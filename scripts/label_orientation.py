"""Etiqueta a mano la orientacion del avion de cada clip.

Muestra de golpe los fotogramas de un clip en un mosaico y espera una tecla.
Una etiqueta por clip, que es la unidad de la division del dataset.

POR QUE A MANO. La orientacion frente/espaldas no esta en ADS-B, que da el
movimiento (llegada o salida) y no la orientacion; y el movimiento tampoco se
puede copiar, porque ADS-B apunta la hora del despegue o del aterrizaje
mientras que el avion se ve rodando bastantes minutos antes o despues. Ver
:mod:`lanzarote_tracker.classification.annotations`.

TECLAS (salen escritas en la propia ventana):

    f  de frente: viene hacia la camara y se le ve el MORRO
    e  de espaldas: se aleja de la camara y se le ve la COLA
    d  de perfil, dudoso o cambia dentro del clip -> fuera del entrenamiento
    x  no se ve ningun avion -> fuera del entrenamiento
    v  alterna entre el mosaico y los fotogramas de uno en uno
    espacio / n  fotograma siguiente      p  fotograma anterior
    z  deshacer el ultimo clip etiquetado
    q o ESC  salir guardando

Se puede cortar y seguir otro dia: cada etiqueta se escribe al momento y al
volver se empieza por el primer clip sin etiquetar.

Uso::

    python scripts/label_orientation.py
    python scripts/label_orientation.py --review          # repasa los ya hechos
    python scripts/label_orientation.py --only front      # repasa solo esos
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from lanzarote_tracker.classification.annotations import (
    ClipLabel,
    annotations_path,
    append_label,
    frames_by_clip,
    label_counts,
    load_labels,
    pending_clips,
    rewrite_labels,
    summarize,
    utc_stamp,
)
from lanzarote_tracker.common.debug import make_grid, make_tile
from lanzarote_tracker.common.io_utils import load_image
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, ClassificationConfig, get_config

_logger = get_logger(__name__)

Image = np.ndarray

#: Tamano de la ventana. El mosaico se reescala para caber en una pantalla
#: normal sin que haya que moverla.
WINDOW_SIZE = (1600, 900)

#: Nombre de la ventana de OpenCV.
WINDOW_NAME = "Etiquetado de orientacion"

#: Alto de la banda de texto que se dibuja encima del mosaico.
HEADER_HEIGHT = 74

#: Como se lee cada etiqueta en la ventana. El criterio se dice en morro y
#: cola porque "de frente" a secas se presta a duda: lo que hay que mirar es si
#: el avion viene hacia la camara (se le ve el morro) o se aleja (se le ve la
#: cola). Un avion de perfil, que rodando por la calle de rodaje es lo
#: habitual, no es ninguna de las dos cosas y va a `unclear`.
LABEL_TEXT: Dict[str, str] = {
    "front": "DE FRENTE (morro)",
    "back": "DE ESPALDAS (cola)",
    "unclear": "de perfil / dudoso",
    "no_plane": "sin avion",
    # Anotacion de MOVIMIENTO (`scripts/label_movement.py`), que reutiliza
    # esta misma ventana. No es la etiqueta del clasificador.
    "landing": "ATERRIZA (tren fuera, baja)",
    "takeoff": "DESPEGA (rota, sube)",
    "taxiing": "solo rueda / no se sabe",
}

#: Color de cada etiqueta en BGR.
LABEL_COLOR: Dict[str, Sequence[int]] = {
    "front": (0, 220, 0),
    "back": (0, 170, 255),
    "unclear": (0, 215, 215),
    "no_plane": (120, 120, 120),
    "landing": (0, 220, 0),
    "takeoff": (0, 170, 255),
    "taxiing": (0, 215, 215),
}


def legend(config: ClassificationConfig) -> str:
    """Construye la linea de teclas que se dibuja en la ventana.

    Args:
        config: Configuracion de clasificacion, de la que salen las teclas.

    Returns:
        El texto de la leyenda.
    """
    parts = [
        f"[{key}] {LABEL_TEXT.get(name, name)}" for key, name in config.labelling_keys.items()
    ]
    parts += ["[v] vista", "[z] deshacer", "[q] salir"]
    return "   ".join(parts)


def draw_header(image: Image, title: str, progress: str, keys: str) -> Image:
    """Pone una banda de texto encima de la imagen.

    Se dibuja sobre una COPIA: las funciones de dibujo de OpenCV modifican el
    array que reciben.

    Args:
        image: Mosaico o fotograma ya compuesto.
        title: Nombre del clip y la vista.
        progress: Resumen del avance.
        keys: Leyenda de teclas.

    Returns:
        Una imagen nueva con la banda encima.
    """
    width = image.shape[1]
    header = np.zeros((HEADER_HEIGHT, width, 3), dtype=np.uint8)
    for text, origin, scale, color in (
        (title, (12, 24), 0.62, (255, 255, 255)),
        (progress, (12, 46), 0.52, (180, 180, 180)),
        (keys, (12, 66), 0.48, (140, 220, 140)),
    ):
        cv2.putText(
            header, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
        )
    return np.vstack([header, image])


def contact_sheet(frames: Sequence[Path], config: ClassificationConfig) -> Optional[Image]:
    """Compone el mosaico con todos los fotogramas de un clip.

    Args:
        frames: Fotogramas del clip, en orden.
        config: Configuracion de clasificacion, de la que salen la rejilla y la
            altura de cada casilla.

    Returns:
        El mosaico, o None si no se pudo leer ningun fotograma.
    """
    tiles: List[Image] = []
    for index, path in enumerate(frames):
        try:
            image = load_image(path)
        except (FileNotFoundError, ValueError) as error:
            _logger.warning("No se pudo leer %s: %s", path.name, error)
            continue
        tiles.append(make_tile(image, f"{index + 1}", config.review_tile_height))
    if not tiles:
        return None
    return make_grid(tiles, config.review_columns)


def single_frame(frames: Sequence[Path], index: int) -> Optional[Image]:
    """Lee un fotograma suelto para mirarlo de cerca.

    Args:
        frames: Fotogramas del clip.
        index: Cual de ellos.

    Returns:
        El fotograma, o None si no se pudo leer.
    """
    try:
        return load_image(frames[index])
    except (FileNotFoundError, IndexError, ValueError) as error:
        _logger.warning("No se pudo leer el fotograma %d: %s", index + 1, error)
        return None


def fit_to_window(image: Image, size: Sequence[int]) -> Image:
    """Reescala una imagen para que quepa en la ventana sin deformarla.

    Args:
        image: Imagen a reescalar.
        size: Tamano de la ventana (ancho, alto).

    Returns:
        La imagen reescalada, o la misma si ya cabe.
    """
    width, height = size
    scale = min(width / float(image.shape[1]), height / float(image.shape[0]), 1.0)
    if scale >= 1.0:
        return image
    new_size = (max(int(image.shape[1] * scale), 1), max(int(image.shape[0] * scale), 1))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def clips_to_show(
    grouped: Dict[str, List[Path]],
    labels: Dict[str, ClipLabel],
    review: bool,
    only: Optional[str],
    restrict: Optional[Sequence[str]] = None,
) -> List[str]:
    """Decide que clips hay que mirar en esta sesion.

    Args:
        grouped: Fotogramas por clip.
        labels: Etiquetas ya puestas.
        review: True para repasar los ya etiquetados en vez de los pendientes.
        only: Si se da, solo los clips con esa etiqueta (implica repaso).
        restrict: Si se da, solo estos clips. Lo usa
            `scripts/label_movement.py` para mirar unicamente los clips cuya
            orientacion ya se conoce, que son los unicos sobre los que la
            tabla de pista predice algo.

    Returns:
        Los nombres de los clips, en orden cronologico.
    """
    if restrict is not None:
        allowed = set(restrict)
        grouped = {clip: frames for clip, frames in grouped.items() if clip in allowed}
    if only is not None:
        return [clip for clip in grouped if labels.get(clip, None) and labels[clip].label == only]
    if review:
        return [clip for clip in grouped if clip in labels]
    return pending_clips(grouped, labels)


def run(
    config: AppConfig,
    review: bool,
    only: Optional[str],
    restrict: Optional[Sequence[str]] = None,
) -> int:
    """Etiqueta los clips uno a uno hasta que se acaben o se salga.

    La ventana y las teclas salen de `config.classification`, asi que este
    mismo bucle sirve para anotar otra cosa cambiando la configuracion: es lo
    que hace `scripts/label_movement.py` con el movimiento.

    Args:
        config: Configuracion de la aplicacion.
        review: True para repasar los clips ya etiquetados.
        only: Repasar solo los clips con esta etiqueta.
        restrict: Si se da, solo se miran estos clips.

    Returns:
        0 si termina correctamente, 1 si no hay nada que etiquetar.
    """
    grouped = frames_by_clip(config.paths)
    if not grouped:
        _logger.error(
            "No hay fotogramas en %s, asi que no hay nada que etiquetar.",
            config.paths.frames,
        )
        return 1

    labels = load_labels(config.paths, config.classification)
    queue = clips_to_show(grouped, labels, review, only, restrict)
    if not queue:
        _logger.info(
            "No queda ningun clip por etiquetar: %s. Usa --review para repasarlos.",
            summarize(list(labels.values()), len(grouped)),
        )
        return 0

    keys = legend(config.classification)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, *WINDOW_SIZE)

    done: List[str] = []
    undone = False
    position = 0
    sheet_view = True
    frame_index = 0

    while 0 <= position < len(queue):
        clip = queue[position]
        frames = grouped[clip]
        if sheet_view:
            view = contact_sheet(frames, config.classification)
            where = f"mosaico, {len(frames)} fotogramas"
        else:
            view = single_frame(frames, frame_index)
            where = f"fotograma {frame_index + 1}/{len(frames)}"

        if view is None:
            _logger.warning("Sin fotogramas legibles en %s; se salta.", clip)
            position += 1
            continue

        current = labels.get(clip)
        mark = f"  ->  {LABEL_TEXT.get(current.label, current.label)}" if current else ""
        title = f"{clip}   ({where}){mark}"
        progress = (
            f"clip {position + 1}/{len(queue)} de esta sesion   |   "
            f"{summarize(list(labels.values()), len(grouped))}"
        )
        shown = draw_header(fit_to_window(view, WINDOW_SIZE), title, progress, keys)
        if current is not None:
            cv2.rectangle(
                shown,
                (0, 0),
                (shown.shape[1] - 1, shown.shape[0] - 1),
                tuple(LABEL_COLOR.get(current.label, (255, 255, 255))),
                3,
            )
        cv2.imshow(WINDOW_NAME, shown)

        key = cv2.waitKey(0) & 0xFF
        character = chr(key).lower() if 32 <= key < 127 else ""

        if key == 27 or character == "q":
            break
        if character == "v":
            sheet_view = not sheet_view
            frame_index = 0
            continue
        if character in ("n", " ") or key == 32:
            frame_index = (frame_index + 1) % len(frames)
            sheet_view = False
            continue
        if character == "p":
            frame_index = (frame_index - 1) % len(frames)
            sheet_view = False
            continue
        if character == "z":
            if not done:
                _logger.info("No hay nada que deshacer todavia.")
                continue
            previous = done.pop()
            labels.pop(previous, None)
            undone = True
            position = queue.index(previous)
            sheet_view = True
            _logger.info("Deshecha la etiqueta de %s; vuelve a mirarlo.", previous)
            continue

        name = config.classification.labelling_keys.get(character)
        if name is None:
            continue

        label = ClipLabel(
            clip=clip, label=name, frames=len(frames), labelled_at=utc_stamp()
        )
        append_label(label, config.paths, config.classification)
        labels[clip] = label
        done.append(clip)
        position += 1
        sheet_view = True
        frame_index = 0

    cv2.destroyAllWindows()

    if undone:
        # Deshacer solo quita la etiqueta de la memoria; el fichero se escribe
        # anadiendo, asi que hay que dejarlo igual que la memoria antes de irse.
        rewrite_labels(labels, config.paths, config.classification)

    counts = label_counts(labels.values())
    usable = counts.get("front", 0) + counts.get("back", 0)
    _logger.info(
        "Etiquetados %d de %d clips en total (%d sirven para entrenar).",
        len(labels),
        len(grouped),
        usable,
    )
    for name in sorted(counts):
        _logger.info("  %-10s %4d", LABEL_TEXT.get(name, name), counts[name])
    _logger.info("Guardado en %s", annotations_path(config.paths, config.classification))
    if usable and min(counts.get("front", 0), counts.get("back", 0)) == 0:
        _logger.warning(
            "Todavia no hay ejemplos de las dos orientaciones: el clasificador "
            "no se puede entrenar hasta que los haya."
        )
    return 0


def main() -> int:
    """Punto de entrada del script.

    Returns:
        El codigo de salida del proceso.
    """
    config = get_config()
    parser = argparse.ArgumentParser(
        description=(
            "Etiqueta a mano si el avion de cada clip se ve de frente o de "
            "espaldas. Una etiqueta por clip; se puede cortar y seguir."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Repasa los clips ya etiquetados en vez de los pendientes.",
    )
    parser.add_argument(
        "--only",
        choices=sorted(set(config.classification.labelling_keys.values())),
        default=None,
        help="Repasa solo los clips con esta etiqueta.",
    )
    args = parser.parse_args()

    setup_logging(config.debug)
    return run(config, review=args.review, only=args.only)


if __name__ == "__main__":
    raise SystemExit(main())
