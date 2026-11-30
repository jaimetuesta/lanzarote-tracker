"""Etiquetas de orientacion puestas a mano, una por clip.

POR QUE A MANO Y NO DESDE ADS-B. Lo que el clasificador predice es la
ORIENTACION (el avion se ve de frente o de espaldas), y eso ADS-B no lo sabe:
ADS-B da el MOVIMIENTO (llegada o salida), que es otra cosa y que ademas solo
se obtiene con la hora del despegue o del aterrizaje. El avion se ve rodando
por la pista bastantes minutos antes de despegar o despues de aterrizar, asi
que cruzar un clip con las fichas por cercania en el tiempo acierta poco:
medido sobre los 191 clips, en una ventana de +-5 min hay 3,5 vuelos distintos
de media y en el 67 % de los clips hay llegadas Y salidas a la vez. Por eso la
verdad de referencia del proyecto se pone a mano, con
``scripts/label_orientation.py``, y el movimiento de ADS-B queda como contraste
independiente.

UNA ETIQUETA POR CLIP, no por fotograma. La division del dataset es por clips
completos (dos fotogramas del mismo clip son casi identicos), asi que la unidad
natural de etiquetado es el clip. Si dentro de un clip la orientacion cambia,
se marca ``unclear`` y el clip se queda fuera del entrenamiento.

El fichero es un CSV en ``data/annotations/``, que se escribe con cada etiqueta
para que una interrupcion no pierda el trabajo hecho.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from lanzarote_tracker.common.log import get_logger
from lanzarote_tracker.config import AppConfig, ClassificationConfig, PathsConfig

_logger = get_logger(__name__)

#: Columnas del CSV, en orden.
FIELDNAMES: Tuple[str, ...] = ("clip", "label", "frames", "labelled_at")

#: Nombre de fotograma del reparto ligero: ``clip_20261128T121109Z_f000315.jpg``.
_FLAT_FRAME = re.compile(r"^(clip_\d{8}T\d{6}Z)_f\d+$")

#: Extensiones de imagen que se admiten como fotogramas.
_FRAME_SUFFIXES: Tuple[str, ...] = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class ClipLabel:
    """Etiqueta de orientacion de un clip entero.

    Attributes:
        clip: Nombre del clip sin extension, p. ej. ``clip_20261128T121109Z``.
        label: Una de `ClassificationConfig.labelling_keys`, es decir "front",
            "back", "unclear" o "no_plane".
        frames: Cuantos fotogramas se miraron para decidirla.
        labelled_at: Marca de tiempo UTC en ISO 8601 de cuando se puso.
    """

    clip: str
    label: str
    frames: int = 0
    labelled_at: str = ""

    @property
    def is_usable(self) -> bool:
        """True si la etiqueta sirve para entrenar.

        Lo que la deja fuera esta en `ClassificationConfig.excluded_labels`.
        Hoy solo queda fuera `no_plane`: un clip sin avion no ensena nada,
        mientras que uno de perfil si, porque es la clase con la que el sistema
        aprende a no pronunciarse.
        """
        return self.label not in ClassificationConfig().excluded_labels


def annotations_path(
    paths: Optional[PathsConfig] = None,
    config: Optional[ClassificationConfig] = None,
) -> Path:
    """Devuelve la ruta del CSV de etiquetas.

    Args:
        paths: Rutas del proyecto.
        config: Configuracion de clasificacion, de la que sale el nombre.

    Returns:
        La ruta del fichero, exista o no.
    """
    paths = paths or PathsConfig()
    config = config or ClassificationConfig()
    return Path(paths.annotations) / config.annotations_filename


def clip_name_of(frame_path: Path) -> Optional[str]:
    """Deduce a que clip pertenece un fotograma.

    Se admiten los dos repartos que hay en `data/frames/`: una carpeta por clip
    (``clip_X/frame_000030.png``, que es lo que escribe
    `scripts/build_dataset.py --extraer`) y los fotogramas sueltos con el clip en el
    nombre (``clip_X_f000315.jpg``, que es lo que llega en el envio ligero de
    `scripts/prepare_share.py`).

    Args:
        frame_path: Ruta del fotograma.

    Returns:
        El nombre del clip, o None si el fichero no sigue ninguno de los dos
        repartos.
    """
    if frame_path.suffix.lower() not in _FRAME_SUFFIXES:
        return None
    flat = _FLAT_FRAME.match(frame_path.stem)
    if flat is not None:
        return flat.group(1)
    parent = frame_path.parent.name
    return parent if parent.startswith("clip_") else None


def frames_by_clip(paths: Optional[PathsConfig] = None) -> Dict[str, List[Path]]:
    """Agrupa por clip todos los fotogramas extraidos.

    Args:
        paths: Rutas del proyecto.

    Returns:
        Un diccionario clip -> fotogramas ordenados por nombre, que es el orden
        temporal porque el nombre lleva el indice del fotograma. Los clips van
        en orden alfabetico, que por como se nombran es el cronologico.
    """
    paths = paths or PathsConfig()
    root = Path(paths.frames)
    grouped: Dict[str, List[Path]] = {}
    if not root.is_dir():
        _logger.warning(
            "No hay fotogramas en %s. Extraelos antes con "
            "`python scripts/build_dataset.py --extraer`.",
            root,
        )
        return grouped

    for frame_path in root.rglob("*"):
        if not frame_path.is_file():
            continue
        clip = clip_name_of(frame_path)
        if clip is not None:
            grouped.setdefault(clip, []).append(frame_path)

    return {clip: sorted(grouped[clip]) for clip in sorted(grouped)}


def load_labels(
    paths: Optional[PathsConfig] = None,
    config: Optional[ClassificationConfig] = None,
) -> Dict[str, ClipLabel]:
    """Lee las etiquetas ya puestas.

    Args:
        paths: Rutas del proyecto.
        config: Configuracion de clasificacion.

    Returns:
        Un diccionario clip -> etiqueta. Vacio si todavia no se ha etiquetado
        nada. Si un clip aparece repetido gana la ultima linea, que es la mas
        reciente: asi `scripts/label_orientation.py` puede corregir una
        etiqueta escribiendola otra vez en vez de reescribir el fichero.
    """
    path = annotations_path(paths, config)
    if not path.is_file():
        return {}

    labels: Dict[str, ClipLabel] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            clip = (row.get("clip") or "").strip()
            label = (row.get("label") or "").strip()
            if not clip or not label:
                continue
            try:
                frames = int(row.get("frames") or 0)
            except ValueError:
                frames = 0
            labels[clip] = ClipLabel(
                clip=clip,
                label=label,
                frames=frames,
                labelled_at=(row.get("labelled_at") or "").strip(),
            )
    return labels


def append_label(
    label: ClipLabel,
    paths: Optional[PathsConfig] = None,
    config: Optional[ClassificationConfig] = None,
) -> Path:
    """Anade una etiqueta al CSV, creandolo con su cabecera si hace falta.

    Se escribe una etiqueta por vez, en vez de todas al final, para que cortar
    el etiquetado a medias no pierda lo ya hecho.

    Args:
        label: Etiqueta a guardar.
        paths: Rutas del proyecto.
        config: Configuracion de clasificacion.

    Returns:
        La ruta del CSV.
    """
    path = annotations_path(paths, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(
            {
                "clip": label.clip,
                "label": label.label,
                "frames": label.frames,
                "labelled_at": label.labelled_at or utc_stamp(),
            }
        )
    return path


def rewrite_labels(
    labels: Dict[str, ClipLabel],
    paths: Optional[PathsConfig] = None,
    config: Optional[ClassificationConfig] = None,
) -> Path:
    """Reescribe el CSV entero a partir de las etiquetas en memoria.

    Hace falta para DESHACER. Durante el etiquetado se anade una linea por
    etiqueta, asi que deshacer deja en el fichero una linea que ya no vale: si
    el clip se vuelve a etiquetar no importa, porque gana la ultima, pero si se
    sale sin volver a etiquetarlo el clip aparecerla etiquetado al dia
    siguiente. Reescribir al salir deja el fichero igual que la memoria.

    Args:
        labels: Etiquetas buenas, clip -> etiqueta.
        paths: Rutas del proyecto.
        config: Configuracion de clasificacion.

    Returns:
        La ruta del CSV.
    """
    path = annotations_path(paths, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for clip in sorted(labels):
            label = labels[clip]
            writer.writerow(
                {
                    "clip": label.clip,
                    "label": label.label,
                    "frames": label.frames,
                    "labelled_at": label.labelled_at or utc_stamp(),
                }
            )
    return path


def utc_stamp() -> str:
    """Devuelve la hora actual en UTC, en ISO 8601 y al segundo.

    Returns:
        La marca de tiempo, p. ej. ``2026-11-29T10:42:11Z``.
    """
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pending_clips(
    available: Iterable[str],
    labelled: Dict[str, ClipLabel],
) -> List[str]:
    """Devuelve los clips que todavia no tienen etiqueta.

    Args:
        available: Clips de los que hay fotogramas.
        labelled: Etiquetas ya puestas.

    Returns:
        Los clips pendientes, en el mismo orden en que llegan.
    """
    return [clip for clip in available if clip not in labelled]


def label_counts(labels: Iterable[ClipLabel]) -> Dict[str, int]:
    """Cuenta cuantos clips hay de cada etiqueta.

    Args:
        labels: Etiquetas a contar.

    Returns:
        Un diccionario etiqueta -> numero de clips.
    """
    counts: Dict[str, int] = {}
    for label in labels:
        counts[label.label] = counts.get(label.label, 0) + 1
    return counts


def usable_labels(labels: Iterable[ClipLabel]) -> List[ClipLabel]:
    """Filtra las etiquetas que sirven para entrenar.

    Args:
        labels: Etiquetas a filtrar.

    Returns:
        Las que entrenan: hoy "front", "back" y "unclear" (de perfil). Fuera
        se queda `no_plane`, que no ensena nada.
    """
    return [label for label in labels if label.is_usable]


def summarize(labels: Sequence[ClipLabel], total: int) -> str:
    """Resume el avance del etiquetado en una linea.

    Args:
        labels: Etiquetas puestas hasta ahora.
        total: Clips que hay en total.

    Returns:
        Un texto del tipo ``37/187 etiquetados - front 20, back 15, unclear 2``.
    """
    counts = label_counts(labels)
    detail = ", ".join(f"{name} {counts[name]}" for name in sorted(counts))
    return f"{len(labels)}/{total} etiquetados" + (f" - {detail}" if detail else "")


#: Orientaciones sobre las que la tabla de pista predice una fase. Son las
#: unicas clips sobre los que tiene sentido anotar el movimiento.
PREDICTED_ORIENTATIONS: Tuple[str, ...] = ("front", "back")


def movement_config(config: AppConfig) -> AppConfig:
    """Devuelve la configuracion que anota MOVIMIENTO en vez de orientacion.

    El etiquetador esta parametrizado por `config.classification`, asi que
    basta cambiarle el fichero y las teclas para que el mismo bucle sirva para
    anotar otra cosa.

    NO ES LA ETIQUETA DEL CLASIFICADOR. El clasificador predice la orientacion
    (frente/espaldas); el movimiento (aterriza/despega) solo sirve para
    contrastar la tabla orientacion x cabecera de pista.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        La misma configuracion con el vocabulario de movimiento.
    """
    classification = config.classification
    return replace(
        config,
        classification=replace(
            classification,
            annotations_filename=classification.movement_annotations_filename,
            labelling_keys=dict(classification.movement_keys),
            excluded_labels=classification.movement_excluded,
        ),
    )


def clips_with_orientation(config: AppConfig) -> List[str]:
    """Reune los clips etiquetados de frente o de espaldas que tienen fotogramas.

    Son los unicos sobre los que la tabla de pista predice algo: en los de
    perfil el sistema se abstiene y no hay nada que contrastar.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        Los nombres de esos clips, ordenados.
    """
    labels = load_labels(config.paths, config.classification)
    available = frames_by_clip(config.paths)
    return sorted(
        clip
        for clip, label in labels.items()
        if label.label in PREDICTED_ORIENTATIONS and clip in available
    )


__all__ = [
    "FIELDNAMES",
    "ClipLabel",
    "annotations_path",
    "append_label",
    "clip_name_of",
    "frames_by_clip",
    "movement_config",
    "clips_with_orientation",
    "PREDICTED_ORIENTATIONS",
    "label_counts",
    "load_labels",
    "pending_clips",
    "rewrite_labels",
    "summarize",
    "usable_labels",
    "utc_stamp",
]
