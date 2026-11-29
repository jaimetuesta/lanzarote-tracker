"""Recortes del avion y particiones, listos para entrenar y medir.

El clasificador no ve el fotograma entero, sino el RECORTE que le da la caja
del seguidor. Asi que el dataset tambien son recortes, y se sacan con el MISMO
detector que corre en marcha: si se recortaran a mano, el clasificador
aprenderia sobre recortes mas limpios de los que luego va a recibir y las
metricas del informe saldrian infladas.

Un recorte por fotograma, guardado en ``data/crops/<clip>/<fotograma>.jpg``.
La etiqueta no va en el nombre: es la del clip, que esta en
``data/annotations/orientation.csv`` (ver
:mod:`lanzarote_tracker.classification.annotations`). Y la particion tampoco,
que esta en ``data/splits/``: asi se puede rehacer el reparto sin volver a
recortar nada.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from lanzarote_tracker.classification.annotations import ClipLabel
from lanzarote_tracker.common.io_utils import load_image, write_image
from lanzarote_tracker.common.log import get_logger
from lanzarote_tracker.config import PathsConfig

Image = np.ndarray

_logger = get_logger(__name__)

#: Extension con la que se guardan los recortes. JPEG porque son miles y la
#: perdida es irrelevante para SIFT, que trabaja sobre gradientes.
CROP_EXTENSION = ".jpg"


def crops_dir_for(clip: str, paths: Optional[PathsConfig] = None) -> Path:
    """Devuelve el directorio de recortes de un clip.

    Args:
        clip: Nombre del clip.
        paths: Rutas del proyecto.

    Returns:
        El directorio, exista o no.
    """
    paths = paths or PathsConfig()
    return Path(paths.crops) / clip


def save_crop(
    image: Image,
    clip: str,
    frame_stem: str,
    paths: Optional[PathsConfig] = None,
) -> Path:
    """Guarda el recorte de un fotograma.

    Args:
        image: Recorte del avion.
        clip: Clip al que pertenece.
        frame_stem: Nombre del fotograma sin extension.
        paths: Rutas del proyecto.

    Returns:
        La ruta escrita.
    """
    directory = crops_dir_for(clip, paths)
    directory.mkdir(parents=True, exist_ok=True)
    return write_image(directory / f"{frame_stem}{CROP_EXTENSION}", image)


def crops_by_clip(paths: Optional[PathsConfig] = None) -> Dict[str, List[Path]]:
    """Agrupa por clip los recortes ya generados.

    Args:
        paths: Rutas del proyecto.

    Returns:
        Un diccionario clip -> recortes ordenados por nombre, que es el orden
        temporal. Vacio si todavia no se ha generado ninguno.
    """
    paths = paths or PathsConfig()
    root = Path(paths.crops)
    if not root.is_dir():
        return {}

    grouped: Dict[str, List[Path]] = {}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        found = sorted(directory.glob(f"*{CROP_EXTENSION}"))
        if found:
            grouped[directory.name] = found
    return grouped


def crop_box(
    frame: Image,
    bbox: Tuple[int, int, int, int],
    margin: float = 0.0,
) -> Image:
    """Recorta una caja de un fotograma, con un margen opcional.

    La caja se ajusta a los bordes del fotograma antes de recortar: una caja
    que se sale devolveria un recorte vacio sin avisar.

    Args:
        frame: Fotograma completo.
        bbox: Caja (x, y, ancho, alto).
        margin: Fraccion del lado que se anade por cada lado.

    Returns:
        El recorte.

    Raises:
        ValueError: Si la caja no deja ningun pixel dentro del fotograma.
    """
    height, width = frame.shape[:2]
    x, y, box_width, box_height = (int(round(value)) for value in bbox)
    pad_x = int(round(box_width * margin))
    pad_y = int(round(box_height * margin))

    left = max(x - pad_x, 0)
    top = max(y - pad_y, 0)
    right = min(x + box_width + pad_x, width)
    bottom = min(y + box_height + pad_y, height)
    if right <= left or bottom <= top:
        raise ValueError(f"La caja {bbox} no deja ningun pixel dentro del fotograma.")
    return frame[top:bottom, left:right]


def load_split(
    clips: Sequence[str],
    labels: Dict[str, ClipLabel],
    paths: Optional[PathsConfig] = None,
) -> Tuple[List[Image], List[str], List[str]]:
    """Carga los recortes de unos clips con su etiqueta.

    Args:
        clips: Clips de la particion.
        labels: Etiqueta de cada clip.
        paths: Rutas del proyecto.

    Returns:
        Tres listas de la misma longitud: los recortes, su etiqueta y el clip
        del que sale cada uno. El clip hace falta para poder medir tambien POR
        CLIP, no solo por recorte: un clip con muchos fotogramas pesaria mas
        que otro en la media si solo se contaran recortes.
    """
    grouped = crops_by_clip(paths)
    images: List[Image] = []
    names: List[str] = []
    sources: List[str] = []

    for clip in clips:
        label = labels.get(clip)
        if label is None:
            continue
        for path in grouped.get(clip, []):
            try:
                images.append(load_image(path))
            except (FileNotFoundError, ValueError) as error:
                _logger.warning("No se pudo leer el recorte %s: %s", path.name, error)
                continue
            names.append(label.label)
            sources.append(clip)

    return images, names, sources


def majority_label(labels: Sequence[str], margin: float = 0.0) -> Optional[str]:
    """Devuelve la etiqueta mas repetida de un clip.

    El sistema decide por clip, no por fotograma suelto: `PhaseDecider` ya pide
    varios fotogramas coherentes antes de pronunciarse. Asi que para medir por
    clip se agregan las predicciones de sus recortes por mayoria.

    Args:
        labels: Predicciones de los recortes de un clip.
        margin: Ventaja minima del lider sobre el segundo, en fraccion de los
            votos. Es `ClassificationConfig.decision_margin`, y se pasa para
            que medir y ejecutar usen LA MISMA REGLA: si aqui se midiera con
            mayoria simple y en marcha se exigiera ventaja, el numero del
            informe no describiria el sistema.

    Returns:
        La etiqueta mas votada, o None si no hay votos o si el lider no saca
        la ventaja pedida. None significa que el clip se queda sin prediccion,
        que es lo mismo que hace `PhaseDecider` en marcha.
    """
    if not labels:
        return None
    counts: Dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    runner_up = ordered[1][1] if len(ordered) > 1 else 0
    if (ordered[0][1] - runner_up) <= margin * len(labels):
        return None
    return ordered[0][0]


def resize_for_report(image: Image, height: int) -> Image:
    """Reescala un recorte a una altura fija, para las figuras del informe.

    Args:
        image: Recorte.
        height: Altura destino en pixeles.

    Returns:
        El recorte reescalado, sin deformar.
    """
    scale = height / float(image.shape[0])
    width = max(int(round(image.shape[1] * scale)), 1)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


__all__ = [
    "CROP_EXTENSION",
    "crop_box",
    "crops_by_clip",
    "crops_dir_for",
    "load_split",
    "majority_label",
    "resize_for_report",
    "save_crop",
]
