"""Prepara el dataset: fotogramas, recortes del avion y division en particiones.

Tres pasos, encadenados o sueltos:

1. con `--extraer`, saca los fotogramas de los clips a `data/frames/<clip>/`,
   uno de cada `--step`. Cada clip tiene su subdirectorio para no perder de
   donde viene cada fotograma;
2. recorta el avion de cada fotograma etiquetado con el MISMO detector que
   corre en marcha. Recortarlos a mano daria recortes mas limpios de los que
   el clasificador vera luego, y las metricas saldrian infladas;
3. reparte los clips en train, val y test POR CLIPS COMPLETOS y estratificando
   por clase, porque las clases son desiguales (ver `split_by_clip`).

El punto de partida son las ETIQUETAS, no los ficheros de video: los clips se
recortan solo si estan etiquetados.

Uso::

    python scripts/build_dataset.py --extraer
    python scripts/build_dataset.py
    python scripts/build_dataset.py --splits-only
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Dict, List

from lanzarote_tracker.capture.frames import (
    extract_all_frames,
    split_by_clip,
    write_splits,
)
from lanzarote_tracker.classification.annotations import (
    ClipLabel,
    frames_by_clip,
    load_labels,
    usable_labels,
)
from lanzarote_tracker.classification.dataset import crop_box, save_crop
from lanzarote_tracker.common.io_utils import load_image
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config
from lanzarote_tracker.detection.factory import create_detector

_logger = get_logger(__name__)


def usable_clips(config: AppConfig) -> Dict[str, ClipLabel]:
    """Devuelve los clips etiquetados de frente o de espaldas que tienen fotogramas.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        Un diccionario clip -> etiqueta.
    """
    labels = load_labels(config.paths, config.classification)
    available = frames_by_clip(config.paths)
    return {
        label.clip: label
        for label in usable_labels(labels.values())
        if label.clip in available
    }


def extract_crops(config: AppConfig, clips: Dict[str, ClipLabel]) -> Dict[str, int]:
    """Recorta el avion en cada fotograma de cada clip y lo guarda.

    Args:
        config: Configuracion de la aplicacion.
        clips: Clips a recortar, con su etiqueta.

    Returns:
        Cuantos recortes salieron de cada clip.

    Raises:
        RuntimeError: Si el detector no se puede construir.
    """
    detector = create_detector(config.detection)
    frames = frames_by_clip(config.paths)
    written: Dict[str, int] = {}
    missed = 0

    for position, clip in enumerate(sorted(clips), start=1):
        count = 0
        for frame_path in frames[clip]:
            try:
                frame = load_image(frame_path)
            except (FileNotFoundError, ValueError) as error:
                _logger.warning("No se pudo leer %s: %s", frame_path.name, error)
                continue

            best = detector.detect_best(frame)
            if best is None:
                missed += 1
                continue
            try:
                crop = crop_box(frame, best.bbox, config.classification.crop_margin)
            except ValueError as error:
                _logger.warning("Caja inservible en %s: %s", frame_path.name, error)
                continue
            save_crop(crop, clip, frame_path.stem, config.paths)
            count += 1

        written[clip] = count
        if count == 0:
            _logger.warning("Ningun recorte en %s: el detector no vio nada.", clip)
        if position % 20 == 0:
            _logger.info("Recortados %d de %d clips.", position, len(clips))

    if missed:
        _logger.info(
            "El detector no encontro avion en %d fotogramas; se quedan fuera.", missed
        )
    return written


def main() -> int:
    """Punto de entrada del script.

    Returns:
        0 si termina correctamente, 1 si falta material o la division falla.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Recorta el avion de cada fotograma etiquetado y divide los clips "
            "en train, val y test POR CLIPS COMPLETOS y por clases."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="La division nunca se hace por fotogramas sueltos.",
    )
    config = get_config()
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        metavar=("TRAIN", "VAL", "TEST"),
        default=list(config.classification.split_ratios),
        help="Proporciones de cada particion; deben sumar 1.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.classification.random_state,
        help="Semilla del reparto, para que sea reproducible.",
    )
    parser.add_argument(
        "--detector",
        choices=list(config.detection.available_backends),
        default=config.detection.backend,
        help="Backend con el que se sacan los recortes.",
    )
    parser.add_argument(
        "--extraer",
        action="store_true",
        help=(
            "Sacar antes los fotogramas de los clips, uno de cada --step. Es "
            "el paso previo: sin fotogramas no hay nada que recortar."
        ),
    )
    parser.add_argument(
        "--step",
        type=int,
        default=config.capture.frame_step,
        help="Al extraer, guardar uno de cada N fotogramas del clip.",
    )
    parser.add_argument(
        "--splits-only",
        action="store_true",
        help="Rehace solo el reparto, sin volver a recortar.",
    )
    args = parser.parse_args()

    setup_logging(config.debug)
    config = replace(
        config,
        capture=replace(config.capture, frame_step=args.step),
        detection=replace(config.detection, backend=args.detector),
        classification=replace(
            config.classification,
            split_ratios=tuple(args.ratios),
            random_state=args.seed,
        ),
    )

    if args.extraer:
        # Paso previo: de los clips a `data/frames/<clip>/`. Cada clip tiene su
        # subdirectorio para no perder de donde viene cada fotograma, que es
        # imprescindible para dividir el dataset por clips completos.
        try:
            per_clip = extract_all_frames(config.paths, config.capture)
        except FileNotFoundError as error:
            _logger.error("%s", error)
            return 1
        total = sum(len(items) for items in per_clip.values())
        _logger.info("Extraidos %d fotogramas de %d clips.", total, len(per_clip))

    clips = usable_clips(config)
    if not clips:
        _logger.error(
            "No hay ningun clip etiquetado de frente o de espaldas. Etiquetalos "
            "con `python scripts/label_orientation.py`."
        )
        return 1

    counts: Dict[str, int] = {}
    for label in clips.values():
        counts[label.label] = counts.get(label.label, 0) + 1
    _logger.info(
        "%d clips utiles: %s",
        len(clips),
        ", ".join(f"{name} {counts[name]}" for name in sorted(counts)),
    )

    if not args.splits_only:
        try:
            written = extract_crops(config, clips)
        except (RuntimeError, ValueError) as error:
            _logger.error("%s", error)
            return 1
        total = sum(written.values())
        empty = [clip for clip, count in written.items() if count == 0]
        _logger.info("Escritos %d recortes en %s", total, config.paths.crops)
        if empty:
            _logger.warning(
                "%d clips se quedaron sin ningun recorte y no serviran para "
                "entrenar: %s",
                len(empty),
                ", ".join(sorted(empty)[:5]) + (" ..." if len(empty) > 5 else ""),
            )
        # Un clip sin recortes no puede estar en ninguna particion.
        clips = {clip: label for clip, label in clips.items() if written.get(clip, 0)}

    labels_by_clip = {clip: label.label for clip, label in clips.items()}
    try:
        splits = split_by_clip(sorted(clips), config.classification, labels_by_clip)
        paths_written = write_splits(splits, config.paths)
    except ValueError as error:
        _logger.error("%s", error)
        return 1

    classes = sorted(set(labels_by_clip.values()))
    for name in ("train", "val", "test"):
        members: List[str] = list(splits[name])
        detail = ", ".join(
            f"{label} {sum(1 for clip in members if labels_by_clip[clip] == label)}"
            for label in classes
        )
        _logger.info("%-6s %3d clips  (%s)", name, len(members), detail)
    for path in paths_written:
        _logger.info("Escrito %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
