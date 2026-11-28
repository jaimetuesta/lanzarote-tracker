"""Compara los backends de deteccion sobre los mismos fotogramas.

Genera la figura de comparacion que pide el informe: cada fotograma aparece dos
veces, con la caja del backend `classic` a la izquierda y las del backend
`coco` a la derecha, con su confianza.

El sentido de esto no es elegir el mas bonito, sino poder escribir en la
memoria "el enfoque clasico resuelve esto y falla en aquello, aqui esta la
diferencia medida" en vez de "usamos deep learning".

Uso::

    python scripts/compare_detectors.py --output results/detection
    python scripts/compare_detectors.py --output results/detection --count 24
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from lanzarote_tracker.common.io_utils import write_image
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config
from lanzarote_tracker.detection.base import Detection, PlaneDetector
from lanzarote_tracker.detection.factory import create_detector

_logger = get_logger(__name__)

#: Tamano de cada vista dentro de la figura, en pixeles.
TILE = (480, 270)
#: Color de cada backend en la figura, en BGR.
COLORS = {"classic": (0, 255, 255), "coco": (0, 255, 0)}


def draw_panel(
    frame: np.ndarray,
    detections: List[Detection],
    name: str,
    show_confidence: bool,
) -> np.ndarray:
    """Dibuja las detecciones de un backend sobre una copia del fotograma.

    Args:
        frame: Fotograma de entrada, que NO se modifica.
        detections: Detecciones a dibujar.
        name: Nombre del backend, que da el color y la etiqueta.
        show_confidence: Si se escribe la confianza sobre cada caja. Solo tiene
            sentido en `coco`: el clasico no da una probabilidad.

    Returns:
        La vista ya reescalada al tamano de la figura.
    """
    panel = frame.copy()
    color = COLORS.get(name, (255, 255, 255))
    for detection in detections:
        x, y, width, height = detection.bbox
        cv2.rectangle(panel, (x, y), (x + width, y + height), color, 6)
        if show_confidence:
            cv2.putText(
                panel,
                f"{detection.confidence:.2f}",
                (x, max(y - 12, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                color,
                3,
                cv2.LINE_AA,
            )
    cv2.putText(
        panel, name, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 4, cv2.LINE_AA
    )
    return cv2.resize(panel, TILE, interpolation=cv2.INTER_AREA)


def run_backend(
    detector: PlaneDetector,
    frames: List[np.ndarray],
    top_only: bool,
) -> Tuple[List[List[Detection]], float]:
    """Ejecuta un backend sobre todos los fotogramas y mide su tiempo.

    Args:
        detector: Detector a ejecutar.
        frames: Fotogramas de entrada.
        top_only: Si solo se conserva la mejor deteccion de cada fotograma.

    Returns:
        Una tupla (detecciones por fotograma, milisegundos medios).
    """
    results: List[List[Detection]] = []
    times: List[float] = []
    for frame in frames:
        start = time.perf_counter()
        found = detector.detect(frame)
        times.append(time.perf_counter() - start)
        results.append(found[:1] if top_only else found)
    return results, statistics.mean(times) * 1000.0 if times else 0.0


def main() -> int:
    """Punto de entrada del script.

    Returns:
        0 si termina correctamente, 1 si falta material o el extra `dl`.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compara los backends de deteccion sobre los mismos fotogramas y "
            "genera la figura de comparacion del informe."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    config = get_config()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(config.paths.results) / "detection",
        help="Directorio donde se escribe la figura.",
    )
    parser.add_argument(
        "--count", type=int, default=16, help="Fotogramas a comparar."
    )
    parser.add_argument(
        "--seed", type=int, default=3, help="Semilla del muestreo, para repetirlo."
    )
    args = parser.parse_args()

    setup_logging(config.debug)
    paths = sorted(Path(config.paths.frames).glob("*.jpg"))
    if not paths:
        _logger.error(
            "No hay fotogramas en %s. Extraelos con "
            "`python scripts/extract_frames.py`.",
            config.paths.frames,
        )
        return 1

    random.Random(args.seed).shuffle(paths)
    sample = paths[: args.count]
    frames = [cv2.imread(str(path)) for path in sample]
    frames = [frame for frame in frames if frame is not None]

    panels: List[np.ndarray] = []
    summary: List[str] = []
    for name in ("classic", "coco"):
        detector = create_detector(replace(config.detection, backend=name))
        try:
            results, millis = run_backend(detector, frames, top_only=(name == "classic"))
        except RuntimeError as error:
            _logger.error("%s", error)
            return 1
        found = sum(1 for item in results if item)
        summary.append(f"{name}: {found}/{len(frames)} con deteccion, {millis:.0f} ms/fotograma")
        panels.append(
            [
                draw_panel(frame, item, name, show_confidence=(name == "coco"))
                for frame, item in zip(frames, results)
            ]
        )

    pairs = [np.hstack([left, right]) for left, right in zip(panels[0], panels[1])]
    rows = [np.hstack(pairs[i : i + 2]) for i in range(0, len(pairs) - len(pairs) % 2, 2)]
    figure = np.vstack(rows)
    path = write_image(Path(args.output) / "comparativa_detectores.png", figure)

    print()
    for line in summary:
        print(f"  {line}")
    print(f"\nFigura en {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
