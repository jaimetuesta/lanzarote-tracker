"""Contrasta la tabla orientacion x cabecera contra los clips anotados a mano.

Cruza dos anotaciones independientes del mismo clip: la ORIENTACION
(`data/annotations/orientation.csv`, la del clasificador) y el MOVIMIENTO
(`data/annotations/movement.csv`, anotado con `scripts/label_movement.py`).
La tabla de `classification/arrival_departure.py` dice que fase deberia
deducirse de cada orientacion con la cabecera en uso; aqui se cuenta cuantas
veces acierta.

COMO SE LEE EL RESULTADO, QUE TIENE TRAMPA:

- acierto ALTO: la tabla es correcta para la cabecera con la que se contrasta;
- acierto BAJO: **no** significa que la orientacion no sirva. Significa que la
  tabla esta al reves para estos clips, que es lo mismo que decir que la
  cabecera en uso era la otra. Se arregla cambiando
  `config.classification.runway_in_use`;
- acierto POR EL MEDIO: eso si seria malo. Querria decir que la orientacion no
  predice el movimiento, y entonces el criterio entero se cae. La explicacion
  mas probable seria que la cabecera en uso cambio durante las grabaciones, y
  habria que saber cual estaba en uso en cada clip en vez de fijarla en la
  configuracion.

Uso::

    python scripts/check_runway_table.py
    python scripts/check_runway_table.py --runway 21
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Dict, List, Tuple

from lanzarote_tracker.classification.annotations import load_labels
from lanzarote_tracker.classification.arrival_departure import (
    MOVEMENT_PHASE,
    PHASE_TABLE,
    check_table,
)
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config

_logger = get_logger(__name__)

#: Como se lee cada etiqueta por pantalla.
TEXT: Dict[str, str] = {
    "front": "de frente",
    "back": "de espaldas",
    "landing": "aterriza",
    "takeoff": "despega",
}


def paired_labels(config: AppConfig) -> List[Tuple[str, str]]:
    """Reune los clips que tienen las DOS anotaciones.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        Un par (orientacion, movimiento) por clip, ordenado por clip.
    """
    orientation = load_labels(config.paths, config.classification)
    movement = load_labels(
        config.paths,
        replace(
            config.classification,
            annotations_filename=config.classification.movement_annotations_filename,
            excluded_labels=config.classification.movement_excluded,
        ),
    )
    return [
        (orientation[clip].label, movement[clip].label)
        for clip in sorted(set(orientation) & set(movement))
    ]


def report(evidence, config: AppConfig) -> None:
    """Escribe el recuento y el veredicto.

    Args:
        evidence: Resultado de `check_table`.
        config: Configuracion de la aplicacion.
    """
    orientations = sorted({key[0] for key in PHASE_TABLE})
    movements = sorted(MOVEMENT_PHASE)

    _logger.info(
        "Contrastando la tabla con la cabecera %s sobre %d clips anotados por "
        "las dos vias:",
        evidence.runway,
        evidence.total,
    )
    _logger.info("      %-12s %s", "", "  ".join(f"{TEXT[name]:>10}" for name in movements))
    for orientation in orientations:
        row = "  ".join(
            f"{evidence.counts.get((orientation, movement), 0):>10}"
            for movement in movements
        )
        predicted = PHASE_TABLE[(orientation, evidence.runway)]
        _logger.info("      %-12s %s   <- la tabla dice %s", TEXT[orientation], row, predicted.value)

    if not evidence.total:
        _logger.error(
            "Ningun clip tiene las dos anotaciones. Anota el movimiento con "
            "`python scripts/label_movement.py`."
        )
        return

    _logger.info("   la tabla acierta %d de %d  (%.0f %%)", evidence.agree, evidence.total, 100 * evidence.rate)

    if evidence.verdict == "insuficiente":
        _logger.warning(
            "SIN VEREDICTO: hacen falta al menos %d clips de cada orientacion "
            "y no los hay. Anota mas con `python scripts/label_movement.py`.",
            config.classification.min_clips_per_orientation,
        )
    elif evidence.verdict == "correcta":
        _logger.info(
            "TABLA CORRECTA con la cabecera %s. Deja de ser una hipotesis: ya "
            "se puede decir en el informe que esta contrastada sobre %d clips.",
            evidence.runway,
            evidence.total,
        )
    elif evidence.verdict == "invertida":
        other = sorted({key[1] for key in PHASE_TABLE} - {evidence.runway})[0]
        _logger.warning(
            "TABLA INVERTIDA: acierta el %.0f %%, asi que la cabecera en uso "
            "durante estas grabaciones era la %s y no la %s. Cambia "
            "`config.classification.runway_in_use` a %r y vuelve a mirar.",
            100 * evidence.rate,
            other,
            evidence.runway,
            other,
        )
    else:
        _logger.error(
            "SIN RELACION: acierta el %.0f %%, ni una cosa ni la otra. La "
            "orientacion no predice el movimiento con una cabecera fija. Lo "
            "mas probable es que la cabecera cambiara durante las "
            "grabaciones, y entonces hay que saber cual estaba en uso en cada "
            "clip en vez de fijarla en la configuracion.",
            100 * evidence.rate,
        )


def main() -> int:
    """Punto de entrada del script.

    Returns:
        0 si hay veredicto, 1 si no hay datos suficientes.
    """
    config = get_config()
    parser = argparse.ArgumentParser(
        description=(
            "Contrasta la tabla orientacion x cabecera de pista contra los "
            "clips anotados a mano por las dos vias."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Un acierto bajo no tumba el criterio: quiere decir que la "
            "cabecera en uso era la otra. Lo que lo tumbaria es quedarse por "
            "el medio."
        ),
    )
    parser.add_argument(
        "--runway",
        choices=sorted({key[1] for key in PHASE_TABLE}),
        default=config.classification.runway_in_use,
        help="Cabecera con la que contrastar.",
    )
    args = parser.parse_args()

    setup_logging(config.debug)
    pairs = paired_labels(config)
    evidence = check_table(
        pairs, args.runway, config.classification.min_clips_per_orientation
    )
    report(evidence, config)
    return 0 if evidence.verdict != "insuficiente" else 1


if __name__ == "__main__":
    raise SystemExit(main())
