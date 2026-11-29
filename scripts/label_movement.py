"""Anota a mano si el avion ATERRIZA o DESPEGA, para contrastar la tabla.

PARA QUE SIRVE ESTO, QUE NO ES OBVIO. El clasificador predice la ORIENTACION
del avion (de frente o de espaldas). Para convertir eso en «llegada» o
«salida», `classification/arrival_departure.py` usa una tabla que cruza la
orientacion con la cabecera de pista en uso. **Esa tabla es la unica pieza del
alcance base que no esta medida**: es una hipotesis razonada sobre la geometria
de la camara, y el sistema se apoya en ella para dar su veredicto.

Esto NO entrena nada y NO es una etiqueta del clasificador. Es la anotacion con
la que se comprueba si la tabla acierta, y se cruza con el etiquetado de
orientacion en `scripts/check_runway_table.py`.

POR QUE A MANO Y NO CON ADS-B. Ya se intento y no concluye. ADS-B apunta la
hora del despegue o del aterrizaje, pero el avion se ve rodando por la pista
bastantes minutos antes o despues: en una ventana de +-5 min hay 3,5 vuelos de
media y el 67 % de los clips tienen llegadas Y salidas. Cruzando los clips con
las fichas inequivocas quedan 23, y 20 son salidas: con tres llegadas no se
contrasta nada.

SOLO SE MIRAN LOS CLIPS YA ETIQUETADOS DE FRENTE O DE ESPALDAS, porque son los
unicos sobre los que la tabla predice algo. En los de perfil el sistema se
abstiene, asi que no hay nada que contrastar.

Como se anota:

- se ve el tren desplegado y el avion bajando hacia la pista -> **[a] aterriza**;
- se ve rotar y subir -> **[d] despega**;
- solo rueda, o no se puede saber -> **[r]**. Usala sin miedo: forzar una
  respuesta aqui seria inventar datos, y el contraste los descarta.

Uso::

    python scripts/label_movement.py
    python scripts/label_movement.py --review
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import List

from lanzarote_tracker.classification.annotations import (
    annotations_path,
    frames_by_clip,
    load_labels,
)
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config

_logger = get_logger(__name__)

#: Orientaciones sobre las que la tabla predice una fase. Las demas (de
#: perfil) no se anotan porque no hay nada que contrastar.
PREDICTED_ORIENTATIONS = ("front", "back")


def movement_config(config: AppConfig) -> AppConfig:
    """Devuelve la configuracion que anota MOVIMIENTO en vez de orientacion.

    El bucle de etiquetado esta parametrizado por `config.classification`, asi
    que basta cambiarle el fichero y las teclas para reutilizarlo entero.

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


def main() -> int:
    """Punto de entrada del script.

    Returns:
        0 si termina correctamente, 1 si no hay clips que anotar.
    """
    config = get_config()
    parser = argparse.ArgumentParser(
        description=(
            "Anota a mano si el avion aterriza o despega, para contrastar la "
            "tabla orientacion x cabecera de pista."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "No entrena nada: es la anotacion con la que se comprueba la "
            "tabla. Mira el resultado con "
            "`python scripts/check_runway_table.py`."
        ),
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Repasar los clips ya anotados en vez de los que faltan.",
    )
    args = parser.parse_args()

    setup_logging(config.debug)
    queue = clips_with_orientation(config)
    if not queue:
        _logger.error(
            "No hay clips etiquetados de frente o de espaldas. Etiqueta la "
            "orientacion antes con `python scripts/label_orientation.py`."
        )
        return 1

    moved = movement_config(config)
    _logger.info(
        "%d clips con orientacion conocida. Se anota si ATERRIZA o DESPEGA; "
        "si solo rueda, [r].",
        len(queue),
    )
    _logger.info("Se guarda en %s", annotations_path(moved.paths, moved.classification))

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from label_orientation import run as label

    return label(moved, args.review, None, restrict=queue)


if __name__ == "__main__":
    raise SystemExit(main())
