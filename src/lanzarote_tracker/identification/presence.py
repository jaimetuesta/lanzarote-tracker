"""Registro de QUE aviones habia sobre el aeropuerto en cada momento.

POR QUE EXISTE ESTO, MEDIDO EL 30/11/2026. La ficha del vuelo se cruzaba con
el clip por la hora del DESPEGUE o del ATERRIZAJE, que es lo unico que se
guardaba. Y eso falla: el avion se ve en camara mientras rueda, cinco o diez
minutos antes de despegar, asi que su evento cae fuera de la ventana de
busqueda. Comprobado contra el rotulo que el propio directo lleva impreso, la
ficha acertaba en **6 de 10 clips**, y en 3 de los 4 fallos el vuelo correcto
**no estaba registrado**: sus rotulos lo mostraban a 0 kts, 1 kt y 29 km/h, es
decir parado o rodando.

Ensanchar la ventana no arregla eso, solo mete mas candidatos equivocados. Lo
que hace falta es otra pregunta: en vez de «a que vuelo le cuadra mejor el
evento», **«quien estaba en la pista a esta hora y moviendose»**. Para poder
contestarla hay que apuntar donde esta cada avion en CADA sondeo, que es lo que
guarda este modulo.

Es un registro aparte de `flights.jsonl` y mucho mas simple: una linea por
avion y sondeo, sin consultar nada a adsbdb. Los datos de la ficha --modelo,
matricula, ruta-- siguen saliendo de alli; esto solo sirve para elegir DE QUIEN
es la ficha.

OJO: esto solo mejora lo que se grabe a partir de ahora. Los clips ya grabados
no tienen registro de posiciones y siguen cruzandose por la hora del evento.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from lanzarote_tracker.common.log import get_logger
from lanzarote_tracker.config import IdentificationConfig, PathsConfig
from lanzarote_tracker.identification.adsb_client import (
    RawAircraft,
    altitude_ft,
    callsign,
    icao24,
)

_logger = get_logger(__name__)


@dataclass(frozen=True)
class PresenceSample:
    """Un avion visto en un sondeo.

    Attributes:
        recorded_at: Marca de tiempo UNIX del sondeo.
        icao24: Identificador ICAO24 del avion.
        callsign: Indicativo del vuelo.
        altitude_ft: Altura en pies, o None si no la da.
        ground_speed_kt: Velocidad en suelo, en nudos.
        distance_nm: Distancia al aeropuerto en millas nauticas.
    """

    recorded_at: int
    icao24: str
    callsign: str
    altitude_ft: Optional[int]
    ground_speed_kt: float
    distance_nm: float


@dataclass(frozen=True)
class AircraftPresence:
    """Lo que hizo un avion dentro de una ventana de tiempo.

    Attributes:
        icao24: Identificador ICAO24.
        callsign: Indicativo del vuelo.
        samples: Cuantos sondeos se le vio.
        top_speed_kt: Velocidad en suelo mayor que se le vio.
        closest_nm: Lo mas cerca del aeropuerto que estuvo.
        lowest_ft: La altura mas baja que se le vio, o None.
    """

    icao24: str
    callsign: str
    samples: int
    top_speed_kt: float
    closest_nm: float
    lowest_ft: Optional[int]

    def is_moving(self, config: IdentificationConfig) -> bool:
        """Dice si el avion se movio, en vez de estar aparcado.

        Args:
            config: Configuracion de identificacion.

        Returns:
            True si en algun momento fue mas rapido que
            `config.moving_ground_speed_kt`.
        """
        return self.top_speed_kt >= config.moving_ground_speed_kt


def presence_path(
    paths: Optional[PathsConfig] = None,
    config: Optional[IdentificationConfig] = None,
) -> Path:
    """Devuelve la ruta del registro de presencias.

    Args:
        paths: Rutas del proyecto.
        config: Configuracion de identificacion.

    Returns:
        La ruta del JSONL, exista o no.
    """
    paths = paths or PathsConfig()
    config = config or IdentificationConfig()
    return Path(paths.flight_records) / config.presence_filename


def sample_from(
    aircraft: RawAircraft,
    now: int,
    config: Optional[IdentificationConfig] = None,
) -> Optional[PresenceSample]:
    """Construye la muestra de un avion tal cual lo da la API.

    Args:
        aircraft: Avion tal cual lo devuelve la API ADS-B.
        now: Marca de tiempo UNIX del sondeo.
        config: Configuracion de identificacion.

    Returns:
        La muestra, o None si el avion no trae identificador.
    """
    config = config or IdentificationConfig()
    hexcode = icao24(aircraft)
    if not hexcode:
        return None
    return PresenceSample(
        recorded_at=int(now),
        icao24=hexcode,
        callsign=callsign(aircraft),
        altitude_ft=altitude_ft(aircraft, config),
        ground_speed_kt=float(aircraft.get("gs") or 0.0),
        distance_nm=float(aircraft.get("dst") or 0.0),
    )


def append_samples(
    samples: Sequence[PresenceSample],
    paths: Optional[PathsConfig] = None,
    config: Optional[IdentificationConfig] = None,
) -> Optional[Path]:
    """Anade las muestras de un sondeo al registro.

    Se escribe en JSONL, una linea por avion, para poder ir anadiendo sin
    reescribir nada: el seguimiento corre durante horas.

    Args:
        samples: Muestras del sondeo.
        paths: Rutas del proyecto.
        config: Configuracion de identificacion.

    Returns:
        La ruta escrita, o None si no habia nada que escribir.
    """
    if not samples:
        return None
    path = presence_path(paths, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(
                json.dumps(
                    {
                        "t": sample.recorded_at,
                        "icao24": sample.icao24,
                        "callsign": sample.callsign,
                        "alt": sample.altitude_ft,
                        "gs": round(sample.ground_speed_kt, 1),
                        "dst": round(sample.distance_nm, 3),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return path


def load_samples(
    paths: Optional[PathsConfig] = None,
    config: Optional[IdentificationConfig] = None,
) -> List[PresenceSample]:
    """Lee el registro de presencias entero.

    Args:
        paths: Rutas del proyecto.
        config: Configuracion de identificacion.

    Returns:
        Las muestras en el orden en que se escribieron. Vacio si no hay
        registro todavia, que es lo normal para los clips grabados antes de
        que existiera.
    """
    path = presence_path(paths, config)
    if not path.is_file():
        return []

    samples: List[PresenceSample] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            samples.append(
                PresenceSample(
                    recorded_at=int(payload["t"]),
                    icao24=str(payload["icao24"]),
                    callsign=str(payload.get("callsign", "")),
                    altitude_ft=payload.get("alt"),
                    ground_speed_kt=float(payload.get("gs") or 0.0),
                    distance_nm=float(payload.get("dst") or 0.0),
                )
            )
        except (ValueError, KeyError, TypeError) as error:
            _logger.warning("Linea %d del registro de presencias ilegible: %s", number, error)
    return samples


def presence_during(
    samples: Iterable[PresenceSample],
    start: float,
    end: float,
) -> List[AircraftPresence]:
    """Resume que aviones hubo entre dos instantes.

    Args:
        samples: Muestras del registro.
        start: Marca de tiempo UNIX de inicio.
        end: Marca de tiempo UNIX de fin.

    Returns:
        Un resumen por avion, sin ordenar.
    """
    grouped: Dict[str, List[PresenceSample]] = {}
    for sample in samples:
        if start <= sample.recorded_at <= end:
            grouped.setdefault(sample.icao24, []).append(sample)

    found: List[AircraftPresence] = []
    for hexcode, group in grouped.items():
        heights = [item.altitude_ft for item in group if item.altitude_ft is not None]
        found.append(
            AircraftPresence(
                icao24=hexcode,
                callsign=next((item.callsign for item in group if item.callsign), ""),
                samples=len(group),
                top_speed_kt=max(item.ground_speed_kt for item in group),
                closest_nm=min(item.distance_nm for item in group),
                lowest_ft=min(heights) if heights else None,
            )
        )
    return found


def rank_presence(
    presences: Sequence[AircraftPresence],
    config: Optional[IdentificationConfig] = None,
) -> List[AircraftPresence]:
    """Ordena los aviones por lo probable que es que sean el que se ve.

    EL CRITERIO, Y POR QUE ESE. La camara sigue al avion que se mueve: un
    aparcado en el muelle no es lo que se esta grabando. Asi que primero van
    los que SE MOVIERON, y entre ellos el que estuvo mas cerca del aeropuerto,
    que es donde apunta la camara. A igualdad, el que se vio durante mas
    sondeos, porque llevaba mas rato ahi.

    Args:
        presences: Resumenes a ordenar.
        config: Configuracion de identificacion.

    Returns:
        Los resumenes, del mas probable al menos.
    """
    config = config or IdentificationConfig()
    return sorted(
        presences,
        key=lambda item: (
            not item.is_moving(config),
            item.closest_nm,
            -item.samples,
            item.icao24,
        ),
    )


__all__ = [
    "AircraftPresence",
    "PresenceSample",
    "append_samples",
    "load_samples",
    "presence_during",
    "presence_path",
    "rank_presence",
    "sample_from",
]
