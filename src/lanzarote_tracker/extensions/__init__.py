"""AMPLIACIONES: NO forman parte del alcance base del proyecto.

Nada de este paquete se usa desde el codigo base. El orden de prioridad
acordado es:

1. :mod:`lanzarote_tracker.extensions.kalman` - filtro de Kalman. STUB.
2. :mod:`lanzarote_tracker.extensions.camera_motion` - compensacion del
   movimiento de camara con homografia. STUB.
3. :mod:`lanzarote_tracker.extensions.live` - funcionamiento en directo.
   Implementada. Se ejecuta con `python scripts/run_live.py`.
4. :mod:`lanzarote_tracker.extensions.texture_security` - seguridad reforzada
   con texturas. STUB.

Las demas solo tienen la descripcion de lo que haran y un
`raise NotImplementedError`.

La ampliacion en directo usa el sistema base sin modificarlo. Sus parametros
estan en `config.LiveConfig`.
"""

from __future__ import annotations

from lanzarote_tracker.extensions.live import (
    EpisodeEvent,
    EpisodeTracker,
    FlightBoard,
    FrameGrabber,
    LiveFrame,
    LivePipeline,
)

__all__ = [
    "kalman",
    "camera_motion",
    "live",
    "texture_security",
    "EpisodeEvent",
    "EpisodeTracker",
    "FlightBoard",
    "FrameGrabber",
    "LiveFrame",
    "LivePipeline",
]
