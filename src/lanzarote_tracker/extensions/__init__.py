"""AMPLIACIONES: NO forman parte del alcance base del proyecto.

Nada de este paquete se usa desde el codigo base. El orden de prioridad
acordado es:

1. :mod:`lanzarote_tracker.extensions.kalman` - filtro de Kalman. STUB.
2. :mod:`lanzarote_tracker.extensions.camera_motion` - compensacion del
   movimiento de camara con homografia. STUB.
3. :mod:`lanzarote_tracker.extensions.live` - funcionamiento en directo.
   IMPLEMENTADA (29/11/2026), por ser la que mas cambia lo que el sistema
   puede hacer. Se ejecuta con `python scripts/run_live.py`.
4. :mod:`lanzarote_tracker.extensions.texture_security` - seguridad reforzada
   con texturas. STUB.

Las que siguen siendo stubs lo son a proposito: cada una es un docstring que
explica que hara y un `raise NotImplementedError` con un mensaje accionable.

La ampliacion en directo USA el sistema base pero no lo modifica: importa sus
piezas y las orquesta. Lo unico suyo que vive fuera de este paquete son sus
parametros, en `config.LiveConfig`, porque la regla de no repartir valores
magicos por el codigo vale tambien para las ampliaciones.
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
