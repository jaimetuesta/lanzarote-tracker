"""Capa de informacion superpuesta al video: FPS, estado y ficha.

Reune en una sola llamada todo lo que se pinta sobre cada fotograma, de modo
que los scripts no tengan que acordarse del orden ni de copiar la imagen.

El FPS va SIEMPRE el ultimo, para que quede por encima de la ficha: el video de
entrega tiene que llevarlo incrustado y visible.
"""

from __future__ import annotations

from dataclasses import replace

from typing import Optional, Tuple

import cv2
import numpy as np

from lanzarote_tracker.common.fps import draw_fps
from lanzarote_tracker.config import IdentificationConfig, VisualizationConfig
from lanzarote_tracker.identification.flight_info import FlightInfo
from lanzarote_tracker.security.types import SecurityState
from lanzarote_tracker.visualization.draw import draw_box, put_text
from lanzarote_tracker.visualization.info_card import draw_info_card

Image = np.ndarray
BoundingBox = Tuple[int, int, int, int]
Color = Tuple[int, int, int]

#: Color del texto segun el estado del desbloqueo, en BGR.
STATE_COLORS = {
    SecurityState.WAITING: (255, 255, 255),
    SecurityState.READING: (0, 255, 255),
    SecurityState.CHECKING: (0, 255, 255),
    SecurityState.UNLOCKED: (0, 255, 0),
    SecurityState.ERROR: (0, 0, 255),
    SecurityState.LOCKED: (0, 0, 255),
}
#: Color de un aviso puntual, en BGR.
NOTICE_COLOR: Color = (0, 165, 255)


#: Altura de fotograma para la que estan pensadas las medidas en pixeles de
#: `VisualizationConfig`: la del material grabado, 1080p.
REFERENCE_HEIGHT = 1080


def scaled_for(frame: Image, config: VisualizationConfig) -> VisualizationConfig:
    """Ajusta las medidas de la capa de informacion al tamano del fotograma.

    POR QUE HACE FALTA, VISTO EL 29/11/2026. Las medidas de la ficha, de la
    fuente y de los margenes estan en PIXELES, y se eligieron mirando los
    clips, que son 1080p. En cuanto el directo paso a pedirse a 720p, la misma
    ficha ocupaba el 30 % del alto del fotograma en vez del 20 %: no es que se
    rompiera, es que estaba dibujada para otro tamano. Escalando con la altura,
    la capa se ve igual de grande en proporcion a cualquier resolucion.

    Args:
        frame: Fotograma sobre el que se va a dibujar.
        config: Configuracion de visualizacion, en medidas de 1080p.

    Returns:
        La configuracion con las medidas en pixeles ajustadas. Si el fotograma
        ya es de 1080 de alto se devuelve la misma, sin tocar.
    """
    factor = frame.shape[0] / float(REFERENCE_HEIGHT)
    if abs(factor - 1.0) < 1e-6:
        return config
    return replace(
        config,
        font_scale=config.font_scale * factor,
        font_thickness=max(int(round(config.font_thickness * factor)), 1),
        box_thickness=max(int(round(config.box_thickness * factor)), 1),
        card_margin=max(int(round(config.card_margin * factor)), 1),
        card_width=max(int(round(config.card_width * factor)), 1),
        card_line_height=max(int(round(config.card_line_height * factor)), 1),
        fps_margin=(
            max(int(round(config.fps_margin[0] * factor)), 0),
            max(int(round(config.fps_margin[1] * factor)), 0),
        ),
    )


def draw_hud(
    frame: Image,
    fps: float,
    bbox: Optional[BoundingBox] = None,
    label: str = "",
    info: Optional[FlightInfo] = None,
    visualization: Optional[VisualizationConfig] = None,
    identification: Optional[IdentificationConfig] = None,
    box_color: Optional[Color] = None,
) -> Image:
    """Dibuja caja, etiqueta, ficha y FPS sobre una COPIA del fotograma.

    El FPS se dibuja SIEMPRE que `visualization.draw_fps` sea True, porque el
    video de entrega debe llevarlo incrustado.

    Args:
        frame: Fotograma de entrada, que NO se modifica.
        fps: FPS actual, de
            :class:`~lanzarote_tracker.common.fps.FpsMeter`.
        bbox: Caja del avion, si hay.
        label: Texto de la caja, p. ej. "avion (seguimiento)".
        info: Ficha del vuelo, si ya se ha identificado.
        visualization: Configuracion de visualizacion.
        identification: Configuracion de identificacion.
        box_color: Color de la caja, para distinguir deteccion de seguimiento.

    Returns:
        Una copia del fotograma con toda la capa de informacion dibujada.
    """
    visualization = scaled_for(frame, visualization or VisualizationConfig())
    annotated = frame

    if bbox is not None:
        annotated = draw_box(annotated, bbox, label, visualization, color=box_color)
    if info is not None:
        annotated = draw_info_card(
            annotated, info, visualization, identification, anchor=visualization.card_anchor
        )
    if visualization.draw_fps:
        annotated = draw_fps(annotated, fps, visualization)

    # Si no se ha dibujado nada, se devuelve una copia igualmente: quien llama
    # no tiene por que saber si habia avion para poder modificar el resultado.
    return annotated if annotated is not frame else frame.copy()


def draw_security_hud(
    frame: Image,
    fps: float,
    state: SecurityState,
    status_message: str,
    progress: float = 0.0,
    bbox: Optional[BoundingBox] = None,
    card_label: str = "",
    notice: str = "",
    visualization: Optional[VisualizationConfig] = None,
) -> Image:
    """Dibuja el estado del desbloqueo sobre una COPIA del fotograma.

    La barra de progreso es lo que hace entendible la espera: sin ella, los N
    fotogramas que tarda en confirmarse una tarjeta parecen que el sistema se
    ha colgado.

    Args:
        frame: Fotograma de la webcam, que NO se modifica.
        fps: FPS actual.
        state: Estado de la maquina, que decide el color.
        status_message: Mensaje de
            :meth:`~lanzarote_tracker.security.sequence_fsm.SequenceFsm.status_message`.
        progress: Fraccion de la lectura en curso, entre 0 y 1.
        bbox: Caja de la tarjeta que se esta viendo, si hay.
        card_label: Texto de la caja, p. ej. "circle/red".
        notice: Aviso puntual que se muestra por encima del estado.
        visualization: Configuracion de visualizacion.

    Returns:
        Una copia del fotograma con el estado dibujado.
    """
    visualization = visualization or VisualizationConfig()
    color = STATE_COLORS.get(state, (255, 255, 255))

    annotated = draw_fps(frame, fps, visualization)
    height, width = annotated.shape[:2]

    if bbox is not None:
        x, y, box_width, box_height = (int(value) for value in bbox)
        cv2.rectangle(
            annotated, (x, y), (x + box_width, y + box_height), color, visualization.box_thickness
        )
        if card_label:
            put_text(annotated, card_label, (x, max(y - 8, 16)), visualization, color=color)

    if notice:
        put_text(
            annotated, notice, (12, height - 72), visualization, color=NOTICE_COLOR, scale=0.6
        )

    put_text(annotated, status_message, (12, height - 46), visualization, color=color, scale=0.7)

    # Barra de progreso de la lectura en curso.
    bar_left, bar_right = 12, width - 12
    cv2.rectangle(annotated, (bar_left, height - 30), (bar_right, height - 16), (60, 60, 60), 1)
    filled = int((bar_right - bar_left) * max(0.0, min(1.0, progress)))
    if filled > 0:
        cv2.rectangle(
            annotated, (bar_left, height - 30), (bar_left + filled, height - 16), color, -1
        )
    return annotated


__all__ = ["STATE_COLORS", "NOTICE_COLOR", "draw_hud", "draw_security_hud"]
