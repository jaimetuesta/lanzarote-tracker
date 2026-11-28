"""Dibujo de cajas, contornos y etiquetas sobre los fotogramas.

Todas las funciones de este modulo COPIAN la imagen antes de dibujar: las
funciones de dibujo de OpenCV (cv2.rectangle, cv2.putText, cv2.drawContours)
modifican el array que reciben, y si no se copia se estropea el fotograma
original que el resto del pipeline todavia necesita.

El texto se dibuja siempre dos veces, primero un contorno oscuro grueso y
encima el color: sobre el cielo claro de Lanzarote un texto blanco a secas se
vuelve ilegible, y sobre el asfalto uno oscuro tambien.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from lanzarote_tracker.config import VisualizationConfig

Image = np.ndarray
BoundingBox = Tuple[int, int, int, int]
Contour = np.ndarray
Color = Tuple[int, int, int]

#: Color del contorno que se dibuja debajo del texto, en BGR.
TEXT_OUTLINE_COLOR: Color = (0, 0, 0)
#: Grosor extra del contorno respecto al del texto.
TEXT_OUTLINE_EXTRA: int = 2


def put_text(
    image: Image,
    text: str,
    origin: Tuple[int, int],
    config: VisualizationConfig,
    color: Optional[Color] = None,
    scale: Optional[float] = None,
) -> None:
    """Escribe texto legible sobre cualquier fondo, EN SITIO.

    Es la unica funcion del modulo que modifica la imagen que recibe: la usan
    las demas, que si copian antes. No se exporta por eso.

    Args:
        image: Imagen sobre la que escribir, que SI se modifica.
        text: Texto a escribir.
        origin: Esquina inferior izquierda del texto.
        config: Configuracion de visualizacion.
        color: Color del texto; por defecto el de la configuracion.
        scale: Tamano de la fuente; por defecto el de la configuracion.
    """
    scale = config.font_scale if scale is None else scale
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        TEXT_OUTLINE_COLOR,
        config.font_thickness + TEXT_OUTLINE_EXTRA,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color or config.text_color,
        config.font_thickness,
        cv2.LINE_AA,
    )


def draw_box(
    frame: Image,
    bbox: BoundingBox,
    label: str = "",
    config: Optional[VisualizationConfig] = None,
    color: Optional[Color] = None,
) -> Image:
    """Dibuja un recuadro, con su etiqueta encima, sobre una copia del fotograma.

    Si la caja esta pegada al borde superior, la etiqueta se pone DENTRO en vez
    de encima: si no, se saldria del fotograma y no se leeria.

    Args:
        frame: Fotograma de entrada, que NO se modifica.
        bbox: Caja (x, y, ancho, alto) en pixeles.
        label: Texto a escribir sobre la caja; vacio para no escribir nada.
        config: Configuracion de visualizacion (grosor, colores, fuente).
        color: Color BGR que sustituye al de la configuracion. Sirve para
            distinguir una caja de deteccion de una de seguimiento.

    Returns:
        Una copia del fotograma con la caja dibujada.
    """
    config = config or VisualizationConfig()
    annotated = frame.copy()
    box_color = color or config.box_color

    x, y, width, height = (int(value) for value in bbox)
    cv2.rectangle(
        annotated, (x, y), (x + width, y + height), box_color, config.box_thickness
    )

    if label:
        above = y - 8
        origin = (x, above if above > 16 else y + 20)
        put_text(annotated, label, origin, config, color=box_color)
    return annotated


def draw_contours(
    frame: Image,
    contours: Sequence[Contour],
    config: Optional[VisualizationConfig] = None,
    color: Optional[Color] = None,
) -> Image:
    """Dibuja contornos sobre una copia del fotograma.

    Args:
        frame: Fotograma de entrada, que NO se modifica.
        contours: Contornos devueltos por cv2.findContours.
        config: Configuracion de visualizacion.
        color: Color BGR que sustituye al de la configuracion.

    Returns:
        Una copia del fotograma con los contornos dibujados.
    """
    config = config or VisualizationConfig()
    annotated = frame.copy()
    if contours:
        cv2.drawContours(
            annotated, list(contours), -1, color or config.box_color, config.box_thickness
        )
    return annotated


def draw_text(
    frame: Image,
    text: str,
    origin: Tuple[int, int],
    config: Optional[VisualizationConfig] = None,
    color: Optional[Color] = None,
) -> Image:
    """Escribe una linea de texto sobre una copia del fotograma.

    Args:
        frame: Fotograma de entrada, que NO se modifica.
        text: Texto a escribir.
        origin: Esquina inferior izquierda del texto, en pixeles.
        config: Configuracion de visualizacion.
        color: Color BGR que sustituye al de la configuracion.

    Returns:
        Una copia del fotograma con el texto dibujado.
    """
    config = config or VisualizationConfig()
    annotated = frame.copy()
    put_text(annotated, text, origin, config, color=color)
    return annotated


def draw_tracks(
    frame: Image,
    points: np.ndarray,
    previous_points: Optional[np.ndarray] = None,
    config: Optional[VisualizationConfig] = None,
) -> Image:
    """Dibuja los puntos del flujo optico y sus trayectorias.

    Practica 5: es la visualizacion habitual de Lucas-Kanade, con una linea
    entre la posicion anterior y la actual de cada punto. Sirve para ver de un
    vistazo si el seguimiento esta agarrado al avion o se le ha ido al fondo.

    Args:
        frame: Fotograma de entrada, que NO se modifica.
        points: Puntos actuales, con forma (N, 1, 2) o (N, 2).
        previous_points: Puntos en el fotograma anterior, para las trayectorias.
        config: Configuracion de visualizacion.

    Returns:
        Una copia del fotograma con los puntos y las lineas dibujados.
    """
    config = config or VisualizationConfig()
    annotated = frame.copy()
    if points is None or len(points) == 0:
        return annotated

    current = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    earlier = (
        np.asarray(previous_points, dtype=np.float32).reshape(-1, 2)
        if previous_points is not None and len(previous_points)
        else None
    )

    for index, (x, y) in enumerate(current):
        point = (int(round(x)), int(round(y)))
        if earlier is not None and index < len(earlier):
            before = (int(round(earlier[index][0])), int(round(earlier[index][1])))
            cv2.line(annotated, before, point, config.box_color, 1, cv2.LINE_AA)
        cv2.circle(annotated, point, 3, config.box_color, -1, cv2.LINE_AA)
    return annotated


def draw_mask_regions(
    frame: Image,
    regions: Sequence[BoundingBox],
    config: Optional[VisualizationConfig] = None,
) -> Image:
    """Tapa unas zonas del fotograma con negro, sobre una copia.

    Se usa para los rotulos fijos del stream del aeropuerto. El de arriba a la
    derecha incluye una FOTO DE UN AVION, asi que cualquier detector se
    dispararia con ella antes que con el avion de la pista.

    Args:
        frame: Fotograma de entrada, que NO se modifica.
        regions: Zonas a tapar, cada una como (x, y, ancho, alto).
        config: Configuracion de visualizacion, sin usar de momento.

    Returns:
        Una copia del fotograma con esas zonas en negro.
    """
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    for x, y, region_width, region_height in regions:
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1 = min(width, int(x) + int(region_width))
        y1 = min(height, int(y) + int(region_height))
        if x1 > x0 and y1 > y0:
            annotated[y0:y1, x0:x1] = 0
    return annotated


__all__ = [
    "TEXT_OUTLINE_COLOR",
    "draw_box",
    "draw_contours",
    "draw_text",
    "draw_tracks",
    "draw_mask_regions",
]
