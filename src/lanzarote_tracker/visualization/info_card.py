"""Ficha de datos superpuesta al video.

Dibuja un panel semitransparente con los datos fijos del vuelo: modelo,
matricula, origen y destino. Sin altura, sin velocidad y sin posicion.

El panel se compone con cv2.addWeighted sobre una copia del fotograma, que es
la forma habitual de conseguir transparencia en OpenCV: se dibuja el
rectangulo opaco sobre una capa aparte y se mezcla con el fotograma usando
`VisualizationConfig.card_alpha`. La transparencia importa porque la ficha se
superpone al cielo o al terminal, y un panel opaco taparia justo la parte de
la imagen que el espectador quiere ver.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from lanzarote_tracker.config import IdentificationConfig, VisualizationConfig
from lanzarote_tracker.identification.flight_info import FlightInfo
from lanzarote_tracker.visualization.draw import put_text

Image = np.ndarray

#: Esquinas admitidas para anclar la ficha.
ANCHORS = ("top-left", "top-right", "bottom-left", "bottom-right")
#: Separacion entre la columna de etiquetas y la de valores, en pixeles.
LABEL_GAP = 12


def text_width(text: str, config: VisualizationConfig) -> int:
    """Mide lo que ocupa un texto con la fuente de la configuracion.

    Hace falta medir de verdad y no estimar: "Llegada o salida" y
    "Hora de despegue" son mucho mas anchos que "Modelo", y con una columna de
    ancho fijo la etiqueta se comia el valor. Se vio al dibujar la ficha sobre
    un fotograma real, no en los tests.

    Args:
        text: Texto a medir.
        config: Configuracion de visualizacion.

    Returns:
        El ancho en pixeles.
    """
    (width, _), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, config.font_scale, config.font_thickness
    )
    return int(width)


def card_lines(
    info: FlightInfo,
    identification: IdentificationConfig,
) -> List[Tuple[str, str]]:
    """Devuelve las lineas de la ficha como pares (etiqueta, valor).

    Args:
        info: Datos del vuelo.
        identification: Configuracion de identificacion.

    Returns:
        Las lineas, en el orden de `identification.card_fields`.
    """
    return info.as_lines(identification)


def label_column_width(
    info: FlightInfo,
    config: VisualizationConfig,
    identification: IdentificationConfig,
) -> int:
    """Ancho de la columna de etiquetas, medido sobre la etiqueta mas larga.

    Args:
        info: Datos del vuelo.
        config: Configuracion de visualizacion.
        identification: Configuracion de identificacion.

    Returns:
        El ancho en pixeles, ya con la separacion hasta la columna de valores.
    """
    lines = card_lines(info, identification)
    if not lines:
        return 0
    widest = max(text_width(f"{label}:", config) for label, _ in lines)
    return widest + LABEL_GAP


def card_size(
    info: FlightInfo,
    config: VisualizationConfig,
    identification: Optional[IdentificationConfig] = None,
) -> Tuple[int, int]:
    """Calcula el tamano en pixeles que ocupara la ficha.

    El ancho se MIDE sobre los textos que van a entrar, no se fija: los campos
    salen de `card_fields` y sus valores los trae el vuelo, asi que un ancho
    constante o deja hueco de sobra o corta la hora por la mitad.
    `config.card_width` queda como ancho MINIMO, para que una ficha con pocos
    datos no salga raquitica.

    El alto sale del numero de lineas, de modo que anadir o quitar campos no
    obliga a tocar nada mas.

    Args:
        info: Datos del vuelo.
        config: Configuracion de visualizacion.
        identification: Configuracion de identificacion.

    Returns:
        El par (ancho, alto) de la ficha.
    """
    identification = identification or IdentificationConfig()
    lines = card_lines(info, identification)
    height = config.card_margin * 2 + config.card_line_height * len(lines)
    if not lines:
        return config.card_width, height

    values = max(text_width(value, config) for _, value in lines)
    width = (
        config.card_margin * 2
        + label_column_width(info, config, identification)
        + values
    )
    return max(config.card_width, width), height


def anchor_origin(
    anchor: str,
    frame_shape: Tuple[int, ...],
    size: Tuple[int, int],
    margin: int,
) -> Tuple[int, int]:
    """Calcula la esquina superior izquierda de la ficha segun donde se ancle.

    Args:
        anchor: Una de `ANCHORS`.
        frame_shape: Forma del fotograma, tal cual la da `image.shape`.
        size: Tamano de la ficha, (ancho, alto).
        margin: Separacion respecto al borde del fotograma.

    Returns:
        El punto (x, y) de la esquina superior izquierda.

    Raises:
        ValueError: Si el ancla no es una de las admitidas.
    """
    if anchor not in ANCHORS:
        raise ValueError(
            f"Ancla desconocida: {anchor!r}. Disponibles: {', '.join(ANCHORS)}."
        )
    frame_height, frame_width = frame_shape[0], frame_shape[1]
    width, height = size
    x = margin if anchor.endswith("left") else frame_width - width - margin
    y = margin if anchor.startswith("top") else frame_height - height - margin
    return max(0, x), max(0, y)


def draw_info_card(
    frame: Image,
    info: FlightInfo,
    visualization: Optional[VisualizationConfig] = None,
    identification: Optional[IdentificationConfig] = None,
    anchor: str = "top-right",
) -> Image:
    """Superpone la ficha de datos sobre una COPIA del fotograma.

    Args:
        frame: Fotograma de entrada, que NO se modifica.
        info: Datos del vuelo ya resueltos.
        visualization: Configuracion de visualizacion (tamano, colores, alpha).
        identification: Configuracion de identificacion, de la que se toman los
            campos que se muestran (`card_fields`).
        anchor: Esquina donde se ancla la ficha.

    Returns:
        Una copia del fotograma con la ficha dibujada.

    Raises:
        ValueError: Si el ancla no es una de las admitidas.
    """
    visualization = visualization or VisualizationConfig()
    identification = identification or IdentificationConfig()

    annotated = frame.copy()
    lines = card_lines(info, identification)
    if not lines:
        return annotated

    width, height = card_size(info, visualization, identification)
    # Por si la ficha no cabe: antes que salirse del fotograma, se recorta.
    width = min(width, annotated.shape[1] - visualization.card_margin * 2)
    x, y = anchor_origin(anchor, annotated.shape, (width, height), visualization.card_margin)

    # Transparencia: el panel se pinta en una capa aparte y se mezcla, para no
    # tapar del todo la imagen que hay debajo.
    overlay = annotated.copy()
    cv2.rectangle(
        overlay,
        (x, y),
        (x + width, y + height),
        visualization.card_background_color,
        thickness=-1,
    )
    cv2.addWeighted(
        overlay,
        visualization.card_alpha,
        annotated,
        1.0 - visualization.card_alpha,
        0.0,
        annotated,
    )
    cv2.rectangle(
        annotated, (x, y), (x + width, y + height), visualization.box_color, 1
    )

    # El texto va DESPUES de mezclar: si entrara en la capa se volveria
    # translucido y es justo lo que tiene que leerse.
    label_column = label_column_width(info, visualization, identification)
    text_y = y + visualization.card_margin + visualization.card_line_height // 2
    for label, value in lines:
        put_text(
            annotated,
            f"{label}:",
            (x + visualization.card_margin, text_y),
            visualization,
            color=visualization.text_color,
        )
        put_text(
            annotated,
            value,
            (x + visualization.card_margin + label_column, text_y),
            visualization,
            color=visualization.box_color,
        )
        text_y += visualization.card_line_height
    return annotated


__all__ = [
    "ANCHORS",
    "LABEL_GAP",
    "text_width",
    "card_lines",
    "label_column_width",
    "card_size",
    "anchor_origin",
    "draw_info_card",
]
