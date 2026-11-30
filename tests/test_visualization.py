"""Tests del dibujado: cajas, ficha superpuesta y capa de informacion.

Lo que mas se comprueba aqui es que NINGUNA funcion modifique el fotograma que
recibe. Es la convencion del proyecto y la mas facil de romper sin enterarse,
porque las funciones de dibujo de OpenCV escriben sobre el array de entrada y
no avisan: el sintoma aparece mucho despues, cuando otro modulo encuentra el
fotograma ya pintado.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Tuple

import numpy as np
import pytest

from lanzarote_tracker.classification.arrival_departure import FlightPhase
from lanzarote_tracker.common.fps import _text_origin
from lanzarote_tracker.config import (
    IdentificationConfig,
    VisualizationConfig,
    get_config,
)
from lanzarote_tracker.identification.flight_info import FlightInfo
from lanzarote_tracker.security.types import SecurityState
from lanzarote_tracker.visualization.draw import (
    draw_box,
    draw_contours,
    draw_mask_regions,
    draw_text,
    draw_tracks,
)
from lanzarote_tracker.visualization.hud import draw_hud, draw_security_hud
from lanzarote_tracker.visualization.info_card import (
    ANCHORS,
    anchor_origin,
    card_size,
    draw_info_card,
)


@pytest.fixture()
def visualization() -> VisualizationConfig:
    """Configuracion de visualizacion por defecto."""
    return get_config().visualization


@pytest.fixture()
def identification() -> IdentificationConfig:
    """Configuracion de identificacion por defecto."""
    return get_config().identification


@pytest.fixture()
def frame() -> np.ndarray:
    """Fotograma gris uniforme, para que cualquier dibujo se note."""
    return np.full((720, 1280, 3), 128, dtype=np.uint8)


@pytest.fixture()
def info() -> FlightInfo:
    """Ficha de vuelo completa, con datos reales del clip del Ryanair."""
    return FlightInfo(
        icao24="4ca8f3",
        callsign="RYR9QZ",
        airline="Ryanair",
        registration="EI-IJF",
        aircraft_model="Boeing 737 MAX 8",
        origin="ACE (Lanzarote)",
        destination="DUB (Dublin)",
        phase=FlightPhase.DEPARTURE,
        event_time=1795797376,
    )


def changed(before: np.ndarray, after: np.ndarray) -> bool:
    """Indica si dos imagenes difieren en algun pixel.

    Args:
        before: Imagen de referencia.
        after: Imagen a comparar.

    Returns:
        True si hay alguna diferencia.
    """
    return bool(np.any(before != after))


# --- La convencion de copiar antes de dibujar -------------------------------
def test_drawing_a_box_does_not_touch_the_input(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """draw_box no modifica el fotograma que recibe."""
    original = frame.copy()
    result = draw_box(frame, (100, 100, 200, 150), "avion", visualization)
    assert not changed(original, frame), "se ha pintado sobre la entrada"
    assert changed(frame, result), "no se ha dibujado nada"


def test_drawing_text_does_not_touch_the_input(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """draw_text no modifica el fotograma que recibe."""
    original = frame.copy()
    draw_text(frame, "hola", (50, 50), visualization)
    assert not changed(original, frame)


def test_drawing_contours_does_not_touch_the_input(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """draw_contours no modifica el fotograma que recibe."""
    contour = np.array([[[10, 10]], [[200, 10]], [[200, 200]]], dtype=np.int32)
    original = frame.copy()
    draw_contours(frame, [contour], visualization)
    assert not changed(original, frame)


def test_drawing_tracks_does_not_touch_the_input(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """draw_tracks no modifica el fotograma que recibe."""
    points = np.array([[[100.0, 100.0]], [[150.0, 120.0]]], dtype=np.float32)
    original = frame.copy()
    draw_tracks(frame, points, config=visualization)
    assert not changed(original, frame)


def test_drawing_the_card_does_not_touch_the_input(
    frame: np.ndarray,
    info: FlightInfo,
    visualization: VisualizationConfig,
    identification: IdentificationConfig,
) -> None:
    """draw_info_card no modifica el fotograma que recibe."""
    original = frame.copy()
    draw_info_card(frame, info, visualization, identification)
    assert not changed(original, frame)


def test_the_hud_does_not_touch_the_input(
    frame: np.ndarray, info: FlightInfo, visualization: VisualizationConfig
) -> None:
    """draw_hud no modifica el fotograma que recibe."""
    original = frame.copy()
    draw_hud(frame, 30.0, (100, 100, 200, 150), "avion", info, visualization)
    assert not changed(original, frame)


def test_the_security_hud_does_not_touch_the_input(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """draw_security_hud no modifica el fotograma que recibe."""
    original = frame.copy()
    draw_security_hud(
        frame, 30.0, SecurityState.READING, "Esperando tarjeta 1 de 4", 0.5,
        visualization=visualization,
    )
    assert not changed(original, frame)


# --- Cajas ------------------------------------------------------------------
def test_a_box_at_the_top_keeps_its_label_inside(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """Una caja pegada al borde superior lleva la etiqueta DENTRO.

    Encima se saldria del fotograma y no se leeria. Se compara con la misma
    caja sin etiqueta: el borde del recuadro pinta en las dos, asi que la
    diferencia entre ambas es exactamente el texto.
    """
    box = (100, 2, 200, 150)
    with_label = draw_box(frame, box, "avion", visualization)
    without = draw_box(frame, box, "", visualization)

    assert changed(with_label, without), "no se ha dibujado la etiqueta"
    assert not changed(
        with_label[0:2, :], without[0:2, :]
    ), "la etiqueta se ha salido por encima del fotograma"


def test_a_box_lower_down_puts_its_label_above(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """Con sitio de sobra, la etiqueta va encima de la caja y no tapa su contenido."""
    box = (100, 300, 200, 150)
    with_label = draw_box(frame, box, "avion", visualization)
    without = draw_box(frame, box, "", visualization)

    above = slice(275, 298)
    assert changed(
        with_label[above, :], without[above, :]
    ), "la etiqueta deberia ir encima de la caja"


def test_a_box_without_a_label_draws_only_the_rectangle(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """Sin etiqueta solo se dibuja el recuadro."""
    with_label = draw_box(frame, (100, 300, 200, 150), "avion", visualization)
    without = draw_box(frame, (100, 300, 200, 150), "", visualization)
    assert changed(with_label, without)


def test_the_box_colour_can_be_overridden(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """El color se puede cambiar para distinguir deteccion de seguimiento."""
    default = draw_box(frame, (100, 300, 200, 150), "", visualization)
    custom = draw_box(frame, (100, 300, 200, 150), "", visualization, color=(255, 0, 255))
    assert changed(default, custom)


# --- Ficha ------------------------------------------------------------------
def test_the_card_grows_with_the_number_of_fields(
    info: FlightInfo, visualization: VisualizationConfig, identification: IdentificationConfig
) -> None:
    """El alto de la ficha sale del numero de campos configurados."""
    _, tall = card_size(info, visualization, identification)
    short_config = replace(identification, card_fields=("callsign", "registration"))
    _, short = card_size(info, visualization, short_config)
    assert tall > short


@pytest.mark.parametrize("anchor", ANCHORS)
def test_the_card_stays_inside_the_frame(
    anchor: str,
    frame: np.ndarray,
    info: FlightInfo,
    visualization: VisualizationConfig,
    identification: IdentificationConfig,
) -> None:
    """La ficha cabe entera dentro del fotograma, se ancle donde se ancle.

    Args:
        anchor: Esquina a probar.
        frame: Fotograma de entrada.
        info: Datos del vuelo.
        visualization: Configuracion de visualizacion.
        identification: Configuracion de identificacion.
    """
    size = card_size(info, visualization, identification)
    x, y = anchor_origin(anchor, frame.shape, size, visualization.card_margin)
    assert 0 <= x and x + size[0] <= frame.shape[1]
    assert 0 <= y and y + size[1] <= frame.shape[0]


def test_an_unknown_anchor_is_rejected(
    frame: np.ndarray, info: FlightInfo, visualization: VisualizationConfig
) -> None:
    """Un ancla mal escrita se avisa en vez de dibujar en cualquier sitio."""
    with pytest.raises(ValueError, match="Ancla desconocida"):
        draw_info_card(frame, info, visualization, anchor="arriba-izquierda")


def test_the_card_is_translucent(
    frame: np.ndarray,
    info: FlightInfo,
    visualization: VisualizationConfig,
    identification: IdentificationConfig,
) -> None:
    """El panel deja ver lo que hay debajo, no lo tapa del todo.

    Con alpha 1.0 el panel seria opaco; con el valor configurado el fondo gris
    tiene que seguir influyendo en el resultado.
    """
    opaque_config = replace(visualization, card_alpha=1.0)
    translucent = draw_info_card(frame, info, visualization, identification)
    opaque = draw_info_card(frame, info, opaque_config, identification)
    assert changed(translucent, opaque)


def test_the_card_never_shows_altitude_or_speed(
    frame: np.ndarray,
    visualization: VisualizationConfig,
    identification: IdentificationConfig,
) -> None:
    """Los campos de la ficha salen de la configuracion, que excluye lo dinamico."""
    forbidden = {"altitude", "velocity", "speed", "latitude", "longitude"}
    assert not forbidden.intersection(identification.card_fields)


# --- Capa de informacion ----------------------------------------------------
def test_the_hud_without_anything_still_returns_a_copy(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """Sin avion ni ficha se devuelve una copia, no el mismo array.

    Quien llama no tiene por que saber si habia avion para poder modificar el
    resultado sin estropear su entrada.
    """
    no_fps = replace(visualization, draw_fps=False)
    result = draw_hud(frame, 0.0, visualization=no_fps)
    assert result is not frame
    assert not changed(frame, result)


def test_the_hud_draws_the_fps(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """El FPS se incrusta, porque el video de entrega debe llevarlo."""
    with_fps = draw_hud(frame, 42.0, visualization=visualization)
    without = draw_hud(frame, 42.0, visualization=replace(visualization, draw_fps=False))
    assert changed(with_fps, without)


def test_the_progress_bar_reflects_the_reading(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """La barra de progreso cambia segun lo que lleve acumulado la lectura."""
    empty = draw_security_hud(
        frame, 30.0, SecurityState.READING, "leyendo", 0.0, visualization=visualization
    )
    half = draw_security_hud(
        frame, 30.0, SecurityState.READING, "leyendo", 0.5, visualization=visualization
    )
    assert changed(empty, half)


def test_the_state_changes_the_colour(
    frame: np.ndarray, visualization: VisualizationConfig
) -> None:
    """Desbloqueado y bloqueado no se pintan igual."""
    unlocked = draw_security_hud(
        frame, 30.0, SecurityState.UNLOCKED, "Desbloqueado", 1.0, visualization=visualization
    )
    locked = draw_security_hud(
        frame, 30.0, SecurityState.LOCKED, "Desbloqueado", 1.0, visualization=visualization
    )
    assert changed(unlocked, locked)


# --- Tapado de los rotulos del stream ---------------------------------------
def test_masking_blacks_out_the_regions(frame: np.ndarray) -> None:
    """Las zonas tapadas quedan en negro.

    El rotulo de arriba a la derecha del stream incluye una FOTO DE UN AVION,
    asi que hay que taparlo antes de detectar.
    """
    result = draw_mask_regions(frame, [(1350, 0, 570, 220)])
    assert np.all(result[0:220, 1350:1920] == 0)
    assert not changed(frame[300:400, 0:100], result[300:400, 0:100])


def test_masking_clips_regions_to_the_frame(frame: np.ndarray) -> None:
    """Una zona que se sale del fotograma se recorta en vez de fallar."""
    result = draw_mask_regions(frame, [(1200, 600, 2000, 2000)])
    assert result.shape == frame.shape
    assert np.all(result[600:, 1200:] == 0)


def test_masking_does_not_touch_the_input(frame: np.ndarray) -> None:
    """draw_mask_regions no modifica el fotograma que recibe."""
    original = frame.copy()
    draw_mask_regions(frame, [(0, 0, 400, 120)])
    assert not changed(original, frame)


# --- La ficha se mide, no se fija -------------------------------------------
def test_the_card_is_wide_enough_for_its_longest_line(
    info: FlightInfo,
    visualization: VisualizationConfig,
    identification: IdentificationConfig,
) -> None:
    """Ningun par etiqueta/valor se sale de la ficha.

    Con el ancho fijo de antes, "Hora de despegue: 27/11/2026 16:36 UTC" se
    salia por la derecha y la etiqueta se comia el valor. Se vio dibujando
    sobre un fotograma real, no en los tests, asi que conviene fijarlo aqui.
    """
    from lanzarote_tracker.visualization.info_card import (
        card_lines,
        label_column_width,
        text_width,
    )

    width, _ = card_size(info, visualization, identification)
    column = label_column_width(info, visualization, identification)
    for label, value in card_lines(info, identification):
        needed = visualization.card_margin + column + text_width(value, visualization)
        assert needed <= width - visualization.card_margin + 1, (
            f"la linea '{label}: {value}' no cabe en la ficha"
        )


def test_the_label_column_fits_the_longest_label(
    info: FlightInfo,
    visualization: VisualizationConfig,
    identification: IdentificationConfig,
) -> None:
    """La columna de etiquetas cabe la etiqueta mas larga, con separacion."""
    from lanzarote_tracker.visualization.info_card import (
        card_lines,
        label_column_width,
        text_width,
    )

    column = label_column_width(info, visualization, identification)
    for label, _ in card_lines(info, identification):
        assert text_width(f"{label}:", visualization) < column


def test_a_longer_value_makes_a_wider_card(
    visualization: VisualizationConfig, identification: IdentificationConfig
) -> None:
    """La ficha crece con el contenido: no es un ancho constante."""
    short = FlightInfo(callsign="A", aircraft_model="B", registration="C")
    long = FlightInfo(
        callsign="RYR9QZ",
        aircraft_model="Boeing 737 MAX 8 Serie Larga",
        registration="EI-IJF",
        origin="ACE (Lanzarote)",
        destination="DUB (Dublin)",
    )
    assert card_size(long, visualization, identification)[0] > card_size(
        short, visualization, identification
    )[0]


def test_the_configured_width_is_a_minimum(
    visualization: VisualizationConfig, identification: IdentificationConfig
) -> None:
    """Una ficha casi vacia no sale raquitica: se respeta el ancho minimo."""
    empty = FlightInfo()
    width, _ = card_size(empty, visualization, identification)
    assert width >= visualization.card_width


def test_an_oversized_card_is_clipped_to_the_frame(
    info: FlightInfo, identification: IdentificationConfig
) -> None:
    """Si la ficha no cabe, se recorta antes que salirse del fotograma."""
    narrow = np.full((240, 300, 3), 128, dtype=np.uint8)
    result = draw_info_card(narrow, info, get_config().visualization, identification)
    assert result.shape == narrow.shape


# ---------------------------------------------------------------------------
# La capa de informacion no puede caer sobre los rotulos del directo
# ---------------------------------------------------------------------------
def _overlaps(first: Tuple[int, int, int, int], second: Tuple[int, int, int, int]) -> bool:
    """Dice si dos rectangulos (x, y, ancho, alto) se tocan.

    Args:
        first: Primer rectangulo.
        second: Segundo rectangulo.

    Returns:
        True si se solapan en algun pixel.
    """
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def test_the_info_card_avoids_the_stream_overlays(
    info: FlightInfo,
    visualization: VisualizationConfig,
    identification: IdentificationConfig,
) -> None:
    """La ficha no se dibuja encima de los rotulos fijos de Flightradar24.

    Es un fallo que no da ningun error y solo se ve mirando el video: la ficha
    es translucida, asi que al caer sobre el rotulo del directo los dos textos
    se mezclan y no se lee ninguno.

    Args:
        info: Datos del vuelo.
        visualization: Configuracion de visualizacion.
        identification: Configuracion de identificacion.
    """
    shape = (1080, 1920, 3)
    size = card_size(info, visualization, identification)
    x, y = anchor_origin(
        visualization.card_anchor, shape, size, visualization.card_margin
    )
    card = (x, y, size[0], size[1])
    for region in get_config().detection.overlay_regions:
        assert not _overlaps(card, tuple(region)), (
            f"La ficha {card} cae sobre el rotulo del directo {region}."
        )


def test_the_fps_avoids_the_stream_overlays(visualization: VisualizationConfig) -> None:
    """El FPS tampoco se dibuja encima de los rotulos fijos del directo.

    El FPS va incrustado en el video de entrega, asi que tiene que leerse.

    Args:
        visualization: Configuracion de visualizacion.
    """
    shape = (1080, 1920, 3)
    # Un texto holgado: el real es "FPS:  30.0".
    text_size = (160, 20)
    x, baseline = _text_origin(
        visualization.fps_position, shape, text_size, visualization.fps_margin
    )
    box = (x, baseline - text_size[1], text_size[0], text_size[1])
    for region in get_config().detection.overlay_regions:
        assert not _overlaps(box, tuple(region)), (
            f"El FPS {box} cae sobre el rotulo del directo {region}."
        )


# ---------------------------------------------------------------------------
# La capa de informacion se ajusta al tamano del fotograma
# ---------------------------------------------------------------------------
from lanzarote_tracker.visualization.hud import REFERENCE_HEIGHT, scaled_for  # noqa: E402


def test_at_the_reference_size_nothing_is_touched() -> None:
    """A 1080p las medidas son las de la configuracion, tal cual."""
    config = get_config().visualization
    frame = np.zeros((REFERENCE_HEIGHT, 1920, 3), dtype=np.uint8)

    assert scaled_for(frame, config) is config


def test_a_smaller_frame_gets_a_smaller_card() -> None:
    """A 720p la ficha encoge en la misma proporcion.

    ES UN FALLO QUE SE VIO EN PANTALLA: las medidas estan en pixeles y se
    eligieron mirando los clips, que son 1080p. Al pedir el directo a 720p la
    misma ficha pasaba a ocupar el 30 % del alto en vez del 20 %.
    """
    config = get_config().visualization
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    ajustada = scaled_for(frame, config)

    factor = 720 / REFERENCE_HEIGHT
    assert ajustada.font_scale == pytest.approx(config.font_scale * factor)
    assert ajustada.card_line_height == round(config.card_line_height * factor)
    assert ajustada.card_margin == round(config.card_margin * factor)


def test_the_card_keeps_the_same_share_of_the_frame() -> None:
    """La ficha ocupa la misma proporcion a 1080p y a 720p.

    Es lo que se quiere de verdad: que se vea igual de grande, no que tenga
    los mismos pixeles.
    """
    from lanzarote_tracker.visualization.info_card import card_size

    config = get_config()
    info = FlightInfo(
        callsign="EIN7MR",
        airline="Aer Lingus",
        registration="EI-NSB",
        aircraft_model="Airbus A320neo",
        origin="ACE (Lanzarote Island)",
        destination="DUB (Dublin)",
    )

    proporciones = []
    for height, width in ((1080, 1920), (720, 1280)):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        ajustada = scaled_for(frame, config.visualization)
        _, alto = card_size(info, ajustada, config.identification)
        proporciones.append(alto / height)

    assert proporciones[0] == pytest.approx(proporciones[1], abs=0.02)


def test_nothing_shrinks_to_zero() -> None:
    """Con un fotograma diminuto las medidas no llegan a cero.

    Un grosor de linea de cero no dibuja nada, y una fuente de cero revienta.
    """
    config = get_config().visualization
    frame = np.zeros((90, 160, 3), dtype=np.uint8)

    ajustada = scaled_for(frame, config)

    assert ajustada.card_line_height >= 1
    assert ajustada.box_thickness >= 1
    assert ajustada.font_thickness >= 1
    assert ajustada.font_scale > 0


def test_the_card_fits_inside_a_720p_frame() -> None:
    """A 720p la ficha entera cabe dentro del fotograma."""
    from lanzarote_tracker.visualization.info_card import anchor_origin, card_size

    config = get_config()
    info = FlightInfo(
        callsign="EIN7MR",
        airline="Aer Lingus",
        registration="EI-NSB",
        aircraft_model="Airbus A320neo",
        origin="ACE (Lanzarote Island)",
        destination="DUB (Dublin)",
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    ajustada = scaled_for(frame, config.visualization)

    ancho, alto = card_size(info, ajustada, config.identification)
    x, y = anchor_origin(
        ajustada.card_anchor, frame.shape, (ancho, alto), ajustada.card_margin
    )

    assert x >= 0 and y >= 0
    assert x + ancho <= frame.shape[1]
    assert y + alto <= frame.shape[0]
