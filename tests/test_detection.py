"""Tests del detector classic.

Se prueban las piezas deterministas (tapado de rotulos, cielo conectado al
borde, filtros de tamano) sobre imagenes construidas a proposito. Lo que NO se
prueba aqui es "encuentra el avion en un clip real": eso depende del fondo y es
justo la limitacion conocida del metodo, medida aparte.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from lanzarote_tracker.config import DetectionConfig, get_config
from lanzarote_tracker.detection.classic import (
    ClassicPlaneDetector,
    accepts,
    connected_to_top,
    holes_in_sky,
    mask_overlays,
    sky_mask,
)


@pytest.fixture()
def config() -> DetectionConfig:
    """Configuracion de deteccion por defecto."""
    return get_config().detection


def contour_of(mask: np.ndarray) -> np.ndarray:
    """Devuelve el contorno mayor de una mascara.

    Args:
        mask: Mascara binaria.

    Returns:
        El contorno con mas area.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea)


def sky_frame(height: int = 1080, width: int = 1920) -> np.ndarray:
    """Devuelve un fotograma de cielo claro uniforme.

    Args:
        height: Alto en pixeles.
        width: Ancho en pixeles.

    Returns:
        El fotograma BGR.
    """
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (235, 225, 215)
    return frame


# --- Tapado de los rotulos del directo --------------------------------------
def test_overlays_are_blacked_out(config: DetectionConfig) -> None:
    """Las zonas de los rotulos quedan en negro."""
    masked = mask_overlays(np.full((1080, 1920, 3), 200, dtype=np.uint8), config)
    for x, y, width, height in config.overlay_regions:
        assert np.all(masked[y : y + height, x : x + width] == 0)


def test_masking_scales_with_the_frame(config: DetectionConfig) -> None:
    """Las zonas estan dadas a 1920x1080 y se reescalan al tamano real."""
    masked = mask_overlays(np.full((540, 960, 3), 200, dtype=np.uint8), config)
    assert masked.shape == (540, 960, 3)
    assert np.all(masked[0:50, 0:150] == 0), "no se ha reescalado el rotulo"


def test_masking_does_not_touch_the_input(config: DetectionConfig) -> None:
    """mask_overlays no modifica el fotograma que recibe."""
    frame = np.full((1080, 1920, 3), 200, dtype=np.uint8)
    original = frame.copy()
    mask_overlays(frame, config)
    assert np.array_equal(original, frame)


def test_the_overlay_plane_photo_is_not_detected(config: DetectionConfig) -> None:
    """La foto de avion del rotulo NO se detecta, porque se tapa antes.

    Sin el tapado seria la deteccion mas fiable de todo el fotograma, y la
    misma en los 200 clips.
    """
    frame = sky_frame()
    cv2.rectangle(frame, (1500, 40), (1850, 180), (40, 40, 45), thickness=-1)
    assert ClassicPlaneDetector(config).detect(frame) == []


# --- El cielo es lo que toca el borde superior ------------------------------
def test_only_regions_touching_the_top_survive() -> None:
    """Una mancha suelta en medio no es cielo aunque tenga su color.

    Es lo que separa el cielo del suelo palido y del terminal blanco, que por
    color caen dentro de cualquier rango de cielo razonable.
    """
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[0:60, :] = 255
    mask[120:160, 20:80] = 255
    result = connected_to_top(mask)
    assert result[10, 100] == 255
    assert result[140, 50] == 0


def test_an_empty_mask_has_no_sky() -> None:
    """Sin nada que toque arriba, no hay cielo."""
    assert np.all(connected_to_top(np.zeros((100, 100), dtype=np.uint8)) == 0)


def test_sky_mask_accepts_pale_and_blue_sky(config: DetectionConfig) -> None:
    """El rango cubre el cielo azul y el blanco lechoso de la calima.

    Un rango por TONO dejaria fuera el cielo de mediodia, que es casi blanco.
    """
    blue = np.zeros((10, 10, 3), dtype=np.uint8)
    blue[:, :] = (200, 150, 110)
    pale = np.full((10, 10, 3), 230, dtype=np.uint8)
    assert np.any(sky_mask(blue, config) == 255)
    assert np.any(sky_mask(pale, config) == 255)


# --- Agujeros ---------------------------------------------------------------
def test_a_hole_in_the_sky_is_recovered(config: DetectionConfig) -> None:
    """Un objeto rodeado de cielo aparece como agujero."""
    sky = np.full((300, 300), 255, dtype=np.uint8)
    cv2.rectangle(sky, (120, 140), (180, 160), 0, thickness=-1)
    assert holes_in_sky(sky, config)[150, 150] == 255


def test_the_sky_itself_is_not_a_hole(config: DetectionConfig) -> None:
    """Un cielo limpio no genera ninguna deteccion."""
    sky = np.full((300, 300), 255, dtype=np.uint8)
    assert np.count_nonzero(holes_in_sky(sky, config)) == 0


# --- Filtros de tamano y forma ----------------------------------------------
def test_a_speck_is_rejected(config: DetectionConfig) -> None:
    """Por debajo del area minima son postes, senales y jirones de nube."""
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.rectangle(mask, (100, 100), (110, 108), 255, thickness=-1)
    assert accepts(contour_of(mask), config, scale=1.0) is False


def test_a_tall_thin_object_is_rejected(config: DetectionConfig) -> None:
    """Lo alargado en VERTICAL es un poste o una antena, no un avion."""
    mask = np.zeros((600, 600), dtype=np.uint8)
    cv2.rectangle(mask, (300, 100), (340, 500), 255, thickness=-1)
    assert accepts(contour_of(mask), config, scale=1.0) is False


def test_a_plane_shaped_blob_is_accepted(config: DetectionConfig) -> None:
    """Una mancha apaisada del tamano de un avion pasa los filtros."""
    mask = np.zeros((600, 900), dtype=np.uint8)
    cv2.rectangle(mask, (150, 250), (720, 360), 255, thickness=-1)
    assert accepts(contour_of(mask), config, scale=1.0) is True


def test_a_head_on_plane_is_accepted(config: DetectionConfig) -> None:
    """De frente el avion es casi cuadrado y tambien tiene que pasar."""
    mask = np.zeros((600, 600), dtype=np.uint8)
    cv2.rectangle(mask, (200, 200), (420, 380), 255, thickness=-1)
    assert accepts(contour_of(mask), config, scale=1.0) is True


def test_the_area_filter_accounts_for_the_working_scale(
    config: DetectionConfig,
) -> None:
    """El area se mide en pixeles del fotograma, no de la imagen reducida.

    Sin corregir la escala, trabajar a la mitad descartaria aviones buenos por
    parecer cuatro veces mas pequenos.
    """
    mask = np.zeros((300, 450), dtype=np.uint8)
    cv2.rectangle(mask, (75, 125), (360, 180), 255, thickness=-1)
    contour = contour_of(mask)
    assert accepts(contour, config, scale=0.5) is True
    assert accepts(contour, replace(config, min_area=100000.0), scale=0.5) is False


# --- El detector completo ---------------------------------------------------
def test_a_plane_against_clear_sky_is_found(config: DetectionConfig) -> None:
    """Un avion recortado contra el cielo se encuentra.

    Es el caso para el que sirve este backend.
    """
    frame = sky_frame()
    cv2.rectangle(frame, (700, 480), (1250, 600), (40, 40, 45), thickness=-1)
    found = ClassicPlaneDetector(config).detect_best(frame)
    assert found is not None
    x, y, width, height = found.bbox
    assert x < 900 and x + width > 1000, "la caja no cubre el avion"


def test_an_empty_sky_gives_no_detections(config: DetectionConfig) -> None:
    """Un cielo vacio no produce falsos positivos."""
    assert ClassicPlaneDetector(config).detect(sky_frame()) == []


def test_detections_come_sorted_by_area(config: DetectionConfig) -> None:
    """La mayor va primero, que es la que usa detect_best."""
    frame = sky_frame()
    cv2.rectangle(frame, (300, 400), (480, 520), (40, 40, 45), thickness=-1)
    cv2.rectangle(frame, (900, 400), (1500, 560), (40, 40, 45), thickness=-1)
    found = ClassicPlaneDetector(config).detect(frame)
    assert len(found) >= 2
    assert found[0].area >= found[1].area
