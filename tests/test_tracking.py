"""Tests del seguimiento: Lucas-Kanade, meanShift y el gestor.

Los seguidores se prueban sobre fotogramas sinteticos con textura que se
desplazan o se escalan de forma conocida, de modo que se puede comprobar que la
caja va a donde debe y no solo que devuelve algo.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Tuple

import cv2
import numpy as np
import pytest

from lanzarote_tracker.config import TrackingConfig, get_config
from lanzarote_tracker.detection.base import Detection
from lanzarote_tracker.tracking.manager import (
    TrackingManager,
    TrackState,
    choose_detection,
    intersection_over_union,
)
from lanzarote_tracker.tracking.mean_shift import MeanShiftTracker
from lanzarote_tracker.tracking.optical_flow import (
    LucasKanadeTracker,
    clamp_box,
    estimate_scale,
)


@pytest.fixture()
def config() -> TrackingConfig:
    """Configuracion de seguimiento por defecto."""
    return get_config().tracking


@pytest.fixture()
def textured() -> np.ndarray:
    """Fotograma con textura ESTRUCTURADA, para que haya esquinas que seguir.

    No vale ruido pixel a pixel: no se parece a una imagen real y el flujo
    optico se pierde con el, porque a esa escala no hay nada que correlacionar
    de un fotograma al siguiente. Se dibujan rectangulos y circulos de
    distintos tamanos, que es lo que da esquinas a varias escalas.
    """
    rng = np.random.default_rng(0)
    frame = np.full((400, 600, 3), 90, dtype=np.uint8)
    for _ in range(80):
        x, y = int(rng.integers(0, 560)), int(rng.integers(0, 360))
        size = int(rng.integers(8, 40))
        colour = tuple(int(value) for value in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(frame, (x, y), (x + size, y + size), colour, -1)
        else:
            cv2.circle(frame, (x, y), size // 2, colour, -1)
    return cv2.GaussianBlur(frame, (3, 3), 0)


# --- Utilidades geometricas -------------------------------------------------
def test_clamp_keeps_the_box_inside_the_frame() -> None:
    """Una caja que se sale se recorta, no rompe el seguimiento."""
    assert clamp_box((-50, -50, 200, 200), 300, 400) == (0, 0, 200, 200)
    assert clamp_box((380, 280, 200, 200), 300, 400) == (380, 280, 20, 20)


def test_clamp_never_gives_an_empty_box() -> None:
    """El recorte deja al menos un pixel de ancho y alto."""
    x, y, width, height = clamp_box((1000, 1000, 10, 10), 300, 400)
    assert width >= 1 and height >= 1


def test_scale_detects_points_spreading_apart() -> None:
    """Si los puntos se separan, el objeto se acerca o la camara hace zoom."""
    before = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    assert estimate_scale(before, before * 2.0) == pytest.approx(2.0, rel=1e-3)


def test_scale_ignores_pure_translation() -> None:
    """Mover todos los puntos igual NO es un cambio de escala."""
    before = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    assert estimate_scale(before, before + 50.0) == pytest.approx(1.0, rel=1e-3)


def test_scale_with_too_few_points_is_neutral() -> None:
    """Con menos de tres puntos no se puede estimar: se deja en 1."""
    assert estimate_scale(np.array([[0.0, 0.0]]), np.array([[5.0, 5.0]])) == 1.0


# --- Lucas-Kanade -----------------------------------------------------------
def test_lk_follows_a_translation(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """La caja se desplaza lo mismo que la imagen."""
    tracker = LucasKanadeTracker(config)
    tracker.init(textured, (200, 150, 160, 120))
    moved = tracker.update(np.roll(textured, 12, axis=1))
    assert moved is not None
    assert moved[0] == pytest.approx(212, abs=2)
    assert moved[1] == pytest.approx(150, abs=2)


def test_lk_keeps_the_size_when_nothing_scales(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Una traslacion pura no cambia el tamano de la caja."""
    tracker = LucasKanadeTracker(config)
    tracker.init(textured, (200, 150, 160, 120))
    moved = tracker.update(np.roll(textured, 8, axis=0))
    assert moved is not None
    assert moved[2] == pytest.approx(160, abs=4)
    assert moved[3] == pytest.approx(120, abs=4)


def test_lk_is_not_initialised_without_corners(config: TrackingConfig) -> None:
    """Sobre una imagen lisa no hay esquinas que seguir."""
    flat = np.full((300, 300, 3), 128, dtype=np.uint8)
    tracker = LucasKanadeTracker(config)
    tracker.init(flat, (100, 100, 80, 80))
    assert tracker.is_initialized is False
    assert tracker.update(flat) is None


def test_lk_rejects_a_degenerate_box(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Una caja de un pixel no sirve para iniciar el seguimiento."""
    with pytest.raises(ValueError):
        LucasKanadeTracker(config).init(textured, (10, 10, 1, 1))


def test_lk_gives_up_when_the_scene_goes_blank(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Si la escena se queda sin estructura, se da el objetivo por perdido.

    Es lo que pasa cuando una palmera tapa el avion o el clip se corta: mejor
    decir que no hay nada que seguir devolviendo una caja inventada.
    """
    tracker = LucasKanadeTracker(config)
    tracker.init(textured, (200, 150, 160, 120))
    blank = np.full_like(textured, 128)
    for _ in range(5):
        if tracker.update(blank) is None:
            return
    pytest.fail("deberia haber perdido el objetivo")


def test_lk_scale_changes_are_capped(config: TrackingConfig) -> None:
    """Un salto de escala brusco en un fotograma se recorta.

    Significa que los puntos se han ido al fondo, no que el avion se haya
    acercado de golpe.
    """
    assert config.min_scale_step < 1.0 < config.max_scale_step
    assert config.max_scale_step < 1.5


def test_lk_reset_forgets_everything(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """reset deja el seguidor como recien creado."""
    tracker = LucasKanadeTracker(config)
    tracker.init(textured, (200, 150, 160, 120))
    tracker.reset()
    assert tracker.is_initialized is False
    assert tracker.bbox is None


# --- meanShift --------------------------------------------------------------
def coloured_frame(position: int) -> np.ndarray:
    """Devuelve un fotograma con una mancha de color en una posicion dada.

    Args:
        position: Coordenada x de la mancha.

    Returns:
        El fotograma BGR.
    """
    frame = np.full((300, 600, 3), 30, dtype=np.uint8)
    cv2.rectangle(frame, (position, 100), (position + 80, 180), (40, 200, 60), -1)
    return frame


def test_meanshift_follows_a_coloured_target(config: TrackingConfig) -> None:
    """La ventana sigue a la mancha de color cuando se desplaza."""
    tracker = MeanShiftTracker(config)
    tracker.init(coloured_frame(200), (200, 100, 80, 80))
    moved = tracker.update(coloured_frame(240))
    assert moved is not None
    assert moved[0] > 205, "la ventana no ha seguido al objetivo"


def test_meanshift_does_not_change_the_window_size(config: TrackingConfig) -> None:
    """meanShift NO ajusta el tamano, y conviene tenerlo presente.

    Es su limitacion frente a Lucas-Kanade con una camara que hace zoom.
    """
    tracker = MeanShiftTracker(config)
    tracker.init(coloured_frame(200), (200, 100, 80, 80))
    moved = tracker.update(coloured_frame(240))
    assert moved is not None
    assert (moved[2], moved[3]) == (80, 80)


def test_meanshift_rejects_a_degenerate_box(config: TrackingConfig) -> None:
    """Una caja de un pixel no sirve para construir el histograma."""
    with pytest.raises(ValueError):
        MeanShiftTracker(config).init(coloured_frame(200), (10, 10, 1, 1))


def test_meanshift_without_init_tracks_nothing(config: TrackingConfig) -> None:
    """Sin iniciar no devuelve ninguna caja."""
    assert MeanShiftTracker(config).update(coloured_frame(200)) is None


# --- Solape y eleccion del objetivo -----------------------------------------
def test_iou_of_identical_boxes_is_one() -> None:
    """Dos cajas iguales se solapan del todo."""
    assert intersection_over_union((0, 0, 100, 100), (0, 0, 100, 100)) == 1.0


def test_iou_of_disjoint_boxes_is_zero() -> None:
    """Dos cajas que no se tocan no se solapan."""
    assert intersection_over_union((0, 0, 50, 50), (200, 200, 50, 50)) == 0.0


def test_iou_of_a_degenerate_box_is_zero() -> None:
    """Una caja sin area no se solapa con nada."""
    assert intersection_over_union((0, 0, 0, 0), (0, 0, 100, 100)) == 0.0


def test_without_a_target_the_most_confident_wins(config: TrackingConfig) -> None:
    """Al empezar se coge la deteccion mas fiable."""
    weak = Detection((0, 0, 100, 100), 0.6)
    strong = Detection((500, 0, 100, 100), 0.99)
    chosen = choose_detection([weak, strong], None, config.min_track_iou)
    assert chosen is strong


def test_while_tracking_continuity_beats_confidence(
    config: TrackingConfig,
) -> None:
    """Siguiendo a un avion se continua con EL MISMO, aunque otro sea mas fiable.

    Es lo que evita que el sistema salte de avion a avion cada K fotogramas
    cuando hay varios en el apron.
    """
    tracked = Detection((0, 0, 100, 100), 0.6)
    other = Detection((500, 0, 100, 100), 0.99)
    chosen = choose_detection([tracked, other], (10, 0, 100, 100), config.min_track_iou)
    assert chosen is tracked


def test_when_the_target_is_gone_a_new_one_is_taken(
    config: TrackingConfig,
) -> None:
    """Si ninguna deteccion cae donde estabamos, se empieza de nuevo."""
    far = Detection((500, 400, 100, 100), 0.95)
    chosen = choose_detection([far], (0, 0, 100, 100), config.min_track_iou)
    assert chosen is far


def test_choosing_from_nothing_gives_nothing(config: TrackingConfig) -> None:
    """Sin detecciones no hay nada que elegir."""
    assert choose_detection([], None, config.min_track_iou) is None


# --- Gestor -----------------------------------------------------------------
class FakeDetector:
    """Detector de mentira que devuelve cajas fijas."""

    name = "fake"

    def __init__(self, bbox, confidence: float = 0.9) -> None:
        """Inicializa el doble.

        Args:
            bbox: Caja a devolver, o None para no devolver nada.
            confidence: Confianza de la deteccion.
        """
        self.bbox = bbox
        self.confidence = confidence
        self.calls = 0

    def detect(self, frame, recorder=None):
        """Devuelve la caja configurada y cuenta la llamada."""
        self.calls += 1
        return [] if self.bbox is None else [Detection(self.bbox, self.confidence)]

    def detect_best(self, frame, recorder=None):
        """Devuelve la primera deteccion, o None."""
        found = self.detect(frame, recorder)
        return found[0] if found else None


def test_the_manager_detects_on_the_first_frame(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """El primer fotograma siempre detecta: todavia no hay nada que seguir."""
    detector = FakeDetector((200, 150, 160, 120))
    manager = TrackingManager(detector, LucasKanadeTracker(config), config)
    state = manager.update(textured)
    assert state.from_detection is True
    assert state.bbox == (200, 150, 160, 120)


def test_the_manager_tracks_between_detections(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Entre deteccion y deteccion se sigue, sin volver a detectar.

    Es lo que hace que el sistema vaya en tiempo real: detectar cuesta cientos
    de milisegundos y seguir, unos pocos.
    """
    detector = FakeDetector((200, 150, 160, 120))
    manager = TrackingManager(detector, LucasKanadeTracker(config), config)
    manager.update(textured)
    before = detector.calls
    for shift in range(1, 5):
        state = manager.update(np.roll(textured, shift, axis=1))
        assert state.from_detection is False
    assert detector.calls == before, "no deberia haber vuelto a detectar"


def test_the_manager_detects_again_every_k_frames(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Cada K fotogramas se vuelve a detectar, para corregir la deriva."""
    short = replace(config, detect_every_k_frames=3)
    detector = FakeDetector((200, 150, 160, 120))
    manager = TrackingManager(detector, LucasKanadeTracker(short), short)
    kinds = [manager.update(np.roll(textured, i, axis=1)).from_detection for i in range(7)]
    assert sum(kinds) >= 2, "deberia haber detectado mas de una vez"


def test_the_manager_reports_no_target_when_nothing_is_found(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Sin detecciones y sin seguimiento, el estado dice que no hay avion."""
    manager = TrackingManager(FakeDetector(None), LucasKanadeTracker(config), config)
    states = [manager.update(textured) for _ in range(config.max_frames_lost + 2)]
    assert states[-1].bbox is None
    assert states[-1].lost_frames >= config.max_frames_lost


def test_the_manager_keeps_the_box_for_a_few_frames(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Perder la deteccion un fotograma no borra la caja de inmediato.

    Un parpadeo del detector no deberia hacer desaparecer el recuadro del
    video.
    """
    detector = FakeDetector((200, 150, 160, 120))
    manager = TrackingManager(detector, LucasKanadeTracker(config), config)
    manager.update(textured)
    detector.bbox = None
    state = manager.update(textured)
    assert state.bbox is not None


def test_the_manager_reset_clears_everything(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """reset deja el gestor como recien creado."""
    manager = TrackingManager(
        FakeDetector((200, 150, 160, 120)), LucasKanadeTracker(config), config
    )
    manager.update(textured)
    manager.reset()
    assert manager.bbox is None
    assert manager.should_detect() is True


def test_the_state_carries_the_frame_index(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """El estado dice de que fotograma es, que hace falta para situarlo en el tiempo."""
    manager = TrackingManager(
        FakeDetector((200, 150, 160, 120)), LucasKanadeTracker(config), config
    )
    assert manager.update(textured).frame_index == 0
    assert manager.update(textured).frame_index == 1


def test_an_empty_scene_does_not_run_the_detector_every_frame(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Sin avion, el detector sigue entrando solo cada K fotogramas.

    ERA UN FALLO REAL, medido el 29/11/2026. No tener caja bastaba para
    detectar, asi que en un clip sin avion el detector corria en TODOS los
    fotogramas: un clip de 60 s tardaba 416 s en procesarse, siete veces su
    propia duracion. Y no es un caso raro: 25 de los 191 clips grabados no
    tienen avion, y en otros muchos desaparece a ratos.

    Args:
        textured: Fotograma sintetico con textura.
        config: Configuracion de seguimiento.
    """
    detector = FakeDetector(None)
    manager = TrackingManager(detector, LucasKanadeTracker(config), config)

    frames = 60
    for _ in range(frames):
        manager.update(textured)

    esperadas = frames // config.detect_every_k_frames
    assert detector.calls <= esperadas + 1
    assert detector.calls < frames


def test_the_first_frame_always_detects(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Respetar la cadencia no puede retrasar la primera deteccion.

    Args:
        textured: Fotograma sintetico con textura.
        config: Configuracion de seguimiento.
    """
    detector = FakeDetector(None)
    manager = TrackingManager(detector, LucasKanadeTracker(config), config)

    manager.update(textured)

    assert detector.calls == 1


def test_after_a_reset_the_next_frame_detects(
    textured: np.ndarray, config: TrackingConfig
) -> None:
    """Tras reiniciar se vuelve a mirar enseguida.

    Lo usa la ampliacion en directo al cerrar un episodio: ahi se quiere
    empezar de cero, no esperar a que toque por cadencia.

    Args:
        textured: Fotograma sintetico con textura.
        config: Configuracion de seguimiento.
    """
    detector = FakeDetector(None)
    manager = TrackingManager(detector, LucasKanadeTracker(config), config)
    for _ in range(3):
        manager.update(textured)
    antes = detector.calls

    manager.reset()
    manager.update(textured)

    assert detector.calls == antes + 1
