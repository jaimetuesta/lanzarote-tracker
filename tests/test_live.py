"""Tests de la AMPLIACION de funcionamiento en directo.

Todo va sin red y sin stream: la lectura se prueba con una captura de mentira y
el bucle del hilo esta partido en `pump()`, que hace una sola lectura.

El filtro de aviones parados si necesita imagenes de verdad, porque mide flujo
optico, asi que se le fabrica una escena sintetica: un panorama con textura del
que se recorta una ventana (la camara) y un parche con textura encima (el
avion). Moviendo uno, el otro o los dos se reproducen los CUATRO casos que el
filtro tiene que distinguir, incluido el que rompio la primera version.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytest

from lanzarote_tracker.classification.arrival_departure import FlightPhase
from lanzarote_tracker.classification.base import Orientation
from lanzarote_tracker.config import AppConfig, LiveConfig, get_config
from lanzarote_tracker.extensions.live import (
    EpisodeEvent,
    EpisodeTracker,
    FlightBoard,
    FrameGrabber,
    LivePipeline,
    MotionGate,
)
from lanzarote_tracker.identification.flight_info import FlightInfo
from lanzarote_tracker.tracking.manager import TrackState

BoundingBox = Tuple[int, int, int, int]


@pytest.fixture()
def live_config() -> LiveConfig:
    """Configuracion del directo con huecos cortos, para no escribir bucles largos."""
    return replace(get_config().live, episode_gap_frames=3, min_episode_frames=2)


# ---------------------------------------------------------------------------
# Episodios
# ---------------------------------------------------------------------------
def test_an_episode_starts_when_a_plane_appears(live_config: LiveConfig) -> None:
    """El primer fotograma con avion abre el episodio.

    Args:
        live_config: Configuracion del directo.
    """
    tracker = EpisodeTracker(live_config)

    assert tracker.update(False, 0.0) is EpisodeEvent.IDLE
    assert not tracker.active
    assert tracker.update(True, 1.0) is EpisodeEvent.STARTED
    assert tracker.active


def test_a_short_gap_does_not_cut_the_episode(live_config: LiveConfig) -> None:
    """El seguimiento parpadea, y partir el episodio por eso tiraria los votos.

    Args:
        live_config: Configuracion del directo.
    """
    tracker = EpisodeTracker(live_config)
    tracker.update(True, 0.0)

    assert tracker.update(False, 1.0) is EpisodeEvent.RUNNING
    assert tracker.update(False, 2.0) is EpisodeEvent.RUNNING
    assert tracker.active
    assert tracker.update(True, 3.0) is EpisodeEvent.RUNNING


def test_a_long_gap_closes_the_episode(live_config: LiveConfig) -> None:
    """Cuando el avion deja de verse un rato, el episodio termina.

    Args:
        live_config: Configuracion del directo.
    """
    tracker = EpisodeTracker(live_config)
    tracker.update(True, 0.0)
    tracker.update(True, 1.0)

    events = [tracker.update(False, float(step)) for step in range(2, 5)]

    assert events[-1] is EpisodeEvent.ENDED
    assert not tracker.active
    assert tracker.last_closed is not None
    assert tracker.last_closed.with_plane == 2


def test_the_gap_counter_resets_between_episodes(live_config: LiveConfig) -> None:
    """Tras cerrar uno, el siguiente avion abre un episodio nuevo y limpio.

    Args:
        live_config: Configuracion del directo.
    """
    tracker = EpisodeTracker(live_config)
    tracker.update(True, 0.0)
    for step in range(1, 4):
        tracker.update(False, float(step))

    assert tracker.update(True, 5.0) is EpisodeEvent.STARTED
    assert tracker.stats is not None
    assert tracker.stats.with_plane == 1


def test_a_two_frame_blip_is_not_worth_reporting(live_config: LiveConfig) -> None:
    """Una deteccion suelta no es un avion, y no se cuenta como episodio.

    Args:
        live_config: Configuracion del directo.
    """
    tracker = EpisodeTracker(live_config)
    tracker.update(True, 0.0)
    for step in range(1, 4):
        tracker.update(False, float(step))

    assert not tracker.worth_reporting()


def test_a_zero_gap_is_reported(live_config: LiveConfig) -> None:
    """Con hueco cero, un solo fotograma perdido cerraria el episodio."""
    with pytest.raises(ValueError, match="episode_gap_frames"):
        EpisodeTracker(replace(live_config, episode_gap_frames=0))


# ---------------------------------------------------------------------------
# Pizarra de fichas en vivo
# ---------------------------------------------------------------------------
def _card(hexcode: str, phase: FlightPhase) -> FlightInfo:
    """Construye una ficha de prueba.

    Args:
        hexcode: Identificador ICAO24.
        phase: Fase del vuelo.

    Returns:
        La ficha.
    """
    return FlightInfo(icao24=hexcode, callsign=hexcode.upper(), phase=phase)


def test_the_board_keeps_the_most_recent_card_first(live_config: LiveConfig) -> None:
    """Las fichas se ordenan de la mas reciente a la mas antigua.

    Args:
        live_config: Configuracion del directo.
    """
    board = FlightBoard(live_config)
    board.add(_card("aaa", FlightPhase.ARRIVAL), now=100.0)
    board.add(_card("bbb", FlightPhase.DEPARTURE), now=200.0)

    assert [card.icao24 for card in board.current(now=200.0)] == ["bbb", "aaa"]


def test_an_old_card_expires(live_config: LiveConfig) -> None:
    """Un avion que opero hace mucho ya no es el que se esta viendo.

    Args:
        live_config: Configuracion del directo.
    """
    board = FlightBoard(live_config)
    board.add(_card("aaa", FlightPhase.ARRIVAL), now=0.0)

    assert board.current(now=live_config.card_ttl_seconds + 1.0) == []


def test_a_card_without_identifier_is_ignored(live_config: LiveConfig) -> None:
    """Una ficha sin ICAO24 ni indicativo no se puede cruzar con nada.

    Args:
        live_config: Configuracion del directo.
    """
    board = FlightBoard(live_config)
    board.add(FlightInfo(), now=0.0)

    assert board.current(now=0.0) == []


def test_without_a_vision_phase_the_newest_card_is_shown(
    live_config: LiveConfig,
) -> None:
    """Mientras la vision no se pronuncia, se ensena la ficha mas reciente.

    Args:
        live_config: Configuracion del directo.
    """
    board = FlightBoard(live_config)
    board.add(_card("aaa", FlightPhase.ARRIVAL), now=100.0)
    board.add(_card("bbb", FlightPhase.DEPARTURE), now=200.0)

    best = board.best_for(FlightPhase.UNKNOWN, now=200.0)

    assert best is not None and best.icao24 == "bbb"


def test_the_card_matching_the_vision_phase_wins(live_config: LiveConfig) -> None:
    """Se elige la ficha que coincide con lo que ha visto la camara.

    Args:
        live_config: Configuracion del directo.
    """
    board = FlightBoard(live_config)
    board.add(_card("aaa", FlightPhase.ARRIVAL), now=100.0)
    board.add(_card("bbb", FlightPhase.DEPARTURE), now=200.0)

    best = board.best_for(FlightPhase.ARRIVAL, now=200.0)

    assert best is not None and best.icao24 == "aaa"


def test_a_card_that_contradicts_the_vision_is_never_shown(
    live_config: LiveConfig,
) -> None:
    """Si la camara ve una llegada y solo hay salidas, no se muestra ficha.

    Ensenar la salida seria dar por buena una identificacion que sabemos
    incompatible: es preferible no decir nada.

    Args:
        live_config: Configuracion del directo.
    """
    board = FlightBoard(live_config)
    board.add(_card("bbb", FlightPhase.DEPARTURE), now=200.0)

    assert board.best_for(FlightPhase.ARRIVAL, now=200.0) is None


def test_a_card_whose_phase_adsb_does_not_know_still_counts(
    live_config: LiveConfig,
) -> None:
    """Una ficha sin fase no contradice a la vision, asi que vale.

    Args:
        live_config: Configuracion del directo.
    """
    board = FlightBoard(live_config)
    board.add(_card("ccc", FlightPhase.UNKNOWN), now=200.0)

    best = board.best_for(FlightPhase.ARRIVAL, now=200.0)

    assert best is not None and best.icao24 == "ccc"


def test_the_missing_card_is_only_reported_once(
    live_config: LiveConfig, caplog
) -> None:
    """El aviso de que no hay ficha no se repite en cada fotograma.

    Sin esto, una pasada de 180 s escribio 165 lineas identicas seguidas y el
    log dejo de servir para leer que habia pasado.

    Args:
        live_config: Configuracion del directo.
        caplog: Captura de los mensajes de log de pytest.
    """
    board = FlightBoard(live_config)
    board.add(_card("bbb", FlightPhase.DEPARTURE), now=200.0)

    with caplog.at_level("INFO", logger="lanzarote_tracker.extensions.live"):
        for _ in range(20):
            board.best_for(FlightPhase.ARRIVAL, now=200.0)

    avisos = [line for line in caplog.messages if "no se muestra ficha" in line]
    assert len(avisos) == 1


def test_the_card_comes_back_after_the_situation_changes(
    live_config: LiveConfig, caplog
) -> None:
    """Si la situacion cambia y vuelve, se avisa otra vez.

    Callar para siempre seria tan malo como repetirlo: lo que se quiere es una
    linea por cambio.

    Args:
        live_config: Configuracion del directo.
        caplog: Captura de los mensajes de log de pytest.
    """
    board = FlightBoard(live_config)
    board.add(_card("bbb", FlightPhase.DEPARTURE), now=200.0)

    with caplog.at_level("INFO", logger="lanzarote_tracker.extensions.live"):
        board.best_for(FlightPhase.ARRIVAL, now=200.0)
        board.add(_card("aaa", FlightPhase.ARRIVAL), now=200.0)
        assert board.best_for(FlightPhase.ARRIVAL, now=200.0) is not None
        board.add(_card("ccc", FlightPhase.DEPARTURE), now=201.0)
        board.best_for(FlightPhase.DEPARTURE, now=201.0)

    avisos = [line for line in caplog.messages if "no se muestra ficha" in line]
    assert len(avisos) == 1


# ---------------------------------------------------------------------------
# Lectura del stream y colchon de reproduccion
# ---------------------------------------------------------------------------
@pytest.fixture()
def buffered_config(live_config: LiveConfig) -> LiveConfig:
    """Colchon corto, para no escribir bucles largos.

    Args:
        live_config: Configuracion del directo.

    Returns:
        La configuracion con un segundo de colchon y 10 fotogramas guardados
        por segundo de stream.
    """
    return replace(live_config, display_delay_seconds=1.0, buffer_fps=10.0)


class FakeCapture:
    """Captura de mentira de un stream a 60 fps que luego falla.

    Attributes:
        grabs: Veces que se ha avanzado un fotograma.
        retrieves: Veces que se ha DESCOMPRIMIDO un fotograma. Es el recuento
            que importa: lo que no se guarda no deberia descomprimirse.
        released: True si se cerro.
    """

    def __init__(
        self,
        frames: int = 600,
        fps: float = 60.0,
        fail_after: Optional[int] = None,
        start: float = 0.0,
    ) -> None:
        """Prepara la captura.

        Args:
            frames: Fotogramas que entrega antes de fallar.
            fps: Fotogramas por segundo del stream simulado.
            fail_after: Avances tras los que empieza a fallar. None para que
                falle cuando se acaben los fotogramas.
            start: Segundo del stream en el que empieza.
        """
        self.fps = fps
        self.fail_after = frames if fail_after is None else fail_after
        self.grabs = 0
        self.retrieves = 0
        self.released = False
        self._start = start
        self._stream = start

    def grab(self) -> bool:
        """Avanza un fotograma sin descomprimirlo.

        Returns:
            True si habia fotograma.
        """
        self.grabs += 1
        if self.grabs > self.fail_after:
            return False
        self._stream = self._start + self.grabs / self.fps
        return True

    def retrieve(self):
        """Descomprime el fotograma al que se ha avanzado.

        Returns:
            El par (ok, fotograma).
        """
        self.retrieves += 1
        return True, np.full((8, 8, 3), self.grabs % 251, dtype=np.uint8)

    def read(self):
        """Avanza y descomprime, como `cv2.VideoCapture.read`.

        Returns:
            El par (ok, fotograma).
        """
        if not self.grab():
            return False, None
        return self.retrieve()

    def get(self, prop: int) -> float:
        """Devuelve la propiedad pedida.

        Args:
            prop: Constante de OpenCV.

        Returns:
            El segundo del stream en milisegundos, o 0 para lo demas.
        """
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self._stream * 1000.0
        return 0.0

    def release(self) -> None:
        """Cierra la captura."""
        self.released = True


def _fill(grabber: FrameGrabber, veces: int) -> None:
    """Hace leer al lector unas cuantas veces.

    Args:
        grabber: Lector.
        veces: Cuantas lecturas.
    """
    for _ in range(veces):
        grabber.pump()


def test_only_the_frames_that_fit_the_buffer_rate_are_decoded(
    buffered_config: LiveConfig,
) -> None:
    """De un stream a 60 fps se guardan 10, y el resto ni se descomprime.

    Descomprimir cuesta 6,9 ms por fotograma a 1080p60, que es el 57 % de un
    nucleo gastado en imagenes que se iban a tirar. Con `grab()` no se paga.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    capture = FakeCapture()
    grabber = FrameGrabber(lambda: capture, buffered_config, sleep=lambda _: None)

    _fill(grabber, 120)  # dos segundos de stream a 60 fps

    assert grabber.produced == 120
    # 10 por segundo de stream, dos segundos: una veintena.
    assert 18 <= capture.retrieves <= 22
    assert capture.grabs == 120


def test_nothing_is_served_until_there_is_a_cushion(
    buffered_config: LiveConfig,
) -> None:
    """Mientras no hay colchon no se enseña nada.

    Es la espera del principio, la misma que hace cualquier reproductor de
    video antes de arrancar.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    capture = FakeCapture()
    grabber = FrameGrabber(lambda: capture, buffered_config, sleep=lambda _: None)

    _fill(grabber, 30)  # medio segundo de stream, menos del segundo pedido
    assert grabber.next_frame(now=0.0) is None

    _fill(grabber, 60)  # ya hay mas de un segundo
    assert grabber.next_frame(now=0.0) is not None


def test_the_frames_are_served_following_the_clock(
    buffered_config: LiveConfig,
) -> None:
    """Cada fotograma sale cuando le toca, no en cuanto llega.

    Es lo que convierte una rafaga de 300 fotogramas en video que va a su
    velocidad en vez de un tiron seguido de un salto.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    capture = FakeCapture()
    grabber = FrameGrabber(lambda: capture, buffered_config, sleep=lambda _: None)
    _fill(grabber, 180)  # tres segundos de stream de golpe

    primero = grabber.next_frame(now=100.0)
    assert primero is not None
    # Sin avanzar el reloj no toca ninguno mas.
    assert grabber.next_frame(now=100.0) is None
    # Medio segundo despues toca uno medio segundo mas adelante del stream.
    siguiente = grabber.next_frame(now=100.5)
    assert siguiente is not None
    assert siguiente.stream_seconds - primero.stream_seconds == pytest.approx(0.5, abs=0.15)


def test_a_burst_does_not_run_the_video_fast(buffered_config: LiveConfig) -> None:
    """Tres segundos de stream tardan tres segundos en salir.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    capture = FakeCapture()
    grabber = FrameGrabber(lambda: capture, buffered_config, sleep=lambda _: None)
    _fill(grabber, 240)

    servidos = []
    reloj = 100.0
    while reloj < 102.0:
        frame = grabber.next_frame(now=reloj)
        if frame is not None:
            servidos.append(frame)
        reloj += 0.05

    assert servidos
    recorrido = servidos[-1].stream_seconds - servidos[0].stream_seconds
    assert recorrido == pytest.approx(2.0, abs=0.3)


def test_emptying_the_buffer_waits_for_a_new_cushion(
    buffered_config: LiveConfig,
) -> None:
    """Si se vacia, se vuelve a coger colchon en vez de ir a tirones.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    capture = FakeCapture()
    grabber = FrameGrabber(lambda: capture, buffered_config, sleep=lambda _: None)
    _fill(grabber, 90)

    # Se arranca y luego se adelanta el reloj: el colchon se vacia de golpe.
    assert grabber.next_frame(now=500.0) is not None
    assert grabber.next_frame(now=505.0) is not None
    assert grabber.pending == 0
    # Y con poco guardado todavia no se sirve.
    _fill(grabber, 12)
    assert grabber.next_frame(now=501.0) is None


def test_a_jump_in_the_stream_resyncs(buffered_config: LiveConfig) -> None:
    """Un salto grande de tiempo no se cuela como si fuera continuo.

    Pasa al reconectar: el stream vuelve a empezar en otro punto.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    capture = FakeCapture()
    grabber = FrameGrabber(lambda: capture, buffered_config, sleep=lambda _: None)
    _fill(grabber, 90)
    assert grabber.pending > 1

    capture._start = 1000.0  # el stream salta hacia delante
    grabber.pump()

    # Lo de antes del salto se tira: era otra linea de tiempo.
    assert grabber.pending == 1
    assert grabber.next_frame(now=0.0) is None


def test_a_broken_stream_is_reopened(buffered_config: LiveConfig) -> None:
    """Cuando la lectura falla se abre una captura nueva.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    opened: List[FakeCapture] = []

    def factory() -> FakeCapture:
        """Abre una captura nueva y la apunta."""
        capture = FakeCapture(frames=1)
        opened.append(capture)
        return capture

    grabber = FrameGrabber(factory, buffered_config, sleep=lambda _: None)
    assert grabber.pump()
    assert not grabber.pump()

    assert len(opened) == 2
    assert opened[0].released
    assert not grabber.failed


def test_giving_up_is_reported_instead_of_looping(
    buffered_config: LiveConfig,
) -> None:
    """Si no hay forma de abrir el stream, se deja de intentar.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    attempts: List[int] = []

    def factory():
        """Falla siempre al abrir, y apunta cada intento."""
        attempts.append(1)
        raise RuntimeError("no hay directo")

    grabber = FrameGrabber(factory, buffered_config, sleep=lambda _: None)

    assert not grabber.pump()
    assert grabber.failed
    assert len(attempts) == buffered_config.reconnect_attempts


def test_a_silent_stream_is_detected(buffered_config: LiveConfig) -> None:
    """Pasado el plazo sin fotogramas, el lector se da por atascado.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    moment = [0.0]
    capture = FakeCapture()
    grabber = FrameGrabber(
        lambda: capture,
        buffered_config,
        clock=lambda: moment[0],
        sleep=lambda _: None,
    )
    grabber.pump()

    assert not grabber.is_stale()
    moment[0] = buffered_config.stale_after_seconds + 1.0
    assert grabber.is_stale()


def test_a_buffer_rate_of_zero_is_reported(buffered_config: LiveConfig) -> None:
    """Sin fotogramas por segundo no se podria guardar nada."""
    with pytest.raises(ValueError, match="buffer_fps"):
        FrameGrabber(
            lambda: FakeCapture(), replace(buffered_config, buffer_fps=0.0)
        )


# ---------------------------------------------------------------------------
# Escena sintetica para el filtro de aviones parados
# ---------------------------------------------------------------------------
#: Panorama del que se recorta la ventana de la camara. Se suaviza porque el
#: ruido pixel a pixel no deja gradientes utilizables, y Lucas-Kanade resuelve
#: justo con gradientes: sobre ruido puro no seguiria nada.
_RNG = np.random.default_rng(7)
PANORAMA = cv2.GaussianBlur(
    _RNG.integers(0, 255, (400, 1200, 3), dtype=np.uint8), (5, 5), 0
)
PLANE_PATCH = cv2.GaussianBlur(
    _RNG.integers(0, 255, (80, 160, 3), dtype=np.uint8), (5, 5), 0
)

#: Donde se pega el avion dentro de la ventana y como de grande es.
PLANE_TOP = 110
PLANE_HEIGHT, PLANE_WIDTH = PLANE_PATCH.shape[:2]
VIEW_HEIGHT, VIEW_WIDTH = 300, 400
#: Pixeles que avanza en cada fotograma lo que se mueva.
STEP = 3
#: Ritmo al que se simula que se procesan los fotogramas. El filtro mide
#: pixeles POR SEGUNDO, asi que sin reloj no se puede comprobar su umbral.
PROCESSED_FPS = 10.0


def _at(index: int) -> float:
    """Instante de un fotograma, a `PROCESSED_FPS`.

    Args:
        index: Numero de fotograma.

    Returns:
        Los segundos transcurridos.
    """
    return index / PROCESSED_FPS


def _scene(camera_x: int, plane_x: int) -> np.ndarray:
    """Fabrica un fotograma con la camara en una posicion y el avion en otra.

    Args:
        camera_x: Columna del panorama por la que empieza la ventana, es decir
            hacia donde mira la camara.
        plane_x: Columna de la VENTANA en la que se pega el avion.

    Returns:
        El fotograma en color.
    """
    frame = PANORAMA[:VIEW_HEIGHT, camera_x : camera_x + VIEW_WIDTH].copy()
    frame[
        PLANE_TOP : PLANE_TOP + PLANE_HEIGHT, plane_x : plane_x + PLANE_WIDTH
    ] = PLANE_PATCH
    return frame


def _sequence(
    kind: str, count: int
) -> Tuple[List[np.ndarray], List[Optional[BoundingBox]]]:
    """Genera los fotogramas y las cajas de uno de los cuatro casos.

    Args:
        kind: "parado" (camara y avion quietos), "rodando" (camara quieta y
            avion moviendose), "camara_girando" (la camara gira sobre un avion
            aparcado, que entonces se desplaza en la imagen igual que el fondo)
            o "camara_siguiendo" (la camara persigue al avion, que se queda
            quieto en la imagen mientras el fondo pasa).
        count: Cuantos fotogramas.

    Returns:
        Los fotogramas y la caja del avion en cada uno.

    Raises:
        ValueError: Si el caso no es uno de los cuatro.
    """
    frames: List[np.ndarray] = []
    boxes: List[Optional[BoundingBox]] = []
    for step in range(count):
        if kind == "parado":
            camera_x, plane_x = 100, 120
        elif kind == "rodando":
            camera_x, plane_x = 100, 120 + STEP * step
        elif kind == "camara_girando":
            camera_x, plane_x = 100 + STEP * step, 120 - STEP * step
        elif kind == "camara_siguiendo":
            camera_x, plane_x = 100 + STEP * step, 120
        else:
            raise ValueError(f"Caso desconocido: {kind!r}.")
        frames.append(_scene(camera_x, plane_x))
        boxes.append((plane_x, PLANE_TOP, PLANE_WIDTH, PLANE_HEIGHT))
    return frames, boxes


def _verdicts(kind: str, count: int, config: LiveConfig) -> List[Optional[bool]]:
    """Pasa una secuencia entera por el filtro y recoge sus respuestas.

    Args:
        kind: Caso de :func:`_sequence`.
        count: Cuantos fotogramas.
        config: Configuracion del directo.

    Returns:
        La respuesta del filtro en cada fotograma.
    """
    gate = MotionGate(config)
    frames, boxes = _sequence(kind, count)
    return [
        gate.update(frame, box, _at(index))
        for index, (frame, box) in enumerate(zip(frames, boxes))
    ]


# ---------------------------------------------------------------------------
# Filtro de aviones parados: los cuatro casos
# ---------------------------------------------------------------------------
def test_a_still_camera_on_a_still_plane_is_not_operating(
    live_config: LiveConfig,
) -> None:
    """Camara quieta y avion quieto: no opera.

    Es el avion aparcado en el muelle que hizo falta filtrar.

    Args:
        live_config: Configuracion del directo.
    """
    verdicts = _verdicts("parado", live_config.motion_window_frames + 3, live_config)

    assert verdicts[-1] is False
    assert True not in verdicts


def test_a_still_camera_on_a_taxiing_plane_is_operating(
    live_config: LiveConfig,
) -> None:
    """Camara quieta y avion moviendose: opera.

    Args:
        live_config: Configuracion del directo.
    """
    verdicts = _verdicts("rodando", live_config.motion_window_frames, live_config)

    assert verdicts[-1] is True
    assert False not in verdicts


def test_panning_over_a_parked_plane_is_not_operating(live_config: LiveConfig) -> None:
    """La camara gira sobre un avion aparcado: no opera.

    El avion SE MUEVE en la imagen, igual que el fondo. Mirar solo la caja
    diria que opera; mirando el movimiento relativo, no.

    Args:
        live_config: Configuracion del directo.
    """
    verdicts = _verdicts(
        "camara_girando", live_config.motion_window_frames + 3, live_config
    )

    assert verdicts[-1] is False
    assert True not in verdicts


def test_a_camera_following_a_plane_is_operating(live_config: LiveConfig) -> None:
    """La camara persigue al avion: opera, aunque su caja no se mueva.

    ES EL CASO QUE ROMPIO LA PRIMERA VERSION: la camara de Flightradar24 sigue
    al avion, asi que este se queda quieto en la imagen y lo que se mueve es el
    fondo. Un Jet2 rodando a 50 km/h salio marcado como "parado".

    Args:
        live_config: Configuracion del directo.
    """
    verdicts = _verdicts(
        "camara_siguiendo", live_config.motion_window_frames, live_config
    )

    assert verdicts[-1] is True
    assert False not in verdicts


def test_while_there_is_no_evidence_the_answer_is_unknown(
    live_config: LiveConfig,
) -> None:
    """Sin medidas suficientes no se dice ni que si ni que no.

    Y un fotograma que no se sabe no vota: si contara como "se mueve", los
    primeros fotogramas de un avion aparcado bastarian para pronunciarse, que
    es justo el fallo que este filtro evita.

    Args:
        live_config: Configuracion del directo.
    """
    verdicts = _verdicts("parado", live_config.motion_min_frames, live_config)

    assert all(verdict is None for verdict in verdicts)


def test_a_moving_plane_is_recognised_without_filling_the_window(
    live_config: LiveConfig,
) -> None:
    """En cuanto hay movimiento se dice que si, sin esperar la ventana entera.

    Esperar seria perder los primeros segundos de cada pasada, que a seis
    fotogramas por segundo son muchos.

    Args:
        live_config: Configuracion del directo.
    """
    verdicts = _verdicts("rodando", live_config.motion_window_frames, live_config)

    assert verdicts.index(True) < live_config.motion_window_frames - 1


def test_losing_the_plane_forgets_the_history(live_config: LiveConfig) -> None:
    """Sin caja se olvida todo: lo que venga despues es otro avion.

    Args:
        live_config: Configuracion del directo.
    """
    gate = MotionGate(live_config)
    frames, boxes = _sequence("rodando", live_config.motion_window_frames)
    for index, (frame, box) in enumerate(zip(frames, boxes)):
        gate.update(frame, box, _at(index))

    assert gate.update(frames[-1], None, _at(99)) is None
    assert gate.relative_shift() == pytest.approx(0.0)
    # Sin fotograma anterior con el que comparar, el siguiente no decide nada.
    assert gate.update(frames[0], boxes[0], _at(100)) is None


def test_a_featureless_frame_decides_nothing(live_config: LiveConfig) -> None:
    """Sobre una imagen sin textura no hay puntos que seguir, y no se inventa.

    Args:
        live_config: Configuracion del directo.
    """
    gate = MotionGate(live_config)
    blank = np.zeros((VIEW_HEIGHT, VIEW_WIDTH, 3), dtype=np.uint8)
    box = (120, PLANE_TOP, PLANE_WIDTH, PLANE_HEIGHT)

    verdicts = [
        gate.update(blank, box, _at(index))
        for index in range(live_config.motion_window_frames + 3)
    ]

    assert all(verdict is None for verdict in verdicts)


def test_a_window_of_one_frame_is_reported(live_config: LiveConfig) -> None:
    """Con un solo fotograma no hay movimiento que medir."""
    with pytest.raises(ValueError, match="motion_window_frames"):
        MotionGate(replace(live_config, motion_window_frames=1))


def test_a_minimum_that_does_not_fit_the_window_is_reported(
    live_config: LiveConfig,
) -> None:
    """Pedir mas medidas minimas que ventana no se podria cumplir nunca."""
    with pytest.raises(ValueError, match="motion_min_frames"):
        MotionGate(replace(live_config, motion_window_frames=4, motion_min_frames=9))


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------
class FakeManager:
    """Gestor de mentira que devuelve la caja que se le diga."""

    def __init__(self, boxes: Sequence[Optional[BoundingBox]]) -> None:
        """Prepara el gestor.

        Args:
            boxes: Caja de cada fotograma, o None donde no haya avion.
        """
        self.boxes = list(boxes)
        self.index = 0
        self.resets = 0

    def update(self, frame: np.ndarray, recorder=None) -> TrackState:
        """Devuelve el estado del siguiente fotograma.

        Args:
            frame: Fotograma, que se ignora.
            recorder: Grabador de depuracion, que se ignora.

        Returns:
            El estado del seguimiento.
        """
        box = self.boxes[min(self.index, len(self.boxes) - 1)]
        self.index += 1
        return TrackState(
            bbox=box,
            from_detection=True,
            frame_index=self.index,
            lost_frames=0,
            confidence=0.9,
        )

    def reset(self) -> None:
        """Olvida el objetivo."""
        self.resets += 1


class FakeClassifier:
    """Clasificador de mentira que siempre dice lo mismo."""

    name = "fake"

    def __init__(self, label: str) -> None:
        """Prepara el clasificador.

        Args:
            label: Etiqueta que devolvera siempre.
        """
        self.label = label

    def predict(self, image: np.ndarray) -> Orientation:
        """Devuelve la etiqueta fija.

        Args:
            image: Recorte, que se ignora.

        Returns:
            La orientacion.
        """
        return Orientation(label=self.label, confidence=0.9)


def _config() -> AppConfig:
    """Configuracion con episodios cortos, para no escribir bucles largos.

    Returns:
        La configuracion.
    """
    base = get_config()
    return replace(
        base, live=replace(base.live, episode_gap_frames=3, min_episode_frames=2)
    )


def _pipeline(
    boxes: Sequence[Optional[BoundingBox]],
    label: str = "front",
    config: Optional[AppConfig] = None,
) -> LivePipeline:
    """Monta un pipeline con todas las piezas de mentira.

    Args:
        boxes: Caja de cada fotograma.
        label: Etiqueta que devuelve el clasificador.
        config: Configuracion. Si es None se usa la de :func:`_config`.

    Returns:
        El pipeline listo para procesar.
    """
    config = config or _config()
    return LivePipeline(
        config,
        manager=FakeManager(boxes),
        classifier=FakeClassifier(label),
        board=FlightBoard(config.live),
        flight_tracker=object(),
    )


def _run(pipeline: LivePipeline, frames: Sequence[np.ndarray], start: int = 0):
    """Pasa una lista de fotogramas por el pipeline.

    Args:
        pipeline: Pipeline a alimentar.
        frames: Fotogramas.
        start: Numero del primer fotograma.

    Returns:
        El resultado del ultimo fotograma, o None si no habia fotogramas.
    """
    result = None
    for offset, frame in enumerate(frames):
        result = pipeline.process(frame, index=start + offset, now=_at(start + offset))
    return result


def test_processing_before_building_is_reported() -> None:
    """Procesar sin haber montado las piezas falla con un mensaje claro."""
    pipeline = LivePipeline(get_config())
    frames, _ = _sequence("rodando", 1)

    with pytest.raises(RuntimeError, match="build"):
        pipeline.process(frames[0], index=1)


def test_the_votes_decide_the_phase_over_several_frames() -> None:
    """Con bastantes fotogramas de un avion que opera, el sistema se pronuncia."""
    frames, boxes = _sequence("rodando", 40)
    pipeline = _pipeline(boxes)

    result = _run(pipeline, frames)

    assert result is not None
    assert result.decision.phase is not FlightPhase.UNKNOWN
    assert pipeline.stats.parked == 0


def test_a_parked_plane_never_votes() -> None:
    """Un avion quieto no esta llegando ni saliendo, asi que no vota.

    Es el fallo que aparecio en la primera pasada real: la camara encarada a un
    avion aparcado en el muelle y el sistema diciendo "llegada" con diez votos.
    """
    frames, boxes = _sequence("parado", 40)
    pipeline = _pipeline(boxes)

    result = _run(pipeline, frames)

    assert result is not None
    assert result.decision.phase is FlightPhase.UNKNOWN
    assert result.decision.frames == 0
    assert pipeline.stats.parked > 0
    assert result.label == "avion parado"


def test_a_plane_the_camera_follows_does_vote() -> None:
    """La camara persiguiendo al avion no impide que su fotograma vote.

    Es el otro lado del fallo de la segunda pasada: pasarse de filtro dejaria
    fuera justo los aviones que mas interesan.
    """
    frames, boxes = _sequence("camara_siguiendo", 40)
    pipeline = _pipeline(boxes)

    result = _run(pipeline, frames)

    assert result is not None
    assert result.decision.phase is not FlightPhase.UNKNOWN
    assert pipeline.stats.parked == 0


def test_closing_an_episode_throws_the_votes_away() -> None:
    """Los votos de un avion no cuentan para el siguiente.

    Es LA diferencia con el diferido: sobre un clip los votos se acumulan de
    principio a fin porque el clip entero es un avion, pero el directo no tiene
    final y mezclarlos daria una fase sin sentido.
    """
    frames, boxes = _sequence("rodando", 30)
    blank = np.zeros_like(frames[0])
    pipeline = _pipeline(list(boxes) + [None] * 4 + [boxes[0]])

    decided = _run(pipeline, frames)
    assert decided is not None
    assert decided.decision.phase is not FlightPhase.UNKNOWN

    events = [
        pipeline.process(blank, index=30 + step, now=_at(30 + step)).event
        for step in range(4)
    ]
    assert EpisodeEvent.ENDED in events

    after = pipeline.process(frames[0], index=35, now=_at(35))
    assert after.decision.phase is FlightPhase.UNKNOWN
    assert after.decision.frames == 0


def test_closing_an_episode_also_resets_the_tracker() -> None:
    """Al cerrar el episodio, el seguidor olvida el objetivo anterior."""
    frames, boxes = _sequence("rodando", 15)
    blank = np.zeros_like(frames[0])
    pipeline = _pipeline(list(boxes) + [None] * 4)
    manager = pipeline._manager  # noqa: SLF001 - se comprueba el efecto

    _run(pipeline, frames)
    for step in range(4):
        pipeline.process(blank, index=15 + step, now=_at(15 + step))

    assert isinstance(manager, FakeManager)
    assert manager.resets == 1


def test_the_card_follows_what_the_camera_sees() -> None:
    """La ficha que se muestra es la compatible con la fase vista."""
    frames, boxes = _sequence("rodando", 40)
    pipeline = _pipeline(boxes)
    # Con la pista 03, un avion de frente esta llegando.
    pipeline.board.add(_card("aaa", FlightPhase.ARRIVAL), now=0.0)
    pipeline.board.add(_card("bbb", FlightPhase.DEPARTURE), now=1.0)

    result = _run(pipeline, frames)

    assert result is not None
    assert result.info is not None
    assert result.info.icao24 == "aaa"


def test_a_frame_without_a_plane_is_counted_but_does_not_vote() -> None:
    """Sin avion no hay voto, pero el fotograma sigue contando como procesado."""
    frames, _ = _sequence("rodando", 5)
    pipeline = _pipeline([None] * 5)

    result = _run(pipeline, frames)

    assert result is not None
    assert pipeline.stats.processed == 5
    assert pipeline.stats.empty == 5
    assert result.decision.frames == 0


def test_the_summary_says_how_many_frames_were_dropped() -> None:
    """El resumen cuenta lo que se tiro, que es la medida de ir en vivo."""
    frames, _ = _sequence("rodando", 1)
    pipeline = _pipeline([None])

    assert "No se proceso" in pipeline.summary()
    pipeline.process(frames[0], index=1, now=_at(1))
    assert "1 fotogramas procesados" in pipeline.summary()


# ---------------------------------------------------------------------------
# Hilo de identificacion
# ---------------------------------------------------------------------------
class CountingTracker:
    """Seguimiento ADS-B de mentira que cuenta las vueltas."""

    def __init__(self, fail: bool = False) -> None:
        """Prepara el seguidor.

        Args:
            fail: Si cada vuelta debe lanzar una excepcion.
        """
        self.steps = 0
        self.fail = fail

    def step(self) -> None:
        """Cuenta la vuelta y falla si se le ha pedido.

        Raises:
            RuntimeError: Si se construyo con `fail`.
        """
        self.steps += 1
        if self.fail:
            raise RuntimeError("la red se ha caido")


def _wait_for(condition, timeout: float = 5.0) -> bool:
    """Espera a que se cumpla una condicion, sin dormir de mas.

    Args:
        condition: Funcion sin argumentos que devuelve un booleano.
        timeout: Segundos como mucho.

    Returns:
        True si se cumplio dentro del plazo.
    """
    import time

    limit = time.monotonic() + timeout
    while time.monotonic() < limit:
        if condition():
            return True
        time.sleep(0.05)
    return False


def test_the_identification_thread_keeps_polling() -> None:
    """El hilo de ADS-B da vueltas de verdad.

    Se comprueba porque en la primera pasada real no aparecio ninguna ficha y
    habia que descartar que el hilo no estuviera corriendo.
    """
    base = get_config()
    config = replace(base, live=replace(base.live, adsb_poll_seconds=0.2))
    tracker = CountingTracker()
    pipeline = LivePipeline(config, flight_tracker=tracker)

    pipeline.start_identification()
    try:
        assert _wait_for(lambda: tracker.steps >= 2)
    finally:
        pipeline.stop_identification()


def test_a_network_failure_does_not_stop_the_live_run() -> None:
    """Si ADS-B falla, el hilo sigue: quedarse sin video seria mucho peor."""
    base = get_config()
    config = replace(base, live=replace(base.live, adsb_poll_seconds=0.2))
    tracker = CountingTracker(fail=True)
    pipeline = LivePipeline(config, flight_tracker=tracker)

    pipeline.start_identification()
    try:
        assert _wait_for(lambda: tracker.steps >= 2)
    finally:
        pipeline.stop_identification()


# ---------------------------------------------------------------------------
# Escritura del video contra el reloj
# ---------------------------------------------------------------------------
class RecordingWriter:
    """Escritor de mentira que cuenta los fotogramas que recibe."""

    def __init__(self) -> None:
        """Prepara el escritor."""
        self.writes = 0

    def write(self, frame: np.ndarray) -> None:
        """Cuenta el fotograma.

        Args:
            frame: Fotograma, que se ignora.
        """
        self.writes += 1


def _pacer():
    """Importa la funcion de escritura del script del directo.

    Returns:
        La funcion `write_against_the_clock`.
    """
    import sys

    sys.path.insert(0, "scripts")
    from run_live import write_against_the_clock

    return write_against_the_clock


def test_the_video_lasts_what_the_session_lasted() -> None:
    """El video dura lo mismo que la sesion, vaya el proceso rapido o lento.

    ES LO QUE FALLO TRES VECES. Adivinando el ritmo, una pasada escribio el
    video a 50,6 FPS procesando a 5,9, y otra a 1,0. Y con el tope puesto en
    numero de copias, una sesion de 123 s salio en un fichero de 63 s.
    """
    write = _pacer()
    config = get_config()
    writer = RecordingWriter()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    # Diez segundos de sesion procesando a 2 FPS, la cuarta parte de la salida.
    now = 0.0
    next_write = 0.0
    while now < 10.0:
        next_write, _ = write(writer, frame, next_write, now, config)
        now += 0.5

    duration = writer.writes / config.live.output_fps
    assert duration == pytest.approx(10.0, abs=0.6)


def test_the_detector_pauses_do_not_shorten_the_video() -> None:
    """Las paradas del detector no se comen tiempo de video.

    Es el fallo concreto del tope en copias: el detector entra cada
    `detect_every_k_frames` y tarda mas de un segundo, asi que cada parada
    perdia su hueco y el video acababa durando la mitad.
    """
    write = _pacer()
    config = get_config()
    writer = RecordingWriter()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    now = 0.0
    next_write = 0.0
    for index in range(300):
        next_write, _ = write(writer, frame, next_write, now, config)
        # Una parada de segundo y medio cada quince fotogramas.
        now += 1.5 if index % 15 == 14 else 0.15

    duration = writer.writes / config.live.output_fps
    assert duration == pytest.approx(now, rel=0.05)


def test_a_fast_stretch_does_not_stuff_the_video() -> None:
    """Procesando mas rapido que los FPS de salida se descartan fotogramas.

    Si no, el video iria a camara lenta.
    """
    write = _pacer()
    config = get_config()
    writer = RecordingWriter()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    now = 0.0
    next_write = 0.0
    for _ in range(200):
        next_write, _ = write(writer, frame, next_write, now, config)
        now += 0.025

    duration = writer.writes / config.live.output_fps
    assert duration == pytest.approx(5.0, abs=0.6)


def test_a_stall_longer_than_the_limit_is_skipped() -> None:
    """Un paron enorme se salta en vez de llenar el fichero de copias.

    El video da un salto, que es el mal menor frente a cientos de copias del
    mismo fotograma.
    """
    write = _pacer()
    config = get_config()
    writer = RecordingWriter()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    _, written = write(writer, frame, 0.0, 60.0, config)

    assert written == 1


def test_the_threshold_does_not_depend_on_the_processing_rate(
    live_config: LiveConfig,
) -> None:
    """El mismo avion da el mismo veredicto vaya la maquina rapida o lenta.

    Es el fallo que tenia medir en pixeles por FOTOGRAMA: el mismo avion daba
    cuatro veces mas pixeles a 5 FPS que a 19, asi que el filtro era mas o
    menos exigente segun lo cargada que estuviera la maquina. Aqui se le pasa
    la MISMA secuencia a dos ritmos distintos y tiene que contestar igual.

    Args:
        live_config: Configuracion del directo.
    """
    frames, boxes = _sequence("rodando", live_config.motion_window_frames)

    verdicts = []
    for fps in (5.0, 20.0):
        gate = MotionGate(live_config)
        answers = [
            gate.update(frame, box, index / fps)
            for index, (frame, box) in enumerate(zip(frames, boxes))
        ]
        verdicts.append(answers[-1])

    assert verdicts[0] is verdicts[1] is True


def test_a_frame_that_arrives_at_the_same_instant_decides_nothing(
    live_config: LiveConfig,
) -> None:
    """Sin tiempo entre dos fotogramas no hay velocidad que medir.

    Args:
        live_config: Configuracion del directo.
    """
    gate = MotionGate(live_config)
    frames, boxes = _sequence("rodando", 3)

    assert gate.update(frames[0], boxes[0], 1.0) is None
    assert gate.update(frames[1], boxes[1], 1.0) is None


def test_waiting_for_a_frame_returns_as_soon_as_it_is_due(
    buffered_config: LiveConfig,
) -> None:
    """Con colchon hecho, la espera vuelve enseguida.

    Sondear con `sleep` costaba unos 15 ms por vuelta en Windows, mas que todo
    el procesamiento junto.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    import time as clock

    capture = FakeCapture()
    grabber = FrameGrabber(lambda: capture, buffered_config, sleep=lambda _: None)
    _fill(grabber, 120)

    start = clock.monotonic()
    latest = grabber.next_frame(timeout=5.0)

    assert latest is not None
    assert clock.monotonic() - start < 0.5


def test_waiting_without_a_frame_gives_up_after_the_timeout(
    buffered_config: LiveConfig,
) -> None:
    """Sin fotograma, la espera acaba en el plazo y el bucle puede comprobar
    si el stream se ha cortado.

    Args:
        buffered_config: Configuracion con colchon corto.
    """
    import time as clock

    capture = FakeCapture(frames=0)
    grabber = FrameGrabber(lambda: capture, buffered_config, sleep=lambda _: None)

    start = clock.monotonic()
    assert grabber.next_frame(timeout=0.2) is None
    assert 0.15 < clock.monotonic() - start < 1.0
