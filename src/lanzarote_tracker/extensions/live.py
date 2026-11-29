"""AMPLIACION 3 (NO BASE): funcionamiento en directo sobre el stream.

Ejecuta el sistema completo --deteccion, seguimiento, clasificacion
frente/espaldas, deduccion de llegada o salida y ficha del vuelo-- sobre el
directo de Flightradar24, sin grabar clips. El alcance base sigue trabajando
sobre clips grabados y este modulo no lo toca: usa sus piezas tal cual y no
hay nada de aqui importado desde el codigo base.

TRES PROBLEMAS QUE EN DIFERIDO NO EXISTEN Y AQUI SI
---------------------------------------------------

1. EL PROCESO NO SIGUE EL RITMO DEL STREAM. Un clip se lee tan despacio como
   haga falta; el directo no espera. El detector tarda bastante mas que los 33
   ms que hay entre fotogramas, asi que leer en el mismo bucle que se procesa
   haria que `cv2.VideoCapture` fuera acumulando un bufer y acabaramos
   mostrando una imagen de hace minutos. La solucion es :class:`FrameGrabber`:
   un hilo que lee sin parar y se queda SOLO con el ultimo fotograma. Los demas
   se descartan a proposito, y se cuentan, porque cuantos se tiran es justo la
   medida de si el sistema va en tiempo real.

2. NO HAY FINAL. Sobre un clip, `PhaseDecider` acumula los votos de principio a
   fin y el clip entero es un avion. En directo los votos de un avion que acaba
   de salir se sumarian a los del siguiente que aterriza. Por eso el directo se
   parte en EPISODIOS (:class:`EpisodeTracker`): empieza cuando aparece un
   avion, termina cuando deja de verse un rato, y al terminar se reinician los
   votos y la ficha. Un episodio es el equivalente en vivo de un clip, asi que
   la regla de decision sigue siendo la MISMA que se mide en el informe.

3. LA FICHA SE ELIGE DE OTRA MANERA, Y MEJOR. En diferido hay que cruzar la
   hora del clip con las fichas guardadas, y eso es ambiguo: en una ventana de
   +-5 min hay 3,5 vuelos de media y en el 67 % de los clips hay llegadas y
   salidas a la vez. En directo no hace falta ventana ninguna: el seguimiento
   ADS-B dice que aviones estan operando AHORA (:class:`FlightBoard`). Sigue
   pudiendo haber mas de uno, y entonces se avisa; pero el problema es mucho
   mas pequeno.

Fuera de las practicas: el hilo de lectura y la reconexion no son tecnicas de
vision, son ingenieria de captura; en el informe van como tal y no como
aportacion de vision por ordenador.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from lanzarote_tracker.capture.recorder import open_stream
from lanzarote_tracker.capture.stream_url import get_stream_url
from lanzarote_tracker.classification.arrival_departure import (
    FlightPhase,
    PhaseDecider,
    PhaseDecision,
)
from lanzarote_tracker.classification.base import OrientationClassifier
from lanzarote_tracker.classification.dataset import crop_box
from lanzarote_tracker.classification.factory import create_classifier
from lanzarote_tracker.common.log import get_logger
from lanzarote_tracker.config import AppConfig, LiveConfig
from lanzarote_tracker.detection.factory import create_detector
from lanzarote_tracker.identification.flight_info import FlightInfo
from lanzarote_tracker.identification.live_tracker import FlightTracker
from lanzarote_tracker.tracking.factory import create_tracker
from lanzarote_tracker.tracking.manager import TrackingManager

_logger = get_logger(__name__)

Image = np.ndarray
BoundingBox = Tuple[int, int, int, int]

#: Funcion que abre una captura de video. Se inyecta para poder probar la
#: lectura y la reconexion sin red y sin stream.
CaptureFactory = Callable[[], Any]

#: Como se lee cada fase en pantalla. Es el mismo texto que usa el sistema
#: base; se repite aqui para no importar nada desde un script.
PHASE_TEXT: Dict[FlightPhase, str] = {
    FlightPhase.ARRIVAL: "llegada",
    FlightPhase.DEPARTURE: "salida",
    FlightPhase.UNKNOWN: "",
}


# ---------------------------------------------------------------------------
# Episodios
# ---------------------------------------------------------------------------
class EpisodeEvent(str, Enum):
    """Que le ha pasado al episodio en este fotograma.

    Attributes:
        IDLE: No hay episodio abierto y en este fotograma tampoco hay avion.
        STARTED: Acaba de aparecer un avion y se abre un episodio.
        RUNNING: Hay un episodio abierto.
        ENDED: El avion lleva bastante sin verse y el episodio se cierra.
    """

    IDLE = "idle"
    STARTED = "started"
    RUNNING = "running"
    ENDED = "ended"


@dataclass
class EpisodeStats:
    """Recuento de un episodio.

    Attributes:
        frames: Fotogramas que ha durado, con avion o sin el.
        with_plane: Fotogramas en los que habia avion.
        started_at: Marca de tiempo UNIX en la que empezo.
    """

    frames: int = 0
    with_plane: int = 0
    started_at: float = 0.0


class EpisodeTracker:
    """Parte el directo en episodios, que son el equivalente de un clip.

    Un episodio se abre en cuanto se ve un avion y se cierra cuando pasan
    `config.episode_gap_frames` fotogramas SEGUIDOS sin verlo. Mientras el
    episodio esta abierto, un hueco corto no lo corta: el seguimiento parpadea
    a menudo y partir el episodio por eso tiraria los votos a la mitad de la
    pasada del avion.

    Attributes:
        config: Configuracion de la ampliacion en directo.
        stats: Recuento del episodio abierto, o None si no hay ninguno.
    """

    def __init__(self, config: LiveConfig) -> None:
        """Inicializa el seguidor de episodios sin ninguno abierto.

        Args:
            config: Configuracion de la ampliacion en directo.

        Raises:
            ValueError: Si `episode_gap_frames` no es positivo, porque entonces
                cualquier fotograma sin avion cerraria el episodio.
        """
        if config.episode_gap_frames <= 0:
            raise ValueError(
                "config.live.episode_gap_frames tiene que ser positivo y es "
                f"{config.episode_gap_frames}: con cero, un solo fotograma sin "
                "avion cerraria el episodio."
            )
        self.config: LiveConfig = config
        self.stats: Optional[EpisodeStats] = None
        self._gap: int = 0
        self._closed: Optional[EpisodeStats] = None

    @property
    def active(self) -> bool:
        """True si hay un episodio abierto."""
        return self.stats is not None

    @property
    def last_closed(self) -> Optional[EpisodeStats]:
        """Recuento del ultimo episodio cerrado, o None si no se ha cerrado ninguno."""
        return self._closed

    def update(self, has_plane: bool, now: float) -> EpisodeEvent:
        """Procesa un fotograma y dice en que estado queda el episodio.

        Args:
            has_plane: Si en este fotograma hay avion.
            now: Marca de tiempo UNIX del fotograma.

        Returns:
            El evento del episodio en este fotograma.
        """
        if has_plane:
            self._gap = 0
            if self.stats is None:
                self.stats = EpisodeStats(frames=1, with_plane=1, started_at=now)
                return EpisodeEvent.STARTED
            self.stats.frames += 1
            self.stats.with_plane += 1
            return EpisodeEvent.RUNNING

        if self.stats is None:
            return EpisodeEvent.IDLE

        self.stats.frames += 1
        self._gap += 1
        if self._gap < self.config.episode_gap_frames:
            return EpisodeEvent.RUNNING

        self._closed = self.stats
        self.stats = None
        self._gap = 0
        return EpisodeEvent.ENDED

    def worth_reporting(self, stats: Optional[EpisodeStats] = None) -> bool:
        """Dice si un episodio tiene fotogramas suficientes para hacerle caso.

        Una deteccion suelta en dos fotogramas es casi siempre un error del
        detector, no un avion.

        Args:
            stats: Episodio a juzgar. Si es None se usa el ultimo cerrado.

        Returns:
            True si merece la pena contarlo.
        """
        stats = stats or self._closed
        if stats is None:
            return False
        return stats.with_plane >= self.config.min_episode_frames


# ---------------------------------------------------------------------------
# Aviones parados
# ---------------------------------------------------------------------------
class MotionGate:
    """Distingue el avion que opera del que esta aparcado.

    POR QUE EXISTE, Y NO ES UNA PRECAUCION TEORICA. En la primera pasada real
    de 150 s el sistema estuvo el 100 % del tiempo "viendo un avion" y se
    pronuncio: "llegada", con 10 votos. Al mirar el video grabado, la camara
    estaba encarada primero a una PALMERA y despues a un TUI APARCADO en el
    muelle, con la escalerilla puesta. Sobre los clips esto no se veia, porque
    los grababa el disparador de ADS-B justo cuando habia una operacion; en
    directo, la camara se pasa la mayor parte del rato mirando aviones quietos.
    Un avion parado no esta llegando ni saliendo, asi que su fotograma no debe
    votar.

    POR QUE NO VALE MIRAR SI LA CAJA SE MUEVE. Fue el primer intento y acerto
    con el avion aparcado, pero en la segunda pasada marco como "parado" a un
    Jet2 que rodaba a 50 km/h. La razon es que **la camara de Flightradar24
    SIGUE al avion**: mientras lo sigue, el avion se queda quieto en el centro
    de la imagen y lo que se mueve es el fondo. Con una camara asi, el
    movimiento de la caja da la respuesta justo al reves.

    LO QUE SI DISTINGUE LAS DOS COSAS es el movimiento RELATIVO entre el avion
    y el fondo. Se mide con flujo optico de Lucas-Kanade (Practica 5): puntos
    de Shi-Tomasi dentro de la caja y fuera de ella, se siguen de un fotograma
    al siguiente y se compara el desplazamiento mediano de cada grupo. Los
    cuatro casos salen bien:

    =====================  ==========  =========
    Camara                 Avion       Veredicto
    =====================  ==========  =========
    quieta                 quieto      no opera
    quieta                 rodando     opera
    girando                aparcado    no opera
    siguiendo al avion     rodando     opera
    =====================  ==========  =========

    Es una version local y barata de la ampliacion 2 (compensacion del
    movimiento de camara con homografia), reducida a contestar una sola
    pregunta. La ampliacion 2 entera sigue sin hacerse.

    Attributes:
        config: Configuracion de la ampliacion en directo.
    """

    def __init__(self, config: LiveConfig) -> None:
        """Inicializa el filtro sin historial.

        Args:
            config: Configuracion de la ampliacion en directo.

        Raises:
            ValueError: Si la ventana es menor que dos fotogramas o si el
                minimo de medidas no cabe en ella.
        """
        if config.motion_window_frames < 2:
            raise ValueError(
                "config.live.motion_window_frames tiene que ser al menos 2 y es "
                f"{config.motion_window_frames}: con uno no hay movimiento que medir."
            )
        if not 1 <= config.motion_min_frames <= config.motion_window_frames:
            raise ValueError(
                f"config.live.motion_min_frames ({config.motion_min_frames}) tiene "
                f"que caber en motion_window_frames ({config.motion_window_frames})."
            )
        self.config: LiveConfig = config
        self._shifts: List[float] = []
        self._previous: Optional[Image] = None
        self._previous_at: Optional[float] = None

    def reset(self) -> None:
        """Olvida las medidas acumuladas y el fotograma anterior."""
        self._shifts.clear()
        self._previous = None
        self._previous_at = None

    def update(
        self,
        frame: Image,
        bbox: Optional[BoundingBox],
        now: Optional[float] = None,
    ) -> Optional[bool]:
        """Mide el fotograma y dice si el avion esta operando.

        SON TRES RESPUESTAS, NO DOS, y la tercera es la que lo hace correcto.
        Para afirmar que SI opera bastan `motion_min_frames` medidas, que a
        seis fotogramas por segundo es menos de un segundo. Para decir que NO
        se exige la ventana entera, porque un avion puede quedarse un momento
        parado en la pista sin estar aparcado. Mientras no se sabe se devuelve
        None, y un fotograma que no se sabe NO VOTA.

        Que no vote es lo importante. La primera version daba el beneficio de
        la duda mientras se llenaba la ventana, y eso dejaba votar a los
        primeros 19 fotogramas de un avion aparcado: con `decision_frames` en
        10, de sobra para pronunciarse sobre un avion quieto.

        LA MEDIDA VA POR SEGUNDO, no por fotograma. Si fuera por fotograma, su
        significado dependeria del ritmo de proceso: el mismo avion da cuatro
        veces mas pixeles a 5 FPS que a 19, asi que el filtro seria mas o menos
        exigente segun lo cargada que estuviera la maquina.

        Args:
            frame: Fotograma completo, en color o en gris.
            bbox: Caja del avion, o None si en este fotograma no hay. Sin caja
                se olvida el historial: lo que venga despues es otra cosa.
            now: Marca de tiempo del fotograma, de un reloj monotono. Si es
                None se toma del reloj; pasarla permite probar sin esperas.

        Returns:
            True si opera, False si lleva la ventana entera sin moverse
            respecto al fondo, None si todavia no hay con que decidirlo.
        """
        if bbox is None:
            self.reset()
            return None

        now = time.monotonic() if now is None else now
        scaled, factor = self._prepare(frame)
        previous, self._previous = self._previous, scaled
        previous_at, self._previous_at = self._previous_at, now
        if previous is None or previous_at is None or previous.shape != scaled.shape:
            return None

        seconds = now - previous_at
        if seconds <= 0:
            return None

        shift = self._relative_shift(previous, scaled, self._scale_box(bbox, factor))
        if shift is None:
            # Sin puntos suficientes no se inventa una respuesta.
            return None

        self._shifts.append(shift / seconds)
        if len(self._shifts) > self.config.motion_window_frames:
            self._shifts.pop(0)

        if (
            len(self._shifts) >= self.config.motion_min_frames
            and self.relative_shift() >= self.config.min_relative_shift_px_per_second
        ):
            return True
        if len(self._shifts) < self.config.motion_window_frames:
            return None
        return False

    def relative_shift(self) -> float:
        """Devuelve la medida acumulada de movimiento relativo.

        Se usa la MEDIANA y no la media: un fotograma con el flujo optico mal
        resuelto da un valor enorme y la media se iria detras de el.

        Returns:
            La mediana de los desplazamientos relativos de la ventana, en
            pixeles POR SEGUNDO a `config.motion_scale_width`. 0 si no hay
            medidas.
        """
        if not self._shifts:
            return 0.0
        return float(np.median(self._shifts))

    def _prepare(self, frame: Image) -> Tuple[Image, float]:
        """Pasa el fotograma a gris y lo reescala para el flujo optico.

        Args:
            frame: Fotograma completo, en color o ya en gris.

        Returns:
            El fotograma reducido en gris y el factor de escala aplicado.
        """
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        width = gray.shape[1]
        if width <= self.config.motion_scale_width:
            return gray, 1.0
        factor = self.config.motion_scale_width / float(width)
        height = max(int(round(gray.shape[0] * factor)), 1)
        resized = cv2.resize(
            gray, (self.config.motion_scale_width, height), interpolation=cv2.INTER_AREA
        )
        return resized, factor

    @staticmethod
    def _scale_box(bbox: BoundingBox, factor: float) -> BoundingBox:
        """Lleva la caja a la escala del fotograma reducido.

        Args:
            bbox: Caja en el fotograma original.
            factor: Factor de escala aplicado.

        Returns:
            La caja reescalada.
        """
        x, y, width, height = (int(round(value * factor)) for value in bbox)
        return x, y, width, height

    def _relative_shift(
        self, previous: Image, current: Image, bbox: BoundingBox
    ) -> Optional[float]:
        """Mide cuanto se mueve el avion respecto al fondo entre dos fotogramas.

        Practica 5: `goodFeaturesToTrack` (Shi-Tomasi) y `calcOpticalFlowPyrLK`.

        Args:
            previous: Fotograma anterior en gris.
            current: Fotograma actual en gris.
            bbox: Caja del avion en esa escala.

        Returns:
            El modulo de la diferencia entre el desplazamiento mediano de los
            puntos de dentro y el de los de fuera, en pixeles. None si no hay
            puntos suficientes en alguno de los dos grupos.
        """
        inside_mask, outside_mask = self._masks(previous.shape, bbox)
        inside = self._flow(previous, current, inside_mask)
        outside = self._flow(previous, current, outside_mask)
        if inside is None or outside is None:
            return None
        return float(np.linalg.norm(inside - outside))

    def _masks(self, shape: Tuple[int, ...], bbox: BoundingBox) -> Tuple[Image, Image]:
        """Construye las mascaras de dentro y de fuera de la caja.

        La de fuera deja un margen alrededor de la caja: justo en el borde hay
        pixeles del avion y del fondo mezclados, y meterlos en el grupo del
        fondo emborronaria la diferencia que se quiere medir.

        Args:
            shape: Forma del fotograma reducido.
            bbox: Caja del avion en esa escala.

        Returns:
            La mascara de dentro y la de fuera.
        """
        height, width = shape[:2]
        x, y, box_width, box_height = bbox
        inside = np.zeros((height, width), dtype=np.uint8)
        inside[max(y, 0) : y + box_height, max(x, 0) : x + box_width] = 255

        pad_x = int(round(box_width * 0.15))
        pad_y = int(round(box_height * 0.15))
        outside = np.full((height, width), 255, dtype=np.uint8)
        outside[
            max(y - pad_y, 0) : y + box_height + pad_y,
            max(x - pad_x, 0) : x + box_width + pad_x,
        ] = 0
        return inside, outside

    def _flow(
        self, previous: Image, current: Image, mask: Image
    ) -> Optional[np.ndarray]:
        """Sigue puntos de una region y devuelve su desplazamiento mediano.

        Args:
            previous: Fotograma anterior en gris.
            current: Fotograma actual en gris.
            mask: Region de la que sacar los puntos.

        Returns:
            El desplazamiento mediano (dx, dy), o None si no hay puntos
            suficientes que hayan sobrevivido al seguimiento.
        """
        points = cv2.goodFeaturesToTrack(
            previous,
            maxCorners=120,
            qualityLevel=0.01,
            minDistance=4,
            mask=mask,
        )
        if points is None or len(points) < self.config.motion_min_points:
            return None

        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, current, points.astype(np.float32), None
        )
        if moved is None or status is None:
            return None

        keep = status.reshape(-1) == 1
        if int(keep.sum()) < self.config.motion_min_points:
            return None

        shifts = moved.reshape(-1, 2)[keep] - points.reshape(-1, 2)[keep]
        return np.median(shifts, axis=0)


# ---------------------------------------------------------------------------
# Fichas de vuelo en vivo
# ---------------------------------------------------------------------------
class FlightBoard:
    """Guarda las fichas que el seguimiento ADS-B va emitiendo en vivo.

    Es la ventaja grande del directo frente al diferido. En diferido hay que
    adivinar que vuelo sale en un clip cruzando horas, y la ventana de +-5 min
    suele tener varios candidatos. Aqui la pregunta es otra: que aviones estan
    operando AHORA MISMO, que es justo lo que ADS-B contesta.

    La pizarra la escribe el hilo de identificacion y la lee el bucle de video,
    asi que todo pasa por un cerrojo.

    Attributes:
        config: Configuracion de la ampliacion en directo.
    """

    def __init__(self, config: LiveConfig) -> None:
        """Inicializa la pizarra vacia.

        Args:
            config: Configuracion de la ampliacion en directo.
        """
        self.config: LiveConfig = config
        self._cards: Dict[str, Tuple[float, FlightInfo]] = {}
        self._lock = threading.Lock()
        # Lo ultimo que se dijo por el log. Sin esto, `best_for` escribe una
        # linea POR FOTOGRAMA: en una pasada de 180 s salieron 165 lineas
        # identicas seguidas y el log dejo de servir para nada. Solo se avisa
        # cuando la situacion cambia.
        self._reported: Optional[Tuple[str, int]] = None

    def add(self, card: FlightInfo, now: Optional[float] = None) -> None:
        """Apunta o actualiza la ficha de un avion.

        Args:
            card: Ficha emitida por el seguimiento ADS-B.
            now: Marca de tiempo UNIX. Si es None se toma del reloj.
        """
        now = time.time() if now is None else now
        key = card.icao24 or card.callsign
        if not key:
            return
        with self._lock:
            self._cards[key] = (now, card)

    def prune(self, now: float) -> int:
        """Tira las fichas que ya han caducado.

        Args:
            now: Marca de tiempo UNIX.

        Returns:
            Cuantas se han tirado.
        """
        with self._lock:
            stale = [
                key
                for key, (stamp, _) in self._cards.items()
                if now - stamp > self.config.card_ttl_seconds
            ]
            for key in stale:
                del self._cards[key]
        return len(stale)

    def current(self, now: Optional[float] = None) -> List[FlightInfo]:
        """Devuelve las fichas vigentes, de la mas reciente a la mas antigua.

        Args:
            now: Marca de tiempo UNIX. Si es None se toma del reloj.

        Returns:
            Las fichas que no han caducado.
        """
        now = time.time() if now is None else now
        self.prune(now)
        with self._lock:
            ordered = sorted(self._cards.values(), key=lambda item: -item[0])
        return [card for _, card in ordered]

    def best_for(
        self, phase: FlightPhase, now: Optional[float] = None
    ) -> Optional[FlightInfo]:
        """Elige la ficha que mejor cuadra con lo que ha visto la camara.

        NUNCA DEVUELVE UNA FICHA QUE CONTRADIGA A LA VISION. Si la camara dice
        que el avion esta llegando y en la pizarra solo hay salidas, se
        devuelve None y no se muestra ficha: ensenar la salida seria dar por
        buena una identificacion que sabemos incompatible. Si una la contradice
        pero ADS-B todavia no sabe su fase (UNKNOWN), esa si vale, porque no
        contradice nada.

        Args:
            phase: Fase deducida POR VISION. Va en este sentido y nunca al
                reves: rellenar la fase de vision con la de ADS-B seria evaluar
                el sistema contra si mismo.
            now: Marca de tiempo UNIX. Si es None se toma del reloj.

        Returns:
            La ficha elegida, o None si no hay ninguna compatible.
        """
        cards = self.current(now)
        if not cards:
            return None
        if phase is FlightPhase.UNKNOWN:
            return cards[0]

        exact = [card for card in cards if card.phase is phase]
        undecided = [card for card in cards if card.phase is FlightPhase.UNKNOWN]
        chosen = exact or undecided
        if not chosen:
            if self._report(("sin-ficha", len(cards))):
                _logger.info(
                    "La camara ve una %s y ninguna de las %d fichas en vivo lo "
                    "es: no se muestra ficha.",
                    PHASE_TEXT[phase],
                    len(cards),
                )
            return None
        if len(chosen) > 1 and self._report(("varias", len(chosen))):
            _logger.warning(
                "Hay %d aviones operando compatibles con una %s (%s): se coge "
                "el de la ficha mas reciente, pero puede no ser el que se ve.",
                len(chosen),
                PHASE_TEXT[phase],
                ", ".join(card.callsign or card.icao24 or "?" for card in chosen),
            )
        elif len(chosen) == 1:
            self._report(("una", 1))
        return chosen[0]

    def _report(self, state: Tuple[str, int]) -> bool:
        """Dice si hay que escribir el aviso, para no repetirlo cada fotograma.

        Args:
            state: Situacion actual, que se compara con la ultima avisada.

        Returns:
            True si la situacion ha cambiado desde el ultimo aviso.
        """
        if self._reported == state:
            return False
        self._reported = state
        return True


# ---------------------------------------------------------------------------
# Lectura del stream
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BufferedFrame:
    """Un fotograma guardado, con el momento del stream al que corresponde.

    Attributes:
        index: Numero de fotograma leido del directo.
        image: El fotograma.
        stream_seconds: Segundo del stream al que pertenece, de
            `cv2.CAP_PROP_POS_MSEC`. Es lo que permite reproducir a la
            velocidad real aunque lleguen a rafagas.
    """

    index: int
    image: Image
    stream_seconds: float


class FrameGrabber:
    """Lee el directo en un hilo y lo sirve con unos segundos de retraso.

    POR QUE HACE FALTA UN HILO. El detector tarda mas que los 16 ms que separan
    dos fotogramas del directo. Si se leyera en el mismo bucle que se procesa,
    la captura iria acumulando un bufer y la imagen se quedaria cada vez mas
    atras: a los cinco minutos se estaria viendo un avion que ya no esta.

    POR QUE SE RETRASA A PROPOSITO, Y ESTE ES EL PUNTO. YouTube no entrega el
    directo de forma continua, sino a RAFAGAS. Medido sobre 60 s: el 99 % de
    las lecturas vuelven en menos de 5 ms --se esta vaciando un segmento ya
    descargado-- y trece tardan mas de 100 ms y suman 52 de esos 60 segundos.
    Llegan unos 300 fotogramas de golpe y despues no hay nada durante unos
    4,6 s.

    Enseñandolos segun llegan se ve lo que es: un tiron a camara lenta y luego
    un salto. Guardando unos segundos y sirviendolos con ese retraso, los
    huecos se rellenan con lo ya guardado y la imagen va seguida. Es lo que
    hace cualquier reproductor de video por internet, y por eso todos van con
    retraso.

    COMO SE SABE CUANDO TOCA CADA FOTOGRAMA. No por cuando llego --eso es la
    rafaga-- sino por `cv2.CAP_PROP_POS_MSEC`, que dice a que segundo del
    stream pertenece. Con eso se descartan los sobrantes por tiempo del stream
    (y sin descomprimirlos, con `grab()` en vez de `read()`, que ademas ahorra
    CPU) y se entrega cada uno cuando le corresponde.

    Attributes:
        config: Configuracion de la ampliacion en directo.
        reconnections: Veces que se ha tenido que reabrir el stream.
        failed: True si se agotaron los intentos de reconexion.
    """

    def __init__(
        self,
        open_capture: CaptureFactory,
        config: LiveConfig,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Prepara el lector sin abrir todavia el stream.

        Args:
            open_capture: Funcion que abre la captura. Se inyecta para poder
                probar sin red.
            config: Configuracion de la ampliacion en directo.
            clock: Reloj monotono. Se inyecta para poder probar sin esperas.
            sleep: Funcion de espera. Se inyecta para poder probar sin esperas.

        Raises:
            ValueError: Si `buffer_fps` no es positivo.
        """
        if config.buffer_fps <= 0:
            raise ValueError(
                f"config.live.buffer_fps tiene que ser positivo y es {config.buffer_fps}."
            )
        self.config: LiveConfig = config
        self.reconnections: int = 0
        self.failed: bool = False

        self._open = open_capture
        self._clock = clock
        self._sleep = sleep
        self._capture: Optional[Any] = None
        self._period = 1.0 / config.buffer_fps
        # Un segundo de margen sobre el retraso pedido, para absorber el
        # vaiven de las rafagas sin tirar lo que todavia hace falta.
        self._capacity = max(
            int(round((config.display_delay_seconds + 1.0) * config.buffer_fps)), 2
        )
        self._frames: Deque[BufferedFrame] = deque(maxlen=self._capacity)
        self._last_kept: Optional[float] = None
        self._anchor: Optional[Tuple[float, float]] = None
        # Fotogramas que el colchon ha tirado por la izquierda desde que se
        # fijo el cabezal. Mientras sea cero, que el frente vaya por delante
        # del cabezal es lo normal: es lo que ya se ha servido.
        self._evicted: int = 0
        self._produced: int = 0
        self._delivered: int = 0
        self._last_frame_at: float = clock()
        self._lock = threading.Lock()
        # Aviso de que hay fotograma nuevo. SIN ESTO el bucle principal tiene
        # que sondear, y en Windows `time.sleep` de 5 ms duerme unos 15 por la
        # resolucion del temporizador: medido, el bucle se iba 210 ms por
        # fotograma esperando, mas que todo el trabajo junto.
        self._ready = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running: bool = False

    # --- Recuentos -----------------------------------------------------------
    @property
    def produced(self) -> int:
        """Fotogramas leidos del stream, guardados o no."""
        return self._produced

    @property
    def delivered(self) -> int:
        """Fotogramas que se han llegado a procesar."""
        return self._delivered

    @property
    def dropped(self) -> int:
        """Fotogramas leidos que no se han procesado."""
        return self._produced - self._delivered

    @property
    def pending(self) -> int:
        """Fotogramas guardados esperando a que les toque."""
        with self._lock:
            return len(self._frames)

    @property
    def buffered_seconds(self) -> float:
        """Segundos de stream que hay guardados por delante."""
        with self._lock:
            if len(self._frames) < 2:
                return 0.0
            return self._frames[-1].stream_seconds - self._frames[0].stream_seconds

    def is_stale(self) -> bool:
        """Dice si lleva demasiado sin entrar un fotograma.

        Returns:
            True si el stream parece cortado.
        """
        with self._lock:
            last = self._last_frame_at
        return (self._clock() - last) > self.config.stale_after_seconds

    # --- Lectura -------------------------------------------------------------
    def pump(self) -> bool:
        """Lee UN fotograma del stream y lo guarda si le toca.

        Los que no tocan se descartan SIN descomprimir: `grab()` avanza y deja
        leer la marca de tiempo, y solo se llama a `retrieve()` cuando el
        fotograma se va a guardar.

        Returns:
            True si se leyo algo, False si la lectura fallo (y entonces ya se
            ha intentado reconectar).
        """
        if self._capture is None:
            if not self._connect():
                return False

        try:
            if not self._capture.grab():
                _logger.warning("El stream no devuelve fotogramas; se reconecta.")
                self._connect()
                return False

            self._produced += 1
            stream = float(self._capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            if not self._is_due_to_keep(stream):
                return True

            ok, frame = self._capture.retrieve()
        except Exception as error:
            # La captura puede estar cerrandose desde otro hilo justo ahora:
            # al parar, `stop()` la libera y OpenCV revienta desde dentro. No
            # es un fallo del directo, asi que no se avisa a voces.
            _logger.debug("Lectura interrumpida: %s", error)
            return False

        if not ok or frame is None:
            return True

        with self._lock:
            self._last_kept = stream
            if len(self._frames) == self._capacity:
                self._evicted += 1
            self._frames.append(
                BufferedFrame(index=self._produced, image=frame, stream_seconds=stream)
            )
            self._last_frame_at = self._clock()
        self._ready.set()
        return True

    def _is_due_to_keep(self, stream: float) -> bool:
        """Dice si este fotograma toca guardarlo.

        Se mide en tiempo DEL STREAM y no en tiempo real, que es la diferencia
        que importa: durante una rafaga llegan 300 fotogramas en medio segundo
        de reloj, pero representan varios segundos de vuelo y hay que quedarse
        con unos cuantos repartidos, no con los primeros.

        Args:
            stream: Segundo del stream al que pertenece el fotograma.

        Returns:
            True si hay que guardarlo.
        """
        with self._lock:
            last = self._last_kept
        if last is None:
            return True
        avance = stream - last
        if avance < 0 or avance > self.config.resync_gap_seconds:
            # El stream ha saltado hacia atras o hay un hueco grande: pasa al
            # reconectar. Se vuelve a sincronizar desde aqui.
            self._resync()
            return True
        return avance >= self._period

    def _resync(self) -> None:
        """Tira el colchon y vuelve a sincronizar la reproduccion.

        LOS FOTOGRAMAS GUARDADOS SE TIRAN, y no es un detalle: despues de un
        salto --una reconexion, o el stream empezando en otro punto-- lo que
        queda en el colchon pertenece a otra linea de tiempo. Mezclarlos daria
        un hueco enorme entre dos fotogramas seguidos y la reproduccion saldria
        disparada para "ponerse al dia" de algo que nunca paso.
        """
        with self._lock:
            self._frames.clear()
            self._last_kept = None
            self._anchor = None
            self._evicted = 0

    # --- Entrega -------------------------------------------------------------
    def next_frame(
        self, timeout: float = 0.0, now: Optional[float] = None
    ) -> Optional[BufferedFrame]:
        """Devuelve el fotograma que toca enseñar ahora, o None si no toca.

        Mientras no hay colchon suficiente no se entrega nada: es la espera del
        principio, la misma que hace cualquier reproductor antes de arrancar.
        Despues se entrega siguiendo el reloj, de modo que el video va a su
        velocidad real aunque los fotogramas hayan llegado a rafagas.

        Args:
            timeout: Segundos que se espera a que entre uno nuevo. Esperar aqui
                evita sondear con `sleep` en el bucle principal.
            now: Reloj monotono. Se inyecta para poder probar sin esperas.

        Returns:
            El fotograma que toca, o None si todavia no toca ninguno.
        """
        if timeout > 0 and not self._frames:
            self._ready.wait(timeout)
        now = self._clock() if now is None else now

        with self._lock:
            if not self._frames:
                self._ready.clear()
                self._anchor = None
                return None

            if self._anchor is None:
                span = (
                    self._frames[-1].stream_seconds - self._frames[0].stream_seconds
                )
                if span < self.config.display_delay_seconds:
                    return None
                self._anchor = (self._frames[0].stream_seconds, now)
                self._evicted = 0

            target = self._anchor[0] + (now - self._anchor[1])
            # SI EL COLCHON SE HA IDO POR DELANTE, se continua desde lo mas
            # antiguo que queda. Pasa porque el lector recibe algo mas deprisa
            # que el tiempo real --va vaciando lo que YouTube tiene ya
            # descargado-- asi que el colchon se llena y tira por la izquierda
            # justo los fotogramas que tocaba servir. Sin esto el cabezal se
            # quedaba atras y no llegaba a tiempo casi ninguno: medido, 16
            # fotogramas procesados en 120 s.
            if self._evicted and self._frames[0].stream_seconds > target:
                target = self._frames[0].stream_seconds
                self._anchor = (target, now)
                self._evicted = 0

            chosen: Optional[BufferedFrame] = None
            while self._frames and self._frames[0].stream_seconds <= target:
                chosen = self._frames.popleft()
            if not self._frames:
                # Se ha vaciado: hay que volver a coger colchon antes de
                # seguir, o se veria a tirones otra vez.
                self._anchor = None
                self._evicted = 0
            if chosen is None:
                return None
            self._delivered += 1
            return chosen

    # --- Hilo ----------------------------------------------------------------
    def start(self) -> None:
        """Arranca el hilo de lectura."""
        if self._thread is not None:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, name="live-frame-grabber", daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        """Bucle del hilo: leer sin parar hasta que se pare o se rinda."""
        while self._running:
            if not self.pump() and (self.failed or not self._running):
                break

    def stop(self) -> None:
        """Para el hilo y cierra el stream."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._release()

    # --- Conexion ------------------------------------------------------------
    def _connect(self) -> bool:
        """Abre el stream, reintentando con esperas que se van doblando.

        Returns:
            True si quedo abierto, False si se agotaron los intentos.
        """
        self._release()
        self._resync()
        backoff = self.config.reconnect_backoff_seconds
        for attempt in range(1, self.config.reconnect_attempts + 1):
            try:
                self._capture = self._open()
            except Exception as error:  # el stream falla de muchas maneras
                _logger.warning(
                    "Intento %d de %d de abrir el stream: %s",
                    attempt,
                    self.config.reconnect_attempts,
                    error,
                )
            else:
                if attempt > 1 or self.reconnections:
                    _logger.info("Stream reabierto.")
                with self._lock:
                    self._last_frame_at = self._clock()
                self.reconnections += 1
                return True
            self._sleep(backoff)
            backoff = min(backoff * 2, self.config.max_backoff_seconds)

        self.failed = True
        _logger.error(
            "No se pudo reabrir el stream tras %d intentos. Se para.",
            self.config.reconnect_attempts,
        )
        return False

    def _release(self) -> None:
        """Cierra la captura si estaba abierta."""
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:  # pragma: no cover - depende del backend
                pass
            self._capture = None


# ---------------------------------------------------------------------------
# Resultado de un fotograma
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LiveFrame:
    """Lo que el sistema ha sacado de un fotograma del directo.

    Attributes:
        index: Numero de fotograma leido del stream.
        bbox: Caja del avion, o None si en este fotograma no hay.
        from_detection: True si la caja viene del detector, False del seguidor.
        label: Texto que acompana a la caja.
        info: Ficha del vuelo elegida, o None si no hay ninguna compatible.
        decision: Decision de fase acumulada en el episodio.
        event: Que le ha pasado al episodio en este fotograma.
    """

    index: int
    bbox: Optional[BoundingBox]
    from_detection: bool
    label: str
    info: Optional[FlightInfo]
    decision: PhaseDecision
    event: EpisodeEvent


@dataclass
class LiveStats:
    """Recuento de toda la sesion en directo.

    Attributes:
        processed: Fotogramas procesados.
        detections: Fotogramas resueltos por el detector.
        tracked: Fotogramas resueltos por el seguidor.
        empty: Fotogramas sin avion.
        parked: Fotogramas con un avion que no se mueve, que no votan.
        episodes: Episodios cerrados con fotogramas suficientes.
        verdicts: Episodios en los que se llego a decir llegada o salida.
    """

    processed: int = 0
    detections: int = 0
    tracked: int = 0
    empty: int = 0
    parked: int = 0
    episodes: int = 0
    verdicts: int = 0


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class LivePipeline:
    """Ejecuta el sistema completo sobre el directo, sin grabar clips.

    Junta tres hilos de trabajo:

    - el de lectura (:class:`FrameGrabber`), que mantiene el ultimo fotograma;
    - el de identificacion, que consulta ADS-B cada pocos segundos y va
      apuntando fichas en la :class:`FlightBoard`;
    - el principal, que procesa fotogramas, decide y dibuja.

    El trabajo de vision esta en :meth:`process`, que recibe un fotograma y no
    sabe nada de hilos ni de ventanas: asi se puede probar entero sin stream.

    Attributes:
        config: Configuracion de la aplicacion.
        board: Pizarra de fichas en vivo.
        episodes: Seguidor de episodios.
        stats: Recuento de la sesion.
    """

    def __init__(
        self,
        config: AppConfig,
        grabber: Optional[FrameGrabber] = None,
        manager: Optional[TrackingManager] = None,
        classifier: Optional[OrientationClassifier] = None,
        board: Optional[FlightBoard] = None,
        flight_tracker: Optional[FlightTracker] = None,
    ) -> None:
        """Monta el pipeline en directo.

        Todas las piezas se pueden inyectar para probar sin red: si no se pasan
        se construyen las de verdad.

        Args:
            config: Configuracion de la aplicacion.
            grabber: Lector del stream.
            manager: Gestor de deteccion y seguimiento.
            classifier: Clasificador de orientacion, o None para no deducir la
                fase.
            board: Pizarra de fichas en vivo.
            flight_tracker: Seguimiento ADS-B.
        """
        self.config: AppConfig = config
        self.live: LiveConfig = config.live
        self.board: FlightBoard = board or FlightBoard(config.live)
        self.episodes: EpisodeTracker = EpisodeTracker(config.live)
        self.motion: MotionGate = MotionGate(config.live)
        self.stats: LiveStats = LiveStats()

        self._grabber = grabber
        self._manager = manager
        self._classifier = classifier
        self._flight_tracker = flight_tracker
        self._decider: Optional[PhaseDecider] = (
            PhaseDecider(config.classification) if classifier is not None else None
        )
        self._info: Optional[FlightInfo] = None
        self._settled: FlightPhase = FlightPhase.UNKNOWN
        self._adsb_thread: Optional[threading.Thread] = None
        self._adsb_running: bool = False

    # --- Construccion perezosa de las piezas reales --------------------------
    def build(self) -> None:
        """Construye las piezas que no se hayan inyectado.

        Se hace aparte del constructor porque abrir el stream y cargar el
        detector tardan y fallan de maneras muy distintas: asi el que llama
        puede atrapar cada fallo con su mensaje.

        Raises:
            RuntimeError: Si no se puede resolver la URL del directo.
            ValueError: Si algun backend configurado no existe.
        """
        if self._manager is None:
            detector = create_detector(self.config.detection)
            tracker = create_tracker(self.config.tracking)
            self._manager = TrackingManager(detector, tracker, self.config.tracking)

        if self._classifier is None:
            self._classifier = self._load_classifier()
            self._decider = (
                PhaseDecider(self.config.classification)
                if self._classifier is not None
                else None
            )

        if self._grabber is None:
            # El directo se pide a MENOS resolucion que los clips. Decodificar
            # 1080p a 60 fps se come el 57 % de un nucleo sin parar, y con la
            # CPU asi todas las etapas iban tres veces mas lentas. Los clips se
            # siguen grabando a `capture.max_height`, que es con lo que estan
            # medidos el dataset y la comparacion de detectores.
            capture_config = replace(
                self.config.capture, max_height=self.live.stream_max_height
            )

            def open_capture() -> Any:
                """Resuelve la URL del directo y abre el stream.

                Se resuelve CADA VEZ: la URL del manifiesto HLS caduca, asi que
                reutilizar la primera haria que la reconexion fallara siempre.
                """
                url = get_stream_url(capture_config.stream_url, capture_config)
                return open_stream(url)

            self._grabber = FrameGrabber(open_capture, self.live)

        if self._flight_tracker is None:
            self._flight_tracker = FlightTracker(
                self.config, on_card=self.board.add
            )

    def _load_classifier(self) -> Optional[OrientationClassifier]:
        """Carga el clasificador de orientacion si esta entrenado.

        Returns:
            El clasificador, o None si todavia no hay modelo. Sin el, el
            sistema sigue funcionando: detecta, sigue e identifica, pero no
            dice si el avion llega o sale.
        """
        try:
            classifier = create_classifier(self.config.classification)
            classifier.load(self.config.paths.models)
        except (FileNotFoundError, NotImplementedError, ValueError) as error:
            _logger.warning(
                "Sin clasificador de orientacion (%s). En directo se vera el "
                "avion y su ficha, pero no si llega o sale.",
                error,
            )
            return None
        return classifier

    # --- Vision --------------------------------------------------------------
    def process(self, frame: Image, index: int, now: Optional[float] = None) -> LiveFrame:
        """Procesa un fotograma del directo de principio a fin.

        Args:
            frame: Fotograma a procesar.
            index: Numero de fotograma leido del stream.
            now: Marca de tiempo UNIX. Si es None se toma del reloj.

        Returns:
            Lo que ha salido del fotograma.

        Raises:
            RuntimeError: Si se llama antes de :meth:`build`.
        """
        if self._manager is None:
            raise RuntimeError(
                "El pipeline en directo no esta montado: llama antes a build()."
            )
        now = time.time() if now is None else now

        state = self._manager.update(frame)
        # Un avion quieto no esta llegando ni saliendo: su caja se dibuja, pero
        # ni abre episodio ni vota. Ver `MotionGate`, que explica de donde sale
        # esta regla y por que sobre clips no hacia falta.
        moving = self.motion.update(frame, state.bbox, now)
        operating = state.bbox is not None and moving is True

        event = self.episodes.update(operating, now)
        if event is EpisodeEvent.ENDED:
            self._close_episode()

        self.stats.processed += 1
        if state.bbox is None:
            self.stats.empty += 1
            label = ""
        elif moving is False:
            self.stats.parked += 1
            label = "avion parado"
        elif moving is None:
            # Se ve un avion pero todavia no se sabe si opera: se dibuja, no vota.
            label = "avion"
        elif state.from_detection:
            self.stats.detections += 1
            label = f"avion ({state.confidence:.2f})" if state.confidence else "avion"
        else:
            self.stats.tracked += 1
            label = "avion (seguimiento)"

        decision = self._classify(frame, state.bbox if operating else None)
        if decision.phase is not FlightPhase.UNKNOWN:
            label = f"{label} - {PHASE_TEXT[decision.phase]}".strip(" -")

        if decision.phase is not self._settled:
            self._settled = decision.phase
            if decision.phase is not FlightPhase.UNKNOWN:
                self.stats.verdicts += 1
                _logger.info(
                    "Por vision es una %s (%.0f %% de %d votos).",
                    PHASE_TEXT[decision.phase],
                    100 * decision.confidence,
                    decision.frames,
                )

        self._info = self.board.best_for(decision.phase, now)
        return LiveFrame(
            index=index,
            bbox=state.bbox,
            from_detection=state.from_detection,
            label=label,
            info=self._info,
            decision=decision,
            event=event,
        )

    def _classify(
        self, frame: Image, bbox: Optional[BoundingBox]
    ) -> PhaseDecision:
        """Clasifica el recorte y acumula su voto en el episodio.

        Args:
            frame: Fotograma completo.
            bbox: Caja del avion, o None si no hay.

        Returns:
            La decision acumulada del episodio en curso.
        """
        if self._classifier is None or self._decider is None:
            return PhaseDecision(FlightPhase.UNKNOWN)
        if bbox is None:
            return self._decider.update(None)
        try:
            crop = crop_box(frame, bbox, self.config.classification.crop_margin)
            orientation = self._classifier.predict(crop)
        except (ValueError, RuntimeError) as error:
            _logger.debug("No se pudo clasificar el recorte: %s", error)
            return self._decider.update(None)
        return self._decider.update(orientation)

    def _close_episode(self) -> None:
        """Cierra el episodio: reinicia los votos y olvida la ficha.

        Es la diferencia de fondo con el diferido. Si los votos siguieran
        acumulandose, los del avion que acaba de salir contarian para el que
        aterriza despues y la fase seria una mezcla de los dos.
        """
        stats = self.episodes.last_closed
        if self.episodes.worth_reporting(stats) and stats is not None:
            self.stats.episodes += 1
            _logger.info(
                "Episodio cerrado: %d fotogramas con avion de %d. Veredicto: %s.",
                stats.with_plane,
                stats.frames,
                PHASE_TEXT.get(self._settled) or "ninguno",
            )
        if self._decider is not None:
            self._decider.reset()
        if self._manager is not None:
            self._manager.reset()
        self.motion.reset()
        self._settled = FlightPhase.UNKNOWN
        self._info = None

    # --- Hilo de identificacion ----------------------------------------------
    def start_identification(self) -> None:
        """Arranca el hilo que consulta ADS-B y va llenando la pizarra.

        Va en un hilo aparte porque cada consulta tarda cientos de milisegundos
        y hacerla en el bucle de video congelaria la imagen.
        """
        if self._flight_tracker is None or self._adsb_thread is not None:
            return
        self._adsb_running = True
        self._adsb_thread = threading.Thread(
            target=self._adsb_loop, name="live-adsb", daemon=True
        )
        self._adsb_thread.start()

    def _adsb_loop(self) -> None:
        """Bucle del hilo de identificacion.

        Un fallo de red NO para el directo: se avisa y se vuelve a intentar en
        la siguiente vuelta. Quedarse sin ficha es molesto; quedarse sin video
        por un timeout seria mucho peor.
        """
        period = self.live.adsb_poll_seconds or self.config.identification.poll_seconds
        while self._adsb_running:
            try:
                if self._flight_tracker is not None:
                    self._flight_tracker.step()
            except Exception as error:  # la red falla de muchas maneras
                _logger.warning("El seguimiento ADS-B ha fallado: %s", error)
            waited = 0.0
            while self._adsb_running and waited < period:
                time.sleep(0.2)
                waited += 0.2

    def stop_identification(self) -> None:
        """Para el hilo de identificacion."""
        self._adsb_running = False
        if self._adsb_thread is not None:
            self._adsb_thread.join(timeout=2.0)
            self._adsb_thread = None

    # --- Acceso para el script -----------------------------------------------
    @property
    def grabber(self) -> Optional[FrameGrabber]:
        """Lector del stream, o None si todavia no se ha montado."""
        return self._grabber

    @property
    def classifier(self) -> Optional[OrientationClassifier]:
        """Clasificador de orientacion, o None si no hay modelo entrenado."""
        return self._classifier

    def summary(self) -> str:
        """Resume la sesion en una linea para el log.

        Returns:
            El texto del resumen.
        """
        stats = self.stats
        if not stats.processed:
            return "No se proceso ningun fotograma."
        dropped = self._grabber.dropped if self._grabber is not None else 0
        read = self._grabber.produced if self._grabber is not None else stats.processed
        pending = self._grabber.pending if self._grabber is not None else 0
        return (
            f"{stats.processed} fotogramas procesados de {read} leidos "
            f"({round(100 * dropped / read) if read else 0} % descartados), "
            f"{round(100 * stats.detections / stats.processed)} % deteccion, "
            f"{round(100 * stats.tracked / stats.processed)} % seguimiento, "
            f"{round(100 * stats.parked / stats.processed)} % avion parado, "
            f"{round(100 * stats.empty / stats.processed)} % sin avion. "
            f"{stats.episodes} episodios, {pending} en cola."
        )


__all__ = [
    "PHASE_TEXT",
    "CaptureFactory",
    "EpisodeEvent",
    "EpisodeStats",
    "EpisodeTracker",
    "FlightBoard",
    "BufferedFrame",
    "FrameGrabber",
    "MotionGate",
    "LiveFrame",
    "LivePipeline",
    "LiveStats",
]
