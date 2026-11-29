"""Gestor de deteccion periodica + seguimiento entre detecciones.

La camara del aeropuerto gira y hace zoom, asi que la sustraccion de fondo no
sirve y detectar en todos los fotogramas es caro. La estrategia del proyecto es:

- detectar cada K fotogramas (`TrackingConfig.detect_every_k_frames`);
- entre detecciones, seguir al avion con el backend elegido;
- forzar una deteccion antes de tiempo si el seguimiento se pierde.

QUE AVION SE SIGUE, CUANDO HAY VARIOS. El detector `coco` encuentra todos los
aviones del fotograma, y en el apron puede haber cinco. El sistema sigue a uno,
asi que hay que elegir, y la eleccion tiene dos reglas:

1. **Si ya se estaba siguiendo a uno, se continua con el mismo**: se elige la
   deteccion que mas se solapa con la caja actual (IoU). Eso evita que el
   sistema salte de avion a avion cada K fotogramas, que seria peor que no
   detectar.
2. **Si no habia ninguno, se coge el mas fiable.**

Lo que NO sirve para elegir es ADS-B, aunque sea tentador: da latitud y
longitud, y para pasarlas a pixeles haria falta saber hacia donde apunta la
camara del aeropuerto, que no es nuestra, gira, hace zoom y no esta calibrada.
ADS-B si dice CUANTOS aviones estan operando, que vale como comprobacion de
cordura, pero no cual es cual en la imagen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from lanzarote_tracker.common.debug import DebugRecorder
from lanzarote_tracker.common.log import get_logger
from lanzarote_tracker.config import TrackingConfig
from lanzarote_tracker.detection.base import BoundingBox, Detection, PlaneDetector
from lanzarote_tracker.tracking.base import PlaneTracker

Image = np.ndarray

_logger = get_logger(__name__)


def intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    """Calcula el solape entre dos cajas, de 0 a 1.

    Args:
        first: Primera caja (x, y, ancho, alto).
        second: Segunda caja.

    Returns:
        El area de la interseccion dividida entre la de la union. 0.0 si no se
        tocan o si alguna es degenerada.
    """
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0

    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0

    overlap = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - overlap
    return overlap / float(union) if union > 0 else 0.0


def choose_detection(
    detections: Sequence[Detection],
    current: Optional[BoundingBox],
    min_iou: float,
) -> Optional[Detection]:
    """Elige a que avion seguir de entre los detectados.

    Ver la nota del modulo: continuidad si ya se seguia a uno, y el mas fiable
    si no.

    Args:
        detections: Detecciones del fotograma.
        current: Caja que se venia siguiendo, o None.
        min_iou: Solape minimo para considerar que una deteccion es el MISMO
            avion que se venia siguiendo.

    Returns:
        La deteccion elegida, o None si no hay ninguna.
    """
    if not detections:
        return None
    if current is None:
        return max(detections, key=lambda item: item.confidence)

    best = max(detections, key=lambda item: intersection_over_union(item.bbox, current))
    if intersection_over_union(best.bbox, current) >= min_iou:
        return best
    # Ninguna deteccion cae donde estabamos: el avion que seguiamos se ha ido
    # del encuadre o lo hemos perdido. Se empieza de nuevo con el mas fiable.
    return max(detections, key=lambda item: item.confidence)


@dataclass(frozen=True)
class TrackState:
    """Resultado del gestor en un fotograma.

    Attributes:
        bbox: Caja del avion en este fotograma, o None si no hay objetivo.
        from_detection: True si la caja viene de una deteccion y False si viene
            del seguimiento. Sirve para pintarlas de colores distintos en el
            video de entrega y para las estadisticas del informe.
        frame_index: Indice del fotograma dentro del clip.
        lost_frames: Fotogramas seguidos sin objetivo valido.
        confidence: Confianza de la ultima deteccion que inicio este
            seguimiento, para poder descartar tramos poco fiables.
    """

    bbox: Optional[BoundingBox]
    from_detection: bool
    frame_index: int
    lost_frames: int
    confidence: float = 0.0


class TrackingManager:
    """Alterna deteccion periodica y seguimiento entre detecciones.

    Attributes:
        detector: Detector de aviones.
        tracker: Seguidor entre detecciones.
        config: Configuracion de seguimiento, de la que se toma K.
    """

    def __init__(
        self,
        detector: PlaneDetector,
        tracker: PlaneTracker,
        config: TrackingConfig,
    ) -> None:
        """Inicializa el gestor sin objetivo.

        Args:
            detector: Detector construido por
                :func:`lanzarote_tracker.detection.factory.create_detector`.
            tracker: Seguidor construido por
                :func:`lanzarote_tracker.tracking.factory.create_tracker`.
            config: Configuracion de seguimiento.
        """
        self.detector: PlaneDetector = detector
        self.tracker: PlaneTracker = tracker
        self.config: TrackingConfig = config
        self._frame_index: int = -1
        self._bbox: Optional[BoundingBox] = None
        self._lost_frames: int = 0
        self._confidence: float = 0.0
        # Empieza en el tope para que el PRIMER fotograma detecte.
        self._since_detection: int = config.detect_every_k_frames

    @property
    def bbox(self) -> Optional[BoundingBox]:
        """Caja actual del objetivo, o None."""
        return self._bbox

    def should_detect(self) -> bool:
        """Decide si en este fotograma toca detectar en vez de seguir.

        LA CADENCIA VALE TAMBIEN CUANDO NO HAY OBJETIVO, y esa es la correccion
        del 29/11/2026. Antes, no tener caja bastaba para detectar, asi que en
        un clip SIN AVION el detector corria en todos los fotogramas en vez de
        uno de cada K. Medido: un clip de 60 s sin avion tardaba 416 s en
        procesarse, siete veces mas que su propia duracion, y el detector se
        llevaba 106 ms de cada fotograma. Y no es un caso raro: de los 191
        clips grabados, 25 no tienen avion y en otros muchos desaparece a
        ratos.

        Mirar y no encontrar nada es informacion: no hay motivo para volver a
        mirar el fotograma siguiente, donde la escena es practicamente la
        misma.

        Returns:
            True si toca detectar, es decir si han pasado
            `config.detect_every_k_frames` desde la ultima vez.
        """
        return self._since_detection >= self.config.detect_every_k_frames

    def update(
        self,
        frame: Image,
        recorder: Optional[DebugRecorder] = None,
    ) -> TrackState:
        """Procesa un fotograma: detecta o sigue, segun toque.

        Args:
            frame: Fotograma del clip.
            recorder: Registro opcional de la secuencia de transformacion.

        Returns:
            El :class:`TrackState` de este fotograma.
        """
        self._frame_index += 1
        self._since_detection += 1

        if self.should_detect():
            self._since_detection = 0
            detections = self.detector.detect(frame, recorder=recorder)
            chosen = choose_detection(detections, self._bbox, self.config.min_track_iou)
            if chosen is not None:
                try:
                    self.tracker.init(frame, chosen.bbox)
                except ValueError as error:
                    _logger.debug("No se pudo iniciar el seguimiento: %s", error)
                    self._bbox = None
                    self._lost_frames += 1
                    return self._state(from_detection=False)
                self._bbox = chosen.bbox
                self._confidence = chosen.confidence
                self._lost_frames = 0
                return self._state(from_detection=True)
            # Sin deteccion: se conserva la ultima caja un rato, por si el
            # avion vuelve, en vez de borrarla al primer fallo.
            self._lost_frames += 1
            if self._lost_frames >= self.config.max_frames_lost:
                self._bbox = None
                self.tracker.reset()
            return self._state(from_detection=False)

        moved = self.tracker.update(frame, recorder=recorder)
        if moved is None:
            self._lost_frames += 1
            if self._lost_frames >= self.config.max_frames_lost:
                self._bbox = None
                self.tracker.reset()
            return self._state(from_detection=False)

        self._bbox = moved
        self._lost_frames = 0
        return self._state(from_detection=False)

    def _state(self, from_detection: bool) -> TrackState:
        """Construye el estado del fotograma actual.

        Args:
            from_detection: Si la caja viene de una deteccion.

        Returns:
            El estado.
        """
        return TrackState(
            bbox=self._bbox,
            from_detection=from_detection,
            frame_index=self._frame_index,
            lost_frames=self._lost_frames,
            confidence=self._confidence,
        )

    def reset(self) -> None:
        """Olvida el objetivo y reinicia el contador de fotogramas."""
        self.tracker.reset()
        self._frame_index = -1
        self._bbox = None
        self._lost_frames = 0
        self._confidence = 0.0
        self._since_detection = self.config.detect_every_k_frames


__all__ = [
    "intersection_over_union",
    "choose_detection",
    "TrackState",
    "TrackingManager",
]
