"""Seguimiento por flujo optico de Lucas-Kanade.

Practica 5: cv2.goodFeaturesToTrack (esquinas de Shi-Tomasi) dentro de la caja
de la deteccion, y cv2.calcOpticalFlowPyrLK para seguir esos puntos de un
fotograma al siguiente.

Es el backend de seguimiento POR DEFECTO: el avion tiene esquinas marcadas
(timon, alas, motores, ventanillas) y el flujo optico aguanta bien el
movimiento de la camara del aeropuerto.

DOS DECISIONES QUE IMPORTAN CON ESTA CAMARA:

1. **La caja se desplaza con la MEDIANA del movimiento de los puntos**, no con
   la media. Siempre hay puntos que saltan al fondo o se quedan enganchados a
   una nube, y la media se va detras de ellos; la mediana los ignora mientras
   sean minoria.
2. **La caja tambien cambia de TAMANO.** La camara del aeropuerto hace zoom, y
   un seguidor que solo traslada la caja acaba con un recuadro del tamano
   equivocado alrededor del avion: suficiente para perderlo y, sobre todo,
   para que el recorte que alimenta al clasificador frente/espaldas no valga.
   La escala se estima comparando cuanto se han separado o juntado los puntos
   entre si.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from lanzarote_tracker.common.debug import DebugRecorder
from lanzarote_tracker.config import TrackingConfig
from lanzarote_tracker.tracking.base import BoundingBox, PlaneTracker

Image = np.ndarray


def to_gray(frame: Image) -> Image:
    """Devuelve el fotograma en escala de grises.

    Args:
        frame: Fotograma BGR o ya en escala de grises.

    Returns:
        La imagen en escala de grises.
    """
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def clamp_box(bbox: BoundingBox, height: int, width: int) -> BoundingBox:
    """Recorta una caja para que quepa dentro del fotograma.

    Args:
        bbox: Caja (x, y, ancho, alto), posiblemente fuera de los limites.
        height: Alto del fotograma.
        width: Ancho del fotograma.

    Returns:
        La caja recortada, con ancho y alto de al menos un pixel.
    """
    x, y, box_width, box_height = (int(round(value)) for value in bbox)
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    box_width = max(1, min(box_width, width - x))
    box_height = max(1, min(box_height, height - y))
    return x, y, box_width, box_height


def estimate_scale(before: np.ndarray, after: np.ndarray) -> float:
    """Estima cuanto se ha acercado o alejado el objeto entre dos fotogramas.

    Se compara la dispersion de los puntos respecto a su propio centro: si el
    avion se acerca (o la camara hace zoom), los puntos se separan entre si.
    Es robusto frente a la traslacion, porque se mide desde el centro de la
    nube y no en coordenadas absolutas.

    Args:
        before: Puntos en el fotograma anterior, con forma (N, 2).
        after: Los mismos puntos en el fotograma actual, con forma (N, 2).

    Returns:
        El factor de escala. 1.0 si no se puede estimar.
    """
    if len(before) < 3 or len(after) < 3:
        return 1.0
    spread_before = float(np.mean(np.linalg.norm(before - before.mean(axis=0), axis=1)))
    spread_after = float(np.mean(np.linalg.norm(after - after.mean(axis=0), axis=1)))
    if spread_before <= 1e-3:
        return 1.0
    return spread_after / spread_before


class LucasKanadeTracker(PlaneTracker):
    """Seguidor por flujo optico de Lucas-Kanade sobre puntos Shi-Tomasi.

    Attributes:
        config: Configuracion de seguimiento.
    """

    name = "lk"

    def __init__(self, config: TrackingConfig) -> None:
        """Inicializa el seguidor sin objetivo.

        Args:
            config: Configuracion de seguimiento, de la que se toman los
                parametros de Shi-Tomasi y de Lucas-Kanade.
        """
        self.config: TrackingConfig = config
        self._previous_gray: Optional[Image] = None
        self._points: Optional[np.ndarray] = None
        self._bbox: Optional[BoundingBox] = None

    @property
    def is_initialized(self) -> bool:
        """True si hay puntos de seguimiento activos."""
        return self._points is not None and len(self._points) >= self.config.min_tracked_points

    @property
    def bbox(self) -> Optional[BoundingBox]:
        """Caja actual del objetivo, o None si no hay seguimiento."""
        return self._bbox

    @property
    def points(self) -> Optional[np.ndarray]:
        """Puntos que se estan siguiendo, con forma (N, 1, 2)."""
        return self._points

    def init(self, frame: Image, bbox: BoundingBox) -> None:
        """Busca puntos Shi-Tomasi dentro de la caja y los toma como objetivo.

        Practica 5: cv2.goodFeaturesToTrack sobre la imagen en escala de grises
        con una mascara que deja pasar solo el interior de la caja, con
        `max_corners`, `quality_level` y `min_distance` de la configuracion.

        Args:
            frame: Fotograma donde se ha detectado el avion.
            bbox: Caja de la deteccion.

        Raises:
            ValueError: Si la caja es degenerada o cae fuera del fotograma.
        """
        height, width = frame.shape[:2]
        x, y, box_width, box_height = clamp_box(bbox, height, width)
        if box_width < 2 or box_height < 2:
            raise ValueError(f"Caja degenerada para iniciar el seguimiento: {bbox}.")

        gray = to_gray(frame)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        mask[y : y + box_height, x : x + box_width] = 255

        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.config.max_corners,
            qualityLevel=self.config.quality_level,
            minDistance=self.config.min_distance,
            mask=mask,
            blockSize=self.config.corner_block_size,
        )

        self._previous_gray = gray
        self._bbox = (x, y, box_width, box_height)
        self._points = points if points is not None else None

    def update(
        self,
        frame: Image,
        recorder: Optional[DebugRecorder] = None,
    ) -> Optional[BoundingBox]:
        """Sigue los puntos al fotograma siguiente y mueve la caja.

        Practica 5: cv2.calcOpticalFlowPyrLK entre el fotograma anterior y el
        actual. Se descartan los puntos cuyo `status` sea 0 y, si quedan menos
        de `config.min_tracked_points`, se considera perdido el objetivo.

        Args:
            frame: Fotograma nuevo.
            recorder: Registro opcional de la secuencia de transformacion, al
                que se entrega el fotograma con las trayectorias dibujadas.

        Returns:
            La caja actualizada, o None si se ha perdido el objetivo.
        """
        if not self.is_initialized or self._previous_gray is None or self._bbox is None:
            return None

        gray = to_gray(frame)
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            self.config.lk_max_iter,
            self.config.lk_epsilon,
        )
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            self._previous_gray,
            gray,
            self._points,
            None,
            winSize=self.config.lk_window_size,
            maxLevel=self.config.lk_max_level,
            criteria=criteria,
        )

        if moved is None or status is None:
            self.reset()
            return None

        keep = status.reshape(-1) == 1
        before = self._points.reshape(-1, 2)[keep]
        after = moved.reshape(-1, 2)[keep]
        if len(after) < self.config.min_tracked_points:
            self.reset()
            return None

        # Mediana y no media: siempre hay puntos que saltan al fondo, y la
        # media se iria detras de ellos.
        shift = np.median(after - before, axis=0)
        scale = estimate_scale(before, after)
        scale = float(np.clip(scale, self.config.min_scale_step, self.config.max_scale_step))

        x, y, box_width, box_height = self._bbox
        center_x = x + box_width / 2.0 + float(shift[0])
        center_y = y + box_height / 2.0 + float(shift[1])
        box_width *= scale
        box_height *= scale

        height, width = gray.shape[:2]
        self._bbox = clamp_box(
            (center_x - box_width / 2.0, center_y - box_height / 2.0, box_width, box_height),
            height,
            width,
        )
        self._previous_gray = gray
        self._points = after.reshape(-1, 1, 2)

        if recorder is not None and recorder.enabled:
            from lanzarote_tracker.visualization.draw import draw_tracks

            recorder.record("flujo_optico", draw_tracks(frame, after, before))
        return self._bbox

    def reset(self) -> None:
        """Olvida los puntos y el fotograma anterior."""
        self._previous_gray = None
        self._points = None
        self._bbox = None


__all__ = ["to_gray", "clamp_box", "estimate_scale", "LucasKanadeTracker"]
