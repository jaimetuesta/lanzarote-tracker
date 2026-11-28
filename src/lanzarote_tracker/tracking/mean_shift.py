"""Seguimiento por meanShift sobre el histograma de tono.

Practica 5: se calcula el histograma del canal H del recorte inicial
(cv2.calcHist), y en cada fotograma se proyecta ese histograma sobre la imagen
entera (cv2.calcBackProject) y se desplaza la ventana con cv2.meanShift hasta
el maximo de la retroproyeccion.

Es la ALTERNATIVA a Lucas-Kanade, y se conserva para compararlas en el informe.
Tiene dos limitaciones que con esta camara se notan y conviene medir:

1. **meanShift NO cambia el tamano de la ventana.** La camara del aeropuerto
   hace zoom, asi que la caja acaba sobrando o quedandose corta alrededor del
   avion. Lucas-Kanade si estima la escala a partir de como se separan sus
   puntos.
2. **Se apoya solo en el color.** Un avion blanco contra un cielo blanco apenas
   tiene tono propio, y entonces la retroproyeccion no tiene un maximo claro y
   la ventana se queda donde estaba o se va al fondo.

Se descartan del histograma los pixeles poco saturados o muy oscuros
(cv2.inRange sobre el HSV), que es lo habitual: en esas zonas el tono es puro
ruido y meterlo en el histograma emborrona el modelo.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from lanzarote_tracker.common.debug import DebugRecorder
from lanzarote_tracker.config import TrackingConfig
from lanzarote_tracker.tracking.base import BoundingBox, PlaneTracker
from lanzarote_tracker.tracking.optical_flow import clamp_box

Image = np.ndarray

#: Rango HSV cuyos pixeles SI entran en el histograma de tono. Por debajo de
#: esta saturacion o este valor el tono es ruido y emborrona el modelo.
HISTOGRAM_RANGE = ((0, 40, 40), (179, 255, 255))


class MeanShiftTracker(PlaneTracker):
    """Seguidor por meanShift sobre la retroproyeccion del histograma de tono.

    Attributes:
        config: Configuracion de seguimiento.
    """

    name = "meanshift"

    def __init__(self, config: TrackingConfig) -> None:
        """Inicializa el seguidor sin objetivo.

        Args:
            config: Configuracion de seguimiento, de la que se toman el numero
                de bins del histograma y los criterios de parada de meanShift.
        """
        self.config: TrackingConfig = config
        self._histogram: Optional[np.ndarray] = None
        self._window: Optional[BoundingBox] = None

    @property
    def is_initialized(self) -> bool:
        """True si hay un histograma modelo y una ventana activa."""
        return self._histogram is not None and self._window is not None

    @property
    def bbox(self) -> Optional[BoundingBox]:
        """Caja actual del objetivo, o None si no hay seguimiento."""
        return self._window

    def init(self, frame: Image, bbox: BoundingBox) -> None:
        """Calcula el histograma de tono del recorte y lo toma como modelo.

        Practica 5: cv2.cvtColor a HSV, cv2.calcHist del canal H dentro de la
        caja con `config.hist_bins` bins, y cv2.normalize del histograma.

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

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        patch = hsv[y : y + box_height, x : x + box_width]
        low, high = HISTOGRAM_RANGE
        mask = cv2.inRange(
            patch, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8)
        )

        histogram = cv2.calcHist([patch], [0], mask, [self.config.hist_bins], [0, 180])
        cv2.normalize(histogram, histogram, 0, 255, cv2.NORM_MINMAX)

        self._histogram = histogram
        self._window = (x, y, box_width, box_height)

    def update(
        self,
        frame: Image,
        recorder: Optional[DebugRecorder] = None,
    ) -> Optional[BoundingBox]:
        """Desplaza la ventana al maximo de la retroproyeccion del histograma.

        Practica 5: cv2.calcBackProject con el histograma guardado y
        cv2.meanShift con los criterios de parada de la configuracion.

        Args:
            frame: Fotograma nuevo.
            recorder: Registro opcional de la secuencia de transformacion, al
                que se entrega la imagen de retroproyeccion.

        Returns:
            La caja desplazada, o None si el seguidor no esta iniciado.
        """
        if not self.is_initialized or self._window is None:
            return None

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        projection = cv2.calcBackProject([hsv], [0], self._histogram, [0, 180], 1)
        # Fuera los pixeles sin tono fiable: si no, el cielo claro puntua igual
        # que el avion y la ventana se va con el.
        low, high = HISTOGRAM_RANGE
        valid = cv2.inRange(
            hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8)
        )
        projection = cv2.bitwise_and(projection, projection, mask=valid)

        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            self.config.meanshift_max_iter,
            self.config.meanshift_epsilon,
        )
        _, window = cv2.meanShift(projection, tuple(self._window), criteria)

        height, width = frame.shape[:2]
        self._window = clamp_box(window, height, width)

        if recorder is not None and recorder.enabled:
            recorder.record("retroproyeccion", projection)
        return self._window

    def reset(self) -> None:
        """Olvida el histograma modelo y la ventana."""
        self._histogram = None
        self._window = None


__all__ = ["HISTOGRAM_RANGE", "MeanShiftTracker"]
