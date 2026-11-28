"""Backend `coco`: detector preentrenado sobre la clase `airplane`.

El profesor aprobo el uso de deep learning (20/11/2026) con la condicion de que
el proyecto sigue siendo de vision por ordenador tradicional. Este backend es
la ALTERNATIVA con la que comparar en el informe; la linea base sigue siendo
`classic`.

POR QUE SE LLEGA AQUI, con datos y no por moda. El backend `classic` busca el
avion como un agujero en la region de cielo, y eso solo funciona con aviones EN
VUELO. Medido sobre 16 fotogramas al azar de los clips: 5 cajas buenas, 5
parciales y 6 sobre el terminal, el mar o el horizonte. En estos clips la
mayoria de los aviones estan en tierra, por delante del terminal, y un avion
blanco contra un terminal blanco no es un agujero en nada. Esa limitacion
medida es lo que justifica probar un detector preentrenado.

Fuera de las practicas: la deteccion por redes preentrenadas no se vio en
clase, asi que en el informe hay que justificar el modelo elegido con
bibliografia y comparar sus resultados con los del backend `classic`.

CUIDADO CON EL INDICE DE LA CLASE. Hay dos convenciones de etiquetas de COCO y
no coinciden: `airplane` es la 4 en las 80 clases contiguas de YOLO y la 5 en
los ids originales del dataset, que son los que usan los modelos preentrenados
de torchvision. Elegir la equivocada no da ningun error: el detector devuelve
motocicletas y el fallo se manifiesta como "no funciona". Lo comprueba el
constructor contra `config.coco_label_convention`.
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

from lanzarote_tracker.common.debug import DebugRecorder
from lanzarote_tracker.common.log import get_logger
from lanzarote_tracker.config import COCO_AIRPLANE_CLASS_ID, DetectionConfig
from lanzarote_tracker.detection.base import BoundingBox, Detection, PlaneDetector

Image = np.ndarray

_logger = get_logger(__name__)

#: Mensaje cuando falta el extra opcional.
_MISSING_EXTRA = (
    "El backend 'coco' necesita torch y torchvision, que NO estan en el entorno "
    "base a proposito. Instalalos con `pip install -e \".[dl]\"`, o con la build "
    "de CUDA desde el indice de PyTorch si tienes GPU."
)


class CocoPlaneDetector(PlaneDetector):
    """Detector de aviones basado en un modelo preentrenado en COCO.

    El modelo se carga PEREZOSAMENTE, en la primera deteccion: asi construir el
    objeto (y por tanto importar el paquete, y pasar los tests) no exige tener
    el extra instalado ni descargar los pesos.

    Attributes:
        config: Configuracion de deteccion.
    """

    name = "coco"

    def __init__(self, config: DetectionConfig) -> None:
        """Inicializa el detector y comprueba la coherencia de las etiquetas.

        Args:
            config: Configuracion de deteccion.

        Raises:
            ValueError: Si `coco_label_convention` no es una de las conocidas, o
                si `coco_airplane_class_id` no corresponde a esa convencion.
        """
        expected = COCO_AIRPLANE_CLASS_ID.get(config.coco_label_convention)
        if expected is None:
            raise ValueError(
                f"Convencion de etiquetas COCO desconocida: "
                f"{config.coco_label_convention!r}. "
                f"Disponibles: {', '.join(COCO_AIRPLANE_CLASS_ID)}."
            )
        if config.coco_airplane_class_id != expected:
            raise ValueError(
                f"La convencion {config.coco_label_convention!r} situa la clase "
                f"'airplane' en el indice {expected}, pero la configuracion dice "
                f"{config.coco_airplane_class_id}. Con un indice equivocado el "
                "detector devuelve otra clase sin dar ningun error."
            )
        self.config: DetectionConfig = config
        self._model: Optional[Any] = None
        self._device: Optional[Any] = None

    @property
    def is_loaded(self) -> bool:
        """True si los pesos ya estan cargados en memoria."""
        return self._model is not None

    def load(self) -> None:
        """Carga el modelo preentrenado y lo deja listo para inferir.

        Usa la GPU si hay una disponible. En CPU el modelo funciona igual pero
        tarda del orden de veinte veces mas, lo que con miles de fotogramas
        marca la diferencia entre minutos y horas.

        Raises:
            RuntimeError: Si falta el extra `dl` con torch y torchvision.
        """
        if self._model is not None:
            return
        try:
            import torch
            from torchvision.models import detection as tv_detection
        except ImportError as error:  # pragma: no cover - depende del entorno
            raise RuntimeError(_MISSING_EXTRA) from error

        builder = getattr(tv_detection, self.config.coco_model, None)
        if builder is None:
            available = [
                name
                for name in dir(tv_detection)
                if name.startswith(("fasterrcnn", "retinanet", "ssd", "fcos"))
            ]
            raise RuntimeError(
                f"Modelo desconocido: {self.config.coco_model!r}. "
                f"Disponibles en torchvision: {', '.join(sorted(available))}."
            )

        self._device = torch.device(
            "cuda" if torch.cuda.is_available() and self.config.coco_use_gpu else "cpu"
        )
        self._model = builder(weights="DEFAULT").eval().to(self._device)
        _logger.info(
            "Modelo %s cargado en %s.", self.config.coco_model, self._device
        )

    def detect(
        self,
        frame: Image,
        recorder: Optional[DebugRecorder] = None,
    ) -> List[Detection]:
        """Detecta los aviones del fotograma con el modelo preentrenado.

        Se queda solo con las cajas de la clase `airplane` que superen
        `config.coco_confidence_threshold`.

        Los rotulos fijos del directo se tapan ANTES de inferir: el de arriba a
        la derecha incluye una foto de un avion, y el modelo la detecta con
        mucha confianza en los 200 clips.

        Args:
            frame: Fotograma BGR del clip.
            recorder: Registro opcional de la secuencia de transformacion.

        Returns:
            Lista de detecciones ordenada de mayor a menor confianza.

        Raises:
            RuntimeError: Si falta el extra `dl`.
        """
        # load() primero: es quien avisa de que falta el extra con un mensaje
        # util. Importar torch antes dejaria escapar un ModuleNotFoundError
        # pelado, que no dice como arreglarlo.
        self.load()

        import torch

        from lanzarote_tracker.detection.classic import mask_overlays

        if recorder is not None:
            recorder.record("original", frame)

        masked = mask_overlays(frame, self.config)
        if recorder is not None:
            recorder.record("rotulos_tapados", masked)

        # torchvision espera RGB en float de 0 a 1, con los canales delante.
        rgb = masked[:, :, ::-1].copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)

        with torch.inference_mode():
            output = self._model([tensor.to(self._device)])[0]

        boxes = output["boxes"].cpu().numpy()
        scores = output["scores"].cpu().numpy()
        labels = output["labels"].cpu().numpy()

        detections: List[Detection] = []
        for box, score, label in zip(boxes, scores, labels):
            if int(label) != self.config.coco_airplane_class_id:
                continue
            if float(score) < self.config.coco_confidence_threshold:
                continue
            x0, y0, x1, y1 = (int(round(value)) for value in box)
            bbox: BoundingBox = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=float(score),
                    area=float(bbox[2] * bbox[3]),
                )
            )

        detections.sort(key=lambda item: item.confidence, reverse=True)
        if recorder is not None:
            import cv2

            drawn = masked.copy()
            for detection in detections:
                x, y, width, height = detection.bbox
                cv2.rectangle(drawn, (x, y), (x + width, y + height), (0, 255, 0), 3)
            recorder.record("detecciones", drawn)
        return detections

    def detect_best(
        self,
        frame: Image,
        recorder: Optional[DebugRecorder] = None,
    ) -> Optional[Detection]:
        """Devuelve la deteccion mas FIABLE, no la mayor.

        A diferencia del backend `classic`, que ordena por area porque no tiene
        una probabilidad, aqui si la hay y es mejor criterio: un avion lejano y
        pequeno detectado con 0.99 vale mas que una mancha grande con 0.3.

        Args:
            frame: Fotograma BGR del clip.
            recorder: Registro opcional de la secuencia de transformacion.

        Returns:
            La deteccion de mayor confianza, o None.
        """
        detections = self.detect(frame, recorder=recorder)
        return detections[0] if detections else None


__all__ = ["CocoPlaneDetector"]
