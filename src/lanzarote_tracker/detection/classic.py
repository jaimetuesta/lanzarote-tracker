"""Backend `classic`: deteccion del avion como agujero en la region de cielo.

ES EL BACKEND POR DEFECTO del proyecto y el unico del alcance base: no usa deep
learning.

POR QUE NO SE RESTA EL CIELO. La idea obvia es segmentar el cielo y quedarse
con lo demas, pero al mirar los fotogramas reales se ve que no puede funcionar:
debajo del cielo esta medio aeropuerto, con el terminal, las montanas, el mar,
la pista y una palmera en primer plano. Restar el cielo deja todo eso.

LO QUE SI FUNCIONA. Un avion EN VUELO es un AGUJERO dentro de la region de
cielo: una isla de pixeles que no son cielo, rodeada de cielo por todas partes.
Y los agujeros se encuentran con morfologia (Practica 3):

1. Se tapan los rotulos fijos del directo, que si no se detectan ellos.
2. Mascara del cielo por rango HSV (Practica 1: cv2.inRange). El cielo de
   Lanzarote va de azul a blanco lechoso, asi que se define por saturacion
   baja y luminosidad alta, no por un tono concreto.
3. CIERRE morfologico de esa mascara con un elemento grande: el agujero del
   avion se rellena y el cielo queda entero.
4. La diferencia entre el cielo cerrado y el cielo original es exactamente lo
   que habia dentro del cielo sin ser cielo, es decir, el avion.
5. Contornos y filtrado por area y relacion de aspecto (Practica 4).

LIMITACION, y conviene medirla en el informe en vez de disimularla: esto
encuentra aviones RECORTADOS CONTRA EL CIELO. Un avion rodando por delante del
terminal no esta dentro de la region de cielo y no se detecta. Es el caso que
justifica comparar con el backend `coco` en la memoria.

NOTA: la camara del aeropuerto gira y hace zoom, asi que NO se usa sustraccion
de fondo (cv2.createBackgroundSubtractorMOG2 y similares): el fondo cambia
continuamente y la sustraccion marcaria la escena entera como movimiento.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from lanzarote_tracker.common.debug import DebugRecorder
from lanzarote_tracker.config import DetectionConfig
from lanzarote_tracker.detection.base import BoundingBox, Detection, PlaneDetector

Image = np.ndarray
Mask = np.ndarray


def mask_overlays(frame: Image, config: DetectionConfig) -> Image:
    """Tapa con negro los rotulos fijos del directo, sobre una COPIA.

    Las zonas de la configuracion estan dadas a 1920x1080 y se reescalan al
    tamano real del fotograma, para que valgan igual si se trabaja con el
    video reducido.

    Args:
        frame: Fotograma de entrada, que NO se modifica.
        config: Configuracion de deteccion.

    Returns:
        Una copia del fotograma con los rotulos tapados.
    """
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    for x0, y0, x1, y1 in scaled_regions(config, height, width):
        annotated[y0:y1, x0:x1] = 0
    return annotated


def scaled_regions(
    config: DetectionConfig, height: int, width: int
) -> List[Tuple[int, int, int, int]]:
    """Reescala las zonas de los rotulos al tamano de una imagen concreta.

    Args:
        config: Configuracion de deteccion.
        height: Alto de la imagen.
        width: Ancho de la imagen.

    Returns:
        Las zonas recortadas a la imagen, como (x0, y0, x1, y1).
    """
    scale_x, scale_y = width / 1920.0, height / 1080.0
    regions = []
    for x, y, region_width, region_height in config.overlay_regions:
        x0 = max(0, int(x * scale_x))
        y0 = max(0, int(y * scale_y))
        x1 = min(width, int((x + region_width) * scale_x))
        y1 = min(height, int((y + region_height) * scale_y))
        if x1 > x0 and y1 > y0:
            regions.append((x0, y0, x1, y1))
    return regions


def suppress_overlays(holes: Mask, config: DetectionConfig) -> Mask:
    """Borra de la mascara de agujeros lo que caiga sobre los rotulos.

    No basta con pintar los rotulos de negro en el fotograma: ese rectangulo
    negro queda rodeado de cielo y se convierte EL MISMO en un agujero, asi que
    el detector se detectaria a si mismo en los 200 clips. Hay que quitarlo
    tambien de los agujeros.

    Args:
        holes: Mascara de agujeros del cielo.
        config: Configuracion de deteccion.

    Returns:
        La mascara sin los agujeros que caen sobre los rotulos.
    """
    cleaned = holes.copy()
    height, width = cleaned.shape[:2]
    for x0, y0, x1, y1 in scaled_regions(config, height, width):
        cleaned[y0:y1, x0:x1] = 0
    return cleaned


def sky_mask(frame: Image, config: DetectionConfig) -> Mask:
    """Construye la mascara del cielo por rango HSV.

    Practica 1: cv2.cvtColor + cv2.inRange por cada rango y cv2.bitwise_or
    para unirlos. El cielo de Lanzarote es unas veces blanco lechoso de calima
    y otras azul franco, y ningun rango unico cubre los dos: el blanco tiene
    saturacion casi nula con cualquier tono, y el azul saturacion alta con el
    tono acotado.

    Args:
        frame: Fotograma BGR, ya con los rotulos tapados.
        config: Configuracion de deteccion.

    Returns:
        Mascara binaria con 255 en los pixeles de cielo.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in config.sky_hsv_ranges:
        piece = cv2.inRange(
            hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8)
        )
        mask = cv2.bitwise_or(mask, piece)
    return mask


def connected_to_top(mask: Mask) -> Mask:
    """Se queda solo con las partes de la mascara que TOCAN el borde superior.

    Es el criterio que de verdad separa el cielo del suelo. Por color no basta:
    el suelo palido de Lanzarote, el terminal blanco y el horizonte con calima
    caen dentro de cualquier rango de cielo razonable, y entonces medio
    aeropuerto pasa a ser "cielo" y todo lo que hay en el, un agujero.

    El cielo, en cambio, siempre llega hasta arriba del encuadre. Asi que de la
    mascara de color se conservan unicamente las componentes conexas que tocan
    la primera fila (Practica 4: cv2.connectedComponents).

    Args:
        mask: Mascara de color del cielo.

    Returns:
        Mascara binaria con el cielo de verdad.
    """
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    top_labels = set(np.unique(labels[0, :])) - {0}
    if not top_labels:
        return np.zeros_like(mask)
    keep = np.isin(labels, list(top_labels))
    return (keep.astype(np.uint8)) * 255


def holes_in_sky(mask: Mask, config: DetectionConfig) -> Mask:
    """Devuelve lo que estaba DENTRO del cielo sin ser cielo.

    Practica 3: un cierre morfologico rellena los agujeros mas pequenos que el
    elemento estructurante. Restando la mascara original del cielo cerrado
    quedan justo esos agujeros, que es donde esta el avion.

    El elemento tiene que ser mayor que el alto del avion; si se queda corto,
    el agujero NO se rellena y el avion no aparece. Por eso su tamano se da
    como fraccion del alto de la imagen y no en pixeles fijos: con el zoom
    puesto un avion ocupa buena parte del encuadre.

    Args:
        mask: Mascara del cielo.
        config: Configuracion de deteccion.

    Returns:
        Mascara binaria con los agujeros del cielo.
    """
    size = max(3, int(mask.shape[0] * config.sky_close_fraction) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    holes = cv2.subtract(closed, mask)
    # Una apertura pequena se lleva los bordes deshilachados de las nubes, que
    # tambien aparecen como agujeros finos.
    opening = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, config.morph_kernel_size)
    return cv2.morphologyEx(
        holes, cv2.MORPH_OPEN, opening, iterations=config.morph_open_iterations
    )


def accepts(contour: np.ndarray, config: DetectionConfig, scale: float) -> bool:
    """Decide si un contorno puede ser un avion por su tamano y su forma.

    Practica 4: cv2.contourArea y cv2.boundingRect. Un avion visto de lado es
    claramente apaisado y visto de frente es casi cuadrado, asi que el rango de
    relacion de aspecto es amplio; lo que descarta es lo muy alargado en
    vertical, que suelen ser postes, mastiles y antenas.

    Args:
        contour: Contorno candidato, en coordenadas de la imagen reducida.
        config: Configuracion de deteccion.
        scale: Factor de reduccion con el que se trabajo.

    Returns:
        True si el contorno pasa los filtros.
    """
    area = cv2.contourArea(contour) / (scale * scale)
    if not (config.min_area <= area <= config.max_area):
        return False
    _, _, width, height = cv2.boundingRect(contour)
    if height <= 0:
        return False
    ratio = width / float(height)
    return config.min_aspect_ratio <= ratio <= config.max_aspect_ratio


class ClassicPlaneDetector(PlaneDetector):
    """Detector del avion por morfologia sobre la region de cielo.

    Attributes:
        config: Configuracion de deteccion.
    """

    name = "classic"

    def __init__(self, config: DetectionConfig) -> None:
        """Inicializa el detector.

        Args:
            config: Configuracion de deteccion, de la que se toman el rango HSV
                del cielo, las areas limite y los parametros morfologicos.
        """
        self.config: DetectionConfig = config

    def detect(
        self,
        frame: Image,
        recorder: Optional[DebugRecorder] = None,
    ) -> List[Detection]:
        """Detecta los aviones recortados contra el cielo.

        Args:
            frame: Fotograma BGR del clip.
            recorder: Registro opcional de la secuencia de transformacion, al
                que se entregan el fotograma, los rotulos tapados, la mascara
                de cielo, los agujeros y el resultado.

        Returns:
            Lista de detecciones ordenada de mayor a menor area. Vacia si no
            hay ningun avion recortado contra el cielo.
        """
        config = self.config
        if recorder is not None:
            recorder.record("original", frame)

        masked = mask_overlays(frame, config)
        if recorder is not None:
            recorder.record("rotulos_tapados", masked)

        # Se trabaja reducido: el cierre con un elemento grande es caro y la
        # silueta del avion sobrevive de sobra a la reduccion.
        scale = max(0.1, min(1.0, config.work_scale))
        small = (
            cv2.resize(masked, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else masked
        )

        sky_colour = sky_mask(small, config)
        sky = connected_to_top(sky_colour)
        holes = suppress_overlays(holes_in_sky(sky, config), config)
        if recorder is not None:
            recorder.record("cielo_por_color", sky_colour)
            recorder.record("cielo_conectado_arriba", sky)
            recorder.record("agujeros_en_el_cielo", holes)

        contours, _ = cv2.findContours(holes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Detection] = []
        for contour in contours:
            if not accepts(contour, config, scale):
                continue
            x, y, width, height = cv2.boundingRect(contour)
            bbox: BoundingBox = (
                int(x / scale),
                int(y / scale),
                int(width / scale),
                int(height / scale),
            )
            area = cv2.contourArea(contour) / (scale * scale)
            # El backend classic no da una probabilidad. Se usa como confianza
            # lo lleno que esta el rectangulo: un avion ocupa buena parte de su
            # caja, mientras que un jiron de nube recortado la deja casi vacia.
            fill = area / float(max(1, bbox[2] * bbox[3]))
            detections.append(Detection(bbox=bbox, confidence=float(fill), area=float(area)))

        detections.sort(key=lambda item: item.area, reverse=True)
        if recorder is not None:
            drawn = masked.copy()
            for detection in detections:
                x, y, width, height = detection.bbox
                cv2.rectangle(drawn, (x, y), (x + width, y + height), (0, 255, 0), 3)
            recorder.record("detecciones", drawn)
        return detections


__all__ = [
    "mask_overlays",
    "scaled_regions",
    "suppress_overlays",
    "sky_mask",
    "connected_to_top",
    "holes_in_sky",
    "accepts",
    "ClassicPlaneDetector",
]
