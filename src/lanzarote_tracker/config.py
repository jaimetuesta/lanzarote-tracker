"""Configuracion centralizada del proyecto.

TODOS los parametros ajustables del sistema viven en este modulo, agrupados en
dataclasses por bloque funcional. Ningun otro fichero debe contener valores
magicos: si hace falta una constante nueva, se anade aqui.

Uso tipico::

    from lanzarote_tracker.config import get_config

    config = get_config()
    n = config.security.consecutive_frames

Las dataclasses son inmutables (``frozen=True``) para evitar que un modulo
modifique por accidente la configuracion de otro. Para probar valores distintos
se construye una copia con :func:`dataclasses.replace`.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

# Un rango HSV es (minimo, maximo) con cada extremo en (H, S, V).
# IMPORTANTE: en OpenCV el tono H va de 0 a 179 (no de 0 a 359).
HsvRange = Tuple[Tuple[int, int, int], Tuple[int, int, int]]

# Raiz del repositorio: este fichero esta en <raiz>/src/lanzarote_tracker/config.py
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

#: Valor maximo del canal de tono H en OpenCV.
MAX_HUE: int = 179

#: Indice de la clase `airplane` en cada convencion de etiquetas de COCO.
#: Ver `DetectionConfig.coco_label_convention`.
COCO_AIRPLANE_CLASS_ID: Dict[str, int] = {"contiguous80": 4, "paper91": 5}


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PathsConfig:
    """Rutas de trabajo del proyecto, todas relativas a la raiz del repositorio."""

    root: Path = PROJECT_ROOT
    data: Path = PROJECT_ROOT / "data"
    clips: Path = PROJECT_ROOT / "data" / "clips"
    frames: Path = PROJECT_ROOT / "data" / "frames"
    annotations: Path = PROJECT_ROOT / "data" / "annotations"
    splits: Path = PROJECT_ROOT / "data" / "splits"
    #: Recortes del avion que come el clasificador, uno por fotograma. Salen
    #: del detector, no de un recorte a mano: asi lo que se entrena es lo mismo
    #: que luego le llega en marcha.
    crops: Path = PROJECT_ROOT / "data" / "crops"
    models: Path = PROJECT_ROOT / "models"
    results: Path = PROJECT_ROOT / "results"
    calibration_images: Path = PROJECT_ROOT / "calibration" / "images"
    calibration_results: Path = PROJECT_ROOT / "calibration" / "results"
    cards: Path = PROJECT_ROOT / "assets" / "cards"
    #: Datos de referencia que SI se versionan (base de aeropuertos).
    reference_data: Path = PROJECT_ROOT / "assets" / "data"
    #: Fichas de vuelo registradas durante el seguimiento en vivo.
    flight_records: Path = PROJECT_ROOT / "data" / "flights"


# ---------------------------------------------------------------------------
# Camara (webcam del usuario)
# ---------------------------------------------------------------------------
def _default_camera_backend() -> str:
    """Devuelve el backend de captura adecuado al sistema operativo.

    ``cv2.CAP_DSHOW`` (DirectShow) solo existe en Windows y alli evita el
    retardo de varios segundos al abrir la webcam. En Linux y macOS se usa
    ``cv2.CAP_ANY`` y OpenCV elige.

    Returns:
        Nombre de la constante de OpenCV, sin el prefijo ``cv2.``.
    """
    if platform.system() == "Windows":
        return "CAP_DSHOW"
    return "CAP_ANY"


@dataclass(frozen=True)
class CameraConfig:
    """Parametros de la webcam, usada en calibracion y en el bloque de seguridad."""

    index: int = 0
    #: Nombre de la constante de backend de OpenCV, p. ej. "CAP_DSHOW" o "CAP_ANY".
    #: Se resuelve a su valor numerico con `common.io_utils.open_camera`.
    backend: str = field(default_factory=_default_camera_backend)
    width: int = 1280
    height: int = 720
    #: FPS solicitados a la camara. 0 significa "no forzar".
    fps: int = 30
    #: Voltear horizontalmente la imagen (modo espejo) al mostrarla.
    mirror: bool = True
    window_name: str = "LanzaroteTracker"
    #: Teclas que cierran las ventanas interactivas: 'q' y ESC.
    quit_keys: Tuple[int, ...] = (ord("q"), 27)


# ---------------------------------------------------------------------------
# Calibracion (Practica 2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CalibrationConfig:
    """Parametros del tablero de ajedrez y de la calibracion pinhole."""

    #: Esquinas internas del tablero (columnas, filas), no numero de cuadrados.
    #: Medido sobre el tablero real del proyecto con
    #: `python scripts/calibrate_camera.py --detect-pattern`.
    pattern_size: Tuple[int, int] = (8, 6)
    #: Lado del cuadrado del tablero impreso, en milimetros.
    #: Solo fija la escala de la escena: afecta a los vectores de traslacion,
    #: pero NO a la matriz K ni a los coeficientes de distorsion, que es lo
    #: unico que usa este proyecto.
    square_size_mm: float = 25.0
    #: Numero minimo de imagenes validas para dar la calibracion por buena.
    min_images: int = 15
    #: Criterios de parada de cv2.cornerSubPix: (max_iter, epsilon).
    subpix_max_iter: int = 30
    subpix_epsilon: float = 0.001
    #: Ventana de busqueda de cv2.cornerSubPix, en pixeles.
    subpix_window: Tuple[int, int] = (11, 11)
    #: RMS de reproyeccion por encima del cual se avisa de calibracion pobre.
    max_acceptable_rms: float = 1.0
    #: Nombres de los ficheros de salida dentro de `PathsConfig.calibration_results`.
    npz_filename: str = "camera_calibration.npz"
    json_filename: str = "camera_calibration.json"


# ---------------------------------------------------------------------------
# Sistema de seguridad (desbloqueo con secuencia de tarjetas)
# ---------------------------------------------------------------------------
#: Rangos HSV por color de tarjeta. El rojo necesita DOS rangos porque su tono
#: esta partido por el extremo del circulo cromatico (cerca de 0 y cerca de 179).
#:
#: MEDIDOS el 27/11/2026 con `scripts/tune_hsv.py` sobre las tarjetas mostradas
#: EN LA PANTALLA DE UN IPAD, no impresas. Una pantalla reproduce casi exactos
#: los colores que `generate_cards.py` genera, asi que este es el caso FACIL:
#: hay que volver a medirlos sobre las tarjetas impresas antes de dar por buena
#: la robustez del sistema, y contar las dos medidas en el informe.
DEFAULT_HSV_RANGES: Dict[str, Tuple[HsvRange, ...]] = {
    "red": (
        ((0, 174, 155), (6, 255, 255)),
        ((169, 174, 155), (MAX_HUE, 255, 255)),
    ),
    "green": (((60, 190, 137), (77, 255, 255)),),
    "blue": (((98, 175, 192), (114, 255, 255)),),
    "yellow": (((19, 129, 98), (35, 255, 255)),),
}


@dataclass(frozen=True)
class SecurityConfig:
    """Parametros del desbloqueo por secuencia de 4 tarjetas."""

    # --- Secuencia -----------------------------------------------------------
    #: Longitud de la secuencia de desbloqueo.
    sequence_length: int = 4
    #: Secuencia correcta, como pares (forma, color). Se comprueba ENTERA al
    #: final, nunca tarjeta a tarjeta, para no filtrar informacion parcial.
    #: TODO: moverla a variable de entorno cuando el sistema se use de verdad.
    expected_sequence: Tuple[Tuple[str, str], ...] = (
        ("circle", "red"),
        ("triangle", "green"),
        ("square", "blue"),
        ("pentagon", "yellow"),
    )

    # --- Validacion temporal -------------------------------------------------
    #: N: fotogramas consecutivos con la misma lectura para dar una tarjeta por leida.
    consecutive_frames: int = 15
    #: Fotogramas consecutivos SIN tarjeta que separan una lectura de la siguiente.
    gap_frames: int = 10
    #: Segundos maximos sin ver ninguna tarjeta antes de abortar la secuencia.
    max_seconds_without_card: float = 10.0
    #: Intentos fallidos consecutivos que disparan el bloqueo.
    max_failed_attempts: int = 3
    #: Duracion del bloqueo tras agotar los intentos, en segundos.
    lockout_seconds: float = 30.0

    # --- Segmentacion por color ----------------------------------------------
    hsv_ranges: Dict[str, Tuple[HsvRange, ...]] = field(
        default_factory=lambda: dict(DEFAULT_HSV_RANGES)
    )
    #: Tamano del elemento estructurante de apertura y cierre morfologicos.
    morph_kernel_size: Tuple[int, int] = (5, 5)
    morph_open_iterations: int = 2
    morph_close_iterations: int = 2
    #: Area minima del contorno, en pixeles, para considerarlo una tarjeta.
    min_contour_area: float = 3000.0

    # --- Clasificacion de forma ----------------------------------------------
    #: Factor epsilon de cv2.approxPolyDP como fraccion del perimetro.
    approx_poly_epsilon_ratio: float = 0.04
    #: Circularidad C = 4*pi*A / P^2 por encima de la cual la forma es un
    #: circulo. Medido sobre las tarjetas generadas: triangulo 0.566, cuadrado
    #: 0.791, pentagono 0.785, circulo 0.897. El circulo no llega a 1.0 porque
    #: cv2.arcLength recorre el borde en escalera y sobreestima el perimetro de
    #: una curva. El umbral va entre el cuadrado y el circulo, y ademas la
    #: circularidad SOLO se consulta cuando los vertices no dan 3, 4 ni 5
    #: (ver security/shape_classifier.py), asi que un cuadrado nunca llega a
    #: compararse contra el.
    circularity_threshold: float = 0.82
    #: Numero de vertices de approxPolyDP por forma poligonal.
    vertices_by_shape: Dict[str, int] = field(
        default_factory=lambda: {"triangle": 3, "square": 4, "pentagon": 5}
    )
    #: Relacion de aspecto admisible para distinguir cuadrado de rectangulo.
    square_aspect_tolerance: float = 0.25
    #: Aplicar correccion de distorsion antes de segmentar. Requiere calibracion.
    undistort: bool = True


# ---------------------------------------------------------------------------
# Captura del stream
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CaptureConfig:
    """Parametros de la grabacion de clips del directo y de la extraccion de fotogramas."""

    #: Directo de Flightradar24 del aeropuerto de Lanzarote en YouTube.
    #: Se puede sobreescribir con la variable de entorno LANZAROTE_STREAM_URL.
    stream_url: str = field(
        default_factory=lambda: os.environ.get(
            "LANZAROTE_STREAM_URL", "https://www.youtube.com/watch?v=4nC8r5neaow"
        )
    )
    #: Altura maxima del formato que pide yt-dlp.
    max_height: int = 1080
    #: Clientes de YouTube que usa yt-dlp. Los clientes tv/ios/android evitan el
    #: error "The page needs to be reloaded" del cliente web.
    ytdlp_player_clients: Tuple[str, ...] = ("tv", "ios", "android")
    #: Duracion por defecto de cada clip grabado, en segundos.
    clip_seconds: float = 60.0
    #: FourCC del codec de cv2.VideoWriter y extension del fichero.
    fourcc: str = "mp4v"
    clip_extension: str = ".mp4"
    #: FPS con los que se escribe el clip si no se pueden medir.
    fallback_fps: float = 25.0

    #: Sufijo del JSON de metadatos que acompana a cada clip.
    metadata_suffix: str = ".json"
    #: Formato de la marca de tiempo UTC de inicio del clip (ISO 8601).
    timestamp_format: str = "%Y%m%dT%H%M%SZ"
    # --- Disparo por trafico real --------------------------------------------
    #: Grabar a ciegas desperdicia disco y tiempo: fuera de las horas punta la
    #: pista esta vacia casi siempre. Con `--when-active` se vigila ADS-B y solo
    #: se graba cuando hay un avion operando de verdad.
    #: Radio de vigilancia, en millas nauticas. Mayor que el de la pista para
    #: tener margen: un avion en aproximacion entra aqui antes de tomar tierra.
    trigger_radius_nm: int = 12
    #: Altura por debajo de la cual un avion dentro del radio se considera en
    #: aproximacion o despegando, no de paso.
    trigger_altitude_ft: int = 6000
    #: Segundos entre consultas a ADS-B mientras se espera.
    trigger_poll_seconds: int = 15
    #: Segundos de espera tras grabar antes de poder volver a disparar, para no
    #: encadenar clips del mismo avion.
    trigger_cooldown_seconds: int = 45

    #: Al extraer fotogramas, guardar uno de cada `frame_step`.
    frame_step: int = 5
    frame_extension: str = ".png"


# ---------------------------------------------------------------------------
# Deteccion del avion
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DetectionConfig:
    """Parametros de la deteccion del avion y eleccion de backend.

    Backends disponibles:
      - ``coco``: detector preentrenado (clase ``airplane``). ES EL BACKEND POR
        DEFECTO desde el 28/11/2026, por la medida que hay debajo.
      - ``classic``: segmentacion propia por color y morfologia. Se conserva
        como LINEA BASE medida para comparar en el informe, y sigue siendo el
        unico que funciona sin el extra `dl`.

    POR QUE CAMBIO EL DEFECTO. Comparados sobre los mismos 16 fotogramas de los
    clips (ver `scripts/compare_detectors.py`): `classic` acierta en unos 5,
    deja 5 parciales y pone 6 cajas sobre el terminal, el mar o el horizonte;
    `coco` acierta en 15 de 16 y no se inventa nada en el fotograma sin avion.
    La diferencia no es de ajuste: `classic` busca el avion como un agujero en
    la region de cielo y en estos clips la mayoria estan en tierra, donde no
    hay tal agujero.

    CONSECUENCIA: el sistema deja de funcionar con el entorno base pelado. Hay
    que instalar el extra con `pip install -e ".[dl]"`.
    """

    backend: str = "coco"
    #: Backends reconocidos por la fabrica.
    available_backends: Tuple[str, ...] = ("classic", "coco")

    # --- Rotulos fijos del stream --------------------------------------------
    #: Zonas (x, y, ancho, alto) que el directo tapa siempre con sus rotulos, a
    #: 1920x1080. Hay que taparlas ANTES de detectar: la de arriba a la derecha
    #: es la ficha de Flightradar24 e incluye una FOTO DE UN AVION, con la que
    #: cualquier detector se dispara antes que con el avion de la pista.
    overlay_regions: Tuple[Tuple[int, int, int, int], ...] = (
        (0, 0, 380, 120),        # datos del aeropuerto, arriba a la izquierda
        (1340, 0, 580, 225),     # ficha del vuelo, arriba a la derecha
        (0, 915, 185, 165),      # logo de WingCam, abajo a la izquierda
    )

    # --- Backend classic -----------------------------------------------------
    #: Rangos HSV del cielo. El avion NO se busca restando el cielo: debajo del
    #: cielo esta medio aeropuerto. Se busca como un AGUJERO dentro de la
    #: region de cielo (ver detection/classic.py).
    #:
    #: Hacen falta DOS rangos, igual que el rojo de las tarjetas pero por otro
    #: motivo: el cielo de Lanzarote es unas veces blanco lechoso de calima
    #: (saturacion muy baja, cualquier tono) y otras azul franco (saturacion
    #: alta, tono acotado). Un solo rango deja fuera uno de los dos casos.
    sky_hsv_ranges: Tuple[HsvRange, ...] = (
        ((0, 0, 110), (179, 95, 255)),      # blanco lechoso, calima
        ((85, 40, 90), (135, 255, 255)),    # azul
    )
    #: Lado del elemento que cierra la region de cielo, como FRACCION del alto
    #: de la imagen con la que se trabaja. Tiene que ser mayor que el alto del
    #: avion para que su silueta se rellene y aparezca como agujero. Se da en
    #: fraccion y no en pixeles porque con el zoom puesto un avion ocupa buena
    #: parte del encuadre: con un valor fijo de 61 px los aviones grandes, que
    #: son justo los mas utiles, se escapaban sin detectar.
    sky_close_fraction: float = 0.28
    #: Factor por el que se reduce la imagen antes del cierre morfologico. El
    #: cierre con un kernel grande es caro y la silueta del avion sobrevive de
    #: sobra a la reduccion.
    work_scale: float = 0.5
    #: Area minima y maxima del contorno del avion, en pixeles, a 1920x1080.
    #: Medido sobre los clips: un avion con el zoom puesto ronda los 50.000 px
    #: y uno lejano en la pista baja a unos 2.000. Por debajo son postes,
    #: senales y jirones de nube.
    min_area: float = 1800.0
    max_area: float = 400000.0
    morph_kernel_size: Tuple[int, int] = (5, 5)
    morph_open_iterations: int = 1
    morph_close_iterations: int = 3
    #: Relacion de aspecto admisible de la caja del avion (ancho/alto). De
    #: frente es casi cuadrado y de lado muy apaisado, de ahi el rango amplio;
    #: lo que descarta es lo alargado en VERTICAL, que son postes y antenas.
    min_aspect_ratio: float = 0.7
    max_aspect_ratio: float = 8.0

    # --- Backend coco (OPCIONAL) ---------------------------------------------
    #: Convencion de indices de clase de COCO que usa el detector elegido. Hay
    #: DOS y NO coinciden:
    #:   - "contiguous80": las 80 clases contiguas con las que trabajan YOLO y
    #:     ultralytics. Ahi `airplane` es la 4.
    #:   - "paper91": los ids originales del dataset COCO, que son los que
    #:     devuelven los modelos preentrenados de torchvision. Ahi `airplane`
    #:     es la 5.
    #: Confundirlas NO da ningun error: el detector devuelve otra clase
    #: (motocicletas en vez de aviones) y el fallo se manifiesta como "el
    #: detector no funciona". Al elegir modelo hay que fijar esto primero.
    #: El backend implementado usa los modelos preentrenados de torchvision,
    #: que devuelven los ids ORIGINALES de COCO: ahi `airplane` es la 5.
    coco_label_convention: str = "paper91"
    #: Indice de la clase `airplane` segun `coco_label_convention`. El test
    #: `test_coco_class_id_matches_its_convention` comprueba que son coherentes.
    coco_airplane_class_id: int = 5
    coco_confidence_threshold: float = 0.5
    #: Constructor de torchvision.models.detection que se usa. El resnet50 v2
    #: es el mas preciso de la familia y con GPU va de sobra; en CPU conviene
    #: bajar a "fasterrcnn_mobilenet_v3_large_fpn", que es mucho mas rapido a
    #: cambio de perder precision con los aviones pequenos.
    coco_model: str = "fasterrcnn_resnet50_fpn_v2"
    #: Usar la GPU si hay una disponible. En CPU el modelo tarda del orden de
    #: veinte veces mas, que con miles de fotogramas son horas en vez de
    #: minutos.
    coco_use_gpu: bool = True
    #: Ruta a unos pesos propios. Vacia: se usan los preentrenados.
    coco_weights_path: str = ""


# ---------------------------------------------------------------------------
# Seguimiento
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrackingConfig:
    """Parametros del seguimiento entre detecciones.

    La camara del aeropuerto gira y hace zoom, asi que NO se usa sustraccion de
    fondo: se detecta cada K fotogramas y entre detecciones se sigue al avion.

    Backends disponibles:
      - ``lk``: flujo optico de Lucas-Kanade sobre puntos Shi-Tomasi dentro de
        la caja (Practica 5).
      - ``meanshift``: meanShift sobre el histograma de tono (Practica 5).
    """

    backend: str = "lk"
    available_backends: Tuple[str, ...] = ("lk", "meanshift")
    #: K: cada cuantos fotogramas se vuelve a detectar en vez de seguir.
    detect_every_k_frames: int = 15
    #: Fotogramas seguidos sin seguimiento valido antes de forzar una deteccion.
    max_frames_lost: int = 10
    #: Solape minimo (IoU) para considerar que una deteccion nueva es el MISMO
    #: avion que se venia siguiendo. Es lo que evita que el sistema salte de un
    #: avion a otro cada K fotogramas cuando hay varios en el apron, que seria
    #: peor que no detectar.
    min_track_iou: float = 0.3

    # --- Shi-Tomasi (cv2.goodFeaturesToTrack) --------------------------------
    max_corners: int = 100
    quality_level: float = 0.3
    min_distance: float = 7.0
    corner_block_size: int = 7

    # --- Lucas-Kanade (cv2.calcOpticalFlowPyrLK) -----------------------------
    lk_window_size: Tuple[int, int] = (15, 15)
    lk_max_level: int = 2
    lk_max_iter: int = 10
    lk_epsilon: float = 0.03
    #: Puntos validos minimos para dar el seguimiento por bueno.
    min_tracked_points: int = 6
    #: Limites del cambio de escala por fotograma. La camara del aeropuerto
    #: hace zoom, asi que la caja tiene que poder crecer y encoger; pero un
    #: salto brusco en un solo fotograma significa que los puntos se han ido al
    #: fondo, no que el avion se haya acercado de golpe.
    min_scale_step: float = 0.92
    max_scale_step: float = 1.08

    # --- meanShift -----------------------------------------------------------
    #: Numero de bins del histograma de tono.
    hist_bins: int = 16
    meanshift_max_iter: int = 10
    meanshift_epsilon: float = 1.0


# ---------------------------------------------------------------------------
# Clasificacion frente/espaldas -> llegada/salida
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClassificationConfig:
    """Parametros de la clasificacion de orientacion y de la logica llegada/salida.

    Backends disponibles:
      - ``bow``: bolsa de palabras SIFT + K-means + SVM (Practica 5, apartado A).
        ES LA LINEA BASE y el backend por defecto.
      - ``cnn``: CNN propia. OPCIONAL. El profesor ha aprobado el uso de deep
        learning, pero el proyecto sigue siendo de vision por ordenador
        tradicional: la CNN es la alternativa con la que comparar en el
        informe, y `bow` sigue siendo la linea base.
    """

    backend: str = "bow"
    available_backends: Tuple[str, ...] = ("bow", "cnn")
    #: Etiquetas de orientacion: el avion viene hacia camara (`front`), se
    #: aleja (`back`) o se ve de perfil (`unclear`).
    #:
    #: `unclear` ES UNA CLASE DE PLENO DERECHO DESDE EL 29/11/2026, no un cajon
    #: de sastre. Con solo dos clases el clasificador no tiene forma de
    #: abstenerse: ve un avion rodando de perfil, que no es ni lo uno ni lo
    #: otro, y tiene que elegir. Se vio en un clip real, donde el sistema dijo
    #: "llegada" de una salida con mucha seguridad. Como un tercio de los clips
    #: son de perfil, el fallo no es raro. Con la tercera clase, `infer_phase`
    #: devuelve UNKNOWN y `PhaseDecider` no se pronuncia, que es lo correcto.
    class_names: Tuple[str, ...] = ("front", "back", "unclear")

    # --- Backend bow ---------------------------------------------------------
    #: Numero de palabras visuales del vocabulario (clusters de K-means).
    vocabulary_size: int = 200
    #: Tamano al que se reescala el recorte del avion antes de extraer SIFT.
    patch_size: Tuple[int, int] = (128, 128)
    #: Margen que se anade alrededor de la caja al recortar, en fraccion del
    #: lado. Esta en 0 a proposito: en marcha el clasificador recibe la caja
    #: del seguidor tal cual, asi que entrenar con margen seria entrenarlo
    #: sobre recortes distintos de los que va a ver. Si se cambia, hay que
    #: cambiarlo para el entrenamiento Y para la ejecucion a la vez.
    crop_margin: float = 0.0
    #: Descriptores como mucho que entran en el K-means del vocabulario. Un
    #: SIFT por recorte da del orden de cien descriptores y hay ochocientos y
    #: pico recortes de entrenamiento, asi que agruparlos todos tarda mucho sin
    #: mejorar el vocabulario. La muestra se toma con `random_state`.
    vocabulary_max_descriptors: int = 100_000
    #: Veces que K-means se reinicia con centroides distintos y se queda con el
    #: mejor reparto.
    kmeans_restarts: int = 10
    svm_kernel: str = "rbf"
    svm_c: float = 1.0
    svm_gamma: str = "scale"
    #: PESO DE LAS CLASES. El etiquetado real son 75 clips de frente y 27 de
    #: espaldas, asi que decir siempre "de frente" ya acierta el 73,5 % y, sin
    #: pesar las clases, el SVM aprende exactamente eso. Con "balanced" cada
    #: clase pesa al reves de lo que abunda. None lo desactiva, para poder
    #: medir en el informe cuanto cambia.
    svm_class_weight: Optional[str] = "balanced"
    random_state: int = 42
    vocabulary_filename: str = "bow_vocabulary.npz"
    classifier_filename: str = "bow_svm.joblib"

    # --- Backend cnn (OPCIONAL) ----------------------------------------------
    cnn_input_size: Tuple[int, int] = (128, 128)
    cnn_weights_filename: str = "cnn_orientation.weights"
    cnn_batch_size: int = 32
    cnn_epochs: int = 20
    cnn_learning_rate: float = 1e-3

    # --- Etiquetado manual ---------------------------------------------------
    #: POR QUE SE ETIQUETA A MANO. La orientacion frente/espaldas no esta en
    #: ADS-B y no hay forma de deducirla de el: ADS-B da el movimiento
    #: (llegada o salida), que es otra cosa. Y ni siquiera el movimiento se
    #: puede copiar, porque ADS-B apunta el despegue o el aterrizaje mientras
    #: que el avion se ve rodando bastantes minutos antes o despues. Medido
    #: sobre los 191 clips: en una ventana de +-5 min hay 3,5 vuelos distintos
    #: de media y en el 67 % de los clips hay llegadas Y salidas a la vez.
    annotations_filename: str = "orientation.csv"
    #: Tecla de cada etiqueta en `scripts/label_orientation.py`.
    labelling_keys: Dict[str, str] = field(
        default_factory=lambda: {
            "f": "front",
            "e": "back",
            "d": "unclear",
            "x": "no_plane",
        }
    )
    #: --- Anotacion de MOVIMIENTO, para contrastar la tabla de pista --------
    #:
    #: NO ES LA ETIQUETA DEL CLASIFICADOR Y NO SE USA PARA ENTRENAR. El
    #: clasificador predice ORIENTACION (frente/espaldas); esto es otra cosa:
    #: si el avion aterriza o despega. Sirve para una sola pregunta, que es la
    #: unica del alcance base que sigue sin medirse: si la tabla
    #: orientacion x cabecera de `arrival_departure.PHASE_TABLE` acierta.
    #:
    #: Se anota a mano por lo mismo que la orientacion: ADS-B apunta la hora
    #: del despegue o del aterrizaje, y el avion se ve rodando minutos antes o
    #: despues, asi que cruzarlo por tiempo no resuelve (3,5 vuelos de media en
    #: +-5 min y el 67 % de los clips con llegadas Y salidas).
    movement_annotations_filename: str = "movement.csv"
    #: Tecla de cada etiqueta en `scripts/label_movement.py`. "taxiing" es
    #: imprescindible: en muchos clips el avion solo rueda y no se puede saber
    #: que iba a hacer, y forzar una respuesta ahi inventaria datos.
    movement_keys: Dict[str, str] = field(
        default_factory=lambda: {
            "a": "landing",
            "d": "takeoff",
            "r": "taxiing",
            "x": "no_plane",
        }
    )
    #: Etiquetas de movimiento que no sirven para contrastar la tabla.
    movement_excluded: Tuple[str, ...] = ("taxiing", "no_plane")
    #: Clips de cada orientacion que hacen falta para dar un veredicto. Con
    #: menos, el contraste no concluye y se dice asi en vez de dar un numero
    #: que no se sostiene.
    min_clips_per_orientation: int = 10

    #: Etiquetas que NO entran en el dataset: el clip se guarda etiquetado para
    #: no volver a mirarlo, pero se queda fuera del entrenamiento. Solo queda
    #: fuera el clip sin avion, que no ensena nada; el de perfil SI entra,
    #: como tercera clase (ver `class_names`).
    excluded_labels: Tuple[str, ...] = ("no_plane",)
    #: Rejilla del mosaico de revision y altura de cada casilla, en pixeles.
    review_columns: int = 4
    review_tile_height: int = 270

    # --- Division del dataset ------------------------------------------------
    #: La division SIEMPRE es por clips completos, nunca por fotogramas: dos
    #: fotogramas del mismo clip son casi identicos y contaminarian la validacion.
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)
    split_by: str = "clip"
    #: Pliegues de la validacion cruzada (`scripts/cross_validate.py`).
    #:
    #: POR QUE SE MIDE TAMBIEN ASI. Una sola division deja el numero del
    #: informe colgando de que clips cayeron en test: son 26 clips y solo 4 de
    #: la clase minoritaria, asi que mover uno de sitio cambia su acierto 25
    #: puntos. Con la validacion cruzada cada clip se mide una vez y el numero
    #: sale de los 165, con su desviacion entre pliegues al lado. El tope son
    #: los clips de la clase minoritaria: con menos clips que pliegues, algun
    #: pliegue se quedaria sin ella.
    cv_folds: int = 5

    # --- Logica llegada/salida -----------------------------------------------
    #: Sentido de uso de la pista, que junto a frente/espaldas decide si el
    #: avion aterriza o despega. Pista 03/21 de GCRR.
    runway_in_use: str = "03"
    available_runways: Tuple[str, ...] = ("03", "21")
    #: Votos minimos antes de pronunciarse sobre llegada o salida. Vota cada
    #: fotograma en el que hay avion que clasificar, incluidos los de perfil,
    #: que votan por NO pronunciarse; los fotogramas sin avion no votan. El
    #: veredicto es el mas votado, no una racha de fotogramas seguidos: la
    #: racha resulto ser un detector de tramos afortunados (ver `PhaseDecider`).
    decision_frames: int = 10
    #: Ventaja minima del lider sobre el segundo, en fraccion de los votos,
    #: para pronunciarse.
    #:
    #: SU PAPEL ES LA ESTABILIDAD, NO EL ACIERTO. Sin ella, en un clip reñido
    #: el lider cambia con cada voto nuevo y la decision se pone a parpadear:
    #: se vio en un clip de perfil que quedaba 186 votos a 185. Con un 10 % de
    #: ventaja exigida, en esos casos el sistema simplemente no se pronuncia.
    #: No esperes que mejore la precision: medido el 29/11/2026, el nivel de
    #: acuerdo no distingue los aciertos de los fallos. Con 0 se recupera el
    #: comportamiento de mayoria simple.
    decision_margin: float = 0.1


# ---------------------------------------------------------------------------
# Identificacion del vuelo (OpenSky Network)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IdentificationConfig:
    """Parametros de la identificacion del vuelo.

    FUENTES DE DATOS. Hay dos caminos y el primario NO es OpenSky:

    - **ADS-B (primario)**: `adsb.lol` y `adsb.fi` dan los aviones que hay ahora
      mismo alrededor del aeropuerto, y `adsbdb.com` da modelo, matricula,
      aerolinea y ruta. No necesitan credenciales y responden AL MOMENTO.
    - **OpenSky (secundario)**: sus consultas de llegadas y salidas por
      aeropuerto solo estan disponibles AL DIA SIGUIENTE, asi que no sirven
      para rellenar la ficha mientras se graba. Se conserva porque permite
      confirmar a posteriori lo deducido y porque su cobertura es distinta.
    """

    #: Codigos del aeropuerto de Lanzarote.
    airport_icao: str = "GCRR"
    airport_iata: str = "ACE"
    #: Nombre que se muestra en la ficha cuando el otro extremo de la ruta es ACE.
    airport_label: str = "ACE (Lanzarote Island)"
    #: Centro de la busqueda de aviones: cabecera del aeropuerto.
    airport_lat: float = 28.945
    airport_lon: float = -13.605
    #: Recuadro geografico para OpenSky: (lat_min, lat_max, lon_min, lon_max).
    bbox: Tuple[float, float, float, float] = (28.85, 29.05, -13.70, -13.50)

    # --- Fuente primaria: ADS-B ----------------------------------------------
    #: Fuentes de aviones en vivo, en orden. Se prueba la siguiente si una falla.
    adsb_sources: Tuple[str, ...] = (
        "https://api.adsb.lol/v2",
        "https://opendata.adsb.fi/api/v2",
    )
    #: Base de datos de aeronaves y rutas.
    adsbdb_url: str = "https://api.adsbdb.com/v0"
    #: Radio de busqueda alrededor del aeropuerto, en millas nauticas.
    search_radius_nm: int = 3
    request_timeout_seconds: float = 15.0

    # --- Fuente secundaria: OpenSky ------------------------------------------
    opensky_base_url: str = "https://opensky-network.org/api"
    #: Endpoint del token OAuth2. OpenSky usa `client_credentials`: NO es
    #: usuario y contrasena.
    opensky_token_url: str = (
        "https://auth.opensky-network.org/auth/realms/opensky-network"
        "/protocol/openid-connect/token"
    )
    #: Nombres de las variables de entorno con las credenciales. NUNCA el valor.
    client_id_env_var: str = "OPENSKY_CLIENT_ID"
    client_secret_env_var: str = "OPENSKY_CLIENT_SECRET"
    #: Margen de seguridad con el que se renueva el token antes de caducar.
    token_refresh_margin_seconds: float = 60.0

    # --- Deteccion de movimiento en la pista ---------------------------------
    #: Altura por encima de la cual se considera un vuelo de paso, en pies.
    max_altitude_ft: int = 5000
    #: Altura por debajo de la cual se considera que el avion esta en tierra.
    #: Hace falta porque no todos los aviones emiten el indicador "ground".
    ground_altitude_ft: int = 100
    #: Velocidad respecto al suelo minima, en nudos, para no considerar que un
    #: avion en tierra esta aparcado o rodando despacio.
    min_ground_speed_kt: int = 30
    #: Distancia maxima al eje de la pista para contar como "en pista", en metros.
    runway_margin_m: int = 75
    #: Velocidad vertical minima, en pies por minuto, para deducir si sube o baja.
    min_vertical_rate_fpm: int = 300
    #: Umbrales de la pista 03/21 de GCRR, como ((lat, lon) de la 03,
    #: (lat, lon) de la 21). Salen de `runways.csv` de OurAirports, la misma
    #: fuente que `assets/data/airports.csv`: fila `airport_ident = GCRR`,
    #: columnas `le_*` para la 03 y `he_*` para la 21.
    #:
    #: COMPROBADO: la distancia entre los dos puntos sale 2.409 m y la pista
    #: mide 7.874 ft = 2.400 m, y su punto medio cae a 54 m del centro del
    #: aeropuerto que ya habia configurado. Si alguien los cambia y esas dos
    #: cuentas dejan de cuadrar, es que se han metido mal.
    #:
    #: Con esto, `is_on_runway` mide la distancia real al eje. Mientras estuvo
    #: en None, un avion en tierra solo contaba como "en pista" si iba a mas de
    #: `min_ground_speed_kt` (30 nudos), lo que dejaba fuera a los que esperan
    #: PARADOS en cabecera, que son justo salidas a punto de despegar.
    runway_endpoints: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = (
        (28.935801, -13.6108),
        (28.955099, -13.5996),
    )

    # --- Ritmo del seguimiento en vivo ---------------------------------------
    #: Segundos entre consultas de la zona del aeropuerto.
    #: Fichero donde se apunta QUE aviones habia en cada sondeo.
    #:
    #: POR QUE SE APUNTA, MEDIDO EL 30/11/2026. Cruzar el clip con la hora del
    #: despegue o del aterrizaje falla, porque el avion se ve rodando cinco o
    #: diez minutos antes: contrastado con el rotulo del propio directo, la
    #: ficha acertaba en 6 de 10 clips, y en 3 de los 4 fallos el vuelo
    #: correcto NO estaba registrado (sus rotulos lo daban a 0 kts, 1 kt y
    #: 29 km/h). Guardando posiciones se puede preguntar otra cosa: quien
    #: estaba en la pista a esta hora y moviendose.
    presence_filename: str = "presence.jsonl"
    #: Nudos a partir de los cuales se considera que un avion SE MUEVE, en vez
    #: de estar aparcado. Es mucho mas bajo que `min_ground_speed_kt` (30), que
    #: mide otra cosa: si esta operando en la pista. Un avion que rueda al
    #: muelle va a 5 o 10 nudos y sigue siendo el que la camara persigue.
    moving_ground_speed_kt: int = 3
    poll_seconds: int = 10
    #: Segundos entre consultas de un avion que ya ha despegado.
    follow_poll_seconds: int = 60
    #: Segundos tras los cuales se deja de seguir una salida.
    max_follow_seconds: int = 4 * 3600
    #: Segundos sin ver un avion para empezar su historial de cero.
    history_reset_seconds: int = 1800
    #: Segundos sin ver un avion para darlo por perdido.
    lost_after_seconds: int = 60
    #: Si se pierde por debajo de esta altura bajando, se da por aterrizado.
    lost_below_ft: int = 1000
    #: Altura por debajo de la cual se supone que una salida perdida ha
    #: aterrizado cerca de su ultima posicion conocida.
    landed_below_ft: int = 3000

    # --- Ficha ---------------------------------------------------------------
    #: Campos FIJOS que se muestran en la ficha. NO se muestran altura,
    #: velocidad ni posicion: el enunciado solo admite datos fijos del avion.
    card_fields: Tuple[str, ...] = (
        "movement",
        "callsign",
        "airline",
        "origin",
        "destination",
        "event_time",
        "aircraft_model",
        "registration",
    )
    #: Etiqueta en espanol de cada campo de la ficha, para mostrarla.
    card_labels: Dict[str, str] = field(
        default_factory=lambda: {
            "movement": "Llegada o salida",
            "callsign": "Indicativo",
            "airline": "Aerolinea",
            "origin": "Origen",
            "destination": "Destino",
            "event_time": "Hora",
            "aircraft_model": "Modelo",
            "registration": "Matricula",
        }
    )
    #: Texto con el que se rellena un campo desconocido.
    unknown_value: str = "-"
    #: Formato de la hora del evento que se muestra en la ficha.
    event_time_format: str = "%d/%m/%Y %H:%M UTC"


# ---------------------------------------------------------------------------
# Visualizacion
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VisualizationConfig:
    """Parametros del dibujo de cajas, ficha de datos y FPS incrustado."""

    #: Colores BGR (OpenCV trabaja en BGR, no en RGB).
    box_color: Tuple[int, int, int] = (0, 255, 0)
    box_thickness: int = 2
    text_color: Tuple[int, int, int] = (255, 255, 255)
    card_background_color: Tuple[int, int, int] = (0, 0, 0)
    #: Opacidad del fondo de la ficha, de 0 (transparente) a 1 (opaco). Con
    #: 0.6 el fondo del directo se transparentaba lo bastante como para que sus
    #: rotulos y los de la ficha se mezclaran y no se leyera ninguno.
    card_alpha: float = 0.78
    card_margin: int = 12
    card_width: int = 320
    card_line_height: int = 24
    font_scale: float = 0.6
    font_thickness: int = 1
    #: DONDE SE PONEN LA FICHA Y EL FPS, Y POR QUE. El directo de Flightradar24
    #: trae sus propios rotulos fijos, que no se pueden quitar y tapan tres de
    #: las cuatro esquinas: el parte meteorologico arriba a la izquierda, su
    #: propia ficha del vuelo arriba a la derecha y el logo WING CAM abajo a la
    #: izquierda (son las mismas regiones que `DetectionConfig.overlay_regions`
    #: enmascara para detectar). La unica esquina libre es la de abajo a la
    #: derecha, y ahi va la ficha.
    card_anchor: str = "bottom-right"
    #: Al FPS le toca entonces la esquina inferior izquierda, con un margen en
    #: x que deja atras el logo WING CAM (185 px de ancho).
    fps_position: str = "bottom-left"
    #: Margen (x, y) del FPS respecto a su esquina, en pixeles.
    fps_margin: Tuple[int, int] = (200, 16)
    #: Fotogramas de la media movil del contador de FPS.
    fps_window: int = 30
    #: Ancho maximo con el que se MUESTRA el video en la ventana. El proceso
    #: sigue usando el fotograma entero: esto solo abarata el `cv2.imshow`,
    #: que con 1920x1080 cuesta bastante y no aporta nada en una ventana de
    #: 1280.
    display_max_width: int = 1280
    #: El video de entrega debe llevar el FPS incrustado.
    draw_fps: bool = True


# ---------------------------------------------------------------------------
# Depuracion: secuencia de transformacion para el informe
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DebugConfig:
    """Control del registro de imagenes intermedias de cada pipeline.

    El enunciado exige en el informe una figura con TODAS las transformaciones
    de la imagen. Con `enabled=True` cada pipeline guarda sus pasos intermedios
    en ``results/<modulo>/``.
    """

    enabled: bool = False
    output_root: Path = PROJECT_ROOT / "results"
    image_extension: str = ".png"
    #: Guardar tambien un mosaico con todos los pasos en una sola figura.
    save_mosaic: bool = True
    mosaic_columns: int = 3
    #: Altura a la que se reescala cada paso dentro del mosaico, en pixeles.
    mosaic_tile_height: int = 240
    #: Nivel de logging del proyecto: "DEBUG", "INFO", "WARNING", "ERROR".
    log_level: str = "INFO"


# ---------------------------------------------------------------------------
# Ampliacion: funcionamiento en directo
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LiveConfig:
    """Parametros del funcionamiento en directo (AMPLIACION, no alcance base).

    El codigo de la ampliacion vive aparte, en
    :mod:`lanzarote_tracker.extensions.live`, y no se mezcla con el sistema
    base. Sus PARAMETROS si estan aqui, con todos los demas, porque la regla de
    no repartir valores magicos por el codigo vale igual para las ampliaciones.
    Nada del alcance base lee esta dataclass.
    """

    # --- Lectura del stream --------------------------------------------------
    #: Segundos sin recibir un fotograma nuevo tras los que se da el stream por
    #: cortado y se reconecta. El directo entrega unos 30 fotogramas por
    #: segundo, asi que varios segundos de silencio ya son una caida.
    stale_after_seconds: float = 8.0
    #: Reconexiones seguidas que se intentan antes de rendirse.
    reconnect_attempts: int = 5
    #: Espera inicial entre reconexiones, que se va doblando.
    reconnect_backoff_seconds: float = 2.0
    #: Tope de esa espera, para no acabar esperando minutos.
    max_backoff_seconds: float = 30.0
    # --- Colchon de reproduccion ---------------------------------------------
    #: Segundos que se va POR DETRAS del ultimo fotograma recibido.
    #:
    #: POR QUE SE RETRASA A PROPOSITO, MEDIDO EL 29/11/2026. YouTube no entrega
    #: el directo de forma continua, sino a RAFAGAS: el 99 % de las lecturas
    #: vuelven en menos de 5 ms --se esta vaciando un segmento ya descargado--
    #: y trece de ellas, en un minuto, tardan mas de 100 ms y suman 52 de los
    #: 60 segundos. Llegan unos 300 fotogramas de golpe y luego no hay nada
    #: durante unos 4,6 s.
    #:
    #: Enseñando los fotogramas segun llegan, eso se ve como lo que es: un
    #: tiron de camara lenta y despues un salto. Guardando unos segundos y
    #: reproduciendo con ese retraso, los huecos entre rafagas se rellenan con
    #: lo que ya hay guardado y la imagen va seguida. Es lo que hace cualquier
    #: reproductor de video por internet, y por eso todos van con retraso.
    #:
    #: SEIS Y NO CUATRO, medido el 29/11/2026: el hueco mas largo entre
    #: rafagas fue de 4,6 s, y con 4 s de colchon una pasada se quedo seca
    #: --cayo a 0,6 s y el video dio un salto de 5,6 s--. Seis cubre el peor
    #: caso medido con margen.
    #:
    #: Cuesta memoria en proporcion: `(display_delay_seconds + 1) * buffer_fps`
    #: fotogramas, que a 720p son 2,8 MB cada uno. Con 6 s y 12 fps son unos
    #: 230 MB.
    display_delay_seconds: float = 6.0
    #: Fotogramas por segundo que se guardan del directo. El resto se descarta
    #: SIN descomprimir --con `grab()` en vez de `read()`--, asi que ademas de
    #: memoria ahorra CPU del hilo lector.
    #:
    #: No tiene sentido guardar mas de los que se pueden procesar: medido, el
    #: sistema entero va a unos 11 por segundo con todo encendido.
    buffer_fps: float = 12.0
    #: Segundos de tiempo DEL STREAM que pueden faltar entre dos fotogramas
    #: guardados antes de dar por rota la continuidad y volver a sincronizar.
    #: Pasa al reconectar y al arrancar.
    resync_gap_seconds: float = 2.0

    #: Segundos que el bucle principal espera a que entre un fotograma nuevo.
    #:
    #: SE ESPERA, NO SE SONDEA. La primera version daba vueltas con
    #: `time.sleep(0.005)`, y en Windows la resolucion del temporizador hace
    #: que eso duerma unos 15 ms: medido el 29/11/2026, el bucle se iba 210 ms
    #: por fotograma esperando, mas que todo el trabajo junto, y era PEOR
    #: cuanto mas rapido fuera el proceso, porque llegaba antes a sondear.
    #: Ahora el hilo lector avisa y el bucle despierta en cuanto hay fotograma;
    #: este plazo solo sirve para volver a mirar si el stream se ha cortado.
    frame_wait_seconds: float = 0.5

    # --- Episodios -----------------------------------------------------------
    #: Fotogramas SEGUIDOS sin avion que cierran un episodio.
    #:
    #: QUE ES UN EPISODIO Y POR QUE HACE FALTA. Sobre un clip, los votos de
    #: `PhaseDecider` se acumulan de principio a fin y el clip entero es un
    #: avion. En directo no hay final: si los votos se acumularan siempre, los
    #: de un easyJet que acaba de salir se sumarian a los del Ryanair que
    #: aterriza despues y la fase seria una mezcla sin sentido. Un episodio es
    #: el equivalente en vivo de un clip: empieza cuando aparece un avion y
    #: acaba cuando deja de verse durante este rato. Al cerrarse se reinician
    #: los votos y la ficha.
    #:
    #: A unos 30 fotogramas por segundo, 45 son segundo y medio: suficiente
    #: para no cortar el episodio porque el seguimiento parpadee, y poco para
    #: no juntar dos aviones distintos.
    episode_gap_frames: int = 45
    #: Fotogramas con avion que debe tener un episodio para que se le haga caso.
    #: Uno de dos fotogramas es casi siempre una deteccion suelta y falsa.
    min_episode_frames: int = 15

    # --- Aviones parados -----------------------------------------------------
    #: COMO SE DISTINGUE UN AVION QUE OPERA DE UNO APARCADO, Y POR QUE ASI.
    #:
    #: El primer intento fue mirar si la caja se movia en la imagen. Funciono
    #: con el avion aparcado en el muelle y fallo con el que rodaba: medido el
    #: 29/11/2026 sobre el directo, un Jet2 rodando a 50 km/h salio marcado
    #: como "parado". El motivo es que **la camara de Flightradar24 SIGUE al
    #: avion**: cuando lo sigue, el avion se queda quieto en el centro de la
    #: imagen y lo que se mueve es el fondo. Con una camara asi, mirar el
    #: movimiento de la caja da la respuesta al reves.
    #:
    #: Lo que de verdad distingue las dos cosas es el movimiento RELATIVO entre
    #: el avion y el fondo, y se mide con flujo optico de Lucas-Kanade
    #: (Practica 5): puntos de Shi-Tomasi dentro de la caja y fuera de ella, se
    #: siguen de un fotograma al siguiente y se compara el desplazamiento
    #: mediano de cada grupo. Los cuatro casos salen bien:
    #:
    #:   - camara quieta y avion quieto: los dos se mueven 0, no opera;
    #:   - camara quieta y avion rodando: solo se mueve el de dentro, opera;
    #:   - camara girando sobre un avion aparcado: dentro y fuera se mueven
    #:     IGUAL, no opera;
    #:   - camara siguiendo a un avion: el de dentro quieto y el fondo
    #:     pasando, opera.
    #:
    #: Esto es una version local y barata de la ampliacion 2 (compensacion del
    #: movimiento de camara), limitada a responder una sola pregunta. La
    #: ampliacion 2 entera, con homografia para todo el pipeline, sigue sin
    #: hacerse.
    #: Fotogramas sobre los que se acumula la medida.
    motion_window_frames: int = 20
    #: Medidas minimas antes de poder afirmar que un avion opera. Para decir lo
    #: contrario se exige la ventana entera: un avion puede pararse un momento
    #: en la pista sin estar aparcado.
    motion_min_frames: int = 5
    #: Ancho al que se reescala el fotograma para el flujo optico. A 1920 el
    #: calculo no aporta precision y cuesta el triple.
    motion_scale_width: int = 640
    #: Puntos de Shi-Tomasi minimos dentro y fuera de la caja para fiarse de la
    #: medida. Con menos, la mediana la decide el ruido.
    motion_min_points: int = 8
    #: Desplazamiento relativo minimo entre el avion y el fondo, en pixeles POR
    #: SEGUNDO y a `motion_scale_width`.
    #:
    #: POR SEGUNDO Y NO POR FOTOGRAMA. La primera version lo media por
    #: fotograma procesado, y entonces su significado dependia del ritmo: el
    #: mismo avion da cuatro veces mas pixeles a 5 FPS que a 19, asi que el
    #: filtro se volvia mas o menos exigente segun lo cargada que estuviera la
    #: maquina. Dividiendo por el tiempo transcurrido, el umbral mide lo que
    #: dice que mide. Como el fotograma se reescala siempre a
    #: `motion_scale_width`, tampoco depende de la resolucion del directo.
    min_relative_shift_px_per_second: float = 6.0

    # --- Fichas de vuelo en vivo ---------------------------------------------
    #: Segundos que una ficha emitida por el seguimiento ADS-B sigue valiendo.
    #: Pasados estos se descarta: un avion que opero hace diez minutos ya no es
    #: el que se esta viendo.
    card_ttl_seconds: float = 420.0
    #: Segundos entre consultas ADS-B del hilo de identificacion. Si es None se
    #: usa `IdentificationConfig.poll_seconds`.
    adsb_poll_seconds: Optional[float] = None

    # --- Lectura del directo -------------------------------------------------
    #: Altura maxima que se le pide a yt-dlp PARA EL DIRECTO.
    #:
    #: 720 Y NO 1080, MEDIDO EL 29/11/2026. El directo se emite en 1080p a 60
    #: fps, y decodificarlo entero cuesta 9,5 ms por fotograma: el hilo lector
    #: se come el 57 % de un nucleo sin parar, aunque se tire el 94 % de lo que
    #: lee. Con la CPU asi de cargada, TODAS las etapas del pipeline iban tres
    #: veces mas lentas que sobre un clip (125 ms por fotograma frente a 43).
    #: A 720p la lectura baja a 3,7 ms y el hilo al 22 %, y ademas la mitad de
    #: pixeles abarata la deteccion, el HUD, los recortes y la escritura.
    #:
    #: Esto NO cambia el sistema base: los clips se siguen grabando con
    #: `CaptureConfig.max_height` (1080), que es la resolucion con la que estan
    #: medidos el dataset y la comparacion de detectores del informe.
    stream_max_height: int = 720

    # --- Pantalla ------------------------------------------------------------
    window_name: str = "LanzaroteTracker en directo"
    window_size: Tuple[int, int] = (1280, 720)
    #: FPS con los que se escribe el video anotado del directo.
    #:
    #: EL VIDEO SE ESCRIBE CONTRA EL RELOJ, NO CONTRA LOS FOTOGRAMAS. El ritmo
    #: de proceso no es constante ni se puede saber de antemano: entre
    #: detecciones solo corre el flujo optico, y ademas el filtro de aviones
    #: parados cuesta mas cuando hay avion. Medido el 29/11/2026, una pasada
    #: empezo a 5,9 FPS y acabo a 3,3. Los dos intentos de adivinar el ritmo
    #: fallaron: midiendo los primeros fotogramas el video salio a 50,6 FPS y
    #: midiendo desde el arranque del bucle, a 1,0. Asi que no se adivina:
    #: cada fotograma anotado se repite o se descarta hasta cuadrar con el
    #: tiempo real transcurrido, y entonces el video dura lo que duro la
    #: sesion, pase lo que pase con el ritmo.
    output_fps: float = 8.0
    #: Hueco mas grande, en segundos, que se rellena repitiendo el fotograma.
    #: Un paron mayor se salta, y el video da un salto en vez de llenarse de
    #: copias. Va en SEGUNDOS y no en numero de copias a proposito: el tope en
    #: copias se quedaba corto en cuanto el detector tardaba mas de un segundo,
    #: y el video salia a la mitad de duracion sin que nada avisara.
    max_catch_up_seconds: float = 4.0
    #: Segundos entre lineas de estado en el log.
    status_every_seconds: float = 30.0


# ---------------------------------------------------------------------------
# Configuracion global
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AppConfig:
    """Agrupa la configuracion de todos los bloques del sistema."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    identification: IdentificationConfig = field(default_factory=IdentificationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    #: AMPLIACION, no alcance base: ver `LiveConfig`.
    live: LiveConfig = field(default_factory=LiveConfig)


def get_config() -> AppConfig:
    """Devuelve la configuracion por defecto del proyecto.

    Returns:
        Una instancia nueva de :class:`AppConfig` con todos los valores por
        defecto. Para variantes, usar ``dataclasses.replace`` sobre el bloque
        que se quiera cambiar::

            config = get_config()
            config = replace(config, debug=replace(config.debug, enabled=True))
    """
    return AppConfig()


def with_debug(config: AppConfig, enabled: bool = True) -> AppConfig:
    """Devuelve una copia de la configuracion con la depuracion activada o no.

    Args:
        config: Configuracion de partida.
        enabled: Si se registran las imagenes intermedias de cada pipeline.

    Returns:
        Una copia de `config` con `debug.enabled` igual a `enabled`.
    """
    return replace(config, debug=replace(config.debug, enabled=enabled))


__all__ = [
    "MAX_HUE",
    "COCO_AIRPLANE_CLASS_ID",
    "PROJECT_ROOT",
    "DEFAULT_HSV_RANGES",
    "HsvRange",
    "PathsConfig",
    "CameraConfig",
    "CalibrationConfig",
    "SecurityConfig",
    "CaptureConfig",
    "DetectionConfig",
    "TrackingConfig",
    "ClassificationConfig",
    "IdentificationConfig",
    "VisualizationConfig",
    "DebugConfig",
    "LiveConfig",
    "AppConfig",
    "get_config",
    "with_debug",
]
