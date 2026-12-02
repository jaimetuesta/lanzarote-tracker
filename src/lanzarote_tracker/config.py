"""Configuracion centralizada del proyecto.

Todos los parametros ajustables del sistema estan en este modulo, agrupados en
dataclasses por bloque funcional.

Uso tipico::

    from lanzarote_tracker.config import get_config

    config = get_config()
    n = config.security.consecutive_frames

Las dataclasses son inmutables (``frozen=True``). Para probar valores distintos
se construye una copia con :func:`dataclasses.replace`.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

# Un rango HSV es (minimo, maximo) con cada extremo en (H, S, V).
# En OpenCV el tono H va de 0 a 179.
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
    #: Recortes del avion para el clasificador. Salen del detector, para que
    #: el entrenamiento use el mismo tipo de recorte que se ve en ejecucion.
    crops: Path = PROJECT_ROOT / "data" / "crops"
    models: Path = PROJECT_ROOT / "models"
    results: Path = PROJECT_ROOT / "results"
    calibration_images: Path = PROJECT_ROOT / "calibration" / "images"
    calibration_results: Path = PROJECT_ROOT / "calibration" / "results"
    cards: Path = PROJECT_ROOT / "assets" / "cards"
    #: Datos de referencia versionados (base de aeropuertos).
    reference_data: Path = PROJECT_ROOT / "assets" / "data"
    #: Fichas de vuelo registradas durante el seguimiento en vivo.
    flight_records: Path = PROJECT_ROOT / "data" / "flights"


# ---------------------------------------------------------------------------
# Camara (webcam del usuario)
# ---------------------------------------------------------------------------
def _default_camera_backend() -> str:
    """Devuelve el backend de captura adecuado al sistema operativo.

    En Windows se usa ``cv2.CAP_DSHOW``, que abre la webcam sin el retardo de
    varios segundos del backend por defecto. En Linux y macOS, ``cv2.CAP_ANY``.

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
    #: Constante de backend de OpenCV, p. ej. "CAP_DSHOW" o "CAP_ANY".
    #: Se resuelve con `common.io_utils.open_camera`.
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

    #: Esquinas internas del tablero (columnas, filas).
    pattern_size: Tuple[int, int] = (8, 6)
    #: Lado del cuadrado del tablero, en milimetros. Solo afecta a la escala
    #: de las traslaciones, no a K ni a los coeficientes de distorsion.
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
    #: Ficheros de salida dentro de `PathsConfig.calibration_results`.
    npz_filename: str = "camera_calibration.npz"
    json_filename: str = "camera_calibration.json"


# ---------------------------------------------------------------------------
# Sistema de seguridad (desbloqueo con secuencia de tarjetas)
# ---------------------------------------------------------------------------
#: Rangos HSV por color de tarjeta, medidos con `scripts/tune_hsv.py`. El rojo
#: necesita dos rangos porque su tono esta cerca de 0 y tambien cerca de 179.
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
    #: Secuencia correcta, como pares (forma, color). Se comprueba entera al
    #: final, no tarjeta a tarjeta, para no revelar en que posicion se fallo.
    expected_sequence: Tuple[Tuple[str, str], ...] = (
        ("circle", "red"),
        ("triangle", "green"),
        ("square", "blue"),
        ("pentagon", "yellow"),
    )

    # --- Validacion temporal -------------------------------------------------
    #: N: fotogramas consecutivos con la misma lectura para dar una tarjeta por leida.
    consecutive_frames: int = 15
    #: Fotogramas consecutivos sin tarjeta que separan una lectura de la siguiente.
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
    #: Elemento estructurante de la apertura y el cierre morfologicos.
    morph_kernel_size: Tuple[int, int] = (5, 5)
    morph_open_iterations: int = 2
    morph_close_iterations: int = 2
    #: Area minima del contorno, en pixeles, para considerarlo una tarjeta.
    min_contour_area: float = 3000.0

    # --- Clasificacion de forma ----------------------------------------------
    #: Epsilon de cv2.approxPolyDP como fraccion del perimetro.
    approx_poly_epsilon_ratio: float = 0.04
    #: Circularidad C = 4*pi*A / P^2 a partir de la cual la forma es un
    #: circulo. En las tarjetas generadas: triangulo 0.566, cuadrado 0.791,
    #: pentagono 0.785 y circulo 0.897. Solo se consulta cuando el numero de
    #: vertices no es 3, 4 ni 5.
    circularity_threshold: float = 0.82
    #: Numero de vertices de approxPolyDP por forma poligonal.
    vertices_by_shape: Dict[str, int] = field(
        default_factory=lambda: {"triangle": 3, "square": 4, "pentagon": 5}
    )
    #: Tolerancia de la relacion de aspecto para distinguir cuadrado de rectangulo.
    square_aspect_tolerance: float = 0.25
    #: Corregir la distorsion antes de segmentar. Requiere calibracion.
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
    #: Formato de la marca de tiempo UTC de inicio del clip.
    timestamp_format: str = "%Y%m%dT%H%M%SZ"
    # --- Disparo por trafico real --------------------------------------------
    # Con `--when-active` solo se graba cuando ADS-B indica que hay un avion
    # operando cerca del aeropuerto.
    #: Radio de vigilancia, en millas nauticas.
    trigger_radius_nm: int = 12
    #: Altura por debajo de la cual un avion dentro del radio se considera en
    #: aproximacion o despegando.
    trigger_altitude_ft: int = 6000
    #: Segundos entre consultas a ADS-B mientras se espera.
    trigger_poll_seconds: int = 15
    #: Segundos de espera tras grabar, para no encadenar clips del mismo avion.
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
      - ``coco``: detector preentrenado en COCO (clase ``airplane``). Es el
        backend por defecto y necesita el extra ``pip install -e ".[dl]"``.
      - ``classic``: segmentacion propia por color y morfologia. Se usa como
        linea base para comparar (ver `scripts/compare_detectors.py`).
    """

    backend: str = "coco"
    #: Backends reconocidos por la fabrica.
    available_backends: Tuple[str, ...] = ("classic", "coco")

    # --- Rotulos fijos del stream --------------------------------------------
    #: Zonas (x, y, ancho, alto) a 1920x1080 que el directo tapa con sus
    #: rotulos. Se enmascaran antes de detectar: la ficha de arriba a la
    #: derecha incluye una foto de un avion que activaria el detector.
    overlay_regions: Tuple[Tuple[int, int, int, int], ...] = (
        (0, 0, 380, 120),        # datos del aeropuerto, arriba a la izquierda
        (1340, 0, 580, 225),     # ficha del vuelo, arriba a la derecha
        (0, 915, 185, 165),      # logo de WingCam, abajo a la izquierda
    )

    # --- Backend classic -----------------------------------------------------
    #: Rangos HSV del cielo. El avion se busca como un agujero dentro de la
    #: region de cielo (ver detection/classic.py). Hay dos rangos: cielo
    #: blanquecino por calima (saturacion baja) y cielo azul.
    sky_hsv_ranges: Tuple[HsvRange, ...] = (
        ((0, 0, 110), (179, 95, 255)),      # blanco lechoso, calima
        ((85, 40, 90), (135, 255, 255)),    # azul
    )
    #: Lado del elemento que cierra la region de cielo, como fraccion del alto
    #: de la imagen. Debe superar el alto del avion para que su silueta quede
    #: como agujero; se da en fraccion porque el zoom cambia mucho su tamano.
    sky_close_fraction: float = 0.28
    #: Factor de reduccion de la imagen antes del cierre morfologico, que con
    #: un kernel grande es costoso.
    work_scale: float = 0.5
    #: Area minima y maxima del contorno del avion, en pixeles, a 1920x1080.
    min_area: float = 1800.0
    max_area: float = 400000.0
    morph_kernel_size: Tuple[int, int] = (5, 5)
    morph_open_iterations: int = 1
    morph_close_iterations: int = 3
    #: Relacion de aspecto admisible de la caja (ancho/alto). Descarta objetos
    #: alargados en vertical, como postes y antenas.
    min_aspect_ratio: float = 0.7
    max_aspect_ratio: float = 8.0

    # --- Backend coco --------------------------------------------------------
    #: Convencion de indices de clase de COCO del detector:
    #:   - "contiguous80": 80 clases contiguas (YOLO, ultralytics); `airplane` es la 4.
    #:   - "paper91": ids originales de COCO, los de torchvision; `airplane` es la 5.
    coco_label_convention: str = "paper91"
    #: Indice de la clase `airplane` segun `coco_label_convention`.
    coco_airplane_class_id: int = 5
    coco_confidence_threshold: float = 0.5
    #: Modelo de torchvision.models.detection. En CPU conviene
    #: "fasterrcnn_mobilenet_v3_large_fpn", mas rapido y algo menos preciso.
    coco_model: str = "fasterrcnn_resnet50_fpn_v2"
    #: Usar la GPU si hay una disponible.
    coco_use_gpu: bool = True
    #: Ruta a unos pesos propios. Vacia: se usan los preentrenados.
    coco_weights_path: str = ""


# ---------------------------------------------------------------------------
# Seguimiento
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrackingConfig:
    """Parametros del seguimiento entre detecciones.

    La camara del aeropuerto gira y hace zoom, asi que no se usa sustraccion de
    fondo: se detecta cada K fotogramas y entre detecciones se sigue al avion.

    Backends disponibles:
      - ``lk``: flujo optico de Lucas-Kanade sobre puntos Shi-Tomasi dentro de
        la caja.
      - ``meanshift``: meanShift sobre el histograma de tono.
    """

    backend: str = "lk"
    available_backends: Tuple[str, ...] = ("lk", "meanshift")
    #: K: cada cuantos fotogramas se vuelve a detectar en vez de seguir.
    detect_every_k_frames: int = 15
    #: Fotogramas seguidos sin seguimiento valido antes de forzar una deteccion.
    max_frames_lost: int = 10
    #: Solape minimo (IoU) para considerar que una deteccion nueva es el mismo
    #: avion que se venia siguiendo, y no saltar a otro avion del apron.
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
    #: Limites del cambio de escala de la caja por fotograma. Permiten seguir
    #: el zoom de la camara pero descartan saltos bruscos, que indican que los
    #: puntos se han ido al fondo.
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
      - ``bow``: bolsa de palabras SIFT + K-means + SVM. Es el backend por
        defecto.
      - ``cnn``: CNN propia. Opcional, sin evaluar.
    """

    backend: str = "bow"
    available_backends: Tuple[str, ...] = ("bow", "cnn")
    #: Etiquetas de orientacion: el avion viene hacia la camara (`front`), se
    #: aleja (`back`) o se ve de perfil (`unclear`). La tercera clase permite
    #: al sistema no pronunciarse con los aviones de perfil.
    class_names: Tuple[str, ...] = ("front", "back", "unclear")

    # --- Backend bow ---------------------------------------------------------
    #: Numero de palabras visuales del vocabulario (clusters de K-means).
    vocabulary_size: int = 200
    #: Tamano al que se reescala el recorte del avion antes de extraer SIFT.
    patch_size: Tuple[int, int] = (128, 128)
    #: Margen alrededor de la caja al recortar, en fraccion del lado. Debe ser
    #: el mismo en entrenamiento y en ejecucion.
    crop_margin: float = 0.0
    #: Numero maximo de descriptores que entran en el K-means del vocabulario.
    #: La muestra se toma con `random_state`.
    vocabulary_max_descriptors: int = 100_000
    #: Reinicios de K-means con centroides distintos.
    kmeans_restarts: int = 10
    svm_kernel: str = "rbf"
    svm_c: float = 1.0
    svm_gamma: str = "scale"
    #: Peso de las clases del SVM. Con "balanced" se compensa el desequilibrio
    #: del dataset (75 clips de frente frente a 27 de espaldas). None lo desactiva.
    svm_class_weight: Optional[str] = "balanced"
    random_state: int = 42
    vocabulary_filename: str = "bow_vocabulary.npz"
    classifier_filename: str = "bow_svm.joblib"

    # --- Backend cnn ---------------------------------------------------------
    cnn_input_size: Tuple[int, int] = (128, 128)
    cnn_weights_filename: str = "cnn_orientation.weights"
    cnn_batch_size: int = 32
    cnn_epochs: int = 20
    cnn_learning_rate: float = 1e-3

    # --- Etiquetado manual ---------------------------------------------------
    #: Etiquetas de orientacion, una por clip, puestas a mano con
    #: `scripts/label_orientation.py`. ADS-B no da la orientacion, y su hora de
    #: despegue o aterrizaje no coincide con la del clip, en el que el avion
    #: suele verse rodando.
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
    #: Anotacion del movimiento (aterriza o despega). No se usa para entrenar:
    #: sirve para contrastar la tabla orientacion x cabecera de
    #: `arrival_departure.PHASE_TABLE` con `scripts/check_runway_table.py`.
    movement_annotations_filename: str = "movement.csv"
    #: Tecla de cada etiqueta en `scripts/label_orientation.py --movimiento`.
    #: "taxiing" marca los clips en que el avion solo rueda.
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
    #: Clips de cada orientacion necesarios para dar un veredicto sobre la tabla.
    min_clips_per_orientation: int = 10
    #: Etiquetas que no entran en el dataset (clips sin avion).
    excluded_labels: Tuple[str, ...] = ("no_plane",)
    #: Rejilla del mosaico de revision y altura de cada casilla, en pixeles.
    review_columns: int = 4
    review_tile_height: int = 270

    # --- Division del dataset ------------------------------------------------
    #: La division es por clips completos, no por fotogramas: dos fotogramas
    #: del mismo clip son casi identicos y contaminarian la validacion.
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)
    split_by: str = "clip"
    #: Pliegues de la validacion cruzada por clips
    #: (`scripts/train_classifier.py --cruzada`). Limitado por el numero de
    #: clips de la clase minoritaria.
    cv_folds: int = 5

    # --- Logica llegada/salida -----------------------------------------------
    #: Cabecera de pista en uso, que junto a frente/espaldas decide si el
    #: avion aterriza o despega. Pista 03/21 de GCRR.
    runway_in_use: str = "03"
    available_runways: Tuple[str, ...] = ("03", "21")
    #: Votos minimos antes de pronunciarse sobre llegada o salida. Vota cada
    #: fotograma con avion (los de perfil votan por no pronunciarse) y gana la
    #: etiqueta mas votada.
    decision_frames: int = 10
    #: Ventaja minima del lider sobre el segundo, en fraccion de los votos.
    #: Evita que la decision oscile en los clips muy igualados. Con 0 se usa
    #: mayoria simple.
    decision_margin: float = 0.1


# ---------------------------------------------------------------------------
# Identificacion del vuelo
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IdentificationConfig:
    """Parametros de la identificacion del vuelo.

    Fuentes de datos:

    - ADS-B (primaria): `adsb.lol` y `adsb.fi` dan los aviones que hay en cada
      momento alrededor del aeropuerto, y `adsbdb.com` da modelo, matricula,
      aerolinea y ruta. No necesitan credenciales.
    - OpenSky (secundaria): sus consultas de llegadas y salidas por aeropuerto
      solo estan disponibles al dia siguiente, asi que se usan para confirmar
      a posteriori.
    """

    #: Codigos del aeropuerto de Lanzarote.
    airport_icao: str = "GCRR"
    airport_iata: str = "ACE"
    #: Nombre que se muestra en la ficha cuando el otro extremo de la ruta es ACE.
    airport_label: str = "ACE (Lanzarote Island)"
    #: Centro de la busqueda de aviones.
    airport_lat: float = 28.945
    airport_lon: float = -13.605
    #: Recuadro geografico para OpenSky: (lat_min, lat_max, lon_min, lon_max).
    bbox: Tuple[float, float, float, float] = (28.85, 29.05, -13.70, -13.50)

    # --- Fuente primaria: ADS-B ----------------------------------------------
    #: Fuentes de aviones en vivo, en orden. Si una falla se prueba la siguiente.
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
    #: Endpoint del token OAuth2 (`client_credentials`).
    opensky_token_url: str = (
        "https://auth.opensky-network.org/auth/realms/opensky-network"
        "/protocol/openid-connect/token"
    )
    #: Variables de entorno con las credenciales.
    client_id_env_var: str = "OPENSKY_CLIENT_ID"
    client_secret_env_var: str = "OPENSKY_CLIENT_SECRET"
    #: Margen con el que se renueva el token antes de caducar, en segundos.
    token_refresh_margin_seconds: float = 60.0

    # --- Deteccion de movimiento en la pista ---------------------------------
    #: Altura por encima de la cual se considera un vuelo de paso, en pies.
    max_altitude_ft: int = 5000
    #: Altura por debajo de la cual se considera que el avion esta en tierra,
    #: para los aviones que no emiten el indicador "ground".
    ground_altitude_ft: int = 100
    #: Velocidad respecto al suelo minima, en nudos, para considerar que un
    #: avion en tierra esta operando en la pista.
    min_ground_speed_kt: int = 30
    #: Distancia maxima al eje de la pista para contar como "en pista", en metros.
    runway_margin_m: int = 75
    #: Velocidad vertical minima, en pies por minuto, para deducir si sube o baja.
    min_vertical_rate_fpm: int = 300
    #: Umbrales de la pista 03/21 de GCRR: ((lat, lon) de la 03, (lat, lon) de
    #: la 21). Fuente: `runways.csv` de OurAirports, fila GCRR. La distancia
    #: entre ambos (2.409 m) coincide con la longitud de la pista (2.400 m).
    runway_endpoints: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = (
        (28.935801, -13.6108),
        (28.955099, -13.5996),
    )

    # --- Ritmo del seguimiento en vivo ---------------------------------------
    #: Fichero donde se registran los aviones presentes en cada sondeo. Permite
    #: saber quien estaba en la pista y moviendose mientras se grababa un clip.
    presence_filename: str = "presence.jsonl"
    #: Velocidad en nudos a partir de la cual se considera que un avion se
    #: mueve (rodando incluido), en vez de estar aparcado.
    moving_ground_speed_kt: int = 3
    #: Segundos entre consultas de la zona del aeropuerto.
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
    #: Campos fijos que se muestran en la ficha. No se muestran altura,
    #: velocidad ni posicion.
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
    #: Etiqueta en espanol de cada campo de la ficha.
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
    #: Texto que se muestra cuando un campo no tiene valor.
    unknown_value: str = "-"
    #: Formato de la hora del evento que se muestra en la ficha.
    event_time_format: str = "%d/%m/%Y %H:%M UTC"


# ---------------------------------------------------------------------------
# Visualizacion
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VisualizationConfig:
    """Parametros del dibujo de cajas, ficha de datos y FPS incrustado."""

    #: Colores BGR.
    box_color: Tuple[int, int, int] = (0, 255, 0)
    box_thickness: int = 2
    text_color: Tuple[int, int, int] = (255, 255, 255)
    card_background_color: Tuple[int, int, int] = (0, 0, 0)
    #: Opacidad del fondo de la ficha, de 0 (transparente) a 1 (opaco).
    card_alpha: float = 0.78
    card_margin: int = 12
    card_width: int = 320
    card_line_height: int = 24
    font_scale: float = 0.6
    font_thickness: int = 1
    #: Posicion de la ficha. Las otras tres esquinas las ocupan los rotulos
    #: fijos del directo (los de `DetectionConfig.overlay_regions`).
    card_anchor: str = "bottom-right"
    #: Posicion del FPS.
    fps_position: str = "bottom-left"
    #: Margen (x, y) del FPS respecto a su esquina, en pixeles. El margen en x
    #: deja libre el logo WING CAM.
    fps_margin: Tuple[int, int] = (200, 16)
    #: Fotogramas de la media movil del contador de FPS.
    fps_window: int = 30
    #: Ancho maximo con el que se muestra el video en la ventana. El proceso
    #: usa el fotograma completo.
    display_max_width: int = 1280
    #: Dibujar el FPS sobre el video.
    draw_fps: bool = True


# ---------------------------------------------------------------------------
# Depuracion: secuencia de transformacion para el informe
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DebugConfig:
    """Control del registro de imagenes intermedias de cada pipeline.

    Con `enabled=True` cada pipeline guarda sus pasos intermedios en
    ``results/<modulo>/``.
    """

    enabled: bool = False
    output_root: Path = PROJECT_ROOT / "results"
    image_extension: str = ".png"
    #: Guardar tambien un mosaico con todos los pasos en una sola figura.
    save_mosaic: bool = True
    mosaic_columns: int = 3
    #: Altura de cada paso dentro del mosaico, en pixeles.
    mosaic_tile_height: int = 240
    #: Nivel de logging del proyecto: "DEBUG", "INFO", "WARNING", "ERROR".
    log_level: str = "INFO"


# ---------------------------------------------------------------------------
# Ampliacion: funcionamiento en directo
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LiveConfig:
    """Parametros del funcionamiento en directo (ampliacion).

    El codigo esta en :mod:`lanzarote_tracker.extensions.live`. El alcance
    base no usa esta dataclass.
    """

    # --- Lectura del stream --------------------------------------------------
    #: Segundos sin recibir fotogramas tras los que se reconecta.
    stale_after_seconds: float = 8.0
    #: Reconexiones seguidas que se intentan antes de rendirse.
    reconnect_attempts: int = 5
    #: Espera inicial entre reconexiones, que se va doblando.
    reconnect_backoff_seconds: float = 2.0
    #: Tope de esa espera.
    max_backoff_seconds: float = 30.0

    # --- Colchon de reproduccion ---------------------------------------------
    #: Retraso de la reproduccion respecto al ultimo fotograma recibido, en
    #: segundos. YouTube entrega el directo a rafagas, con huecos de hasta
    #: unos 4,6 s; el retraso los absorbe.
    display_delay_seconds: float = 6.0
    #: Fotogramas por segundo que se guardan del directo. El resto se descarta
    #: con `grab()`, sin descomprimir.
    buffer_fps: float = 12.0
    #: Hueco maximo, en segundos de stream, entre dos fotogramas guardados
    #: antes de volver a sincronizar.
    resync_gap_seconds: float = 2.0
    #: Tiempo maximo que el bucle principal espera un fotograma nuevo.
    frame_wait_seconds: float = 0.5

    # --- Episodios -----------------------------------------------------------
    #: Fotogramas seguidos sin avion que cierran un episodio. Un episodio es el
    #: equivalente en vivo de un clip: al cerrarse se reinician los votos de
    #: llegada/salida y la ficha.
    episode_gap_frames: int = 45
    #: Fotogramas con avion minimos para tener en cuenta un episodio.
    min_episode_frames: int = 15

    # --- Aviones parados -----------------------------------------------------
    # Un avion opera si se mueve respecto al fondo. Como la camara sigue al
    # avion, no basta con mirar si se mueve la caja: se compara, con flujo
    # optico de Lucas-Kanade, el desplazamiento mediano de los puntos de
    # dentro de la caja con el de los de fuera.
    #: Fotogramas sobre los que se acumula la medida.
    motion_window_frames: int = 20
    #: Medidas minimas para afirmar que un avion opera. Para afirmar lo
    #: contrario se exige la ventana entera.
    motion_min_frames: int = 5
    #: Ancho al que se reescala el fotograma para el flujo optico.
    motion_scale_width: int = 640
    #: Puntos de Shi-Tomasi minimos dentro y fuera de la caja.
    motion_min_points: int = 8
    #: Desplazamiento relativo minimo entre el avion y el fondo, en pixeles por
    #: segundo a `motion_scale_width`.
    min_relative_shift_px_per_second: float = 6.0

    # --- Fichas de vuelo en vivo ---------------------------------------------
    #: Segundos que una ficha emitida por el seguimiento ADS-B sigue valiendo.
    card_ttl_seconds: float = 420.0
    #: Segundos entre consultas ADS-B del hilo de identificacion. Si es None se
    #: usa `IdentificationConfig.poll_seconds`.
    adsb_poll_seconds: Optional[float] = None

    # --- Lectura del directo -------------------------------------------------
    #: Altura maxima que se pide a yt-dlp para el directo. A 720p la
    #: decodificacion carga mucho menos la CPU que a 1080p. Los clips se
    #: siguen grabando con `CaptureConfig.max_height`.
    stream_max_height: int = 720

    # --- Pantalla ------------------------------------------------------------
    window_name: str = "LanzaroteTracker en directo"
    window_size: Tuple[int, int] = (1280, 720)
    #: FPS con los que se escribe el video anotado del directo. Cada fotograma
    #: se repite o se descarta para que el video dure lo mismo que la sesion.
    output_fps: float = 8.0
    #: Hueco maximo, en segundos, que se rellena repitiendo el fotograma.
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
