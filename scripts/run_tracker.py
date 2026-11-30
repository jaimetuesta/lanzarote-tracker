"""Deteccion, seguimiento e identificacion sobre un clip grabado.

Es el sistema propuesto completo menos la clasificacion frente/espaldas, que
todavia no esta: se detecta el avion cada K fotogramas, se sigue entre
detecciones, se cruza la marca de tiempo del clip con las fichas de vuelo
registradas y se superpone la ficha con los datos fijos. El FPS va incrustado
en cada fotograma.

Con `--save-video` escribe el clip anotado en `results/tracker/`, que es la
forma del video de entrega.

Uso::

    python scripts/run_tracker.py data/clips/clip_20261128T121109Z.mp4
    python scripts/run_tracker.py CLIP --save-video --no-window
    python scripts/run_tracker.py CLIP --detector classic --tracker meanshift
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from lanzarote_tracker.capture.recorder import ClipMetadata, clip_time_utc, load_clip_metadata
from lanzarote_tracker.classification.arrival_departure import (
    FlightPhase,
    PhaseDecider,
    PhaseDecision,
)
from lanzarote_tracker.classification.base import OrientationClassifier
from lanzarote_tracker.classification.dataset import crop_box
from lanzarote_tracker.classification.factory import create_classifier
from lanzarote_tracker.common.debug import DebugRecorder
from lanzarote_tracker.common.fps import FpsMeter
from lanzarote_tracker.common.io_utils import is_quit_key, open_video, video_properties
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config
from lanzarote_tracker.detection.factory import create_detector
from lanzarote_tracker.identification.flight_info import FlightInfo
from lanzarote_tracker.identification.matcher import candidates_for, load_records
from lanzarote_tracker.identification.presence import (
    load_samples,
    presence_during,
    rank_presence,
)
from lanzarote_tracker.tracking.factory import create_tracker
from lanzarote_tracker.tracking.manager import TrackingManager
from lanzarote_tracker.visualization.hud import draw_hud

_logger = get_logger(__name__)

Image = np.ndarray

#: Color de la caja segun venga de una deteccion o del seguimiento, en BGR.
#: Distinguirlas de un vistazo es lo que permite ver si el seguimiento aguanta.
DETECTION_COLOR = (0, 255, 0)

#: Como se lee cada fase en pantalla.
PHASE_TEXT = {
    FlightPhase.ARRIVAL: "llegada",
    FlightPhase.DEPARTURE: "salida",
    FlightPhase.UNKNOWN: "",
}
TRACKING_COLOR = (0, 200, 255)


def frames_behind(index: int, elapsed: float, fps: float) -> int:
    """Cuantos fotogramas hay que saltar para ir a la velocidad real del clip.

    POR QUE HACE FALTA SALTAR. Los clips son 1080p a 60 fps y el sistema
    procesa unos 26: mirandolos fotograma a fotograma se ven a menos de la
    mitad de velocidad, un clip de 60 s tarda dos minutos y medio y parece que
    el sistema va mal cuando lo que pasa es que el clip va sobrado.

    Args:
        index: Fotogramas del clip consumidos hasta ahora.
        elapsed: Segundos transcurridos desde que empezo la reproduccion.
        fps: Fotogramas por segundo reales del clip.

    Returns:
        Cuantos fotogramas sobran por delante, o 0 si se va al dia o por
        detras de lo que tocaria.
    """
    if fps <= 0:
        return 0
    due = int(elapsed * fps)
    return max(due - index, 0)


def fit_to_width(image: Image, config: AppConfig) -> Image:
    """Reduce el fotograma para mostrarlo, si es mas ancho de la cuenta.

    El proceso sigue usando el fotograma ENTERO: esto solo abarata el
    `cv2.imshow`, que con 1920x1080 cuesta bastante y no aporta nada en una
    ventana de 1280.

    Args:
        image: Fotograma anotado.
        config: Configuracion de la aplicacion.

    Returns:
        El fotograma tal cual, o reducido si hacia falta.
    """
    limit = config.visualization.display_max_width
    if image.shape[1] <= limit:
        return image
    scale = limit / float(image.shape[1])
    height = max(int(round(image.shape[0] * scale)), 1)
    return cv2.resize(image, (limit, height), interpolation=cv2.INTER_AREA)


def find_by_presence(
    metadata: ClipMetadata,
    config: AppConfig,
    phase: FlightPhase = FlightPhase.UNKNOWN,
) -> Optional[FlightInfo]:
    """Busca la ficha preguntando quien estaba en la pista mientras se grababa.

    ES LA VIA BUENA, y la otra es el apaño de antes. Cruzar por la hora del
    despegue o del aterrizaje falla porque el avion se ve rodando cinco o diez
    minutos antes: medido el 30/11/2026 contra el rotulo del propio directo, la
    ficha acertaba en 6 de 10 clips, y en 3 de los 4 fallos el vuelo correcto
    ni siquiera estaba registrado. Con el registro de presencias la pregunta es
    otra: quien estaba ahi a esa hora, y moviendose.

    Solo funciona para los clips grabados DESPUES de que exista el registro.
    Para los de antes devuelve None y se cae a la via de siempre.

    Args:
        metadata: Metadatos del clip.
        config: Configuracion de la aplicacion.
        phase: Fase deducida POR VISION, que sirve para desempatar. Va en este
            sentido y nunca al reves.

    Returns:
        La ficha, o None si no hay registro de ese rato.
    """
    samples = load_samples(config.paths, config.identification)
    if not samples:
        return None

    start = clip_time_utc(metadata).timestamp()
    present = presence_during(samples, start, start + metadata.duration_seconds)
    if not present:
        return None

    ranked = rank_presence(present, config.identification)
    records = load_records(config.paths)
    cards = {record.info.icao24: record.info for record in records if record.info.icao24}

    # Con fase deducida por vision, se prefiere el primero cuya ficha no la
    # contradiga; si ninguna cuadra, manda el orden por presencia.
    chosen = ranked[0]
    if phase is not FlightPhase.UNKNOWN:
        for candidate in ranked:
            card = cards.get(candidate.icao24)
            if card is not None and card.phase is phase:
                chosen = candidate
                break

    _logger.info(
        "Estaban en la pista %d aviones mientras se grababa; se coge %s "
        "(%.1f kt, a %.2f NM, %d sondeos).",
        len(ranked),
        chosen.callsign or chosen.icao24,
        chosen.top_speed_kt,
        chosen.closest_nm,
        chosen.samples,
    )
    card = cards.get(chosen.icao24)
    if card is not None:
        return card

    _logger.warning(
        "No hay ficha de %s: se muestra solo el indicativo. El seguimiento "
        "ADS-B lo vio pero no llego a emitir su ficha.",
        chosen.callsign or chosen.icao24,
    )
    return FlightInfo(icao24=chosen.icao24, callsign=chosen.callsign)


def find_flight(
    metadata: Optional[ClipMetadata],
    config: AppConfig,
    phase: FlightPhase = FlightPhase.UNKNOWN,
) -> Optional[FlightInfo]:
    """Busca la ficha del vuelo que sale en el clip.

    Se cruza la marca de tiempo UTC del clip con las fichas que el seguimiento
    ADS-B registro MIENTRAS se grababa. Sin esas fichas no hay nada que cruzar:
    los datos ADS-B son efimeros.

    CUIDADO CON ESTA FICHA. Se elige por cercania en el tiempo y nada mas, y eso
    falla a menudo: ADS-B registra el despegue o el aterrizaje, pero el avion se
    ve rodando por la pista bastantes minutos antes de despegar o despues de
    aterrizar. Medido sobre los 191 clips, dentro de una ventana de +-5 min hay
    3,5 vuelos distintos de media y en el 67 % de los clips los hay de llegada
    Y de salida a la vez. Por eso, cuando hay mas de un candidato, se avisa por
    el log con cuales son: la ficha es la mejor conjetura, no un dato seguro.

    Args:
        metadata: Metadatos del clip, o None si no los tiene.
        config: Configuracion de la aplicacion.
        phase: Fase deducida POR VISION, que se usa para descartar candidatos
            incompatibles. Va en este sentido y nunca al reves: rellenar la
            fase con el movimiento de ADS-B seria evaluar el sistema contra si
            mismo.

    Returns:
        La ficha del vuelo, o None si no se encuentra ninguna.
    """
    if metadata is None:
        return None

    by_presence = find_by_presence(metadata, config, phase)
    if by_presence is not None:
        return by_presence

    records = load_records(config.paths)
    if not records:
        return None

    moment = clip_time_utc(metadata, offset_seconds=metadata.duration_seconds / 2.0)
    found = candidates_for(records, moment, phase, config.identification)
    if not found:
        _logger.info("Ninguna ficha de vuelo cuadra con la hora del clip.")
        return None

    best = found[0]
    _logger.info(
        "Vuelo identificado: %s (%s), a %.0f s del centro del clip.",
        best.info.callsign or "sin indicativo",
        best.info.movement,
        best.seconds_apart,
    )
    others = [
        f"{candidate.info.callsign or '?'} ({candidate.info.movement}, "
        f"{candidate.seconds_apart:.0f} s)"
        for candidate in found[1:]
    ]
    if others:
        _logger.warning(
            "De los candidatos compatibles se coge el mas cercano en el "
            "tiempo: habia %d mas en la ventana (%s), asi que puede no ser el "
            "avion que se ve.",
            len(others),
            ", ".join(others),
        )
    return best.info


def load_classifier(config: AppConfig) -> Optional[OrientationClassifier]:
    """Carga el clasificador de orientacion si esta entrenado.

    Que no lo este es normal: el sistema sigue funcionando sin el, solo que no
    dice si el avion llega o sale. Por eso se avisa y se sigue en vez de parar.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        El clasificador cargado, o None si todavia no hay modelo entrenado.
    """
    try:
        classifier = create_classifier(config.classification)
        classifier.load(config.paths.models)
    except (FileNotFoundError, NotImplementedError, ValueError) as error:
        _logger.warning(
            "Sin clasificador de orientacion (%s). Se sigue sin deducir "
            "llegada o salida.",
            error,
        )
        return None
    return classifier


def classify(
    classifier: Optional[OrientationClassifier],
    decider: Optional[PhaseDecider],
    frame: Image,
    bbox: Optional[Tuple[int, int, int, int]],
    config: AppConfig,
) -> PhaseDecision:
    """Clasifica el recorte del fotograma y actualiza la decision acumulada.

    Args:
        classifier: Clasificador de orientacion, o None si no hay.
        decider: Decisor de fase, o None si no hay clasificador.
        frame: Fotograma completo.
        bbox: Caja del avion, o None si en este fotograma no hay.
        config: Configuracion de la aplicacion.

    Returns:
        La decision acumulada. Siempre UNKNOWN si no hay clasificador.
    """
    if classifier is None or decider is None:
        return PhaseDecision(FlightPhase.UNKNOWN)
    if bbox is None:
        return decider.update(None)

    try:
        crop = crop_box(frame, bbox, config.classification.crop_margin)
        orientation = classifier.predict(crop)
    except (ValueError, RuntimeError) as error:
        _logger.debug("No se pudo clasificar el recorte: %s", error)
        return decider.update(None)
    return decider.update(orientation)


def run(
    config: AppConfig,
    clip_path: Path,
    save_video: bool,
    show: bool,
    realtime: bool = True,
) -> int:
    """Ejecuta el sistema propuesto sobre un clip grabado.

    Args:
        config: Configuracion de la aplicacion.
        clip_path: Clip sobre el que trabajar.
        save_video: Si se guarda el video anotado en results/tracker/.
        show: Si se muestra el video en una ventana.

    Returns:
        0 si termina correctamente, 1 si el clip no existe o no se puede abrir.
    """
    clip_path = Path(clip_path)
    try:
        capture = open_video(clip_path)
    except (FileNotFoundError, RuntimeError) as error:
        _logger.error("%s", error)
        return 1

    try:
        metadata = load_clip_metadata(clip_path, config.capture)
    except FileNotFoundError:
        metadata = None
        _logger.warning(
            "El clip no tiene JSON de metadatos: sin la marca de tiempo UTC no "
            "se puede identificar el vuelo. Se sigue sin ficha."
        )

    info = find_flight(metadata, config)

    try:
        detector = create_detector(config.detection)
        tracker = create_tracker(config.tracking)
    except (ValueError, RuntimeError) as error:
        capture.release()
        _logger.error("%s", error)
        return 1

    classifier = load_classifier(config)
    decider = PhaseDecider(config.classification) if classifier is not None else None
    manager = TrackingManager(detector, tracker, config.tracking)
    recorder = DebugRecorder("tracker", config.debug)
    meter = FpsMeter(window=config.visualization.fps_window)

    width, height, _, _ = video_properties(capture)
    # Para escribir el video se usan los FPS EFECTIVOS del clip, no los que
    # declara: son los que hacen que se reproduzca a la velocidad real.
    fps = metadata.effective_fps if metadata is not None else config.capture.fallback_fps

    writer: Optional[cv2.VideoWriter] = None
    if save_video:
        directory = Path(config.paths.results) / "tracker"
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / f"{clip_path.stem}_anotado{config.capture.clip_extension}"
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*config.capture.fourcc), fps, (width, height)
        )
        if not writer.isOpened():
            _logger.error("No se pudo crear el video de salida %s.", output)
            capture.release()
            return 1
        _logger.info("Escribiendo el video anotado en %s", output)

    window_name = f"{clip_path.name} - 'q' o ESC para salir"
    if show:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

    # REPRODUCCION A VELOCIDAD REAL. Los clips son 1080p a 60 fps y el sistema
    # procesa unos 26, asi que mirandolos fotograma a fotograma se ven a menos
    # de la mitad de velocidad: un clip de 60 s tarda dos minutos y medio y
    # parece que va mal. Cuando hay ventana se salta lo que no da tiempo a
    # procesar --con `grab()`, que no descomprime a BGR-- y el clip se ve a su
    # velocidad. Escribiendo video NO se salta nada: ahi interesa el pase
    # completo, y la velocidad da igual porque no lo esta mirando nadie.
    pacing = realtime and show and not save_video
    started = time.monotonic()
    skipped = 0

    detections = 0
    tracked = 0
    lost = 0
    index = 0
    settled = FlightPhase.UNKNOWN
    try:
        while True:
            if pacing:
                behind = frames_behind(index, time.monotonic() - started, fps)
                for _ in range(behind):
                    if not capture.grab():
                        break
                    index += 1
                    skipped += 1

            ok, frame = capture.read()
            if not ok:
                break
            index += 1

            state = manager.update(frame, recorder=recorder)
            if state.bbox is None:
                lost += 1
                label = ""
            elif state.from_detection:
                detections += 1
                label = f"avion ({state.confidence:.2f})" if state.confidence else "avion"
            else:
                tracked += 1
                label = "avion (seguimiento)"

            decision = classify(classifier, decider, frame, state.bbox, config)
            if decision.phase is not FlightPhase.UNKNOWN:
                label = f"{label} - {PHASE_TEXT[decision.phase]}".strip(" -")
            if decision.phase is not settled:
                # La decision es por mayoria, asi que puede cambiar al llegar
                # mas votos. Se sigue, en vez de quedarse con la primera: la
                # mayoria del clip entero es mas fiable que la del principio,
                # y es ademas la regla con la que se mide en el informe.
                settled = decision.phase
                if decision.phase is not FlightPhase.UNKNOWN:
                    info = find_flight(metadata, config, decision.phase) or info
                _logger.info(
                    "Por vision es una %s (fotograma %d, %.0f %% de %d votos).",
                    PHASE_TEXT[decision.phase] or "orientacion sin fase clara",
                    state.frame_index,
                    100 * decision.confidence,
                    decision.frames,
                )

            annotated = draw_hud(
                frame,
                fps=meter.tick(),
                bbox=state.bbox,
                label=label,
                info=info,
                visualization=config.visualization,
                identification=config.identification,
                box_color=DETECTION_COLOR if state.from_detection else TRACKING_COLOR,
            )

            if writer is not None:
                writer.write(annotated)
            if show:
                cv2.imshow(window_name, fit_to_width(annotated, config))
                if is_quit_key(cv2.waitKey(1) & 0xFF, config.camera.quit_keys):
                    break
    except KeyboardInterrupt:
        _logger.info("Interrumpido por el usuario.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    recorder.save_all()
    processed = detections + tracked + lost
    if skipped:
        _logger.info(
            "%d fotogramas saltados para ir a la velocidad real del clip "
            "(%.0f fps). Con --no-realtime se procesan todos.",
            skipped,
            fps,
        )
    if processed:
        _logger.info(
            "%d fotogramas: %d%% deteccion, %d%% seguimiento, %d%% sin avion.",
            processed,
            round(100 * detections / processed),
            round(100 * tracked / processed),
            round(100 * lost / processed),
        )
    return 0


def main() -> int:
    """Punto de entrada del script.

    Returns:
        El codigo de salida del proceso.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta deteccion, seguimiento e identificacion sobre un clip "
            "grabado, con la ficha y el FPS superpuestos."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "La clasificacion frente/espaldas todavia no esta, asi que la ficha "
            "no dice si llega o sale por vision: ese dato viene de ADS-B."
        ),
    )
    config = get_config()
    parser.add_argument("clip", type=Path, help="Clip grabado sobre el que trabajar.")
    parser.add_argument(
        "--detector",
        choices=list(config.detection.available_backends),
        default=config.detection.backend,
        help="Backend de deteccion.",
    )
    parser.add_argument(
        "--tracker",
        choices=list(config.tracking.available_backends),
        default=config.tracking.backend,
        help="Backend de seguimiento.",
    )
    parser.add_argument(
        "--every-k",
        type=int,
        default=config.tracking.detect_every_k_frames,
        help="K: cada cuantos fotogramas se vuelve a detectar.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Guarda el video anotado en results/tracker/.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="No abrir ventana. Util junto a --save-video.",
    )
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help=(
            "Procesar TODOS los fotogramas en vez de ir a la velocidad real "
            "del clip. Se ve a camara lenta, pero no se salta ninguno."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Guarda la secuencia de transformacion en results/tracker/.",
    )
    args = parser.parse_args()

    setup_logging(config.debug)
    config = replace(
        config,
        detection=replace(config.detection, backend=args.detector),
        tracking=replace(
            config.tracking, backend=args.tracker, detect_every_k_frames=args.every_k
        ),
        debug=replace(config.debug, enabled=args.debug),
    )
    return run(
        config,
        args.clip,
        args.save_video,
        show=not args.no_window,
        realtime=not args.no_realtime,
    )


if __name__ == "__main__":
    raise SystemExit(main())
