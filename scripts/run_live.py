"""AMPLIACION: ejecuta el sistema completo sobre el directo, en vivo.

Es el mismo sistema que `scripts/run_tracker.py`, pero sin clip de por medio:
se lee el directo de Flightradar24, se detecta y se sigue al avion, se clasifica
frente/espaldas, se deduce si llega o sale y se superpone la ficha del vuelo que
el seguimiento ADS-B dice que esta operando AHORA.

ESTO NO ES ALCANCE BASE. El sistema que se evalua trabaja sobre clips grabados;
la logica de esta ampliacion vive en `lanzarote_tracker.extensions.live` y no
toca el codigo base.

QUE HACE FALTA PARA QUE SALGA TODO:

- conexion a internet (yt-dlp resuelve el directo y ADS-B responde al momento);
- el clasificador entrenado en `models/`, o no dira si llega o sale;
- `pip install -e ".[dl]"` si el detector es `coco`, que es el de serie.

No hace falta lanzar `scripts/track_flights.py` aparte: el directo lleva su
propio hilo de seguimiento ADS-B y va guardando las fichas igual que aquel.

Uso::

    python scripts/run_live.py
    python scripts/run_live.py --seconds 600 --save-video
    python scripts/run_live.py --detector classic --no-window
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple

import cv2

from lanzarote_tracker.common.fps import FpsMeter
from lanzarote_tracker.common.io_utils import is_quit_key
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config
from lanzarote_tracker.extensions.live import LivePipeline
from lanzarote_tracker.visualization.hud import draw_hud

_logger = get_logger(__name__)

#: Color de la caja segun venga de una deteccion o del seguimiento, en BGR.
DETECTION_COLOR = (0, 255, 0)
TRACKING_COLOR = (0, 200, 255)


def open_writer(config: AppConfig, frame_shape: tuple) -> Optional[cv2.VideoWriter]:
    """Abre el video de salida del directo.

    Args:
        config: Configuracion de la aplicacion.
        frame_shape: Forma del fotograma anotado, como la da numpy.

    Returns:
        El escritor abierto, o None si OpenCV no pudo crearlo.
    """
    directory = Path(config.paths.results) / "live"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    output = directory / f"live_{stamp}{config.capture.clip_extension}"

    height, width = frame_shape[:2]
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*config.capture.fourcc),
        config.live.output_fps,
        (width, height),
    )
    if not writer.isOpened():
        _logger.error("No se pudo crear el video de salida %s.", output)
        return None
    _logger.info(
        "Escribiendo el directo anotado en %s a %.1f FPS.",
        output,
        config.live.output_fps,
    )
    return writer


def write_against_the_clock(
    writer: cv2.VideoWriter,
    frame,
    next_write: float,
    now: float,
    config: AppConfig,
) -> Tuple[float, int]:
    """Escribe el fotograma tantas veces como haga falta para cuadrar el reloj.

    POR QUE ASI Y NO CON LOS FPS MEDIDOS. El ritmo de proceso no es constante
    ni se puede adivinar: entre detecciones solo corre el flujo optico, y el
    filtro de aviones parados cuesta mas cuando hay avion. Una pasada empezo a
    5,9 FPS y acabo a 3,3. Los dos intentos de medirlo fallaron por lados
    opuestos: mirando los primeros fotogramas salio un video a 50,6 FPS, y
    midiendo desde el arranque del bucle, a 1,0. Repitiendo o descartando
    fotogramas hasta cuadrar con el tiempo real, el video dura lo que duro la
    sesion pase lo que pase con el ritmo.

    EL TOPE VA EN SEGUNDOS, NO EN COPIAS. La primera version lo ponia en
    numero de repeticiones y se quedaba corta en cuanto el detector tardaba
    mas de un segundo: cada parada perdia tiempo de video y una sesion de
    123 s salio en un fichero de 63 s, sin que nada avisara.

    Args:
        writer: Escritor ya abierto.
        frame: Fotograma anotado.
        next_write: Instante al que corresponde el siguiente fotograma escrito.
        now: Instante actual, del reloj monotono.
        config: Configuracion de la aplicacion.

    Returns:
        El instante del siguiente fotograma a escribir y cuantas copias se han
        escrito.
    """
    period = 1.0 / config.live.output_fps
    if now - next_write > config.live.max_catch_up_seconds:
        # Un paron tan largo que rellenarlo serian cientos de copias: se salta
        # el hueco y el video da un salto, que es el mal menor.
        _logger.warning(
            "Se salta un hueco de %.1f s en el video: el proceso se ha "
            "quedado atras.",
            now - next_write,
        )
        next_write = now

    written = 0
    while now >= next_write:
        writer.write(frame)
        next_write += period
        written += 1
    return next_write, written


def run(
    config: AppConfig,
    seconds: Optional[float],
    save_video: bool,
    show: bool,
) -> int:
    """Ejecuta el sistema sobre el directo hasta que se pare.

    Args:
        config: Configuracion de la aplicacion.
        seconds: Segundos tras los que parar solo. None para no parar.
        save_video: Si se guarda el directo anotado en results/live/.
        show: Si se muestra en una ventana.

    Returns:
        0 si termina correctamente, 1 si no se pudo arrancar.
    """
    pipeline = LivePipeline(config)
    try:
        pipeline.build()
    except (RuntimeError, ValueError) as error:
        _logger.error("No se pudo montar el directo: %s", error)
        return 1

    grabber = pipeline.grabber
    if grabber is None:  # pragma: no cover - build() siempre lo deja montado
        _logger.error("El lector del stream no se monto.")
        return 1

    meter = FpsMeter(window=config.visualization.fps_window)
    window_name = f"{config.live.window_name} - 'q' o ESC para salir"
    if show:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, *config.live.window_size)

    _logger.info(
        "Arrancando el directo. Detector %s, seguidor %s, %s.",
        config.detection.backend,
        config.tracking.backend,
        "con clasificador" if pipeline.classifier is not None else "sin clasificador",
    )
    _logger.info(
        "Llenando %.0f s de colchon antes de empezar: el directo llega a "
        "rafagas y sin colchon se veria a tirones.",
        config.live.display_delay_seconds,
    )
    grabber.start()
    pipeline.start_identification()

    writer: Optional[cv2.VideoWriter] = None
    started = time.monotonic()
    next_write = started
    written_frames = 0
    playing = False
    last_status = started
    last_stale_warning = 0.0
    code = 0

    try:
        while True:
            if seconds is not None and time.monotonic() - started >= seconds:
                _logger.info("Se acaba el tiempo pedido.")
                break
            if grabber.failed:
                _logger.error("El directo se corto y no se pudo recuperar.")
                code = 1
                break

            # Se ESPERA al aviso del hilo lector en vez de sondear: sondear
            # con `sleep` cuesta unos 15 ms por vuelta en Windows, y eso se
            # comia mas tiempo que todo el procesamiento junto. El lector
            # entrega cada fotograma CUANDO LE TOCA, unos segundos por detras
            # del directo, para que las rafagas no se vean a tirones: ver
            # `FrameGrabber`.
            latest = grabber.next_frame(timeout=config.live.frame_wait_seconds)
            if latest is None:
                moment = time.monotonic()
                if grabber.is_stale() and moment - last_stale_warning > 10.0:
                    last_stale_warning = moment
                    _logger.warning(
                        "Llevan %.0f s sin entrar fotogramas; el lector esta "
                        "reconectando.",
                        config.live.stale_after_seconds,
                    )
                continue

            if not playing:
                playing = True
                _logger.info(
                    "Reproduciendo con %.0f s de retraso sobre el directo.",
                    config.live.display_delay_seconds,
                )
            frame = latest.image
            result = pipeline.process(frame, latest.index)
            fps = meter.tick()

            annotated = draw_hud(
                frame,
                fps=fps,
                bbox=result.bbox,
                label=result.label,
                info=result.info,
                visualization=config.visualization,
                identification=config.identification,
                box_color=(
                    DETECTION_COLOR if result.from_detection else TRACKING_COLOR
                ),
            )

            if save_video:
                if writer is None:
                    writer = open_writer(config, annotated.shape)
                    next_write = time.monotonic()
                if writer is not None:
                    next_write, copies = write_against_the_clock(
                        writer, annotated, next_write, time.monotonic(), config
                    )
                    written_frames += copies

            if show:
                cv2.imshow(window_name, annotated)
                if is_quit_key(cv2.waitKey(1) & 0xFF, config.camera.quit_keys):
                    break

            moment = time.monotonic()
            if moment - last_status >= config.live.status_every_seconds:
                last_status = moment
                _logger.info(
                    "%s %.1f FPS de proceso, %.1f s de colchon.",
                    pipeline.summary(),
                    fps,
                    grabber.buffered_seconds,
                )
    except KeyboardInterrupt:
        _logger.info("Directo detenido por el usuario.")
    finally:
        pipeline.stop_identification()
        grabber.stop()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    _logger.info("%s", pipeline.summary())
    _logger.info("FPS medio de proceso: %.1f", meter.average_fps)
    if written_frames:
        _logger.info(
            "Video: %d fotogramas a %.1f FPS (%.0f s) para una sesion de %.0f s.",
            written_frames,
            config.live.output_fps,
            written_frames / config.live.output_fps,
            time.monotonic() - started,
        )
    return code


def build_parser(config: AppConfig) -> argparse.ArgumentParser:
    """Construye el parser de argumentos.

    Args:
        config: Configuracion de la aplicacion, de la que salen los valores por
            defecto.

    Returns:
        El parser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "AMPLIACION: ejecuta deteccion, seguimiento, clasificacion e "
            "identificacion sobre el directo, en vivo."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "No es alcance base: el sistema que se evalua trabaja sobre clips "
            "grabados. Necesita internet y, con el detector por defecto, el "
            "extra de deep learning (`pip install -e \".[dl]\"`)."
        ),
    )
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
        "--seconds",
        type=float,
        default=None,
        help="Parar solo tras estos segundos. Por defecto no para.",
    )
    parser.add_argument(
        "--episode-gap",
        type=int,
        default=config.live.episode_gap_frames,
        help="Fotogramas seguidos sin avion que cierran un episodio.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Guarda el directo anotado en results/live/.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="No abrir ventana. Util junto a --save-video.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Sube el nivel de log a DEBUG.",
    )
    return parser


def main() -> int:
    """Punto de entrada del script.

    Returns:
        El codigo de salida del proceso.
    """
    config = get_config()
    args = build_parser(config).parse_args()

    config = replace(
        config,
        detection=replace(config.detection, backend=args.detector),
        tracking=replace(
            config.tracking, backend=args.tracker, detect_every_k_frames=args.every_k
        ),
        live=replace(config.live, episode_gap_frames=args.episode_gap),
        debug=replace(config.debug, log_level="DEBUG" if args.debug else config.debug.log_level),
    )
    setup_logging(config.debug)
    return run(config, args.seconds, args.save_video, show=not args.no_window)


if __name__ == "__main__":
    raise SystemExit(main())
