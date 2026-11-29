"""Flujo completo del sistema, de principio a fin.

Encadena las dos mitades del alcance base tal como se propuso el proyecto:

1. el usuario se DESBLOQUEA enseñando a la webcam una secuencia de 4 tarjetas;
2. hecho eso, el sistema trabaja sobre un clip grabado del aeropuerto:
   detecta el avion, lo sigue, clasifica si se ve de frente o de espaldas,
   deduce si llega o sale y superpone la ficha del vuelo.

Si no se consigue el desbloqueo, el tracker NO se ejecuta: esa es toda la
gracia del bloque de seguridad.

No duplica codigo: el bucle de desbloqueo vive en `scripts/run_security.py`, el
del tracker en `scripts/run_tracker.py` y el del directo en
`scripts/run_live.py`. Aqui solo se encadenan.

Uso::

    python scripts/main.py                       # desbloqueo y despues el clip mas reciente
    python scripts/main.py data/clips/CLIP.mp4   # desbloqueo y despues ese clip
    python scripts/main.py --live                # desbloqueo y despues el DIRECTO (ampliacion)
    python scripts/main.py --skip-unlock CLIP    # solo el tracker, sin pedir las tarjetas
    python scripts/main.py --security            # solo el desbloqueo
    python scripts/main.py --preview             # solo la webcam con el FPS incrustado
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional

import cv2

from lanzarote_tracker.common.fps import FpsMeter, draw_fps
from lanzarote_tracker.common.io_utils import is_quit_key, open_camera
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config

_logger = get_logger(__name__)


def _scripts_on_path() -> None:
    """Deja importar los otros scripts, que no forman un paquete.

    Se hace asi para no tener dos copias de cada bucle: el de desbloqueo, el
    del tracker y el del directo viven cada uno en su script.
    """
    folder = str(Path(__file__).resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)


def latest_clip(config: AppConfig) -> Optional[Path]:
    """Devuelve el clip grabado mas reciente.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        La ruta del clip mas nuevo, o None si no hay ninguno.
    """
    folder = Path(config.paths.clips)
    if not folder.is_dir():
        return None
    clips = sorted(folder.glob(f"*{config.capture.clip_extension}"))
    return clips[-1] if clips else None


def describe_sequence(config: AppConfig) -> str:
    """Escribe la secuencia de tarjetas que hay que enseñar.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        Un texto del tipo "circulo rojo -> triangulo verde -> ...".
    """
    shapes = {
        "circle": "circulo",
        "triangle": "triangulo",
        "square": "cuadrado",
        "pentagon": "pentagono",
    }
    colors = {"red": "rojo", "green": "verde", "blue": "azul", "yellow": "amarillo"}
    pairs = [
        f"{shapes.get(shape, shape)} {colors.get(color, color)}"
        for shape, color in config.security.expected_sequence
    ]
    return " -> ".join(pairs)


def run_preview(config: AppConfig) -> int:
    """Muestra la webcam con el FPS incrustado hasta que el usuario sale.

    Sirve para comprobar que la camara y la iluminacion van bien antes de
    intentar el desbloqueo.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        0 si termina correctamente, 1 si la camara no se puede abrir.
    """
    try:
        capture = open_camera(config.camera)
    except RuntimeError as error:
        _logger.error("%s", error)
        return 1

    meter = FpsMeter(window=config.visualization.fps_window)
    window_name = f"{config.camera.window_name} ('q' o ESC para salir)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, config.camera.width, config.camera.height)
    _logger.info("Mostrando la webcam. Pulsa 'q' o ESC para salir.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                _logger.warning("Fotograma perdido; se cierra la camara.")
                break

            if config.camera.mirror:
                frame = cv2.flip(frame, 1)

            annotated = draw_fps(frame, meter.tick(), config.visualization)
            cv2.imshow(window_name, annotated)

            if is_quit_key(cv2.waitKey(1) & 0xFF, config.camera.quit_keys):
                break
    except KeyboardInterrupt:
        _logger.info("Interrumpido por el usuario.")
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return 0


def run_unlock(config: AppConfig) -> int:
    """Ejecuta el desbloqueo por secuencia de tarjetas con la webcam.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        0 si el usuario se desbloquea, 1 si no.
    """
    _scripts_on_path()
    from run_security import run as unlock

    _logger.info("Secuencia a enseñar: %s", describe_sequence(config))
    _logger.info(
        "Una tarjeta se da por leida tras %d fotogramas seguidos, y hay que "
        "APARTARLA antes de enseñar la siguiente.",
        config.security.consecutive_frames,
    )
    return unlock(config)


def run_on_clip(config: AppConfig, clip: Path, save_video: bool, show: bool) -> int:
    """Ejecuta el sistema sobre un clip grabado.

    Args:
        config: Configuracion de la aplicacion.
        clip: Clip sobre el que trabajar.
        save_video: Si se guarda el video anotado.
        show: Si se abre una ventana.

    Returns:
        El codigo de salida del tracker.
    """
    _scripts_on_path()
    from run_tracker import run as tracker

    return tracker(config, clip, save_video, show)


def run_on_stream(config: AppConfig, save_video: bool, show: bool) -> int:
    """Ejecuta el sistema sobre el directo.

    Es la AMPLIACION, no el alcance base: el sistema que se evalua trabaja
    sobre clips grabados.

    Args:
        config: Configuracion de la aplicacion.
        save_video: Si se guarda el video anotado.
        show: Si se abre una ventana.

    Returns:
        El codigo de salida del directo.
    """
    _scripts_on_path()
    from run_live import run as live

    return live(config, None, save_video, show)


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
            "Flujo completo: desbloqueo con la webcam y, si se consigue, "
            "deteccion, seguimiento, clasificacion y ficha del vuelo."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Sin argumentos pide las tarjetas y despues trabaja sobre el clip "
            "mas reciente de data/clips/."
        ),
    )
    parser.add_argument(
        "clip",
        nargs="?",
        type=Path,
        default=None,
        help="Clip sobre el que trabajar. Por defecto, el mas reciente.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Tras el desbloqueo, trabajar sobre el DIRECTO en vez de un clip (ampliacion).",
    )
    parser.add_argument(
        "--skip-unlock",
        action="store_true",
        help="Saltarse el desbloqueo. Para probar solo la parte del aeropuerto.",
    )
    parser.add_argument(
        "--security",
        action="store_true",
        help="Ejecutar solo el desbloqueo y parar ahi.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Ejecutar solo la vista previa de la webcam con el FPS.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Guardar el video anotado en results/.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="No abrir ventana en la parte del aeropuerto.",
    )
    parser.add_argument(
        "--camera", type=int, default=config.camera.index, help="Indice de la webcam."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Guarda la secuencia de transformacion en results/<modulo>/.",
    )
    return parser


def main() -> int:
    """Punto de entrada del script.

    Returns:
        El codigo de salida del proceso.
    """
    config = get_config()
    args = build_parser(config).parse_args()

    setup_logging(config.debug)
    config = replace(
        config,
        camera=replace(config.camera, index=args.camera),
        debug=replace(config.debug, enabled=args.debug),
    )

    if args.preview:
        return run_preview(config)
    if args.security:
        return run_unlock(config)

    # --- Primera mitad: el desbloqueo ---------------------------------------
    if not args.skip_unlock:
        if run_unlock(config) != 0:
            _logger.error("Sin desbloqueo no se sigue. El sistema queda cerrado.")
            return 1
        _logger.info("Desbloqueado. Se pasa al aeropuerto.")

    # --- Segunda mitad: el aeropuerto ---------------------------------------
    show = not args.no_window
    if args.live:
        return run_on_stream(config, args.save_video, show)

    clip = args.clip or latest_clip(config)
    if clip is None:
        _logger.error(
            "No hay clips en %s. Graba alguno con "
            "`python scripts/record_clips.py` (lanzando a la vez "
            "`python scripts/track_flights.py`), o usa --live.",
            config.paths.clips,
        )
        return 1
    _logger.info("Trabajando sobre %s", clip.name)
    return run_on_clip(config, clip, args.save_video, show)


if __name__ == "__main__":
    raise SystemExit(main())
