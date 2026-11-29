"""Flujo completo del sistema, de principio a fin.

Encadena las dos mitades del alcance base tal como se propuso el proyecto:

1. el usuario se DESBLOQUEA enseñando a la webcam una secuencia de 4 tarjetas;
2. hecho eso, elige que mirar y el sistema detecta el avion, lo sigue,
   clasifica si se ve de frente o de espaldas, deduce si llega o sale y
   superpone la ficha del vuelo.

Si no se consigue el desbloqueo, no se sigue: esa es toda la gracia del bloque
de seguridad.

Despues del desbloqueo sale un MENU con las tres formas de usarlo: un clip ya
grabado, un video propio que el sistema no ha visto nunca, o el directo (que es
la ampliacion, no alcance base). Al terminar se vuelve al menu, para poder
enseñar varios casos seguidos sin repetir el desbloqueo.

No duplica codigo: el bucle de desbloqueo vive en `scripts/run_security.py`, el
del tracker en `scripts/run_tracker.py` y el del directo en
`scripts/run_live.py`. Aqui solo se encadenan.

Uso::

    python scripts/main.py                       # desbloqueo y despues el menu
    python scripts/main.py data/clips/CLIP.mp4   # desbloqueo y directo a ese clip
    python scripts/main.py --live                # desbloqueo y despues el DIRECTO
    python scripts/main.py --skip-unlock         # el menu, sin pedir las tarjetas
    python scripts/main.py --security            # solo el desbloqueo
    python scripts/main.py --preview             # solo la webcam con el FPS
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from lanzarote_tracker.capture.recorder import metadata_path_for
from lanzarote_tracker.classification.annotations import load_labels
from lanzarote_tracker.common.fps import FpsMeter, draw_fps
from lanzarote_tracker.common.io_utils import is_quit_key, open_camera
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config

_logger = get_logger(__name__)

#: Etiquetas de orientacion en las que SI se ve un avion que llega o sale.
#: Son las unicas sobre las que el sistema tiene algo que enseñar.
WORTH_SHOWING = ("front", "back")

#: Que hace cada tecla del menu.
MENU_KEYS: Dict[str, str] = {
    "1": "clip",
    "2": "file",
    "3": "live",
    "q": "quit",
}

#: Resolucion para la que estan dadas las zonas de rotulos del directo. Un
#: video con otra forma se procesa igual --las zonas se reescalan-- pero si no
#: viene de Flightradar24, esas zonas taparan cualquier otra cosa.
EXPECTED_SIZE = (1920, 1080)

#: Extensiones de video que se aceptan al elegir un fichero propio.
VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


@dataclass(frozen=True)
class ClipChoice:
    """Un clip que se ofrece en el menu.

    Attributes:
        path: Ruta del clip.
        label: Etiqueta de orientacion, o cadena vacia si no tiene.
        when: Momento en que se grabo, legible.
    """

    path: Path
    label: str
    when: str


def _scripts_on_path() -> None:
    """Deja importar los otros scripts, que no forman un paquete.

    Se hace asi para no tener dos copias de cada bucle: el de desbloqueo, el
    del tracker y el del directo viven cada uno en su script.
    """
    folder = str(Path(__file__).resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)


# ---------------------------------------------------------------------------
# Eleccion de clip
# ---------------------------------------------------------------------------
def clip_time(stem: str) -> str:
    """Lee la hora de grabacion del nombre del clip.

    Los clips se llaman ``clip_20261128T155107Z``, asi que la hora esta en el
    nombre y no hace falta abrir el fichero ni leer su JSON.

    Args:
        stem: Nombre del clip sin extension.

    Returns:
        Un texto del tipo "28/11 15:51 UTC", o el nombre tal cual si no sigue
        ese formato.
    """
    marca = stem.split("_")[-1]
    if len(marca) != 16 or marca[8] != "T" or not marca.endswith("Z"):
        return stem
    if not (marca[:8].isdigit() and marca[9:15].isdigit()):
        return stem
    return f"{marca[6:8]}/{marca[4:6]} {marca[9:11]}:{marca[11:13]} UTC"


def clip_choices(config: AppConfig, limit: int = 10) -> List[ClipChoice]:
    """Reune los clips que merece la pena ofrecer, del mas reciente al menos.

    SOLO LOS QUE TIENEN AVION DE FRENTE O DE ESPALDAS. De los 191 clips
    grabados, 25 no tienen avion y 63 lo tienen rodando de perfil: ofrecerlos
    todos seria ofrecer sobre todo pista vacia. Si no hay etiquetas todavia se
    ofrecen los mas recientes sin filtrar, que es lo unico que se puede saber.

    Args:
        config: Configuracion de la aplicacion.
        limit: Cuantos ofrecer como mucho.

    Returns:
        Los clips, del mas reciente al menos.
    """
    folder = Path(config.paths.clips)
    if not folder.is_dir():
        return []
    clips = sorted(folder.glob(f"*{config.capture.clip_extension}"), reverse=True)
    if not clips:
        return []

    labels = load_labels(config.paths, config.classification)
    worth = [clip for clip in clips if _label_of(clip, labels) in WORTH_SHOWING]
    chosen = worth or clips
    return [
        ClipChoice(path=clip, label=_label_of(clip, labels), when=clip_time(clip.stem))
        for clip in chosen[:limit]
    ]


def _label_of(clip: Path, labels: Dict) -> str:
    """Devuelve la etiqueta de orientacion de un clip.

    Args:
        clip: Ruta del clip.
        labels: Etiquetas cargadas.

    Returns:
        La etiqueta, o cadena vacia si no la tiene.
    """
    found = labels.get(clip.stem)
    return found.label if found is not None else ""


def default_clip(config: AppConfig) -> Optional[Path]:
    """Elige el clip sobre el que trabajar cuando no se dice cual.

    NO ES EL MAS RECIENTE SIN MAS, y eso fue un error. De los 191 clips
    grabados, 25 no tienen avion y 63 lo tienen solo rodando de perfil: casi la
    mitad no enseñan ni un aterrizaje ni un despegue. Cogiendo el ultimo salia
    uno de esos casi la mitad de las veces, y el sistema parecia roto cuando
    estaba haciendo lo correcto.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        La ruta del clip elegido, o None si no hay ninguno.
    """
    choices = clip_choices(config, limit=1)
    return choices[0].path if choices else None


# ---------------------------------------------------------------------------
# Lectura de lo que teclea el usuario
# ---------------------------------------------------------------------------
def parse_menu_choice(answer: str) -> Optional[str]:
    """Traduce lo que se teclea en el menu principal.

    Args:
        answer: Lo tecleado.

    Returns:
        "clip", "file", "live", "quit", o None si no se entiende.
    """
    return MENU_KEYS.get(answer.strip().lower())


def parse_clip_choice(answer: str, choices: List[ClipChoice]) -> Optional[Path]:
    """Traduce el numero tecleado en la lista de clips.

    Args:
        answer: Lo tecleado.
        choices: Clips ofrecidos, en el orden en que se enseñaron.

    Returns:
        La ruta elegida, o None si el numero no corresponde a ninguno.
    """
    answer = answer.strip()
    if not answer.isdigit():
        return None
    position = int(answer)
    if not 1 <= position <= len(choices):
        return None
    return choices[position - 1].path


def resolve_video(text: str) -> Optional[Path]:
    """Convierte lo que se teclea en una ruta de video utilizable.

    Se quitan las comillas porque al copiar una ruta en Windows vienen puestas,
    y se expande `~`. No se comprueba que OpenCV pueda abrirlo: de eso se
    encarga :func:`can_open`, que si tiene que abrir el fichero.

    Args:
        text: Ruta tecleada o pegada.

    Returns:
        La ruta, o None si esta vacia o no es un fichero.
    """
    limpio = text.strip().strip('"').strip("'").strip()
    if not limpio:
        return None
    path = Path(limpio).expanduser()
    return path if path.is_file() else None


def can_open(path: Path) -> bool:
    """Comprueba que OpenCV sabe leer el video.

    Args:
        path: Ruta del video.

    Returns:
        True si se puede abrir y devuelve al menos un fotograma.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return False
        ok, frame = capture.read()
        return bool(ok and frame is not None)
    finally:
        capture.release()


def warn_about(path: Path, config: AppConfig) -> None:
    """Avisa de lo que no va a funcionar con un video de fuera.

    Son dos cosas, y mas vale decirlas antes que dejar que parezcan fallos:

    - sin el JSON de metadatos no hay marca de tiempo UTC, y sin ella no se
      puede cruzar con las fichas ADS-B: saldra el avion pero no su ficha;
    - las zonas que se tapan para detectar son las de los rotulos fijos de
      Flightradar24. En un video de otra procedencia se tapara lo que haya en
      esas tres esquinas.

    Args:
        path: Video elegido.
        config: Configuracion de la aplicacion.
    """
    if not metadata_path_for(path, config.capture).is_file():
        _logger.warning(
            "%s no trae su JSON de metadatos: se vera el avion, pero SIN ficha "
            "de vuelo. La ficha necesita la marca de tiempo UTC para cruzarla "
            "con los datos ADS-B.",
            path.name,
        )

    capture = cv2.VideoCapture(str(path))
    size = (
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    capture.release()
    if size != EXPECTED_SIZE and size != (0, 0):
        _logger.warning(
            "%s es de %dx%d y el sistema esta hecho para %dx%d de "
            "Flightradar24. Funciona igual, pero las tres esquinas que se "
            "tapan para detectar son las de los rotulos de ese directo.",
            path.name,
            size[0],
            size[1],
            EXPECTED_SIZE[0],
            EXPECTED_SIZE[1],
        )


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------
def ask(prompt: str) -> str:
    """Pide algo por teclado.

    Args:
        prompt: Texto que se enseña.

    Returns:
        Lo tecleado, o cadena vacia si se corta la entrada.
    """
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        return ""


def pick_file_with_dialog() -> Optional[Path]:
    """Abre el selector de archivos del sistema, si se puede.

    Es mas comodo que pegar una ruta, pero no siempre esta: tkinter puede no
    estar instalado o no haber escritorio. En ese caso se devuelve None y se
    pide la ruta por teclado.

    Returns:
        El fichero elegido, o None si no se pudo abrir el dialogo o no se
        eligio nada.
    """
    try:
        import tkinter
        from tkinter import filedialog
    except ImportError:  # pragma: no cover - depende de la instalacion
        return None

    try:
        root = tkinter.Tk()
        root.withdraw()
        chosen = filedialog.askopenfilename(
            title="Elige un video",
            filetypes=[("Videos", " ".join(f"*{s}" for s in VIDEO_SUFFIXES))],
        )
        root.destroy()
    except Exception as error:  # pragma: no cover - depende del escritorio
        _logger.debug("No se pudo abrir el selector de archivos: %s", error)
        return None
    return Path(chosen) if chosen else None


def choose_own_video(config: AppConfig) -> Optional[Path]:
    """Deja elegir un video que el sistema no ha visto nunca.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        El video elegido, o None si se cancela o no se puede abrir.
    """
    chosen = pick_file_with_dialog()
    if chosen is None:
        chosen = resolve_video(ask("   Ruta del video (o Enter para volver): "))
    if chosen is None:
        _logger.info("No hay video que abrir.")
        return None

    if not can_open(chosen):
        _logger.error("OpenCV no puede abrir %s.", chosen)
        return None
    warn_about(chosen, config)
    return chosen


def choose_clip(config: AppConfig) -> Optional[Path]:
    """Enseña los clips disponibles y deja elegir uno.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        El clip elegido, o None si no hay o se cancela.
    """
    choices = clip_choices(config)
    if not choices:
        _logger.error(
            "No hay clips en %s. Grabalos con `python scripts/record_clips.py` "
            "lanzando a la vez `python scripts/track_flights.py`.",
            config.paths.clips,
        )
        return None

    print("\n   Clips con avion, del mas reciente al menos:")
    for position, choice in enumerate(choices, start=1):
        etiqueta = {"front": "de frente", "back": "de espaldas"}.get(choice.label, choice.label or "sin etiquetar")
        print(f"     [{position}] {choice.when}   {etiqueta}")
    return parse_clip_choice(ask("   Numero (o Enter para volver): "), choices)


def show_menu() -> Optional[str]:
    """Enseña el menu principal y lee la eleccion.

    Returns:
        "clip", "file", "live" o "quit"; None si no se entiende lo tecleado.
    """
    print("\n   Que quieres ver?")
    print("     [1] Un clip grabado        de los que tienen avion")
    print("     [2] Un video tuyo          que el sistema no ha visto nunca")
    print("     [3] El directo             AMPLIACION, necesita internet")
    print("     [q] Salir")
    return parse_menu_choice(ask("   Opcion: "))


def menu_loop(config: AppConfig, save_video: bool, show: bool) -> int:
    """Enseña el menu hasta que el usuario se va.

    Se vuelve al menu al terminar cada pase, para poder enseñar varios casos
    seguidos sin repetir el desbloqueo.

    Args:
        config: Configuracion de la aplicacion.
        save_video: Si se guarda el video anotado.
        show: Si se abre una ventana.

    Returns:
        El codigo de salida del ultimo pase, o 0 si no se ejecuto ninguno.
    """
    code = 0
    while True:
        option = show_menu()
        if option == "quit" or option is None:
            if option is None:
                _logger.info("Hasta luego.")
            return code
        if option == "live":
            code = run_on_stream(config, save_video, show)
            continue

        clip = choose_clip(config) if option == "clip" else choose_own_video(config)
        if clip is None:
            continue
        _logger.info("Trabajando sobre %s", clip.name)
        code = run_on_clip(config, clip, save_video, show)


# ---------------------------------------------------------------------------
# Los tres bloques
# ---------------------------------------------------------------------------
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
    """Ejecuta el sistema sobre un video grabado.

    Args:
        config: Configuracion de la aplicacion.
        clip: Video sobre el que trabajar.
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


# ---------------------------------------------------------------------------
# Entrada
# ---------------------------------------------------------------------------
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
            "Flujo completo: desbloqueo con la webcam y, si se consigue, un "
            "menu para elegir entre un clip grabado, un video propio o el "
            "directo."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Sin argumentos pide las tarjetas y despues enseña el menu. "
            "Dando un clip o --live se va directo a eso."
        ),
    )
    parser.add_argument(
        "clip",
        nargs="?",
        type=Path,
        default=None,
        help="Video sobre el que trabajar. Si se da, no se enseña el menu.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Ir directo al DIRECTO tras el desbloqueo, sin menu (ampliacion).",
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
    if args.clip is not None:
        if not can_open(args.clip):
            _logger.error("No se puede abrir %s.", args.clip)
            return 1
        warn_about(args.clip, config)
        return run_on_clip(config, args.clip, args.save_video, show)

    # Sin terminal interactiva no se puede enseñar un menu: se coge el clip
    # por defecto, que es lo que hacia antes de haberlo.
    if not sys.stdin.isatty():
        clip = default_clip(config)
        if clip is None:
            _logger.error("No hay clips en %s.", config.paths.clips)
            return 1
        _logger.info("Sin terminal interactiva: se usa %s", clip.name)
        return run_on_clip(config, clip, args.save_video, show)

    return menu_loop(config, args.save_video, show)


if __name__ == "__main__":
    raise SystemExit(main())
