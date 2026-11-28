"""Prepara una carpeta ligera para pasar clips entre los dos ordenadores.

EL PROBLEMA. Un clip de 60 s a 1080p ocupa unos 100 MB, asi que 200 clips son
mas de 20 GB. Eso no se manda por ningun sitio comodo, y ademas no hace falta
mandarlo entero.

QUE NECESITA CADA PARTE DEL PROYECTO:

- El **seguimiento** (flujo optico Lucas-Kanade, meanShift) necesita fotogramas
  CONSECUTIVOS, asi que de eso si hace falta video de verdad. Pero con unos
  pocos clips basta para desarrollarlo.
- La **deteccion** y el **clasificador frente/espaldas** trabajan sobre
  fotogramas sueltos, uno cada tantos. Para eso el video sobra: basta con las
  imagenes.
- El **emparejamiento con las fichas de vuelo** solo necesita el JSON de cada
  clip, que pesa menos de un kilobyte.

Asi que este script copia los JSON de TODOS los clips, unos pocos clips
enteros repartidos a lo largo de la tanda, y fotogramas sueltos en JPEG del
resto. De 22 GB se baja a poco mas de uno.

Uso, en el ordenador donde estan los clips::

    python scripts/prepare_share.py --output C:\\envio
    python scripts/prepare_share.py --output C:\\envio --full 15 --frames 20
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

from lanzarote_tracker.capture.recorder import metadata_path_for
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config

_logger = get_logger(__name__)

#: Nombre del fichero de fichas de vuelo dentro de `data/flights/`.
FLIGHTS_FILENAME = "flights.jsonl"


def pick_spread(items: List[Path], count: int) -> List[Path]:
    """Elige `count` elementos repartidos a lo largo de la lista.

    Se reparten en vez de tomar los primeros para que cubran horas y luces
    distintas: diez clips seguidos de la misma tarde no aportan variedad.

    Args:
        items: Elementos, ya ordenados por nombre (que lleva la fecha).
        count: Cuantos elegir.

    Returns:
        Los elementos elegidos, en orden.
    """
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    step = len(items) / float(count)
    return [items[int(index * step)] for index in range(count)]


def extract_jpeg_frames(
    clip_path: Path,
    output_dir: Path,
    frames: int,
    quality: int,
) -> List[Path]:
    """Extrae fotogramas repartidos de un clip y los guarda en JPEG.

    Se reparten por todo el clip, no se toman los primeros: en los primeros
    segundos el avion suele estar todavia lejos o fuera de cuadro.

    Args:
        clip_path: Clip de origen.
        output_dir: Directorio donde se escriben los fotogramas.
        frames: Cuantos fotogramas extraer.
        quality: Calidad JPEG, de 1 a 100.

    Returns:
        Las rutas escritas.
    """
    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        _logger.warning("No se pudo abrir %s; se omite.", clip_path.name)
        return []

    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        capture.release()
        _logger.warning("%s no declara fotogramas; se omite.", clip_path.name)
        return []

    wanted = sorted({int(index * total / (frames + 1)) for index in range(1, frames + 1)})
    output_dir.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    index = 0
    target = 0
    try:
        while target < len(wanted):
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if index == wanted[target]:
                path = output_dir / f"{clip_path.stem}_f{index:06d}.jpg"
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                written.append(path)
                target += 1
            index += 1
    finally:
        capture.release()
    return written


def folder_size_mb(path: Path) -> float:
    """Calcula el tamano total de una carpeta en megabytes.

    Args:
        path: Carpeta a medir.

    Returns:
        El tamano en MB.
    """
    total = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    return total / (1024 * 1024)


def prepare(
    config: AppConfig,
    output: Path,
    full_clips: int,
    frames_per_clip: int,
    quality: int,
) -> Tuple[int, int, int]:
    """Monta la carpeta de envio.

    Args:
        config: Configuracion de la aplicacion.
        output: Carpeta de destino.
        full_clips: Cuantos clips se copian enteros.
        frames_per_clip: Fotogramas que se extraen de cada clip.
        quality: Calidad JPEG.

    Returns:
        Una tupla (clips enteros, metadatos copiados, fotogramas extraidos).

    Raises:
        FileNotFoundError: Si no hay clips que preparar.
    """
    clips_dir = Path(config.paths.clips)
    clips = sorted(clips_dir.glob(f"*{config.capture.clip_extension}"))
    if not clips:
        raise FileNotFoundError(
            f"No hay clips en {clips_dir}. Grabalos con "
            "`python scripts/record_clips.py --when-active`."
        )

    output.mkdir(parents=True, exist_ok=True)
    (output / "clips").mkdir(exist_ok=True)
    (output / "frames").mkdir(exist_ok=True)

    # 1. Los JSON de TODOS los clips. Sin la marca de tiempo UTC no se puede
    #    saber que avion salia en el clip, y pesan menos de un kilobyte.
    copied_metadata = 0
    for clip in clips:
        metadata = metadata_path_for(clip, config.capture)
        if metadata.is_file():
            shutil.copy2(metadata, output / "clips" / metadata.name)
            copied_metadata += 1

    if copied_metadata < len(clips):
        _logger.warning(
            "%d clips no tienen JSON. De esos no se sabra la hora exacta; el "
            "nombre del fichero da al menos el inicio.",
            len(clips) - copied_metadata,
        )

    # 2. Unos pocos clips enteros, repartidos: el seguimiento necesita
    #    fotogramas consecutivos y eso no se puede reconstruir de imagenes.
    chosen = pick_spread(clips, full_clips)
    for clip in chosen:
        shutil.copy2(clip, output / "clips" / clip.name)

    # 3. Fotogramas sueltos de todos, que es lo que usan la deteccion y el
    #    clasificador.
    total_frames = 0
    for position, clip in enumerate(clips, start=1):
        total_frames += len(
            extract_jpeg_frames(clip, output / "frames", frames_per_clip, quality)
        )
        if position % 25 == 0:
            _logger.info("Procesados %d de %d clips...", position, len(clips))

    # 4. Las fichas de vuelo, si existen: son las etiquetas del clasificador.
    flights = Path(config.paths.flight_records) / FLIGHTS_FILENAME
    if flights.is_file():
        shutil.copy2(flights, output / FLIGHTS_FILENAME)
        _logger.info("Incluidas las fichas de vuelo (%s).", FLIGHTS_FILENAME)
    else:
        _logger.warning(
            "No hay %s: los clips van SIN etiquetas de llegada/salida. Se "
            "pueden reconstruir despues con las consultas de OpenSky, que "
            "estan disponibles al dia siguiente.",
            flights,
        )

    return len(chosen), copied_metadata, total_frames


def main() -> int:
    """Punto de entrada del script.

    Returns:
        0 si termina correctamente, 1 si no hay clips.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Prepara una carpeta ligera con los clips para pasarlos a otro "
            "ordenador: los JSON de todos, unos pocos clips enteros y "
            "fotogramas sueltos en JPEG del resto."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Los clips enteros hacen falta para el seguimiento, que necesita "
            "fotogramas consecutivos. La deteccion y el clasificador se "
            "apanan con fotogramas sueltos."
        ),
    )
    config = get_config()
    parser.add_argument(
        "--output", type=Path, required=True, help="Carpeta donde se monta el envio."
    )
    parser.add_argument(
        "--clips",
        type=Path,
        default=None,
        help="Carpeta con los clips. Por defecto, data/clips del proyecto.",
    )
    parser.add_argument(
        "--full", type=int, default=10, help="Cuantos clips se copian enteros."
    )
    parser.add_argument(
        "--frames", type=int, default=12, help="Fotogramas que se extraen de cada clip."
    )
    parser.add_argument(
        "--quality", type=int, default=85, help="Calidad JPEG, de 1 a 100."
    )
    args = parser.parse_args()

    setup_logging(config.debug)
    if args.clips is not None:
        from dataclasses import replace

        config = replace(config, paths=replace(config.paths, clips=args.clips))

    try:
        full, metadata, frames = prepare(
            config, args.output, args.full, args.frames, args.quality
        )
    except FileNotFoundError as error:
        _logger.error("%s", error)
        return 1

    size = folder_size_mb(args.output)
    print()
    print(f"Preparado en {args.output}")
    print(f"  {metadata} ficheros de metadatos")
    print(f"  {full} clips enteros")
    print(f"  {frames} fotogramas sueltos")
    print(f"  {size:.0f} MB en total")
    print()
    print("Comprimelo y mandalo. En el otro ordenador, los clips y sus JSON van")
    print("a data/clips/ y los fotogramas a data/frames/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
