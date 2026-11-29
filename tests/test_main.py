"""Tests del flujo completo (`scripts/main.py`).

Solo se prueba lo que se puede probar sin webcam y sin clips de verdad: que
encuentra el clip sobre el que trabajar, que describe bien la secuencia de
tarjetas y que los argumentos encadenan las dos mitades como se espera. Los
bucles en si ya tienen sus tests en los modulos de cada bloque.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from lanzarote_tracker.config import AppConfig, get_config

sys.path.insert(0, "scripts")

from main import build_parser, default_clip, describe_sequence  # noqa: E402


@pytest.fixture()
def config() -> AppConfig:
    """Configuracion por defecto del proyecto."""
    return get_config()


def test_the_sequence_is_described_in_spanish(config: AppConfig) -> None:
    """La secuencia se escribe en palabras, para poder enseñarla al usuario.

    Args:
        config: Configuracion de la aplicacion.
    """
    text = describe_sequence(config)

    assert text == "circulo rojo -> triangulo verde -> cuadrado azul -> pentagono amarillo"


def test_an_unknown_shape_is_shown_as_it_comes(config: AppConfig) -> None:
    """Si alguien anade una forma nueva, se escribe tal cual en vez de fallar.

    Args:
        config: Configuracion de la aplicacion.
    """
    other = replace(
        config,
        security=replace(config.security, expected_sequence=(("hexagon", "red"),)),
    )

    assert describe_sequence(other) == "hexagon rojo"


def test_a_clip_with_a_plane_wins_over_the_most_recent(
    config: AppConfig, tmp_path: Path
) -> None:
    """Se elige un clip que enseñe algo, no el ultimo sin mas.

    ES UN FALLO QUE PASO DE VERDAD: de los 191 clips, 25 no tienen avion y 63
    lo tienen solo rodando de perfil. Cogiendo el ultimo salia uno de esos casi
    la mitad de las veces, y el sistema parecia roto haciendo lo correcto.

    Args:
        config: Configuracion de la aplicacion.
        tmp_path: Directorio temporal de pytest.
    """
    clips = tmp_path / "clips"
    clips.mkdir()
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    for name in ("clip_a", "clip_b", "clip_z"):
        (clips / f"{name}{config.capture.clip_extension}").write_bytes(b"")
    (annotations / config.classification.annotations_filename).write_text(
        """clip,label,frames,labelled_at
clip_a,front,12,2026-11-29T00:00:00Z
clip_b,unclear,12,2026-11-29T00:00:00Z
clip_z,no_plane,12,2026-11-29T00:00:00Z
""",
        encoding="utf-8",
    )
    other = replace(
        config,
        paths=replace(config.paths, clips=clips, annotations=annotations),
    )

    chosen = default_clip(other)

    assert chosen is not None
    # clip_z es el mas reciente por nombre, pero no tiene avion.
    assert chosen.stem == "clip_a"


def test_without_labels_the_most_recent_clip_is_used(
    config: AppConfig, tmp_path: Path
) -> None:
    """Sin etiquetas no hay forma de elegir mejor, y se avisa.

    Args:
        config: Configuracion de la aplicacion.
        tmp_path: Directorio temporal de pytest.
    """
    clips = tmp_path / "clips"
    clips.mkdir()
    for name in ("clip_20261101T100000Z", "clip_20261128T161120Z"):
        (clips / f"{name}{config.capture.clip_extension}").write_bytes(b"")
    other = replace(
        config,
        paths=replace(config.paths, clips=clips, annotations=tmp_path / "vacio"),
    )

    chosen = default_clip(other)

    assert chosen is not None
    assert chosen.stem == "clip_20261128T161120Z"


def test_without_clips_there_is_nothing_to_choose(
    config: AppConfig, tmp_path: Path
) -> None:
    """Sin clips se devuelve None, para poder avisar en vez de reventar.

    Args:
        config: Configuracion de la aplicacion.
        tmp_path: Directorio temporal de pytest.
    """
    empty = replace(config, paths=replace(config.paths, clips=tmp_path / "no_existe"))

    assert default_clip(empty) is None


def test_the_flow_runs_the_unlock_by_default(config: AppConfig) -> None:
    """Sin opciones se pide el desbloqueo: es la gracia del bloque de seguridad.

    Args:
        config: Configuracion de la aplicacion.
    """
    args = build_parser(config).parse_args([])

    assert not args.skip_unlock
    assert not args.live
    assert args.clip is None


def test_the_unlock_can_be_skipped_for_testing(config: AppConfig) -> None:
    """Se puede saltar el desbloqueo para probar solo la parte del aeropuerto.

    Args:
        config: Configuracion de la aplicacion.
    """
    args = build_parser(config).parse_args(["--skip-unlock", "data/clips/x.mp4"])

    assert args.skip_unlock
    assert args.clip == Path("data/clips/x.mp4")


def test_the_live_run_is_an_option_of_the_same_flow(config: AppConfig) -> None:
    """El directo se pide con --live, tras el mismo desbloqueo.

    Args:
        config: Configuracion de la aplicacion.
    """
    args = build_parser(config).parse_args(["--live"])

    assert args.live
    assert not args.skip_unlock


# ---------------------------------------------------------------------------
# Reproduccion de los clips a su velocidad real
# ---------------------------------------------------------------------------
from run_tracker import fit_to_width, frames_behind  # noqa: E402


def test_nothing_is_skipped_when_the_playback_keeps_up() -> None:
    """Si se va al dia no se salta nada."""
    # Un segundo transcurrido, 60 fps, 60 fotogramas consumidos: al dia.
    assert frames_behind(index=60, elapsed=1.0, fps=60.0) == 0


def test_the_frames_that_do_not_fit_are_skipped() -> None:
    """Procesando a la mitad de velocidad se salta la mitad.

    Es el caso real: clips a 60 fps y un sistema que procesa unos 26.
    """
    # Un segundo transcurrido y solo 26 fotogramas consumidos de los 60.
    assert frames_behind(index=26, elapsed=1.0, fps=60.0) == 34


def test_going_ahead_of_the_clip_skips_nothing() -> None:
    """Si se va por delante no se salta: se esperaria, no se adelanta."""
    assert frames_behind(index=120, elapsed=1.0, fps=60.0) == 0


def test_a_clip_without_a_frame_rate_is_not_paced() -> None:
    """Sin FPS no hay velocidad real a la que ir, y se procesa todo."""
    assert frames_behind(index=0, elapsed=10.0, fps=0.0) == 0


def test_the_frame_is_shrunk_only_for_the_window(config: AppConfig) -> None:
    """Mostrar 1080p cuesta y no aporta en una ventana de 1280.

    El proceso sigue con el fotograma entero: esto solo toca lo que se pinta.

    Args:
        config: Configuracion de la aplicacion.
    """
    import numpy as np

    big = np.zeros((1080, 1920, 3), dtype=np.uint8)
    small = np.zeros((360, 640, 3), dtype=np.uint8)

    assert fit_to_width(big, config).shape[1] == config.visualization.display_max_width
    # Lo que ya cabe no se toca, ni siquiera para copiarlo.
    assert fit_to_width(small, config) is small
