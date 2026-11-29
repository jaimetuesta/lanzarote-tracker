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

from main import build_parser, describe_sequence, latest_clip  # noqa: E402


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


def test_the_most_recent_clip_is_the_one_chosen(
    config: AppConfig, tmp_path: Path
) -> None:
    """Sin decir cual, se trabaja sobre el clip mas nuevo.

    Los nombres llevan la marca de tiempo UTC, asi que el orden alfabetico es
    el cronologico.

    Args:
        config: Configuracion de la aplicacion.
        tmp_path: Directorio temporal de pytest.
    """
    for name in ("clip_20261101T100000Z", "clip_20261128T161120Z", "clip_20261103T090000Z"):
        (tmp_path / f"{name}{config.capture.clip_extension}").write_bytes(b"")
    other = replace(config, paths=replace(config.paths, clips=tmp_path))

    chosen = latest_clip(other)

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

    assert latest_clip(empty) is None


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
