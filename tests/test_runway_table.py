"""Tests del contraste de la tabla orientacion x cabecera de pista.

La tabla es la unica pieza del alcance base que no esta medida, y el sistema
se apoya en ella para decir «llegada» o «salida». Esto prueba el codigo que la
contrasta contra los clips anotados a mano, que es lo que la sacara de ser una
hipotesis.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from typing import List, Tuple

import pytest

from lanzarote_tracker.classification.arrival_departure import (
    PHASE_TABLE,
    FlightPhase,
    check_table,
)
from lanzarote_tracker.config import get_config

sys.path.insert(0, "scripts")

from label_movement import movement_config  # noqa: E402

Pairs = List[Tuple[str, str]]


def _agreeing(runway: str, count: int) -> Pairs:
    """Clips en los que la tabla acierta.

    Args:
        runway: Cabecera en uso.
        count: Clips de cada orientacion.

    Returns:
        Los pares (orientacion, movimiento).
    """
    movement = {FlightPhase.ARRIVAL: "landing", FlightPhase.DEPARTURE: "takeoff"}
    pairs: Pairs = []
    for orientation in ("front", "back"):
        phase = PHASE_TABLE[(orientation, runway)]
        pairs += [(orientation, movement[phase])] * count
    return pairs


def _disagreeing(runway: str, count: int) -> Pairs:
    """Clips en los que la tabla falla siempre.

    Args:
        runway: Cabecera en uso.
        count: Clips de cada orientacion.

    Returns:
        Los pares (orientacion, movimiento).
    """
    opposite = {"landing": "takeoff", "takeoff": "landing"}
    return [
        (orientation, opposite[movement])
        for orientation, movement in _agreeing(runway, count)
    ]


def test_a_table_that_always_hits_is_correct() -> None:
    """Si acierta en todos los clips, deja de ser una hipotesis."""
    evidence = check_table(_agreeing("03", 12), "03")

    assert evidence.total == 24
    assert evidence.rate == pytest.approx(1.0)
    assert evidence.verdict == "correcta"


def test_a_table_that_always_fails_means_the_other_runway() -> None:
    """Fallar siempre NO tumba el criterio: dice que la cabecera es la otra.

    Es la lectura que mas facil se hace mal. Acertar el 0 % con la 03 es
    exactamente acertar el 100 % con la 21, porque la tabla se invierte entera
    al cambiar de cabecera.
    """
    evidence = check_table(_disagreeing("03", 12), "03")

    assert evidence.rate == pytest.approx(0.0)
    assert evidence.verdict == "invertida"
    # Y con la otra cabecera, los mismos clips dan lo contrario.
    assert check_table(_disagreeing("03", 12), "21").verdict == "correcta"


def test_half_and_half_means_the_criterion_does_not_hold() -> None:
    """Quedarse por el medio si seria malo: la orientacion no prediria nada."""
    pairs = _agreeing("03", 12) + _disagreeing("03", 12)

    assert check_table(pairs, "03").verdict == "sin relacion"


def test_too_few_clips_give_no_verdict() -> None:
    """Con pocos clips no se da un numero que no se sostiene."""
    evidence = check_table(_agreeing("03", 3), "03", minimum=10)

    assert evidence.rate == pytest.approx(1.0)
    assert not evidence.enough
    assert evidence.verdict == "insuficiente"


def test_every_orientation_needs_its_own_clips() -> None:
    """No vale contrastar con clips de una sola orientacion.

    Con solo «de frente» el acierto podria ser del 100 % sin que la tabla
    prediga nada sobre «de espaldas».
    """
    pairs: Pairs = [("front", "landing")] * 40

    assert check_table(pairs, "03").verdict == "insuficiente"


def test_the_clips_without_a_usable_pair_are_ignored() -> None:
    """Los de perfil y los que solo ruedan no cuentan.

    Sobre los de perfil la tabla no predice nada, y «solo rueda» es justo la
    respuesta que se da cuando no se puede saber: contarlos seria inventar.
    """
    pairs = _agreeing("03", 12) + [
        ("unclear", "landing"),
        ("front", "taxiing"),
        ("back", "no_plane"),
    ]

    evidence = check_table(pairs, "03")

    assert evidence.total == 24
    assert evidence.verdict == "correcta"


def test_the_counts_are_broken_down_by_pair() -> None:
    """El recuento sale por combinacion, para poder leer la tabla entera."""
    pairs: Pairs = [("front", "landing")] * 7 + [("front", "takeoff")] * 3

    evidence = check_table(pairs, "03")

    assert evidence.counts[("front", "landing")] == 7
    assert evidence.counts[("front", "takeoff")] == 3
    assert evidence.agree == 7


def test_without_clips_there_is_nothing_to_report() -> None:
    """Sin clips anotados, el acierto es cero y no se divide por cero."""
    evidence = check_table([], "03")

    assert evidence.total == 0
    assert evidence.rate == pytest.approx(0.0)
    assert evidence.verdict == "insuficiente"


def test_an_unknown_runway_is_reported() -> None:
    """Una cabecera que no existe falla en vez de contrastar contra nada."""
    with pytest.raises(ValueError, match="Cabecera desconocida"):
        check_table(_agreeing("03", 12), "09")


# ---------------------------------------------------------------------------
# La configuracion con la que se anota el movimiento
# ---------------------------------------------------------------------------
def test_the_movement_annotation_goes_to_its_own_file() -> None:
    """El movimiento NO se mezcla con las etiquetas del clasificador.

    Son dos cosas distintas --orientacion y movimiento-- y confundirlas seria
    entrenar el clasificador contra si mismo.
    """
    config = get_config()
    moved = movement_config(config)

    assert moved.classification.annotations_filename == "movement.csv"
    assert moved.classification.annotations_filename != config.classification.annotations_filename
    assert set(moved.classification.labelling_keys.values()) == {
        "landing",
        "takeoff",
        "taxiing",
        "no_plane",
    }


def test_the_unusable_movement_labels_are_excluded() -> None:
    """«Solo rueda» y «sin avion» quedan fuera del contraste."""
    moved = movement_config(get_config())

    assert "taxiing" in moved.classification.excluded_labels
    assert "no_plane" in moved.classification.excluded_labels


def test_changing_the_movement_config_does_not_touch_the_original() -> None:
    """La configuracion es inmutable: se devuelve una copia.

    Si se modificara la original, el mismo proceso dejaria de poder leer las
    etiquetas de orientacion.
    """
    config = get_config()
    movement_config(config)

    assert config.classification.annotations_filename == "orientation.csv"
    assert "taxiing" not in config.classification.excluded_labels
