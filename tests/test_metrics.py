"""Tests de las metricas con las que se mide el clasificador.

Son el codigo que produce los numeros del informe, asi que conviene que esten
atados: un fallo aqui no se nota al ejecutar, solo sale como un resultado
demasiado bueno.
"""

from __future__ import annotations

import pytest

from lanzarote_tracker.classification.metrics import (
    NO_MAJORITY,
    abstention_rate,
    accuracy,
    balanced_accuracy,
    by_clip,
    class_recalls,
    confusion,
    majority_baseline,
    mean_and_deviation,
)


# --- Referencia de la clase mayoritaria --------------------------------------


def test_the_baseline_is_the_most_frequent_class_and_its_share() -> None:
    """La referencia es decir siempre la clase que mas abunda."""
    truth = ["front"] * 7 + ["back"] * 3

    best, share = majority_baseline(truth)

    assert best == "front"
    assert share == pytest.approx(0.7)


def test_the_baseline_breaks_ties_the_same_way_every_time() -> None:
    """Con dos clases igual de frecuentes la referencia no cambia al azar."""
    truth = ["front", "back", "front", "back"]

    assert majority_baseline(truth) == majority_baseline(list(reversed(truth)))


def test_the_baseline_without_labels_is_reported() -> None:
    """Sin etiquetas no hay referencia que calcular."""
    with pytest.raises(ValueError):
        majority_baseline([])


# --- Acierto y exactitud equilibrada -----------------------------------------


def test_abstaining_counts_as_a_miss_in_the_plain_accuracy() -> None:
    """No pronunciarse no es acertar.

    Es deliberado: lo que cuesta la abstencion se mide aparte, pero no se
    regala como si fuera un acierto.
    """
    truth = ["front", "back"]

    assert accuracy(truth, ["front", NO_MAJORITY]) == pytest.approx(0.5)


def test_the_baseline_always_scores_fifty_percent_balanced() -> None:
    """Decir siempre la misma clase da 50 % equilibrado con dos clases.

    Es el motivo de dar la exactitud equilibrada: su acierto a secas es alto
    cuando las clases son desiguales, pero equilibrado siempre es el mismo
    numero y por eso la comparacion es honesta.
    """
    truth = ["front"] * 9 + ["back"]
    predicted = ["front"] * 10

    assert accuracy(truth, predicted) == pytest.approx(0.9)
    assert balanced_accuracy(truth, predicted) == pytest.approx(0.5)


def test_with_three_classes_the_constant_baseline_scores_a_third() -> None:
    """Con tres clases, decir siempre la misma da un tercio equilibrado."""
    truth = ["front"] * 8 + ["back"] * 4 + ["unclear"] * 4
    predicted = ["front"] * 16

    assert balanced_accuracy(truth, predicted) == pytest.approx(1 / 3)


def test_the_balanced_accuracy_does_not_weight_by_how_many_there_are() -> None:
    """Acertar toda la clase pequena cuenta tanto como acertar la grande."""
    truth = ["front"] * 90 + ["back"] * 10
    # Acierta la clase pequena entera y la mitad de la grande.
    predicted = ["front"] * 45 + ["back"] * 45 + ["back"] * 10

    assert balanced_accuracy(truth, predicted) == pytest.approx(0.75)


def test_the_recalls_only_cover_the_classes_that_exist() -> None:
    """Una clase que se predice pero que no esta no tiene acierto que medir."""
    recalls = class_recalls(["front", "front"], ["front", "unclear"])

    assert sorted(recalls) == ["front"]
    assert recalls["front"] == pytest.approx(0.5)


def test_the_abstention_rate_counts_the_empty_predictions() -> None:
    """La proporcion de veces que no se da veredicto."""
    assert abstention_rate(["front", NO_MAJORITY, "back", NO_MAJORITY]) == pytest.approx(0.5)
    assert abstention_rate([]) == pytest.approx(0.0)


def test_the_confusion_matrix_counts_every_pair() -> None:
    """Cada combinacion verdadera/predicha se cuenta una vez."""
    matrix = confusion(["front", "front", "back"], ["front", "back", "back"])

    assert matrix[("front", "front")] == 1
    assert matrix[("front", "back")] == 1
    assert matrix[("back", "back")] == 1
    assert ("back", "front") not in matrix


# --- Agregacion por clip -----------------------------------------------------


def test_the_clip_takes_the_most_voted_prediction() -> None:
    """Los recortes de un clip votan y gana el mas votado."""
    clips = ["clip_a"] * 3 + ["clip_b"] * 3
    truth = ["front"] * 3 + ["back"] * 3
    predicted = ["front", "front", "back", "back", "back", "front"]

    clip_truth, clip_predicted = by_clip(clips, truth, predicted)

    assert clip_truth == ["front", "back"]
    assert clip_predicted == ["front", "back"]


def test_one_bad_crop_does_not_change_the_clip() -> None:
    """Un recorte mal clasificado no decide el clip entero.

    Es la razon de agregar: el clasificador se equivoca en recortes sueltos y
    el sistema decide sobre el clip.
    """
    clips = ["clip_a"] * 10
    truth = ["front"] * 10
    predicted = ["front"] * 9 + ["back"]

    _, clip_predicted = by_clip(clips, truth, predicted)

    assert clip_predicted == ["front"]


def test_without_the_required_margin_the_clip_has_no_verdict() -> None:
    """Un clip reñido se queda sin prediccion, igual que en marcha.

    `PhaseDecider` exige la misma ventaja: si aqui se midiera con mayoria
    simple, el numero del informe describiria otro sistema.
    """
    clips = ["clip_a"] * 10
    truth = ["front"] * 10
    predicted = ["front"] * 6 + ["back"] * 4

    # Ventaja de 2 votos sobre 10: supera el 10 % pero no el 30 %.
    assert by_clip(clips, truth, predicted, 0.1)[1] == ["front"]
    assert by_clip(clips, truth, predicted, 0.3)[1] == [NO_MAJORITY]


def test_a_tie_never_gives_a_verdict() -> None:
    """Un empate no es una mayoria ni con margen cero."""
    clips = ["clip_a"] * 4
    truth = ["front"] * 4
    predicted = ["front", "front", "back", "back"]

    assert by_clip(clips, truth, predicted)[1] == [NO_MAJORITY]


def test_the_clips_come_back_sorted_by_name() -> None:
    """El orden es el del nombre del clip, no el de llegada de los recortes.

    `train_classifier.py --cruzada` empareja cada clip con su prediccion por posicion, asi
    que el orden es parte del contrato.
    """
    clips = ["clip_c", "clip_a", "clip_b"]
    truth = ["back", "front", "unclear"]

    clip_truth, _ = by_clip(clips, truth, truth)

    assert clip_truth == ["front", "unclear", "back"]


# --- Media y desviacion entre pliegues ---------------------------------------


def test_the_deviation_is_the_sample_one() -> None:
    """Divide entre n-1: los pliegues son una muestra, no la poblacion."""
    mean, deviation = mean_and_deviation([0.5, 0.7])

    assert mean == pytest.approx(0.6)
    assert deviation == pytest.approx(0.1414213, abs=1e-6)


def test_a_single_fold_has_no_deviation() -> None:
    """Con una sola medida, cero es lo unico que se puede decir."""
    assert mean_and_deviation([0.8]) == (pytest.approx(0.8), pytest.approx(0.0))


def test_the_deviation_without_measurements_is_reported() -> None:
    """Sin medidas no hay media que calcular."""
    with pytest.raises(ValueError):
        mean_and_deviation([])
