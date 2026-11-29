"""Tests del clasificador de orientacion y de su dataset.

Las imagenes de prueba son sinteticas pero CON TEXTURA: SIFT busca esquinas y
gradientes, asi que sobre un rectangulo liso no encuentra nada y los tests no
probarian el pipeline sino el caso degenerado.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from lanzarote_tracker.classification.annotations import ClipLabel
from lanzarote_tracker.classification.arrival_departure import (
    PHASE_TABLE,
    FlightPhase,
    PhaseDecider,
    infer_phase,
)
from lanzarote_tracker.classification.base import Orientation
from lanzarote_tracker.classification.bow import BowOrientationClassifier
from lanzarote_tracker.classification.dataset import (
    CROP_EXTENSION,
    crop_box,
    crops_by_clip,
    load_split,
    majority_label,
    save_crop,
)
from lanzarote_tracker.classification.factory import create_classifier
from lanzarote_tracker.config import ClassificationConfig, PathsConfig, get_config

Image = np.ndarray


@pytest.fixture()
def classification() -> ClassificationConfig:
    """Configuracion pequena, para que los tests no tarden.

    Returns:
        La configuracion con un vocabulario diminuto.
    """
    return replace(
        get_config().classification,
        vocabulary_size=8,
        kmeans_restarts=2,
        vocabulary_max_descriptors=5000,
    )


def textured_patch(seed: int, bright: bool) -> Image:
    """Crea un recorte con textura, separable de los de la otra clase.

    Args:
        seed: Semilla, para que cada recorte sea distinto.
        bright: Si las formas van claras sobre oscuro o al reves.

    Returns:
        Un recorte BGR de 96x140.
    """
    generator = np.random.default_rng(seed)
    background, ink = ((20, 235) if bright else (235, 20))
    patch = np.full((96, 140, 3), background, dtype=np.uint8)
    for _ in range(9):
        x, y = int(generator.integers(5, 110)), int(generator.integers(5, 70))
        if bright:
            cv2.rectangle(patch, (x, y), (x + 22, y + 18), (ink, ink, ink), -1)
        else:
            cv2.circle(patch, (x, y), 11, (ink, ink, ink), -1)
    return cv2.GaussianBlur(patch, (3, 3), 0)


@pytest.fixture()
def training_set() -> Tuple[List[Image], List[str]]:
    """Un conjunto de entrenamiento minimo con las dos clases.

    Returns:
        Los recortes y sus etiquetas.
    """
    images: List[Image] = []
    labels: List[str] = []
    for index in range(10):
        images.append(textured_patch(index, bright=True))
        labels.append("front")
        images.append(textured_patch(100 + index, bright=False))
        labels.append("back")
    return images, labels


# ---------------------------------------------------------------------------
# bow: SIFT + K-means + SVM
# ---------------------------------------------------------------------------
def test_sift_finds_descriptors_in_a_textured_patch(
    classification: ClassificationConfig,
) -> None:
    """Un recorte con textura da descriptores de 128 componentes.

    Args:
        classification: Configuracion de clasificacion.
    """
    classifier = BowOrientationClassifier(classification)

    descriptors = classifier.extract_descriptors(textured_patch(0, bright=True))

    assert descriptors is not None
    assert descriptors.shape[1] == 128


def test_a_flat_patch_has_no_descriptors(classification: ClassificationConfig) -> None:
    """Sobre un recorte liso SIFT no encuentra nada y se avisa con None.

    Pasa de verdad: un avion blanco pequeno contra el cielo puede quedar casi
    sin gradientes. Devolver None en vez de reventar deja que `fit` lo
    descarte y siga.

    Args:
        classification: Configuracion de clasificacion.
    """
    classifier = BowOrientationClassifier(classification)

    assert classifier.extract_descriptors(np.full((80, 80, 3), 128, dtype=np.uint8)) is None


def test_an_empty_patch_is_rejected(classification: ClassificationConfig) -> None:
    """Un recorte vacio se avisa en vez de dar un error raro de OpenCV.

    Args:
        classification: Configuracion de clasificacion.
    """
    classifier = BowOrientationClassifier(classification)

    with pytest.raises(ValueError, match="vacio"):
        classifier.extract_descriptors(np.zeros((0, 10, 3), dtype=np.uint8))


def test_the_histogram_is_normalised(
    classification: ClassificationConfig, training_set: Tuple[List[Image], List[str]]
) -> None:
    """El histograma suma 1, asi que no depende de cuantos puntos haya.

    Es el motivo de normalizarlo: un recorte grande da muchos mas descriptores
    que uno pequeno y, sin normalizar, el SVM aprenderia el tamano del recorte
    en vez de la orientacion.

    Args:
        classification: Configuracion de clasificacion.
        training_set: Recortes y etiquetas.
    """
    images, labels = training_set
    classifier = BowOrientationClassifier(classification)
    classifier.fit(images, labels)

    histogram = classifier.build_histogram(classifier.extract_descriptors(images[0]))

    assert histogram.shape == (classification.vocabulary_size,)
    assert histogram.sum() == pytest.approx(1.0)


def test_a_patch_without_descriptors_gives_an_empty_histogram(
    classification: ClassificationConfig, training_set: Tuple[List[Image], List[str]]
) -> None:
    """Sin descriptores el histograma es todo ceros, no un error.

    Args:
        classification: Configuracion de clasificacion.
        training_set: Recortes y etiquetas.
    """
    images, labels = training_set
    classifier = BowOrientationClassifier(classification)
    classifier.fit(images, labels)

    histogram = classifier.build_histogram(None)

    assert histogram.shape == (classification.vocabulary_size,)
    assert not histogram.any()


def test_the_classifier_learns_two_separable_classes(
    classification: ClassificationConfig, training_set: Tuple[List[Image], List[str]]
) -> None:
    """Con dos clases claramente distintas, acierta lo que ya ha visto.

    No mide la calidad del modelo, solo que el pipeline entero esta bien
    conectado: SIFT, vocabulario, histograma y SVM.

    Args:
        classification: Configuracion de clasificacion.
        training_set: Recortes y etiquetas.
    """
    images, labels = training_set
    classifier = BowOrientationClassifier(classification)
    classifier.fit(images, labels)

    predictions = [classifier.predict(image).label for image in images]
    hits = sum(1 for real, guess in zip(labels, predictions) if real == guess)

    assert hits >= int(0.9 * len(labels))


def test_the_confidence_grows_away_from_the_boundary(
    classification: ClassificationConfig, training_set: Tuple[List[Image], List[str]]
) -> None:
    """La confianza va de 0,5 (en la frontera) hacia 1 (lejos de ella).

    Args:
        classification: Configuracion de clasificacion.
        training_set: Recortes y etiquetas.
    """
    images, labels = training_set
    classifier = BowOrientationClassifier(classification)
    classifier.fit(images, labels)

    for image in images:
        confidence = classifier.predict(image).confidence
        assert 0.5 <= confidence <= 1.0


def test_predicting_before_training_says_so(classification: ClassificationConfig) -> None:
    """Sin entrenar, el mensaje dice como entrenarlo.

    Args:
        classification: Configuracion de clasificacion.
    """
    classifier = BowOrientationClassifier(classification)

    assert not classifier.is_fitted
    with pytest.raises(RuntimeError, match="train_classifier"):
        classifier.predict(textured_patch(0, bright=True))


def test_training_with_a_single_class_is_rejected(
    classification: ClassificationConfig,
) -> None:
    """Con una sola orientacion no hay nada que distinguir.

    Args:
        classification: Configuracion de clasificacion.
    """
    classifier = BowOrientationClassifier(classification)
    images = [textured_patch(index, bright=True) for index in range(4)]

    with pytest.raises(ValueError, match="orientaciones|clase"):
        classifier.fit(images, ["front"] * 4)


def test_mismatched_images_and_labels_are_rejected(
    classification: ClassificationConfig,
) -> None:
    """Una etiqueta por recorte, y si no se avisa.

    Args:
        classification: Configuracion de clasificacion.
    """
    classifier = BowOrientationClassifier(classification)
    images = [textured_patch(index, bright=True) for index in range(4)]

    with pytest.raises(ValueError, match="etiqueta por recorte"):
        classifier.fit(images, ["front", "back"])


def test_a_saved_model_predicts_the_same_after_loading(
    classification: ClassificationConfig,
    training_set: Tuple[List[Image], List[str]],
    tmp_path: Path,
) -> None:
    """Guardar y cargar no cambia lo que el clasificador decide.

    Args:
        classification: Configuracion de clasificacion.
        training_set: Recortes y etiquetas.
        tmp_path: Directorio temporal.
    """
    images, labels = training_set
    trained = BowOrientationClassifier(classification)
    trained.fit(images, labels)
    before = [trained.predict(image).label for image in images]
    trained.save(tmp_path)

    loaded = BowOrientationClassifier(classification)
    loaded.load(tmp_path)

    assert loaded.is_fitted
    assert [loaded.predict(image).label for image in images] == before


def test_loading_a_model_that_is_not_there_says_how_to_train_it(
    classification: ClassificationConfig, tmp_path: Path
) -> None:
    """Sin modelo guardado, el mensaje dice como crearlo.

    Args:
        classification: Configuracion de clasificacion.
        tmp_path: Directorio temporal.
    """
    classifier = BowOrientationClassifier(classification)

    with pytest.raises(FileNotFoundError, match="train_classifier"):
        classifier.load(tmp_path)


def test_the_factory_builds_bow(classification: ClassificationConfig) -> None:
    """La fabrica devuelve el backend que dice la configuracion.

    Args:
        classification: Configuracion de clasificacion.
    """
    assert create_classifier(replace(classification, backend="bow")).name == "bow"


# ---------------------------------------------------------------------------
# dataset: recortes y agregacion por clip
# ---------------------------------------------------------------------------
def test_a_box_is_cropped_from_the_frame() -> None:
    """El recorte sale de donde dice la caja."""
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[20:60, 30:90] = 255

    crop = crop_box(frame, (30, 20, 60, 40))

    assert crop.shape[:2] == (40, 60)
    assert crop.all()


def test_a_box_that_sticks_out_is_clipped() -> None:
    """Una caja que se sale del fotograma se ajusta en vez de dar vacio.

    El seguidor puede devolver una caja que se sale cuando el avion esta
    saliendo del encuadre; recortarla sin ajustar daria un array vacio y el
    fallo aparecerla mucho despues, dentro de SIFT.
    """
    frame = np.full((100, 200, 3), 128, dtype=np.uint8)

    crop = crop_box(frame, (180, 90, 60, 40))

    assert crop.shape[0] > 0 and crop.shape[1] > 0
    assert crop.shape[:2] == (10, 20)


def test_a_box_entirely_outside_the_frame_is_rejected() -> None:
    """Una caja que no toca el fotograma se avisa."""
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="ningun pixel"):
        crop_box(frame, (500, 500, 30, 30))


def test_a_margin_grows_the_crop() -> None:
    """El margen agranda el recorte por los cuatro lados."""
    frame = np.full((200, 200, 3), 128, dtype=np.uint8)

    tight = crop_box(frame, (80, 80, 40, 40))
    padded = crop_box(frame, (80, 80, 40, 40), margin=0.25)

    assert padded.shape[0] > tight.shape[0]
    assert padded.shape[1] > tight.shape[1]


def test_crops_are_saved_and_grouped_by_clip(tmp_path: Path) -> None:
    """Los recortes se guardan por clip y se recuperan en orden.

    Args:
        tmp_path: Directorio temporal.
    """
    paths = replace(get_config().paths, crops=tmp_path / "crops")
    image = textured_patch(0, bright=True)
    for stem in ("frame_000060", "frame_000000", "frame_000030"):
        save_crop(image, "clip_A", stem, paths)
    save_crop(image, "clip_B", "frame_000000", paths)

    grouped = crops_by_clip(paths)

    assert sorted(grouped) == ["clip_A", "clip_B"]
    assert [path.name for path in grouped["clip_A"]] == [
        f"frame_000000{CROP_EXTENSION}",
        f"frame_000030{CROP_EXTENSION}",
        f"frame_000060{CROP_EXTENSION}",
    ]


def test_a_split_loads_its_crops_with_the_clip_label(tmp_path: Path) -> None:
    """Cada recorte llega con la etiqueta de SU clip y con el clip de origen.

    El clip de origen hace falta para medir por clip: sin el, un clip con
    muchos fotogramas pesaria mas que otro en la media.

    Args:
        tmp_path: Directorio temporal.
    """
    paths = replace(get_config().paths, crops=tmp_path / "crops")
    labels = {
        "clip_A": ClipLabel("clip_A", "front", 2),
        "clip_B": ClipLabel("clip_B", "back", 1),
    }
    save_crop(textured_patch(0, bright=True), "clip_A", "frame_000000", paths)
    save_crop(textured_patch(1, bright=True), "clip_A", "frame_000030", paths)
    save_crop(textured_patch(2, bright=False), "clip_B", "frame_000000", paths)

    images, names, sources = load_split(["clip_A", "clip_B"], labels, paths)

    assert len(images) == len(names) == len(sources) == 3
    assert names == ["front", "front", "back"]
    assert sources == ["clip_A", "clip_A", "clip_B"]


def test_a_clip_without_crops_is_simply_absent(tmp_path: Path) -> None:
    """Un clip sin recortes no rompe la carga de la particion.

    Args:
        tmp_path: Directorio temporal.
    """
    paths = replace(get_config().paths, crops=tmp_path / "crops")
    labels = {"clip_A": ClipLabel("clip_A", "front", 1)}
    save_crop(textured_patch(0, bright=True), "clip_A", "frame_000000", paths)

    images, names, _ = load_split(["clip_A", "clip_sin_recortes"], labels, paths)

    assert len(images) == 1
    assert names == ["front"]


@pytest.mark.parametrize(
    ("votes", "expected"),
    [
        (["front", "front", "back"], "front"),
        (["back", "back", "front"], "back"),
        (["front"], "front"),
        ([], None),
        # Un empate NO es una mayoria: el clip se queda sin prediccion, igual
        # que PhaseDecider no se pronuncia en marcha.
        (["front", "back"], None),
        (["front", "back", "unclear"], None),
    ],
)
def test_the_clip_decides_by_majority(votes: List[str], expected: str) -> None:
    """El clip se queda con la orientacion mas votada por sus recortes.

    Args:
        votes: Predicciones de los recortes.
        expected: Lo que debe salir.
    """
    assert majority_label(votes) == expected


# ---------------------------------------------------------------------------
# arrival_departure: orientacion + pista -> llegada o salida
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("label", "runway", "expected"),
    [
        ("front", "03", FlightPhase.ARRIVAL),
        ("back", "03", FlightPhase.DEPARTURE),
        ("front", "21", FlightPhase.DEPARTURE),
        ("back", "21", FlightPhase.ARRIVAL),
    ],
)
def test_the_runway_in_use_flips_the_meaning_of_the_orientation(
    label: str, runway: str, expected: FlightPhase
) -> None:
    """La misma orientacion significa lo contrario segun la cabecera en uso.

    Es el motivo de que haga falta la pista: ver un avion de frente no dice por
    si solo si llega o sale.

    Args:
        label: Orientacion clasificada.
        runway: Cabecera en uso.
        expected: Fase que debe salir.
    """
    assert infer_phase(Orientation(label), runway) == expected


def test_an_unknown_runway_is_rejected() -> None:
    """Una cabecera que no es de GCRR se avisa y dice donde se configura."""
    with pytest.raises(ValueError, match="Cabecera desconocida"):
        infer_phase(Orientation("front"), "09")


def test_an_orientation_the_table_does_not_know_gives_unknown() -> None:
    """Si el clasificador no se pronuncia, tampoco se deduce la fase."""
    assert infer_phase(Orientation("de perfil"), "03") == FlightPhase.UNKNOWN


def test_there_is_no_verdict_until_enough_coherent_frames(
    classification: ClassificationConfig,
) -> None:
    """Hasta reunir decision_frames coherentes no hay veredicto.

    Args:
        classification: Configuracion de clasificacion.
    """
    config = replace(classification, decision_frames=4, runway_in_use="03")
    decider = PhaseDecider(config)

    decisions = [decider.update(Orientation("front")) for _ in range(4)]

    assert [item.phase for item in decisions[:3]] == [FlightPhase.UNKNOWN] * 3
    assert decisions[3].phase == FlightPhase.ARRIVAL
    assert decisions[3].confidence == pytest.approx(1.0)


def test_one_bad_frame_does_not_change_the_verdict(
    classification: ClassificationConfig,
) -> None:
    """Un fotograma mal clasificado no vuelca la decision ni la retira.

    Es justo para lo que esta el decisor: la ficha en pantalla no puede ir
    cambiando de "llegada" a "salida" por un fotograma suelto.

    Args:
        classification: Configuracion de clasificacion.
    """
    config = replace(classification, decision_frames=3, runway_in_use="03")
    decider = PhaseDecider(config)

    for _ in range(3):
        decider.update(Orientation("front"))
    intruder = decider.update(Orientation("back"))

    assert intruder.phase == FlightPhase.ARRIVAL
    assert intruder.confidence == pytest.approx(0.75)


def test_a_tie_is_not_a_majority_and_nothing_is_decided(
    classification: ClassificationConfig,
) -> None:
    """La decision cambia cuando de verdad cambia la mayoria, no antes.

    Es lo que distingue la mayoria de la racha: hacen falta mas votos que la
    otra fase, no un tramo seguido con suerte.

    Args:
        classification: Configuracion de clasificacion.
    """
    config = replace(classification, decision_frames=2, runway_in_use="03")
    decider = PhaseDecider(config)

    for _ in range(3):
        decider.update(Orientation("front"))
    # Tres votos de espaldas igualan, pero no superan: sigue mandando el lider.
    for _ in range(3):
        decider.update(Orientation("back"))
    tied = decider.update(None)
    flipped = decider.update(Orientation("back"))

    assert tied.phase == FlightPhase.UNKNOWN
    assert flipped.phase == FlightPhase.DEPARTURE


def test_a_frame_without_a_plane_does_not_vote(
    classification: ClassificationConfig,
) -> None:
    """Un fotograma sin avion no cuenta, porque no es evidencia de nada.

    No es lo mismo que un avion de perfil: ese SI vota, y vota por no
    pronunciarse.

    Args:
        classification: Configuracion de clasificacion.
    """
    config = replace(classification, decision_frames=3, runway_in_use="03")
    decider = PhaseDecider(config)

    decider.update(Orientation("front"))
    decider.update(Orientation("front"))
    gap = decider.update(None)

    assert gap.phase == FlightPhase.UNKNOWN
    assert gap.frames == 2
    assert decider.frames == 3
    # El hueco no ha contado: basta un voto mas para llegar a los tres.
    assert decider.update(Orientation("front")).phase == FlightPhase.ARRIVAL


def test_resetting_forgets_everything(classification: ClassificationConfig) -> None:
    """Tras reiniciar hay que volver a reunir los fotogramas.

    Args:
        classification: Configuracion de clasificacion.
    """
    config = replace(classification, decision_frames=2, runway_in_use="03")
    decider = PhaseDecider(config)

    decider.update(Orientation("front"))
    decider.update(Orientation("front"))
    decider.reset()

    assert decider.frames == 0
    assert decider.update(Orientation("front")).phase == FlightPhase.UNKNOWN


def test_a_decider_without_frames_to_decide_is_rejected(
    classification: ClassificationConfig,
) -> None:
    """Con decision_frames a cero no se decidiria nunca, y se avisa.

    Args:
        classification: Configuracion de clasificacion.
    """
    with pytest.raises(ValueError, match="decision_frames"):
        PhaseDecider(replace(classification, decision_frames=0))


def test_the_configured_runway_is_one_of_the_known_ones() -> None:
    """La cabecera que trae la configuracion esta en la tabla.

    Si se cambiase a una cabecera sin fila en la tabla, el sistema fallaria en
    marcha y no al arrancar.
    """
    config = get_config().classification
    assert (("front", config.runway_in_use)) in PHASE_TABLE
    assert set(config.available_runways) == {key[1] for key in PHASE_TABLE}


# ---------------------------------------------------------------------------
# Tres clases: el sistema tiene que poder abstenerse
# ---------------------------------------------------------------------------
@pytest.fixture()
def three_class_set() -> Tuple[List[Image], List[str]]:
    """Conjunto de entrenamiento con las TRES clases.

    Returns:
        Los recortes y sus etiquetas.
    """
    images: List[Image] = []
    labels: List[str] = []
    for index in range(8):
        images.append(textured_patch(index, bright=True))
        labels.append("front")
        images.append(textured_patch(100 + index, bright=False))
        labels.append("back")
        # Una tercera textura, ni una cosa ni la otra: rayas.
        patch = np.full((96, 140, 3), 128, dtype=np.uint8)
        for offset in range(0, 140, 12):
            cv2.line(patch, (offset + index, 0), (offset + index, 96), (15, 15, 15), 4)
        images.append(cv2.GaussianBlur(patch, (3, 3), 0))
        labels.append("unclear")
    return images, labels


def test_the_confidence_is_well_defined_with_three_classes(
    classification: ClassificationConfig, three_class_set: Tuple[List[Image], List[str]]
) -> None:
    """Con tres clases la confianza sigue entre 0,5 y 1.

    Es un fallo que no da ningun error: con dos clases `decision_function`
    devuelve un solo numero con signo, y con tres devuelve uno por clase.
    Quedarse con la primera componente, como valia para dos, daria un numero
    sin significado y nadie se enteraria.

    Args:
        classification: Configuracion de clasificacion.
        three_class_set: Recortes y etiquetas de las tres clases.
    """
    images, labels = three_class_set
    classifier = BowOrientationClassifier(classification)
    classifier.fit(images, labels)

    for image in images:
        orientation = classifier.predict(image)
        assert orientation.label in {"front", "back", "unclear"}
        assert 0.5 <= orientation.confidence <= 1.0


def test_a_profile_prediction_makes_the_system_abstain(
    classification: ClassificationConfig,
) -> None:
    """Clasificar "de perfil" deja al decisor sin veredicto.

    Es el motivo entero de la tercera clase: antes el clasificador tenia que
    elegir entre llegada y salida aunque el avion fuera de perfil, y acababa
    dando una respuesta equivocada con toda seguridad.

    Args:
        classification: Configuracion de clasificacion.
    """
    config = replace(classification, decision_frames=3, runway_in_use="03")
    decider = PhaseDecider(config)

    decisions = [decider.update(Orientation("unclear")) for _ in range(5)]

    assert all(item.phase == FlightPhase.UNKNOWN for item in decisions)


def test_the_profile_class_is_in_the_table_but_has_no_phase() -> None:
    """"De perfil" es una clase que se aprende, pero no deduce ninguna fase."""
    config = get_config().classification

    assert "unclear" in config.class_names
    assert "unclear" not in config.excluded_labels
    assert infer_phase(Orientation("unclear"), config.runway_in_use) == FlightPhase.UNKNOWN
