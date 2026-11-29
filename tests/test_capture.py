"""Tests de la captura: clips, metadatos, fotogramas y division del dataset.

No se toca la red: los clips se generan con `cv2.VideoWriter` sobre fotogramas
sinteticos, que es exactamente lo que escribe el grabador.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

from lanzarote_tracker.capture.frames import (
    SPLIT_NAMES,
    extract_frames,
    folds_to_splits,
    frame_offset_seconds,
    read_splits,
    split_by_clip,
    stratified_folds,
    write_splits,
)
from lanzarote_tracker.capture.recorder import (
    ClipMetadata,
    build_clip_name,
    clip_time_utc,
    load_clip_metadata,
    metadata_path_for,
)
from lanzarote_tracker.config import CaptureConfig, ClassificationConfig, get_config


@pytest.fixture()
def capture_config() -> CaptureConfig:
    """Configuracion de captura por defecto."""
    return get_config().capture


def make_clip(path: Path, frames: int, fps: float = 25.0, size=(64, 48)) -> Path:
    """Genera un clip sintetico con un numero conocido de fotogramas.

    Args:
        path: Ruta del clip a escribir.
        frames: Numero de fotogramas.
        fps: FPS del clip.
        size: Tamano (ancho, alto).

    Returns:
        La ruta del clip escrito.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened(), "No se pudo crear el clip de prueba"
    try:
        for index in range(frames):
            frame = np.full((size[1], size[0], 3), index % 256, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


# --- Nombres y metadatos ----------------------------------------------------
def test_clip_name_carries_the_utc_timestamp(capture_config: CaptureConfig) -> None:
    """El nombre del clip lleva su hora de inicio en UTC."""
    moment = datetime(2026, 11, 27, 17, 30, 0, tzinfo=timezone.utc)
    assert build_clip_name(moment, capture_config) == "clip_20261127T173000Z.mp4"


def test_clip_name_converts_to_utc(capture_config: CaptureConfig) -> None:
    """Una hora con otra zona horaria se convierte a UTC, no se copia tal cual."""
    from datetime import timedelta

    madrid = timezone(timedelta(hours=1))
    moment = datetime(2026, 11, 27, 18, 30, 0, tzinfo=madrid)
    assert build_clip_name(moment, capture_config) == "clip_20261127T173000Z.mp4"


def test_metadata_path_sits_next_to_the_clip(capture_config: CaptureConfig) -> None:
    """El JSON acompana al clip con el mismo nombre."""
    path = metadata_path_for(Path("data/clips/clip_20261127T173000Z.mp4"), capture_config)
    assert path.name == "clip_20261127T173000Z.json"


def make_metadata(tmp_path: Path, **overrides) -> ClipMetadata:
    """Construye unos metadatos de prueba.

    Args:
        tmp_path: Directorio temporal.
        **overrides: Campos a sobreescribir.

    Returns:
        Los metadatos.
    """
    started = datetime(2026, 11, 27, 17, 30, 0, tzinfo=timezone.utc)
    defaults = dict(
        clip_path=tmp_path / "clip_20261127T173000Z.mp4",
        started_at_utc=started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        started_at_unix=int(started.timestamp()),
        duration_seconds=60.0,
        fps=25.0,
        effective_fps=25.0,
        width=1920,
        height=1080,
        frame_count=1500,
        source_url="https://www.youtube.com/watch?v=test",
    )
    defaults.update(overrides)
    return ClipMetadata(**defaults)


def test_metadata_round_trip(tmp_path: Path, capture_config: CaptureConfig) -> None:
    """Los metadatos escritos se vuelven a leer igual."""
    metadata = make_metadata(tmp_path)
    json_path = metadata_path_for(metadata.clip_path, capture_config)
    json_path.write_text(
        json.dumps(metadata.to_json(), indent=2), encoding="utf-8"
    )
    loaded = load_clip_metadata(metadata.clip_path, capture_config)
    assert loaded == metadata


def test_missing_metadata_is_reported(
    tmp_path: Path, capture_config: CaptureConfig
) -> None:
    """Sin JSON no se sabe cuando se grabo: hay que avisar, no seguir."""
    with pytest.raises(FileNotFoundError, match="marca de tiempo"):
        load_clip_metadata(tmp_path / "clip_sin_json.mp4", capture_config)


def test_clip_time_adds_the_offset(tmp_path: Path) -> None:
    """La hora de un fotograma es la del clip mas su desplazamiento.

    Es lo que hace falta para cruzar un fotograma concreto con las fichas: no
    vale la hora de inicio si el avion aparece en el segundo 40.
    """
    metadata = make_metadata(tmp_path)
    moment = clip_time_utc(metadata, offset_seconds=40.0)
    assert moment == datetime(2026, 11, 27, 17, 30, 40, tzinfo=timezone.utc)


# --- Extraccion de fotogramas -----------------------------------------------
def test_extract_frames_respects_the_step(
    tmp_path: Path, capture_config: CaptureConfig
) -> None:
    """Se guarda uno de cada `frame_step` fotogramas."""
    clip = make_clip(tmp_path / "clips" / "clip_a.mp4", frames=20)
    config = replace(capture_config, frame_step=5)
    written = extract_frames(clip, tmp_path / "frames", config)
    assert len(written) == 4


def test_extracted_frames_go_to_a_folder_per_clip(
    tmp_path: Path, capture_config: CaptureConfig
) -> None:
    """Cada clip tiene su subdirectorio: de ahi depende dividir por clips."""
    clip = make_clip(tmp_path / "clips" / "clip_a.mp4", frames=10)
    config = replace(capture_config, frame_step=5)
    written = extract_frames(clip, tmp_path / "frames", config)
    assert all(path.parent.name == "clip_a" for path in written)


def test_frame_names_carry_the_clip_index(
    tmp_path: Path, capture_config: CaptureConfig
) -> None:
    """El nombre lleva el indice DENTRO DEL CLIP, no el del conjunto extraido.

    Es lo que permite reconstruir en que segundo aparece cada fotograma.
    """
    clip = make_clip(tmp_path / "clips" / "clip_a.mp4", frames=10)
    config = replace(capture_config, frame_step=5)
    written = extract_frames(clip, tmp_path / "frames", config)
    assert [path.stem for path in written] == ["frame_000000", "frame_000005"]


def test_extract_frames_rejects_a_missing_clip(
    tmp_path: Path, capture_config: CaptureConfig
) -> None:
    """Un clip que no existe se avisa."""
    with pytest.raises(FileNotFoundError):
        extract_frames(tmp_path / "no_existe.mp4", tmp_path / "frames", capture_config)


def test_extract_frames_rejects_a_zero_step(
    tmp_path: Path, capture_config: CaptureConfig
) -> None:
    """Un paso de 0 seria un bucle infinito o una division por cero."""
    clip = make_clip(tmp_path / "clips" / "clip_a.mp4", frames=4)
    with pytest.raises(ValueError):
        extract_frames(clip, tmp_path / "frames", replace(capture_config, frame_step=0))


def test_frame_offset_in_seconds() -> None:
    """El indice del fotograma y los FPS dan el segundo del clip."""
    assert frame_offset_seconds("frame_000250.png", fps=25.0, frame_step=5) == 10.0


def test_frame_offset_must_use_the_effective_fps(tmp_path: Path) -> None:
    """Con los FPS declarados en vez de los reales, el instante sale mal.

    El directo declara 60 FPS y entrega unos 22. Un fotograma del segundo 12
    se situaria en el 4.5, suficiente para cruzarlo con la ficha equivocada.
    """
    metadata = make_metadata(tmp_path, fps=60.0, effective_fps=22.4)
    con_declarados = frame_offset_seconds("frame_000269.png", metadata.fps, 1)
    con_reales = frame_offset_seconds("frame_000269.png", metadata.effective_fps, 1)
    assert con_declarados == pytest.approx(4.48, abs=0.01)
    assert con_reales == pytest.approx(12.0, abs=0.1)


def test_frame_offset_rejects_a_bad_name() -> None:
    """Un nombre sin indice no se puede situar en el tiempo."""
    with pytest.raises(ValueError):
        frame_offset_seconds("imagen.png", fps=25.0, frame_step=5)


# --- Division del dataset ---------------------------------------------------
@pytest.fixture()
def classification_config() -> ClassificationConfig:
    """Configuracion de clasificacion por defecto."""
    return get_config().classification


def test_split_assigns_every_clip_exactly_once(
    classification_config: ClassificationConfig,
) -> None:
    """Ningun clip se pierde ni se repite entre particiones."""
    names = [f"clip_{index:02d}" for index in range(20)]
    splits = split_by_clip(names, classification_config)
    assigned = [name for partition in SPLIT_NAMES for name in splits[partition]]
    assert sorted(assigned) == sorted(names)
    assert len(assigned) == len(set(assigned))


def test_split_never_cuts_a_clip_between_partitions(
    classification_config: ClassificationConfig,
) -> None:
    """Un clip entero cae en una sola particion.

    Es la regla que protege las metricas: dos fotogramas del mismo clip son
    casi identicos.
    """
    names = [f"clip_{index:02d}" for index in range(20)]
    splits = split_by_clip(names, classification_config)
    for first in SPLIT_NAMES:
        for second in SPLIT_NAMES:
            if first < second:
                assert not set(splits[first]) & set(splits[second])


def test_split_is_reproducible(classification_config: ClassificationConfig) -> None:
    """La misma semilla da el mismo reparto."""
    names = [f"clip_{index:02d}" for index in range(20)]
    assert split_by_clip(names, classification_config) == split_by_clip(
        names, classification_config
    )


def test_a_different_seed_changes_the_split(
    classification_config: ClassificationConfig,
) -> None:
    """Cambiar la semilla cambia el reparto."""
    names = [f"clip_{index:02d}" for index in range(20)]
    other = replace(classification_config, random_state=7)
    assert split_by_clip(names, classification_config) != split_by_clip(names, other)


def test_validation_and_test_are_never_empty(
    classification_config: ClassificationConfig,
) -> None:
    """Con pocos clips, el redondeo tiende a dejar val y test vacios.

    Si eso pasa no se puede medir nada, asi que se les garantiza un clip.
    """
    names = ["clip_a", "clip_b", "clip_c"]
    splits = split_by_clip(names, classification_config)
    for partition in SPLIT_NAMES:
        assert splits[partition], f"La particion '{partition}' ha quedado vacia"


def test_split_needs_at_least_one_clip_per_partition(
    classification_config: ClassificationConfig,
) -> None:
    """Con menos clips que particiones no hay division posible."""
    with pytest.raises(ValueError, match="al menos"):
        split_by_clip(["clip_a", "clip_b"], classification_config)


def test_split_rejects_ratios_that_do_not_add_up(
    classification_config: ClassificationConfig,
) -> None:
    """Unas proporciones que no suman 1 son un error de configuracion."""
    broken = replace(classification_config, split_ratios=(0.5, 0.2, 0.2))
    with pytest.raises(ValueError, match="suman"):
        split_by_clip([f"clip_{i}" for i in range(10)], broken)


def test_split_ignores_duplicate_names(
    classification_config: ClassificationConfig,
) -> None:
    """Un clip repetido en la entrada no acaba en dos particiones."""
    names = [f"clip_{index:02d}" for index in range(10)] * 2
    splits = split_by_clip(names, classification_config)
    assigned = [name for partition in SPLIT_NAMES for name in splits[partition]]
    assert len(assigned) == len(set(assigned)) == 10


def test_splits_round_trip(
    tmp_path: Path, classification_config: ClassificationConfig
) -> None:
    """La division escrita se vuelve a leer igual."""
    paths = replace(get_config().paths, splits=tmp_path)
    names = [f"clip_{index:02d}" for index in range(12)]
    splits = split_by_clip(names, classification_config)
    write_splits(splits, paths)
    assert read_splits(paths) == splits


def test_reading_missing_splits_is_reported(tmp_path: Path) -> None:
    """Sin particiones escritas se dice como crearlas."""
    paths = replace(get_config().paths, splits=tmp_path / "vacio")
    with pytest.raises(FileNotFoundError, match="build_dataset"):
        read_splits(paths)


# --- Disparo por trafico real -----------------------------------------------
def test_high_overflight_does_not_trigger() -> None:
    """Un avion de crucero sobre el aeropuerto no es una operacion."""
    from lanzarote_tracker.capture.trigger import is_operating
    from lanzarote_tracker.config import get_config

    config = get_config()
    assert is_operating({"alt_baro": 35000}, config) is False


def test_low_aircraft_triggers() -> None:
    """Un avion bajo y cerca justifica grabar."""
    from lanzarote_tracker.capture.trigger import is_operating
    from lanzarote_tracker.config import get_config

    config = get_config()
    assert is_operating({"alt_baro": 1200}, config) is True


def test_aircraft_on_ground_triggers() -> None:
    """Un avion en tierra tambien: puede estar a punto de despegar."""
    from lanzarote_tracker.capture.trigger import is_operating
    from lanzarote_tracker.config import get_config

    assert is_operating({"alt_baro": "ground"}, get_config()) is True


def test_aircraft_without_altitude_does_not_trigger() -> None:
    """Sin altura utilizable no se puede decidir, asi que no se graba."""
    from lanzarote_tracker.capture.trigger import is_operating
    from lanzarote_tracker.config import get_config

    assert is_operating({}, get_config()) is False


def test_active_aircraft_filters_the_list() -> None:
    """De una lista mezclada solo quedan los que operan."""
    from lanzarote_tracker.capture.trigger import active_aircraft
    from lanzarote_tracker.config import get_config

    aircraft = [
        {"hex": "alto", "alt_baro": 35000},
        {"hex": "bajo", "alt_baro": 900},
        {"hex": "suelo", "alt_baro": "ground"},
    ]
    found = active_aircraft(aircraft, get_config())
    assert [item["hex"] for item in found] == ["bajo", "suelo"]


def test_trigger_thresholds_are_wider_than_the_runway_ones() -> None:
    """El disparo vigila mas lejos y mas alto que la deteccion de operaciones.

    Si se esperase a que el avion ya estuviera EN la pista, se empezaria a
    grabar con el aterrizaje ya hecho.
    """
    config = get_config()
    assert config.capture.trigger_radius_nm > config.identification.search_radius_nm
    assert config.capture.trigger_altitude_ft > config.identification.max_altitude_ft


# --- Preparacion de un envio ligero -----------------------------------------
def test_spread_picks_from_across_the_whole_run() -> None:
    """Los clips enteros se reparten, no se toman los primeros.

    Diez clips seguidos de la misma tarde no dan variedad de luz ni de hora.
    """
    import sys

    sys.path.insert(0, "scripts")
    from prepare_share import pick_spread

    items = [Path(f"clip_{index:03d}.mp4") for index in range(100)]
    chosen = pick_spread(items, 5)
    assert len(chosen) == 5
    assert chosen[0] == items[0]
    assert chosen[-1].name > "clip_070.mp4", "deberia llegar hasta el final de la tanda"


def test_spread_handles_asking_for_more_than_there_are() -> None:
    """Pedir mas clips de los que hay devuelve todos, sin repetir."""
    import sys

    sys.path.insert(0, "scripts")
    from prepare_share import pick_spread

    items = [Path(f"clip_{index}.mp4") for index in range(3)]
    assert pick_spread(items, 10) == items
    assert pick_spread(items, 0) == []


def test_shared_frames_are_spread_through_the_clip(tmp_path: Path) -> None:
    """Los fotogramas se reparten por todo el clip, no se toman los primeros.

    En los primeros segundos el avion suele estar lejos o fuera de cuadro.
    """
    import sys

    sys.path.insert(0, "scripts")
    from prepare_share import extract_jpeg_frames

    clip = make_clip(tmp_path / "clip_a.mp4", frames=100)
    written = extract_jpeg_frames(clip, tmp_path / "out", frames=4, quality=85)
    assert len(written) == 4
    indices = [int(path.stem.split("_f")[-1]) for path in written]
    assert indices[0] > 0, "no deberia empezar por el primer fotograma"
    assert max(indices) > 50, "deberia llegar a la segunda mitad del clip"


def test_sharing_a_broken_clip_does_not_crash(tmp_path: Path) -> None:
    """Un clip ilegible se omite con un aviso, no rompe la preparacion."""
    import sys

    sys.path.insert(0, "scripts")
    from prepare_share import extract_jpeg_frames

    broken = tmp_path / "roto.mp4"
    broken.write_bytes(b"esto no es un video")
    assert extract_jpeg_frames(broken, tmp_path / "out", frames=4, quality=85) == []


# ---------------------------------------------------------------------------
# Division estratificada: cada clase en las tres particiones
# ---------------------------------------------------------------------------
def test_stratifying_makes_the_test_part_stop_depending_on_the_seed(
    classification_config: ClassificationConfig,
) -> None:
    """Sin estratificar, cuanta clase minoritaria hay en test es cuestion de suerte.

    Es el motivo de que `split_by_clip` acepte las etiquetas. Con 75 clips de
    una clase y 27 de la otra, que es la proporcion del etiquetado real,
    repartir al azar deja en test desde ninguno hasta siete clips de la clase
    minoritaria segun la semilla, y nada avisa de que el test no esta midiendo
    esa clase. Estratificando sale siempre lo mismo.

    Args:
        classification_config: Configuracion de clasificacion.
    """
    labels = {f"clip_{index:03d}": ("front" if index < 75 else "back") for index in range(102)}
    names = sorted(labels)

    def minority_in_test(stratify: bool, seed: int) -> int:
        """Cuenta los clips de la clase minoritaria que caen en test.

        Args:
            stratify: Si se pasan las etiquetas al repartir.
            seed: Semilla del reparto.

        Returns:
            El numero de clips "back" en la particion de test.
        """
        config = replace(classification_config, random_state=seed)
        splits = split_by_clip(names, config, labels if stratify else None)
        return sum(1 for clip in splits["test"] if labels[clip] == "back")

    at_random = {minority_in_test(False, seed) for seed in range(10)}
    stratified = {minority_in_test(True, seed) for seed in range(10)}

    assert len(stratified) == 1, f"El reparto estratificado deberia ser estable: {stratified}."
    assert len(at_random) > 1, "El reparto al azar deberia depender de la semilla."
    assert min(at_random) < min(stratified), (
        "Al azar hay semillas peores que el reparto estratificado; si no, este "
        "test ya no esta comprobando nada."
    )


def test_a_stratified_split_keeps_every_class_in_every_part(
    classification_config: ClassificationConfig,
) -> None:
    """Con las etiquetas, las tres particiones conservan las dos clases.

    Args:
        classification_config: Configuracion de clasificacion.
    """
    labels = {f"clip_{index:03d}": ("front" if index < 75 else "back") for index in range(102)}
    names = sorted(labels)

    for seed in range(10):
        config = replace(classification_config, random_state=seed)
        splits = split_by_clip(names, config, labels)
        for part in ("train", "val", "test"):
            present = {labels[clip] for clip in splits[part]}
            assert present == {"front", "back"}, f"{part} con la semilla {seed}: {present}"


def test_a_stratified_split_uses_every_clip_once(
    classification_config: ClassificationConfig,
) -> None:
    """Ningun clip se pierde ni cae en dos particiones.

    Que un clip cayera en train y en test a la vez inflaria las metricas sin
    que se notara, que es justo lo que la division por clips quiere evitar.

    Args:
        classification_config: Configuracion de clasificacion.
    """
    labels = {f"clip_{index:03d}": ("front" if index % 3 else "back") for index in range(40)}
    names = sorted(labels)

    splits = split_by_clip(names, classification_config, labels)
    placed = [clip for part in splits.values() for clip in part]

    assert sorted(placed) == names
    assert len(placed) == len(set(placed))


def test_a_class_with_too_few_clips_is_reported(
    classification_config: ClassificationConfig,
) -> None:
    """Una clase que no llega a las tres particiones se avisa por su nombre.

    Args:
        classification_config: Configuracion de clasificacion.
    """
    labels = {f"clip_{index:03d}": ("front" if index < 20 else "back") for index in range(22)}

    with pytest.raises(ValueError, match="'back'"):
        split_by_clip(sorted(labels), classification_config, labels)


# --- Pliegues de la validacion cruzada ---------------------------------------


def _fold_labels(front: int, back: int) -> dict:
    """Etiquetas de prueba con dos clases desiguales.

    Args:
        front: Clips de la clase mayoritaria.
        back: Clips de la minoritaria.

    Returns:
        Un diccionario clip -> etiqueta.
    """
    labels = {f"clip_f{index:03d}": "front" for index in range(front)}
    labels.update({f"clip_b{index:03d}": "back" for index in range(back)})
    return labels


def test_every_clip_falls_in_exactly_one_fold() -> None:
    """Cada clip se mide una sola vez: esa es la razon de ser de los pliegues."""
    labels = _fold_labels(50, 20)

    folds = stratified_folds(sorted(labels), labels, 5, 42)
    placed = [clip for fold in folds for clip in fold]

    assert len(folds) == 5
    assert sorted(placed) == sorted(labels)
    assert len(placed) == len(set(placed))


def test_the_folds_keep_the_proportion_of_each_class() -> None:
    """Ningun pliegue se queda sin la clase minoritaria.

    Sin estratificar, un pliegue podria no tener ninguna y su exactitud
    equilibrada mediria otra cosa que la de los demas.
    """
    labels = _fold_labels(50, 20)

    folds = stratified_folds(sorted(labels), labels, 5, 42)

    for fold in folds:
        minority = sum(1 for clip in fold if labels[clip] == "back")
        assert 3 <= minority <= 5


def test_the_folds_are_reproducible_and_depend_on_the_seed() -> None:
    """La misma semilla da los mismos pliegues y otra semilla da otros."""
    labels = _fold_labels(50, 20)

    assert stratified_folds(sorted(labels), labels, 5, 42) == stratified_folds(
        sorted(labels), labels, 5, 42
    )
    assert stratified_folds(sorted(labels), labels, 5, 42) != stratified_folds(
        sorted(labels), labels, 5, 7
    )


def test_a_class_with_fewer_clips_than_folds_is_reported() -> None:
    """Pedir mas pliegues que clips de la clase minoritaria se avisa.

    Dejaria algun pliegue sin esa clase, que es justo lo que la
    estratificacion evita.
    """
    labels = _fold_labels(50, 3)

    with pytest.raises(ValueError, match="'back'"):
        stratified_folds(sorted(labels), labels, 5, 42)


def test_fewer_than_two_folds_is_reported() -> None:
    """Con un solo pliegue no hay nada con que entrenar."""
    labels = _fold_labels(10, 10)

    with pytest.raises(ValueError, match="2 pliegues"):
        stratified_folds(sorted(labels), labels, 1, 42)


def test_training_and_test_never_share_a_clip() -> None:
    """El pliegue reservado no aparece en el entrenamiento.

    Es la condicion que hace valido el numero: un clip de entrenamiento medido
    luego daria recortes casi identicos a los vistos.
    """
    labels = _fold_labels(50, 20)
    folds = stratified_folds(sorted(labels), labels, 5, 42)

    for index in range(len(folds)):
        train, test = folds_to_splits(folds, index)
        assert not set(train) & set(test)
        assert sorted(train + test) == sorted(labels)
        assert tuple(test) == folds[index]


def test_an_impossible_fold_index_is_reported() -> None:
    """Reservar un pliegue que no existe falla en vez de medir de menos."""
    labels = _fold_labels(50, 20)
    folds = stratified_folds(sorted(labels), labels, 5, 42)

    with pytest.raises(IndexError):
        folds_to_splits(folds, 5)
