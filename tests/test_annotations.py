"""Tests de las etiquetas de orientacion puestas a mano.

Toda la logica del etiquetado vive en
:mod:`lanzarote_tracker.classification.annotations` precisamente para poder
probarla aqui sin abrir ninguna ventana: `scripts/label_orientation.py` solo
pone la ventana y las teclas.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import List

import pytest

from lanzarote_tracker.classification.annotations import (
    ClipLabel,
    annotations_path,
    append_label,
    clip_name_of,
    frames_by_clip,
    label_counts,
    load_labels,
    pending_clips,
    rewrite_labels,
    summarize,
    usable_labels,
    utc_stamp,
)
from lanzarote_tracker.config import ClassificationConfig, PathsConfig, get_config


@pytest.fixture()
def paths(tmp_path: Path) -> PathsConfig:
    """Rutas del proyecto apuntando a un directorio temporal.

    Args:
        tmp_path: Directorio temporal de pytest.

    Returns:
        Las rutas, con `frames` y `annotations` dentro del temporal.
    """
    return replace(
        get_config().paths,
        frames=tmp_path / "frames",
        annotations=tmp_path / "annotations",
    )


@pytest.fixture()
def classification() -> ClassificationConfig:
    """Configuracion de clasificacion por defecto."""
    return get_config().classification


def _write_frame(path: Path) -> None:
    """Crea un fichero de imagen vacio, que basta para agrupar por nombre.

    Args:
        path: Ruta del fotograma.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


# ---------------------------------------------------------------------------
# De que clip es cada fotograma
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        ("clip_20261128T121109Z/frame_000030.png", "clip_20261128T121109Z"),
        ("clip_20261128T121109Z_f000315.jpg", "clip_20261128T121109Z"),
        ("clip_20261128T121109Z_f000315.JPG", "clip_20261128T121109Z"),
        ("clip_20261127T163737Z/frame_000000.jpeg", "clip_20261127T163737Z"),
    ],
)
def test_the_clip_of_a_frame_is_recognised(relative: str, expected: str) -> None:
    """Se admiten los dos repartos de fotogramas que hay en data/frames.

    Uno viene de `extract_frames.py` (una carpeta por clip) y el otro del envio
    ligero de `prepare_share.py` (sueltos, con el clip en el nombre).

    Args:
        relative: Ruta del fotograma.
        expected: Clip al que pertenece.
    """
    assert clip_name_of(Path(relative)) == expected


@pytest.mark.parametrize(
    "relative",
    [
        "notas.txt",
        "clip_20261128T121109Z/metadatos.json",
        "suelto/imagen.png",
        "clip_mal_puesto.jpg",
    ],
)
def test_a_file_that_is_not_a_frame_is_ignored(relative: str) -> None:
    """Lo que no es un fotograma de un clip no se agrupa con ninguno.

    Args:
        relative: Ruta del fichero.
    """
    assert clip_name_of(Path(relative)) is None


def test_frames_are_grouped_by_clip_and_sorted(paths: PathsConfig) -> None:
    """Los fotogramas se agrupan por clip y quedan en orden temporal.

    El orden importa: el mosaico ensena el clip de principio a fin, asi que
    las casillas tienen que ir en el orden en que se grabaron. Como el nombre
    lleva el indice del fotograma, ordenar por nombre basta.

    Args:
        paths: Rutas del proyecto.
    """
    root = Path(paths.frames)
    for name in ("f000900", "f000315", "f000630"):
        _write_frame(root / f"clip_20261128T121109Z_{name}.jpg")
    for index in (60, 0, 30):
        _write_frame(root / "clip_20261127T163737Z" / f"frame_{index:06d}.png")
    _write_frame(root / "esto_no_es_un_clip.jpg")

    grouped = frames_by_clip(paths)

    assert sorted(grouped) == ["clip_20261127T163737Z", "clip_20261128T121109Z"]
    assert [path.name for path in grouped["clip_20261128T121109Z"]] == [
        "clip_20261128T121109Z_f000315.jpg",
        "clip_20261128T121109Z_f000630.jpg",
        "clip_20261128T121109Z_f000900.jpg",
    ]
    assert [path.name for path in grouped["clip_20261127T163737Z"]] == [
        "frame_000000.png",
        "frame_000030.png",
        "frame_000060.png",
    ]


def test_no_frames_at_all_is_not_an_error(paths: PathsConfig) -> None:
    """Sin fotogramas se devuelve vacio en vez de reventar.

    Args:
        paths: Rutas del proyecto.
    """
    assert frames_by_clip(paths) == {}


# ---------------------------------------------------------------------------
# Guardar y leer las etiquetas
# ---------------------------------------------------------------------------
def test_a_label_is_written_and_read_back(
    paths: PathsConfig, classification: ClassificationConfig
) -> None:
    """Lo que se guarda se vuelve a leer igual, con su cabecera CSV.

    Args:
        paths: Rutas del proyecto.
        classification: Configuracion de clasificacion.
    """
    label = ClipLabel(clip="clip_A", label="front", frames=12, labelled_at=utc_stamp())
    written = append_label(label, paths, classification)

    assert written == annotations_path(paths, classification)
    assert written.read_text(encoding="utf-8").startswith("clip,label,frames,labelled_at")

    recovered = load_labels(paths, classification)
    assert recovered["clip_A"].label == "front"
    assert recovered["clip_A"].frames == 12
    assert recovered["clip_A"].labelled_at == label.labelled_at


def test_each_label_is_written_as_it_is_decided(
    paths: PathsConfig, classification: ClassificationConfig
) -> None:
    """Cortar el etiquetado a medias no pierde lo ya hecho.

    Es la razon de escribir una etiqueta por vez en vez de todas al final:
    etiquetar 190 clips es largo y se hace en varias sentadas.

    Args:
        paths: Rutas del proyecto.
        classification: Configuracion de clasificacion.
    """
    append_label(ClipLabel("clip_A", "front", 12), paths, classification)
    assert set(load_labels(paths, classification)) == {"clip_A"}

    append_label(ClipLabel("clip_B", "back", 12), paths, classification)
    assert set(load_labels(paths, classification)) == {"clip_A", "clip_B"}


def test_relabelling_a_clip_keeps_the_last_decision(
    paths: PathsConfig, classification: ClassificationConfig
) -> None:
    """Repasar un clip y cambiarle la etiqueta gana sobre la anterior.

    Asi `--review` puede corregir anadiendo una linea, sin reescribir el CSV
    entero y sin riesgo de dejarlo a medias.

    Args:
        paths: Rutas del proyecto.
        classification: Configuracion de clasificacion.
    """
    append_label(ClipLabel("clip_A", "front", 12), paths, classification)
    append_label(ClipLabel("clip_A", "back", 12), paths, classification)

    recovered = load_labels(paths, classification)
    assert len(recovered) == 1
    assert recovered["clip_A"].label == "back"


def test_labels_that_do_not_exist_yet_are_no_labels(
    paths: PathsConfig, classification: ClassificationConfig
) -> None:
    """Antes de etiquetar nada no hay fichero y no es un error.

    Args:
        paths: Rutas del proyecto.
        classification: Configuracion de clasificacion.
    """
    assert load_labels(paths, classification) == {}


def test_a_broken_row_does_not_lose_the_rest(
    paths: PathsConfig, classification: ClassificationConfig
) -> None:
    """Una linea incompleta se salta y las demas se leen igual.

    Args:
        paths: Rutas del proyecto.
        classification: Configuracion de clasificacion.
    """
    path = annotations_path(paths, classification)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "clip,label,frames,labelled_at\n"
        "clip_A,front,12,2026-11-29T10:00:00Z\n"
        ",back,12,2026-11-29T10:01:00Z\n"
        "clip_C,,12,2026-11-29T10:02:00Z\n"
        "clip_D,back,no-es-un-numero,2026-11-29T10:03:00Z\n",
        encoding="utf-8",
    )

    recovered = load_labels(paths, classification)

    assert set(recovered) == {"clip_A", "clip_D"}
    assert recovered["clip_D"].frames == 0


# ---------------------------------------------------------------------------
# Avance y uso de las etiquetas
# ---------------------------------------------------------------------------
def test_only_the_unlabelled_clips_are_pending() -> None:
    """Al volver a etiquetar se empieza por donde se dejo."""
    available = ["clip_A", "clip_B", "clip_C"]
    labelled = {"clip_B": ClipLabel("clip_B", "front", 12)}

    assert pending_clips(available, labelled) == ["clip_A", "clip_C"]


def test_the_profile_clips_train_but_the_empty_ones_do_not() -> None:
    """De perfil ES una clase; sin avion no.

    Un clip de perfil ensena al clasificador a NO pronunciarse, que es
    justo lo que le faltaba cuando solo habia dos clases. Uno sin avion no
    ensena nada, pero se guarda etiquetado para no volver a mirarlo al seguir
    etiquetando otro dia.
    """
    labels: List[ClipLabel] = [
        ClipLabel("clip_A", "front", 12),
        ClipLabel("clip_B", "back", 12),
        ClipLabel("clip_C", "unclear", 12),
        ClipLabel("clip_D", "no_plane", 12),
    ]

    assert [label.clip for label in usable_labels(labels)] == [
        "clip_A",
        "clip_B",
        "clip_C",
    ]
    assert label_counts(labels) == {"front": 1, "back": 1, "unclear": 1, "no_plane": 1}


def test_the_excluded_labels_are_the_ones_that_do_not_train(
    classification: ClassificationConfig,
) -> None:
    """La configuracion y `ClipLabel.is_usable` dicen lo mismo.

    Args:
        classification: Configuracion de clasificacion.
    """
    for name in classification.labelling_keys.values():
        excluded = name in classification.excluded_labels
        assert ClipLabel("clip_A", name).is_usable is not excluded


def test_every_label_has_its_own_key(classification: ClassificationConfig) -> None:
    """No hay dos etiquetas compartiendo tecla.

    Args:
        classification: Configuracion de clasificacion.
    """
    names = list(classification.labelling_keys.values())
    assert len(names) == len(set(names))
    assert set(classification.class_names) <= set(names)


def test_the_progress_line_says_what_is_done() -> None:
    """El resumen cuenta los etiquetados y el desglose."""
    labels = [ClipLabel("clip_A", "front", 12), ClipLabel("clip_B", "front", 12)]

    assert summarize(labels, 190) == "2/190 etiquetados - front 2"
    assert summarize([], 190) == "0/190 etiquetados"


def test_rewriting_drops_a_label_that_was_undone(
    paths: PathsConfig, classification: ClassificationConfig
) -> None:
    """Deshacer y salir no deja la etiqueta vieja en el fichero.

    El CSV se escribe anadiendo, asi que deshacer solo quita la etiqueta de la
    memoria: si no se reescribiera, al dia siguiente el clip apareceria
    etiquetado con la etiqueta que se deshizo.

    Args:
        paths: Rutas del proyecto.
        classification: Configuracion de clasificacion.
    """
    append_label(ClipLabel("clip_A", "front", 12), paths, classification)
    append_label(ClipLabel("clip_B", "unclear", 12), paths, classification)

    # El usuario deshace clip_B y se va sin volver a etiquetarlo.
    kept = load_labels(paths, classification)
    kept.pop("clip_B")
    rewrite_labels(kept, paths, classification)

    recovered = load_labels(paths, classification)
    assert set(recovered) == {"clip_A"}
    assert recovered["clip_A"].label == "front"


def test_rewriting_keeps_the_header_and_every_field(
    paths: PathsConfig, classification: ClassificationConfig
) -> None:
    """Reescribir deja un CSV con la misma forma que el que se va anadiendo.

    Args:
        paths: Rutas del proyecto.
        classification: Configuracion de clasificacion.
    """
    labels = {
        "clip_B": ClipLabel("clip_B", "back", 12, "2026-11-29T10:01:00Z"),
        "clip_A": ClipLabel("clip_A", "front", 10, "2026-11-29T10:00:00Z"),
    }
    path = rewrite_labels(labels, paths, classification)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "clip,label,frames,labelled_at"
    # Ordenado por clip, para que el fichero sea estable entre sesiones.
    assert lines[1] == "clip_A,front,10,2026-11-29T10:00:00Z"
    assert lines[2] == "clip_B,back,12,2026-11-29T10:01:00Z"
