"""Entrena el clasificador de orientacion y lo mide.

Entrena sobre la particion de train, ajusta mirando val y da el resultado
final sobre test, que no se toca hasta el final.

COMO SE MIDE, Y POR QUE ASI. Las clases son desiguales (75 clips de frente y
27 de espaldas), asi que la precision a secas enganaria: decir siempre "de
frente" ya acierta el 73,5 %. Por eso se dan tres numeros y no uno:

- el acierto por RECORTE, que es lo que el clasificador decide de verdad;
- el acierto por CLIP, agregando por mayoria los recortes de cada clip, que es
  como decide el sistema entero (`PhaseDecider` pide varios fotogramas
  coherentes antes de pronunciarse);
- y la exactitud EQUILIBRADA, que es la media de los aciertos de cada clase y
  por tanto no se deja engañar por la clase mayoritaria.

Los tres se comparan siempre con la referencia de decir siempre la clase
mayoritaria, que es el minimo que hay que batir para que el clasificador
aporte algo.

Uso::

    python scripts/train_classifier.py
    python scripts/train_classifier.py --backend bow --vocabulary 300
    python scripts/train_classifier.py --no-class-weight   # para el informe
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

from lanzarote_tracker.capture.frames import read_splits
from lanzarote_tracker.classification.annotations import ClipLabel, load_labels
from lanzarote_tracker.classification.base import OrientationClassifier
from lanzarote_tracker.classification.dataset import load_split, majority_label
from lanzarote_tracker.classification.factory import create_classifier
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config

_logger = get_logger(__name__)


def majority_baseline(labels: Sequence[str]) -> Tuple[str, float]:
    """Calcula la referencia de decir siempre la clase mayoritaria.

    Args:
        labels: Etiquetas verdaderas.

    Returns:
        La clase mayoritaria y el acierto que da repetirla siempre.
    """
    counts: Dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    best = max(counts, key=lambda name: counts[name])
    return best, counts[best] / float(len(labels))


def balanced_accuracy(truth: Sequence[str], predicted: Sequence[str]) -> float:
    """Media de los aciertos de cada clase.

    Se calcula a mano, en vez de con sklearn, para que quede claro en el
    informe que es exactamente: por cada clase, cuantos de los suyos acerto, y
    luego la media de esos aciertos sin ponderar por cuantos habia.

    Args:
        truth: Etiquetas verdaderas.
        predicted: Predicciones.

    Returns:
        La exactitud equilibrada, de 0 a 1.
    """
    recalls: List[float] = []
    for name in sorted(set(truth)):
        total = sum(1 for item in truth if item == name)
        hits = sum(1 for real, guess in zip(truth, predicted) if real == name and guess == name)
        if total:
            recalls.append(hits / float(total))
    return sum(recalls) / len(recalls) if recalls else 0.0


def confusion(truth: Sequence[str], predicted: Sequence[str]) -> Dict[Tuple[str, str], int]:
    """Cuenta los aciertos y los fallos de cada combinacion.

    Args:
        truth: Etiquetas verdaderas.
        predicted: Predicciones.

    Returns:
        Un diccionario (verdadera, predicha) -> veces.
    """
    matrix: Dict[Tuple[str, str], int] = {}
    for real, guess in zip(truth, predicted):
        matrix[(real, guess)] = matrix.get((real, guess), 0) + 1
    return matrix


def by_clip(
    clips: Sequence[str],
    truth: Sequence[str],
    predicted: Sequence[str],
    margin: float = 0.0,
) -> Tuple[List[str], List[str]]:
    """Agrega las predicciones de cada clip por mayoria.

    Es LA MISMA REGLA que usa `PhaseDecider` en marcha, margen incluido: medir
    con una regla y ejecutar con otra haria que el numero del informe no
    describiera el sistema.

    Args:
        clips: Clip del que sale cada recorte.
        truth: Etiqueta verdadera de cada recorte.
        predicted: Prediccion de cada recorte.
        margin: Ventaja minima del lider sobre el segundo.

    Returns:
        La etiqueta verdadera y la predicha de cada clip, en el mismo orden.
        La predicha es la cadena vacia cuando el clip se queda sin mayoria.
    """
    grouped: Dict[str, List[str]] = {}
    real: Dict[str, str] = {}
    for clip, label, guess in zip(clips, truth, predicted):
        grouped.setdefault(clip, []).append(guess)
        real[clip] = label

    names = sorted(grouped)
    return (
        [real[clip] for clip in names],
        [majority_label(grouped[clip], margin) or "" for clip in names],
    )


def shown(label: str) -> str:
    """Pone nombre a la etiqueta vacia, que es "no se pronuncia".

    Args:
        label: Etiqueta, posiblemente vacia.

    Returns:
        La etiqueta, o "sin may." si estaba vacia.
    """
    return label or "sin may."


def report(title: str, truth: Sequence[str], predicted: Sequence[str]) -> None:
    """Escribe por el log el resultado de una particion.

    Args:
        title: Nombre de lo que se mide.
        truth: Etiquetas verdaderas.
        predicted: Predicciones.
    """
    if not truth:
        _logger.warning("%s: no hay nada que medir.", title)
        return

    hits = sum(1 for real, guess in zip(truth, predicted) if real == guess)
    accuracy = hits / float(len(truth))
    best, baseline = majority_baseline(truth)
    # Abstenerse NO es acertar, pero tampoco es el mismo error que decir lo
    # contrario: en el informe hay que separarlo.
    abstained = sum(1 for guess in predicted if not guess)

    # La referencia de decir siempre la misma clase acierta mucho cuando las
    # clases son desiguales, pero su exactitud EQUILIBRADA es siempre del 50 %:
    # acierta el 100 % de una clase y el 0 % de la otra. Esa es la comparacion
    # que vale, y por eso se escriben las dos en la misma linea.
    _logger.info("%s (%d):", title, len(truth))
    _logger.info("   acierto              %5.1f %%   (referencia %s: %.1f %%)", 100 * accuracy, best, 100 * baseline)
    _logger.info("   exactitud equilibr.  %5.1f %%   (referencia %s: 50.0 %%)", 100 * balanced_accuracy(truth, predicted), best)
    if abstained:
        _logger.info(
            "   sin mayoria          %5.1f %%   (%d de %d, no se pronuncia)",
            100 * abstained / len(truth),
            abstained,
            len(truth),
        )
    for name in sorted(set(truth)):
        total = sum(1 for item in truth if item == name)
        correct = sum(
            1 for real, guess in zip(truth, predicted) if real == name and guess == name
        )
        _logger.info("   %-6s acierta %3d de %3d  (%5.1f %%)", name, correct, total, 100 * correct / total)


def evaluate(
    classifier: OrientationClassifier,
    clips: Sequence[str],
    labels: Dict[str, ClipLabel],
    config: AppConfig,
    title: str,
) -> None:
    """Mide el clasificador sobre una particion, por recorte y por clip.

    Args:
        classifier: Clasificador ya entrenado.
        clips: Clips de la particion.
        labels: Etiqueta de cada clip.
        config: Configuracion de la aplicacion.
        title: Nombre de la particion.
    """
    images, truth, sources = load_split(clips, labels, config.paths)
    if not images:
        _logger.warning("La particion %s no tiene recortes.", title)
        return

    predicted = [classifier.predict(image).label for image in images]
    report(f"{title} por recorte", truth, predicted)

    clip_truth, clip_predicted = by_clip(
        sources, truth, predicted, config.classification.decision_margin
    )
    report(f"{title} por clip", clip_truth, clip_predicted)

    matrix = confusion(clip_truth, clip_predicted)
    rows = sorted(set(clip_truth))
    columns = sorted(set(clip_predicted))
    _logger.info("   matriz de confusion por clip (fila = verdadera):")
    _logger.info(
        "      %-8s %s", "", "  ".join(f"{shown(name):>8}" for name in columns)
    )
    for real in rows:
        row = "  ".join(f"{matrix.get((real, guess), 0):>8}" for guess in columns)
        _logger.info("      %-8s %s", shown(real), row)


def main() -> int:
    """Punto de entrada del script.

    Returns:
        0 si termina correctamente, 1 si falta el dataset o el entrenamiento falla.
    """
    config = get_config()
    parser = argparse.ArgumentParser(
        description=(
            "Entrena el clasificador de orientacion sobre los recortes de "
            "train y lo mide en val y test."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Las clases son desiguales, asi que el acierto a secas no basta: "
            "se dan tambien la exactitud equilibrada y la referencia de decir "
            "siempre la clase mayoritaria."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=list(config.classification.available_backends),
        default=config.classification.backend,
        help="Backend a entrenar.",
    )
    parser.add_argument(
        "--vocabulary",
        type=int,
        default=config.classification.vocabulary_size,
        help="Palabras visuales del vocabulario.",
    )
    parser.add_argument(
        "--svm-c",
        type=float,
        default=config.classification.svm_c,
        help="Parametro C del SVM.",
    )
    parser.add_argument(
        "--no-class-weight",
        action="store_true",
        help="No pesar las clases, para medir en el informe cuanto cambia.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="No guardar el modelo entrenado en models/.",
    )
    args = parser.parse_args()

    setup_logging(config.debug)
    weight: Optional[str] = None if args.no_class_weight else config.classification.svm_class_weight
    config = replace(
        config,
        classification=replace(
            config.classification,
            backend=args.backend,
            vocabulary_size=args.vocabulary,
            svm_c=args.svm_c,
            svm_class_weight=weight,
        ),
    )

    splits = read_splits(config.paths)
    if not splits.get("train"):
        _logger.error(
            "No hay division del dataset en %s. Creala con "
            "`python scripts/build_dataset.py`.",
            config.paths.splits,
        )
        return 1

    labels = load_labels(config.paths, config.classification)
    images, names, _ = load_split(splits["train"], labels, config.paths)
    if not images:
        _logger.error(
            "No hay recortes de entrenamiento en %s. Creala con "
            "`python scripts/build_dataset.py`.",
            config.paths.crops,
        )
        return 1

    classifier = create_classifier(config.classification)
    _logger.info(
        "Entrenando %s con %d recortes de %d clips (vocabulario %d, C %g, pesos %s).",
        classifier.name,
        len(images),
        len(splits["train"]),
        config.classification.vocabulary_size,
        config.classification.svm_c,
        weight or "sin pesar",
    )
    try:
        classifier.fit(images, names)
    except (NotImplementedError, ValueError) as error:
        _logger.error("%s", error)
        return 1

    for part in ("val", "test"):
        if splits.get(part):
            evaluate(classifier, splits[part], labels, config, part)

    if not args.no_save:
        written = classifier.save(config.paths.models)
        for path in written:
            _logger.info("Guardado %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
