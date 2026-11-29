"""Valida el clasificador de orientacion con validacion cruzada por clips.

POR QUE ESTE SCRIPT Y NO SOLO `train_classifier.py`. Aquel entrena una vez y
mide sobre la particion de test, que son 26 clips y solo 4 de la clase
minoritaria: mover un clip de sitio le cambia el acierto 25 puntos, asi que su
numero no se sostiene en el informe. Aqui cada clip se mide EXACTAMENTE UNA
VEZ, porque se entrena tantas veces como pliegues y cada una deja fuera un
pliegue distinto; asi el resultado sale de todos los clips etiquetados y ademas
viene con su desviacion entre pliegues, que es la que dice si el numero es
solido o si dependia del reparto.

LO QUE ESTO NO ES. No es una busqueda de hiperparametros. El vocabulario, la C
y los pesos vienen fijados de antes, y usar estos mismos pliegues para
elegirlos seria elegir mirando lo que luego se declara como resultado. Si algun
dia hay que ajustarlos de verdad, la forma correcta es una validacion cruzada
anidada.

Cuesta un entrenamiento completo por pliegue, asi que tarda bastante mas que
`train_classifier.py`. Es el precio de un numero que se pueda defender.

Uso::

    python scripts/cross_validate.py
    python scripts/cross_validate.py --folds 10
    python scripts/cross_validate.py --no-class-weight   # para el informe
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

from lanzarote_tracker.capture.frames import folds_to_splits, stratified_folds
from lanzarote_tracker.classification.annotations import (
    ClipLabel,
    load_labels,
    usable_labels,
)
from lanzarote_tracker.classification.dataset import crops_by_clip, load_split
from lanzarote_tracker.classification.factory import create_classifier
from lanzarote_tracker.classification.metrics import (
    abstention_rate,
    accuracy,
    balanced_accuracy,
    by_clip,
    class_recalls,
    confusion,
    majority_baseline,
    mean_and_deviation,
)
from lanzarote_tracker.common.log import get_logger, setup_logging
from lanzarote_tracker.config import AppConfig, get_config

_logger = get_logger(__name__)


@dataclass(frozen=True)
class FoldResult:
    """Resultado de medir un pliegue.

    Attributes:
        index: Numero del pliegue, empezando en 0.
        crop_accuracy: Acierto por recorte.
        crop_balanced: Exactitud equilibrada por recorte.
        clip_accuracy: Acierto por clip, agregando los recortes por mayoria.
        clip_balanced: Exactitud equilibrada por clip.
        abstained: Proporcion de clips que se quedan sin mayoria.
        clips: Una terna (clip, verdadera, predicha) por clip medido.
    """

    index: int
    crop_accuracy: float
    crop_balanced: float
    clip_accuracy: float
    clip_balanced: float
    abstained: float
    clips: Tuple[Tuple[str, str, str], ...]


def labelled_clips(config: AppConfig) -> Dict[str, ClipLabel]:
    """Reune los clips utilizables: etiquetados Y con recortes extraidos.

    Un clip etiquetado del que no se sacaron recortes no aporta nada, y un
    recorte sin etiqueta no se puede medir. Se exige lo uno y lo otro para que
    el recuento que se escribe por pantalla sea el de verdad y no el de los
    clips que hay en el CSV.

    Args:
        config: Configuracion de la aplicacion.

    Returns:
        Un diccionario clip -> etiqueta, solo con los clips utilizables.
    """
    labels = load_labels(config.paths, config.classification)
    available = crops_by_clip(config.paths)
    usable = usable_labels(labels.values())
    missing = [item.clip for item in usable if item.clip not in available]
    if missing:
        _logger.warning(
            "%d clips etiquetados se quedan fuera porque no tienen recortes: %s%s",
            len(missing),
            ", ".join(sorted(missing)[:5]),
            " ..." if len(missing) > 5 else "",
        )
    return {item.clip: item for item in usable if item.clip in available}


def run_fold(
    index: int,
    folds: Sequence[Sequence[str]],
    labels: Dict[str, ClipLabel],
    config: AppConfig,
) -> Optional[FoldResult]:
    """Entrena con todos los pliegues menos uno y mide sobre ese.

    Args:
        index: Pliegue que se reserva para medir.
        folds: Todos los pliegues.
        labels: Etiqueta de cada clip.
        config: Configuracion de la aplicacion.

    Returns:
        El resultado del pliegue, o None si el entrenamiento falla o alguna de
        las dos partes se queda sin recortes.
    """
    train_clips, test_clips = folds_to_splits(folds, index)

    train_images, train_labels, _ = load_split(train_clips, labels, config.paths)
    test_images, test_labels, test_sources = load_split(
        test_clips, labels, config.paths
    )
    if not train_images or not test_images:
        _logger.error(
            "Pliegue %d: %d recortes para entrenar y %d para medir. Se salta.",
            index,
            len(train_images),
            len(test_images),
        )
        return None

    classifier = create_classifier(config.classification)
    started = time.monotonic()
    try:
        classifier.fit(train_images, train_labels)
    except (NotImplementedError, ValueError) as error:
        _logger.error("Pliegue %d: %s", index, error)
        return None

    predicted = [classifier.predict(image).label for image in test_images]
    clip_truth, clip_predicted = by_clip(
        test_sources, test_labels, predicted, config.classification.decision_margin
    )

    _logger.info(
        "   pliegue %d: %d clips, %d recortes, %.0f s",
        index,
        len(test_clips),
        len(test_images),
        time.monotonic() - started,
    )
    # `by_clip` devuelve los clips ordenados por nombre, asi que el orden de
    # `sorted(set(...))` es el mismo. Se comprueba en vez de confiarlo: si
    # cambiara, las parejas clip/prediccion saldrian cruzadas sin dar error.
    names = sorted(set(test_sources))
    if len(names) != len(clip_truth):
        raise RuntimeError(
            f"Pliegue {index}: {len(names)} clips medidos y {len(clip_truth)} "
            "agregados. La agregacion por clip no cuadra."
        )
    return FoldResult(
        index=index,
        crop_accuracy=accuracy(test_labels, predicted),
        crop_balanced=balanced_accuracy(test_labels, predicted),
        clip_accuracy=accuracy(clip_truth, clip_predicted),
        clip_balanced=balanced_accuracy(clip_truth, clip_predicted),
        abstained=abstention_rate(clip_predicted),
        clips=tuple(zip(names, clip_truth, clip_predicted)),
    )


def summarize(results: Sequence[FoldResult], truth: Sequence[str]) -> None:
    """Escribe la media y la desviacion de todos los pliegues.

    La desviacion es la parte importante: dice cuanto se mueve el resultado
    segun que clips toquen en cada pliegue, que es justo lo que no se podia
    saber con una sola division.

    Args:
        results: Resultado de cada pliegue.
        truth: Etiqueta verdadera de todos los clips medidos, para la
            referencia de la clase mayoritaria.
    """
    rows = (
        ("acierto por recorte    ", [item.crop_accuracy for item in results]),
        ("equilibrada por recorte", [item.crop_balanced for item in results]),
        ("acierto por clip       ", [item.clip_accuracy for item in results]),
        ("equilibrada por clip   ", [item.clip_balanced for item in results]),
        ("sin mayoria (clips)    ", [item.abstained for item in results]),
    )

    _logger.info("Resumen de %d pliegues:", len(results))
    for title, values in rows:
        mean, deviation = mean_and_deviation(values)
        _logger.info(
            "   %s  %5.1f %% +- %4.1f   (peor %5.1f %%, mejor %5.1f %%)",
            title,
            100 * mean,
            100 * deviation,
            100 * min(values),
            100 * max(values),
        )

    best, baseline = majority_baseline(truth)
    _logger.info(
        "   referencia (decir siempre %s): %.1f %% de acierto, 50.0 %% equilibrada",
        best,
        100 * baseline,
    )


def pooled(results: Sequence[FoldResult]) -> Tuple[List[str], List[str]]:
    """Junta las predicciones de todos los pliegues.

    Cada clip aparece una sola vez, porque cada uno se midio en un unico
    pliegue. Asi la matriz de confusion es la de TODOS los clips, no la de un
    trozo, que es la diferencia con la que sale de `train_classifier.py`.

    Args:
        results: Resultado de cada pliegue.

    Returns:
        La etiqueta verdadera y la predicha de cada clip.
    """
    truth: List[str] = []
    predicted: List[str] = []
    for item in results:
        for _, real, guess in item.clips:
            truth.append(real)
            predicted.append(guess)
    return truth, predicted


def show_matrix(truth: Sequence[str], predicted: Sequence[str]) -> None:
    """Escribe la matriz de confusion acumulada y el acierto de cada clase.

    Args:
        truth: Etiquetas verdaderas de todos los clips.
        predicted: Predicciones de todos los clips.
    """
    matrix = confusion(truth, predicted)
    columns = sorted(set(predicted))
    _logger.info("Matriz de confusion de los %d clips (fila = verdadera):", len(truth))
    _logger.info(
        "      %-8s %s",
        "",
        "  ".join("{:>8}".format(name or "sin may.") for name in columns),
    )
    for real in sorted(set(truth)):
        row = "  ".join(f"{matrix.get((real, guess), 0):>8}" for guess in columns)
        _logger.info("      %-8s %s", real, row)
    for name, recall in sorted(class_recalls(truth, predicted).items()):
        total = sum(1 for item in truth if item == name)
        _logger.info(
            "   %-8s acierta %3d de %3d  (%5.1f %%)",
            name,
            int(round(recall * total)),
            total,
            100 * recall,
        )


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
            "Mide el clasificador de orientacion con validacion cruzada por "
            "clips completos, sobre todos los clips etiquetados."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Cada clip se mide una sola vez, asi que el resultado sale de "
            "todos los clips y no de la particion de test. No sirve para "
            "elegir hiperparametros, solo para medir."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=list(config.classification.available_backends),
        default=config.classification.backend,
        help="Backend a medir.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=config.classification.cv_folds,
        help="Numero de pliegues.",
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
        "--seed",
        type=int,
        default=config.classification.random_state,
        help="Semilla del reparto en pliegues.",
    )
    return parser


def main() -> int:
    """Punto de entrada del script.

    Returns:
        0 si termina correctamente, 1 si faltan datos o si no se pudo medir
        ningun pliegue.
    """
    config = get_config()
    args = build_parser(config).parse_args()

    setup_logging(config.debug)
    weight: Optional[str] = (
        None if args.no_class_weight else config.classification.svm_class_weight
    )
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

    labels = labelled_clips(config)
    if not labels:
        _logger.error(
            "No hay clips etiquetados con recortes. Etiqueta con "
            "`python scripts/label_orientation.py` y extrae los recortes con "
            "`python scripts/build_dataset.py`."
        )
        return 1

    names = {clip: item.label for clip, item in labels.items()}
    counts: Dict[str, int] = {}
    for label in names.values():
        counts[label] = counts.get(label, 0) + 1
    _logger.info(
        "%d clips utilizables (%s), %d pliegues, %s.",
        len(names),
        ", ".join(f"{name} {counts[name]}" for name in sorted(counts)),
        args.folds,
        f"pesos {weight}" if weight else "sin pesar las clases",
    )

    try:
        folds = stratified_folds(sorted(names), names, args.folds, args.seed)
    except ValueError as error:
        _logger.error("%s", error)
        return 1

    results: List[FoldResult] = []
    started = time.monotonic()
    for index in range(len(folds)):
        result = run_fold(index, folds, labels, config)
        if result is not None:
            results.append(result)

    if not results:
        _logger.error("Ningun pliegue se pudo medir.")
        return 1
    if len(results) < len(folds):
        _logger.warning(
            "Solo %d de %d pliegues se midieron: la media es de esos.",
            len(results),
            len(folds),
        )

    truth, predicted = pooled(results)
    _logger.info("Terminado en %.0f s.", time.monotonic() - started)
    summarize(results, truth)
    show_matrix(truth, predicted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
