"""Entrena el clasificador de orientacion y lo mide, de dos maneras.

DOS PROTOCOLOS, Y UNO VALE MAS QUE EL OTRO:

- por defecto, entrena sobre `train`, ajusta mirando `val` y da el resultado
  sobre `test`. Es rapido, pero el test son 26 clips y solo 4 de la clase
  minoritaria: mover un clip de sitio le cambia el acierto 25 puntos;
- con `--cruzada`, validacion cruzada por CLIPS COMPLETOS sobre todos los
  clips etiquetados. Cada clip se mide exactamente una vez, asi que el numero
  sale de los 165 y viene con su desviacion entre pliegues. **Es el numero
  que va al informe.** Cuesta un entrenamiento por pliegue, unos 40 minutos.

COMO SE MIDE, Y POR QUE ASI. Las clases son desiguales, asi que la precision a
secas enganaria: decir siempre la mayoritaria ya acierta bastante. Por eso se
dan tres numeros y no uno:

- el acierto por RECORTE, que es lo que el clasificador decide de verdad;
- el acierto por CLIP, agregando por mayoria los recortes de cada clip, que es
  como decide el sistema entero (la misma regla que usa `PhaseDecider` en
  marcha, margen incluido);
- y la exactitud EQUILIBRADA, que es la media de los aciertos de cada clase y
  por tanto no se deja enganar por la clase mayoritaria.

Los tres se comparan con la referencia de decir siempre la clase mayoritaria,
que es el minimo que hay que batir. El calculo esta en
:mod:`lanzarote_tracker.classification.metrics`.

LA VALIDACION CRUZADA NO SIRVE PARA ELEGIR HIPERPARAMETROS. Los parametros
vienen fijados de antes; usar sus mismos pliegues para elegirlos seria elegir
mirando lo que luego se declara como resultado.

Uso::

    python scripts/train_classifier.py
    python scripts/train_classifier.py --cruzada
    python scripts/train_classifier.py --no-class-weight   # para el informe
"""

from __future__ import annotations


import argparse
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

from lanzarote_tracker.capture.frames import (
    folds_to_splits,
    read_splits,
    stratified_folds,
)
from lanzarote_tracker.classification.annotations import (
    ClipLabel,
    load_labels,
    usable_labels,
)
from lanzarote_tracker.classification.base import OrientationClassifier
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

    score = accuracy(truth, predicted)
    best, baseline = majority_baseline(truth)
    # Abstenerse NO es acertar, pero tampoco es el mismo error que decir lo
    # contrario: en el informe hay que separarlo.
    abstained = sum(1 for guess in predicted if not guess)

    # La referencia de decir siempre la misma clase acierta mucho cuando las
    # clases son desiguales, pero su exactitud EQUILIBRADA es siempre del 50 %:
    # acierta el 100 % de una clase y el 0 % de la otra. Esa es la comparacion
    # que vale, y por eso se escriben las dos en la misma linea.
    _logger.info("%s (%d):", title, len(truth))
    _logger.info("   acierto              %5.1f %%   (referencia %s: %.1f %%)", 100 * score, best, 100 * baseline)
    _logger.info("   exactitud equilibr.  %5.1f %%   (referencia %s: 50.0 %%)", 100 * balanced_accuracy(truth, predicted), best)
    if abstained:
        _logger.info(
            "   sin mayoria          %5.1f %%   (%d de %d, no se pronuncia)",
            100 * abstention_rate(predicted),
            abstained,
            len(truth),
        )
    for name, recall in sorted(class_recalls(truth, predicted).items()):
        total = sum(1 for item in truth if item == name)
        _logger.info(
            "   %-6s acierta %3d de %3d  (%5.1f %%)",
            name,
            int(round(recall * total)),
            total,
            100 * recall,
        )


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


def usable_clips(config: AppConfig) -> Dict[str, ClipLabel]:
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


def cross_validate(config: AppConfig, folds: int, seed: int) -> int:
    """Mide el clasificador con validacion cruzada por clips completos.

    Cada clip se mide EXACTAMENTE UNA VEZ: se entrena tantas veces como
    pliegues y cada una deja fuera uno distinto. Asi el resultado sale de todos
    los clips etiquetados y viene con su desviacion entre pliegues, que es la
    que dice si el numero es solido o si dependia del reparto.

    Args:
        config: Configuracion de la aplicacion.
        folds: Numero de pliegues.
        seed: Semilla del reparto.

    Returns:
        0 si termina correctamente, 1 si faltan datos o fallan los pliegues.
    """
    labels = usable_clips(config)
    if not labels:
        _logger.error(
            "No hay clips etiquetados con recortes. Etiqueta con "
            "`python scripts/label_orientation.py` y saca los recortes con "
            "`python scripts/build_dataset.py`."
        )
        return 1

    names = {clip: item.label for clip, item in labels.items()}
    counts: Dict[str, int] = {}
    for label in names.values():
        counts[label] = counts.get(label, 0) + 1
    _logger.info(
        "%d clips utilizables (%s), %d pliegues.",
        len(names),
        ", ".join(f"{name} {counts[name]}" for name in sorted(counts)),
        folds,
    )

    try:
        folds_of_clips = stratified_folds(sorted(names), names, folds, seed)
    except ValueError as error:
        _logger.error("%s", error)
        return 1

    results: List[FoldResult] = []
    started = time.monotonic()
    for index in range(len(folds_of_clips)):
        result = run_fold(index, folds_of_clips, labels, config)
        if result is not None:
            results.append(result)

    if not results:
        _logger.error("Ningun pliegue se pudo medir.")
        return 1
    if len(results) < len(folds_of_clips):
        _logger.warning(
            "Solo %d de %d pliegues se midieron: la media es de esos.",
            len(results),
            len(folds_of_clips),
        )

    truth, predicted = pooled(results)
    _logger.info("Terminado en %.0f s.", time.monotonic() - started)
    summarize(results, truth)
    show_matrix(truth, predicted)
    return 0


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
            "Entrena el clasificador de orientacion y lo mide: sobre la "
            "particion de test, o con validacion cruzada por clips."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Las clases son desiguales, asi que el acierto a secas no basta: "
            "se dan tambien la exactitud equilibrada y la referencia de decir "
            "siempre la clase mayoritaria."
        ),
    )
    parser.add_argument(
        "--cruzada",
        action="store_true",
        help=(
            "Validacion cruzada por clips completos sobre TODOS los clips "
            "etiquetados, en vez de medir sobre test. Es el numero del "
            "informe, y tarda unos 40 minutos."
        ),
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=config.classification.cv_folds,
        help="Pliegues de la validacion cruzada.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.classification.random_state,
        help="Semilla del reparto en pliegues.",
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
    return parser


def train_and_measure(config: AppConfig, save: bool) -> int:
    """Entrena sobre train y mide sobre val y test.

    Args:
        config: Configuracion de la aplicacion.
        save: Si se guarda el modelo entrenado.

    Returns:
        0 si termina correctamente, 1 si falta el dataset o el entrenamiento
        falla.
    """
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
        config.classification.svm_class_weight or "sin pesar",
    )
    try:
        classifier.fit(images, names)
    except (NotImplementedError, ValueError) as error:
        _logger.error("%s", error)
        return 1

    for part in ("val", "test"):
        if splits.get(part):
            evaluate(classifier, splits[part], labels, config, part)

    _logger.warning(
        "Este numero sale de UNA particion de 26 clips. El del informe es el "
        "de `--cruzada`, que mide los 165."
    )
    if save:
        for path in classifier.save(config.paths.models):
            _logger.info("Guardado %s", path)
    return 0


def main() -> int:
    """Punto de entrada del script.

    Returns:
        0 si termina correctamente, 1 si faltan datos o el entrenamiento falla.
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

    if args.cruzada:
        return cross_validate(config, args.folds, args.seed)
    return train_and_measure(config, save=not args.no_save)


if __name__ == "__main__":
    raise SystemExit(main())
