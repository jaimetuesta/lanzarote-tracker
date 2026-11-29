"""Metricas para medir el clasificador de orientacion.

Estaban dentro de `scripts/train_classifier.py` y se han traido al paquete
porque las usan DOS scripts: el entrenamiento normal y la validacion cruzada.
Que las dos midan con el mismo codigo no es comodidad, es la condicion para
que sus numeros se puedan comparar en el informe.

POR QUE NO LA PRECISION A SECAS. Las clases son desiguales, asi que decir
siempre la mayoritaria ya acierta bastante. Por eso toda medida va con dos
acompanantes: la referencia de la clase mayoritaria, que es el minimo que hay
que batir, y la exactitud EQUILIBRADA, que promedia el acierto de cada clase y
por tanto vale 50 % para esa referencia por mucho que su acierto a secas sea
alto. La comparacion que cuenta es la equilibrada.

Y por que por CLIP y no solo por recorte: el sistema no decide fotograma a
fotograma, agrega los votos de todo el clip (ver
:class:`lanzarote_tracker.classification.arrival_departure.PhaseDecider`). La
agregacion de aqui usa la misma regla y el mismo margen, para que el numero del
informe describa lo que hace el sistema.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from lanzarote_tracker.classification.dataset import majority_label

#: Etiqueta con la que se escribe "el clip se queda sin mayoria". Es la cadena
#: vacia internamente, que no se puede confundir con ninguna clase real.
NO_MAJORITY = ""


def majority_baseline(labels: Sequence[str]) -> Tuple[str, float]:
    """Calcula la referencia de decir siempre la clase mayoritaria.

    Args:
        labels: Etiquetas verdaderas.

    Returns:
        La clase mayoritaria y el acierto que da repetirla siempre.

    Raises:
        ValueError: Si no hay etiquetas.
    """
    if not labels:
        raise ValueError("No hay etiquetas de las que sacar la referencia.")
    counts: Dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    best = max(sorted(counts), key=lambda name: counts[name])
    return best, counts[best] / float(len(labels))


def accuracy(truth: Sequence[str], predicted: Sequence[str]) -> float:
    """Proporcion de aciertos.

    Abstenerse cuenta como fallo, porque la etiqueta vacia no coincide con
    ninguna clase real. Es deliberado: no pronunciarse no es acertar. Lo que
    cuesta la abstencion se mide aparte, con :func:`abstention_rate`.

    Args:
        truth: Etiquetas verdaderas.
        predicted: Predicciones.

    Returns:
        El acierto, de 0 a 1.
    """
    if not truth:
        return 0.0
    hits = sum(1 for real, guess in zip(truth, predicted) if real == guess)
    return hits / float(len(truth))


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
    recalls = [recall for _, recall in sorted(class_recalls(truth, predicted).items())]
    return sum(recalls) / len(recalls) if recalls else 0.0


def class_recalls(truth: Sequence[str], predicted: Sequence[str]) -> Dict[str, float]:
    """Acierto de cada clase por separado.

    Args:
        truth: Etiquetas verdaderas.
        predicted: Predicciones.

    Returns:
        Un diccionario clase -> proporcion de los suyos que acerto. Solo lleva
        las clases que aparecen en `truth`: una clase que el clasificador
        predice pero que no existe no tiene acierto que medir.
    """
    recalls: Dict[str, float] = {}
    for name in sorted(set(truth)):
        total = sum(1 for item in truth if item == name)
        hits = sum(
            1 for real, guess in zip(truth, predicted) if real == name and guess == name
        )
        if total:
            recalls[name] = hits / float(total)
    return recalls


def abstention_rate(predicted: Sequence[str]) -> float:
    """Proporcion de casos en los que no se da veredicto.

    Args:
        predicted: Predicciones, con la cadena vacia donde no hubo mayoria.

    Returns:
        La proporcion de abstenciones, de 0 a 1.
    """
    if not predicted:
        return 0.0
    return sum(1 for guess in predicted if not guess) / float(len(predicted))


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
        La etiqueta verdadera y la predicha de cada clip, ordenadas por el
        nombre del clip. La predicha es `NO_MAJORITY` cuando el clip se queda
        sin mayoria.
    """
    grouped: Dict[str, List[str]] = {}
    real: Dict[str, str] = {}
    for clip, label, guess in zip(clips, truth, predicted):
        grouped.setdefault(clip, []).append(guess)
        real[clip] = label

    names = sorted(grouped)
    return (
        [real[clip] for clip in names],
        [majority_label(grouped[clip], margin) or NO_MAJORITY for clip in names],
    )


def mean_and_deviation(values: Sequence[float]) -> Tuple[float, float]:
    """Media y desviacion tipica de una serie de medidas.

    Es la desviacion MUESTRAL (divide entre n-1): los pliegues de la validacion
    cruzada son una muestra de los repartos posibles, no la poblacion entera.
    Con un solo valor la desviacion es cero, que es lo unico que se puede decir.

    Args:
        values: Las medidas, una por pliegue.

    Returns:
        La media y la desviacion tipica.

    Raises:
        ValueError: Si no hay ninguna medida.
    """
    if not values:
        raise ValueError("No hay medidas de las que sacar la media.")
    mean = sum(values) / float(len(values))
    if len(values) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / float(len(values) - 1)
    return mean, math.sqrt(variance)


__all__ = [
    "NO_MAJORITY",
    "abstention_rate",
    "accuracy",
    "balanced_accuracy",
    "by_clip",
    "class_recalls",
    "confusion",
    "majority_baseline",
    "mean_and_deviation",
]
