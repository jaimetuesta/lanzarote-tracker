"""Backend `bow`: bolsa de palabras visuales SIFT + K-means + SVM.

Practica 5, apartado A. ES LA LINEA BASE del proyecto y la alternativa clasica
a la CNN. El pipeline es el de la practica:

1. Descriptores SIFT de cada recorte de entrenamiento
   (cv2.SIFT_create().detectAndCompute).
2. Vocabulario visual: K-means sobre todos los descriptores
   (sklearn.cluster.KMeans con `config.vocabulary_size` clusters).
3. Histograma de palabras visuales por imagen, normalizado.
4. SVM sobre esos histogramas (sklearn.svm.SVC).

SIFT esta en el modulo principal de OpenCV desde la version 4.4, asi que NO
hace falta opencv-contrib-python.

DOS COSAS QUE ESTE DATASET OBLIGA A HACER Y QUE LA PRACTICA NO PEDIA:

- **El SVM pesa las clases.** El etiquetado real son 75 clips de frente y 27 de
  espaldas, asi que decir siempre "de frente" ya acierta el 73,5 %. Sin pesar
  las clases, el SVM aprende justo eso. Va en `config.svm_class_weight`.
- **K-means no agrupa todos los descriptores, sino una muestra.** Un SIFT por
  recorte da del orden de cien descriptores, y con ochocientos y pico recortes
  de entrenamiento salen cientos de miles: agruparlos todos tarda mucho y no
  mejora el vocabulario. El tope esta en `config.vocabulary_max_descriptors` y
  la muestra se toma con `config.random_state`, asi que es reproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from lanzarote_tracker.classification.base import Orientation, OrientationClassifier
from lanzarote_tracker.common.debug import DebugRecorder
from lanzarote_tracker.common.log import get_logger
from lanzarote_tracker.config import ClassificationConfig

Image = np.ndarray

_logger = get_logger(__name__)

#: Dimension de un descriptor SIFT. Es fija por definicion del descriptor.
SIFT_DESCRIPTOR_SIZE = 128


class BowOrientationClassifier(OrientationClassifier):
    """Clasificador de orientacion por bolsa de palabras visuales.

    Attributes:
        config: Configuracion de clasificacion.
    """

    name = "bow"

    def __init__(self, config: ClassificationConfig) -> None:
        """Inicializa el clasificador sin entrenar.

        Args:
            config: Configuracion de clasificacion, de la que se toman el
                tamano del vocabulario y los parametros del SVM.
        """
        self.config: ClassificationConfig = config
        self._sift = cv2.SIFT_create()
        # Norma L2, que es la que corresponde a SIFT (NORM_HAMMING es para
        # descriptores binarios como ORB).
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._vocabulary: Optional[np.ndarray] = None
        self._svm = None
        self._classes: Tuple[str, ...] = tuple(config.class_names)

    # -- Pasos del pipeline ---------------------------------------------------
    def extract_descriptors(self, image: Image) -> Optional[np.ndarray]:
        """Extrae los descriptores SIFT de un recorte.

        Practica 5: el recorte se pasa a escala de grises y se reescala a
        `config.patch_size` antes de cv2.SIFT_create().detectAndCompute, para
        que el zoom de la camara no cambie el numero de descriptores.

        Args:
            image: Recorte del avion.

        Returns:
            Un array (N, 128) con los descriptores, o None si SIFT no encuentra
            ningun punto de interes en el recorte.
        """
        _, descriptors = self._detect(image)
        return descriptors

    def _detect(self, image: Image) -> Tuple[Sequence, Optional[np.ndarray]]:
        """Reescala el recorte y le pasa SIFT.

        Args:
            image: Recorte del avion.

        Returns:
            Los puntos de interes y sus descriptores. Los puntos hacen falta
            para la figura de la secuencia de transformacion del informe.

        Raises:
            ValueError: Si el recorte esta vacio.
        """
        if image is None or image.size == 0:
            raise ValueError("El recorte esta vacio: no se le puede pasar SIFT.")

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, self.config.patch_size, interpolation=cv2.INTER_AREA)
        keypoints, descriptors = self._sift.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) == 0:
            return keypoints, None
        return keypoints, np.asarray(descriptors, dtype=np.float32)

    def build_vocabulary(self, descriptors: Sequence[np.ndarray]) -> np.ndarray:
        """Construye el vocabulario visual agrupando los descriptores.

        Practica 5: sklearn.cluster.KMeans con `config.vocabulary_size`
        clusters y `config.random_state` para que el resultado sea reproducible.

        Si hay menos descriptores que palabras pedidas se reduce el vocabulario
        y se avisa, en vez de fallar: pasa con pocas imagenes de entrenamiento
        y el aviso dice que el vocabulario se ha quedado corto.

        Args:
            descriptors: Descriptores SIFT de todas las imagenes de entrenamiento.

        Returns:
            Los centroides del vocabulario, con forma (palabras, 128).

        Raises:
            ValueError: Si no hay ningun descriptor del que partir.
        """
        from sklearn.cluster import KMeans

        usable = [item for item in descriptors if item is not None and len(item)]
        if not usable:
            raise ValueError(
                "Ninguna imagen de entrenamiento tiene descriptores SIFT: no se "
                "puede construir el vocabulario. Revisa que los recortes no "
                "sean planos ni demasiado pequenos."
            )

        stacked = np.vstack(usable).astype(np.float32)
        stacked = self._subsample(stacked)

        words = min(self.config.vocabulary_size, len(stacked))
        if words < self.config.vocabulary_size:
            _logger.warning(
                "Solo hay %d descriptores, asi que el vocabulario se queda en "
                "%d palabras en vez de %d.",
                len(stacked),
                words,
                self.config.vocabulary_size,
            )

        kmeans = KMeans(
            n_clusters=words,
            random_state=self.config.random_state,
            n_init=self.config.kmeans_restarts,
        )
        kmeans.fit(stacked)
        return np.asarray(kmeans.cluster_centers_, dtype=np.float32)

    def _subsample(self, descriptors: np.ndarray) -> np.ndarray:
        """Recorta el numero de descriptores que entran en K-means.

        Args:
            descriptors: Todos los descriptores apilados.

        Returns:
            Los mismos, o una muestra al azar si pasan del tope.
        """
        cap = self.config.vocabulary_max_descriptors
        if cap <= 0 or len(descriptors) <= cap:
            return descriptors
        generator = np.random.default_rng(self.config.random_state)
        chosen = generator.choice(len(descriptors), size=cap, replace=False)
        _logger.info(
            "Se agrupan %d descriptores de los %d que hay, por tiempo de calculo.",
            cap,
            len(descriptors),
        )
        return descriptors[np.sort(chosen)]

    def build_histogram(self, descriptors: np.ndarray) -> np.ndarray:
        """Convierte los descriptores de una imagen en su histograma de palabras.

        Practica 5: cada descriptor se asigna a la palabra visual mas cercana y
        se cuenta; el histograma se normaliza para que no dependa del numero de
        puntos de interes detectados, que cambia mucho de un recorte a otro.

        Args:
            descriptors: Descriptores SIFT de una imagen, o None si no hay.

        Returns:
            El histograma normalizado, con forma (palabras,). Todo ceros si la
            imagen no tiene descriptores.

        Raises:
            RuntimeError: Si todavia no hay vocabulario.
        """
        if self._vocabulary is None:
            raise RuntimeError(
                "No hay vocabulario: entrena el clasificador con fit() o cargalo "
                "con load() antes de construir histogramas."
            )

        words = len(self._vocabulary)
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(words, dtype=np.float32)

        # Asignacion de cada descriptor a su palabra mas cercana con el
        # emparejador por fuerza bruta de OpenCV y norma L2, que es como se
        # emparejan descriptores SIFT en la Practica 5. Hace el bucle en C: en
        # Python, con cientos de miles de descriptores, seria inviable.
        matches = self._matcher.match(
            np.asarray(descriptors, dtype=np.float32), self._vocabulary
        )
        nearest = np.fromiter((match.trainIdx for match in matches), dtype=np.int64)
        histogram = np.bincount(nearest, minlength=words).astype(np.float32)

        total = histogram.sum()
        return histogram / total if total > 0 else histogram

    # -- Entrenamiento y prediccion ------------------------------------------
    def fit(self, images: Sequence[Image], labels: Sequence[str]) -> None:
        """Entrena el vocabulario y el SVM.

        Practica 5: descriptores SIFT de todas las imagenes, K-means para el
        vocabulario, histograma por imagen y sklearn.svm.SVC sobre esos
        histogramas con el kernel y la C de la configuracion.

        Las imagenes en las que SIFT no encuentra nada se descartan, con su
        etiqueta, y se avisa de cuantas eran: entrenar con histogramas vacios
        solo mete ruido.

        Args:
            images: Recortes de entrenamiento.
            labels: Etiqueta de cada recorte, "front" o "back".

        Raises:
            ValueError: Si falta alguna de las dos clases, si las longitudes no
                coinciden o si no hay descriptores.
        """
        from sklearn.svm import SVC

        if len(images) != len(labels):
            raise ValueError(
                f"Hay {len(images)} recortes y {len(labels)} etiquetas: "
                "tiene que haber una etiqueta por recorte."
            )
        present = set(labels)
        if len(present) < 2:
            raise ValueError(
                f"Solo hay ejemplos de {present or 'ninguna clase'}: el "
                "clasificador necesita las dos orientaciones para aprender a "
                "distinguirlas. Etiqueta mas clips con "
                "`python scripts/label_orientation.py`."
            )

        descriptors: List[np.ndarray] = []
        kept_labels: List[str] = []
        skipped = 0
        for image, label in zip(images, labels):
            found = self.extract_descriptors(image)
            if found is None:
                skipped += 1
                continue
            descriptors.append(found)
            kept_labels.append(label)

        if skipped:
            _logger.warning(
                "SIFT no encontro nada en %d de %d recortes; se quedan fuera.",
                skipped,
                len(images),
            )
        if len(set(kept_labels)) < 2:
            raise ValueError(
                "Tras descartar los recortes sin descriptores SIFT ya no quedan "
                "las dos orientaciones."
            )

        self._vocabulary = self.build_vocabulary(descriptors)
        histograms = np.vstack([self.build_histogram(item) for item in descriptors])

        self._svm = SVC(
            kernel=self.config.svm_kernel,
            C=self.config.svm_c,
            gamma=self.config.svm_gamma,
            class_weight=self.config.svm_class_weight,
            random_state=self.config.random_state,
        )
        self._svm.fit(histograms, list(kept_labels))
        self._classes = tuple(str(name) for name in self._svm.classes_)
        _logger.info(
            "Entrenado con %d recortes y un vocabulario de %d palabras.",
            len(histograms),
            len(self._vocabulary),
        )

    def predict(
        self,
        image: Image,
        recorder: Optional[DebugRecorder] = None,
    ) -> Orientation:
        """Clasifica la orientacion de un recorte.

        Args:
            image: Recorte del avion.
            recorder: Registro opcional de la secuencia de transformacion, al
                que se entregan el recorte y sus puntos SIFT dibujados
                (cv2.drawKeypoints).

        Returns:
            La orientacion y su confianza.

        Raises:
            RuntimeError: Si el clasificador no esta entrenado ni cargado.
        """
        if not self.is_fitted or self._svm is None:
            raise RuntimeError(
                "El clasificador bow no esta entrenado. Entrenalo con "
                "`python scripts/train_classifier.py` o cargalo con load()."
            )

        keypoints, descriptors = self._detect(image)
        if recorder is not None and recorder.enabled:
            recorder.record("recorte", image)
            drawn = cv2.drawKeypoints(
                image.copy(),
                keypoints,
                None,
                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
            )
            recorder.record("puntos sift", drawn)

        histogram = self.build_histogram(descriptors).reshape(1, -1)
        label = str(self._svm.predict(histogram)[0])
        return Orientation(label=label, confidence=self._confidence(histogram))

    def _confidence(self, histogram: np.ndarray) -> float:
        """Convierte el margen del SVM en una confianza de 0,5 a 1.

        NO es una probabilidad calibrada: `decision_function` da la distancia
        al hiperplano, asi que lo unico que significa es lo lejos que cae el
        recorte de la frontera. Se aplasta con una sigmoide para que valga 0,5
        justo encima de la frontera y se acerque a 1 lejos de ella.

        CON DOS CLASES Y CON TRES NO ES LO MISMO, y confundirlo no da ningun
        error. Con dos, `decision_function` devuelve un solo numero con signo
        y el margen es su valor absoluto. Con tres devuelve una puntuacion por
        clase, y el margen es cuanto le saca la ganadora a la segunda: quedarse
        con la primera componente, como se hacia cuando solo habia dos clases,
        daria un numero que no significa nada.

        Args:
            histogram: Histograma de palabras de la imagen, con forma (1, N).

        Returns:
            La confianza, entre 0,5 y 1.
        """
        if self._svm is None:
            return 0.0
        scores = np.atleast_2d(self._svm.decision_function(histogram))[0]
        if scores.size == 1:
            margin = abs(float(scores[0]))
        else:
            ordered = np.sort(scores)
            margin = float(ordered[-1] - ordered[-2])
        return float(1.0 / (1.0 + np.exp(-margin)))

    # -- Persistencia ---------------------------------------------------------
    def save(self, directory: Path) -> Tuple[Path, ...]:
        """Guarda el vocabulario y el SVM en `models/`.

        Args:
            directory: Directorio de destino.

        Returns:
            Las rutas del vocabulario y del clasificador.

        Raises:
            RuntimeError: Si el clasificador no esta entrenado.
        """
        import joblib

        if not self.is_fitted:
            raise RuntimeError("No hay nada que guardar: el clasificador no esta entrenado.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        vocabulary_path = directory / self.config.vocabulary_filename
        classifier_path = directory / self.config.classifier_filename

        np.savez(vocabulary_path, vocabulary=self._vocabulary)
        joblib.dump(self._svm, classifier_path)
        return vocabulary_path, classifier_path

    def load(self, directory: Path) -> None:
        """Carga el vocabulario y el SVM guardados previamente.

        Args:
            directory: Directorio donde esta el modelo.

        Raises:
            FileNotFoundError: Si falta el vocabulario o el clasificador.
        """
        import joblib

        directory = Path(directory)
        vocabulary_path = directory / self.config.vocabulary_filename
        classifier_path = directory / self.config.classifier_filename
        for path in (vocabulary_path, classifier_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Falta {path.name} en {directory}. Entrena el clasificador "
                    "con `python scripts/train_classifier.py`."
                )

        with np.load(vocabulary_path) as stored:
            self._vocabulary = np.asarray(stored["vocabulary"], dtype=np.float32)
        self._svm = joblib.load(classifier_path)
        self._classes = tuple(str(name) for name in self._svm.classes_)

    @property
    def is_fitted(self) -> bool:
        """True si hay vocabulario y SVM listos."""
        return self._vocabulary is not None and self._svm is not None

    @property
    def vocabulary(self) -> Optional[np.ndarray]:
        """Palabras visuales aprendidas, o None si no esta entrenado."""
        return self._vocabulary


__all__ = ["SIFT_DESCRIPTOR_SIZE", "BowOrientationClassifier"]
