"""Comprueba que todos los modulos del paquete se importan sin error.

Es un test barato que detecta errores de sintaxis, imports circulares y
nombres mal escritos en los stubs. Importar un modulo NO ejecuta sus
`raise NotImplementedError`, que solo saltan al llamar a las funciones.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from typing import List

import numpy as np
import pytest

import lanzarote_tracker


def iter_module_names() -> List[str]:
    """Lista todos los modulos del paquete.

    Returns:
        Los nombres completos de los modulos, en orden alfabetico.
    """
    return sorted(
        module.name
        for module in pkgutil.walk_packages(
            lanzarote_tracker.__path__, prefix="lanzarote_tracker."
        )
    )


@pytest.mark.parametrize("module_name", iter_module_names())
def test_module_imports(module_name: str) -> None:
    """Cada modulo del paquete se importa sin lanzar excepciones.

    Args:
        module_name: Nombre completo del modulo.
    """
    importlib.import_module(module_name)


def test_package_exposes_version() -> None:
    """El paquete declara su version."""
    assert isinstance(lanzarote_tracker.__version__, str)
    assert lanzarote_tracker.__version__


def test_factories_reject_unknown_backends() -> None:
    """Las fabricas rechazan un backend desconocido con ValueError."""
    from dataclasses import replace

    from lanzarote_tracker.classification.factory import create_classifier
    from lanzarote_tracker.config import get_config
    from lanzarote_tracker.detection.factory import create_detector
    from lanzarote_tracker.tracking.factory import create_tracker

    config = get_config()
    with pytest.raises(ValueError):
        create_detector(replace(config.detection, backend="inventado"))
    with pytest.raises(ValueError):
        create_tracker(replace(config.tracking, backend="inventado"))
    with pytest.raises(ValueError):
        create_classifier(replace(config.classification, backend="inventado"))


def test_deep_learning_backends_can_be_built() -> None:
    """Los backends de deep learning ya se pueden construir.

    El profesor aprobo su uso, asi que la fabrica deja de rechazarlos. Construir
    el objeto NO importa ningun framework de deep learning: los imports van
    dentro de los metodos, para que el entorno base siga sin necesitarlos.
    """
    from dataclasses import replace

    from lanzarote_tracker.classification.factory import create_classifier
    from lanzarote_tracker.config import get_config
    from lanzarote_tracker.detection.factory import create_detector

    config = get_config()
    assert create_detector(replace(config.detection, backend="coco")).name == "coco"
    assert (
        create_classifier(replace(config.classification, backend="cnn")).name == "cnn"
    )


def test_the_cnn_backend_is_not_implemented_yet() -> None:
    """Usar la CNN todavia falla, indicando que la linea base es `bow`."""
    from dataclasses import replace

    import numpy as np

    from lanzarote_tracker.classification.factory import create_classifier
    from lanzarote_tracker.config import get_config

    config = get_config()
    classifier = create_classifier(replace(config.classification, backend="cnn"))
    with pytest.raises(NotImplementedError, match="bow"):
        classifier.predict(np.zeros((64, 64, 3), dtype=np.uint8))


def test_the_coco_backend_says_how_to_install_its_extra() -> None:
    """Sin torch instalado, `coco` dice como instalarlo en vez de reventar.

    El extra `dl` queda fuera del entorno base a proposito, asi que el caso de
    usarlo sin tenerlo es normal y merece un mensaje util.
    """
    import importlib.util
    from dataclasses import replace

    import numpy as np

    from lanzarote_tracker.config import get_config
    from lanzarote_tracker.detection.factory import create_detector

    detector = create_detector(replace(get_config().detection, backend="coco"))
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch esta instalado: este caso no aplica")
    with pytest.raises(RuntimeError, match="dl"):
        detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))


def test_both_detection_backends_can_be_built() -> None:
    """Los dos backends de deteccion se construyen, sea cual sea el defecto.

    `classic` tiene que seguir funcionando aunque ya no sea el defecto: es la
    linea base medida del informe y lo unico que corre sin el extra `dl`.
    """
    from dataclasses import replace

    from lanzarote_tracker.config import get_config
    from lanzarote_tracker.detection.factory import create_detector

    config = get_config()
    for backend in ("classic", "coco"):
        detector = create_detector(replace(config.detection, backend=backend))
        assert detector.name == backend


def test_the_pending_extensions_are_not_implemented() -> None:
    """Las ampliaciones que siguen siendo stubs fallan indicando que lo son.

    La de funcionamiento en directo SI esta implementada desde el 29/11/2026 y
    por eso no sale aqui: se prueba en `tests/test_live.py`.
    """
    from lanzarote_tracker.extensions.camera_motion import estimate_homography
    from lanzarote_tracker.extensions.kalman import KalmanBoxFilter
    from lanzarote_tracker.extensions.texture_security import describe_texture

    patch = np.zeros((8, 8, 3), dtype=np.uint8)
    pending = (
        KalmanBoxFilter,
        lambda: estimate_homography(patch, patch),
        lambda: describe_texture(patch),
    )
    for stub in pending:
        with pytest.raises(NotImplementedError, match="AMPLIACION"):
            stub()


def test_the_live_extension_does_not_touch_the_base_code() -> None:
    """Ningun modulo del alcance base importa la ampliacion en directo.

    Es la regla de CLAUDE.md: las ampliaciones usan el sistema base, nunca al
    reves. Se comprueba leyendo el codigo, que es la unica forma de que no se
    cuele sin querer.
    """
    import ast

    root = Path(lanzarote_tracker.__file__).parent
    offenders: List[str] = []
    for path in root.rglob("*.py"):
        if "extensions" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            elif isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            if any("extensions" in module.split(".") for module in modules):
                offenders.append(path.relative_to(root).as_posix())

    assert offenders == []
