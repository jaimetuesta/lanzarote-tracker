"""Comprueba que los scripts no llaman a nombres que no existen.

POR QUE ESTE TEST. Los bucles de los scripts necesitan webcam, red o GPU, asi
que no se pueden ejecutar en los tests: quedan sin cobertura. Y ahi se cuelan
fallos que Python no ve hasta que la linea se ejecuta de verdad. Paso el
28/11/2026: un commit de visualizacion borro `build_undistorter` de
`run_security.py` sin querer --estaba justo encima de la funcion que sustituia--
y el desbloqueo quedo roto con un `NameError`. La suite entera seguia en verde,
porque nadie ejecuta ese bucle sin una camara delante.

Esto lo caza sin ejecutar nada: se importa cada script y se miran, en el codigo
compilado de todas sus funciones, los nombres GLOBALES a los que se refieren.
Si alguno no esta definido en el modulo ni es un builtin, la llamada fallaria en
cuanto se ejecutara esa linea.

Lo que NO caza: nombres que se resuelven bien pero se usan mal, y fallos dentro
de los bucles. Para eso no hay mas remedio que ejecutarlos a mano.
"""

from __future__ import annotations

import builtins
import dis
import importlib
import sys
import types
from pathlib import Path
from typing import Iterator, List, Set

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


def script_names() -> List[str]:
    """Lista los scripts del proyecto.

    Returns:
        Los nombres de modulo de cada script, ordenados.
    """
    return sorted(
        path.stem
        for path in SCRIPTS_DIR.glob("*.py")
        if not path.stem.startswith("_")
    )


def _code_objects(code: types.CodeType) -> Iterator[types.CodeType]:
    """Recorre un bloque de codigo y los que lleva dentro.

    Hace falta para entrar en las funciones anidadas y en las comprensiones,
    que son bloques de codigo propios.

    Args:
        code: Bloque de codigo.

    Yields:
        El bloque y todos los que contiene.
    """
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _code_objects(const)


def _functions_of(module: types.ModuleType) -> Iterator[types.FunctionType]:
    """Recorre las funciones del modulo, incluidos los metodos de sus clases.

    Args:
        module: Modulo ya importado.

    Yields:
        Cada funcion definida en el modulo.
    """
    origin = getattr(module, "__file__", None)

    def mine(function: types.FunctionType) -> bool:
        """Dice si la funcion esta escrita EN el fichero del script.

        Se compara el fichero del codigo compilado y no `__module__`, por dos
        motivos: las funciones importadas buscan sus globales donde se
        escribieron, no aqui, y los metodos que genera `@dataclass` se compilan
        desde una cadena y llevan el `__module__` de la clase. Mirar cualquiera
        de los dos daria falsos positivos.

        Args:
            function: Funcion a juzgar.

        Returns:
            True si su codigo sale de este fichero.
        """
        code = getattr(function, "__code__", None)
        return code is not None and origin is not None and code.co_filename == origin

    for value in vars(module).values():
        if isinstance(value, types.FunctionType) and mine(value):
            yield value
        elif isinstance(value, type) and value.__module__ == module.__name__:
            for attribute in vars(value).values():
                target = attribute
                if isinstance(target, (staticmethod, classmethod)):
                    target = target.__func__
                if isinstance(target, types.FunctionType) and mine(target):
                    yield target
                elif isinstance(target, property):
                    for part in (target.fget, target.fset, target.fdel):
                        if isinstance(part, types.FunctionType) and mine(part):
                            yield part


def global_names_used(module: types.ModuleType) -> Set[str]:
    """Reune los nombres globales a los que se refieren las funciones.

    Se miran las instrucciones LOAD_GLOBAL del codigo compilado, que son
    exactamente los nombres que Python buscara en el modulo al ejecutar. Mirar
    `co_names` a secas no valdria: ahi tambien estan los nombres de atributo.

    Args:
        module: Modulo ya importado.

    Returns:
        El conjunto de nombres globales usados.
    """
    names: Set[str] = set()
    for function in _functions_of(module):
        for code in _code_objects(function.__code__):
            for instruction in dis.get_instructions(code):
                if instruction.opname == "LOAD_GLOBAL":
                    names.add(str(instruction.argval))
    return names


@pytest.mark.parametrize("name", script_names())
def test_the_script_does_not_use_undefined_names(name: str) -> None:
    """Todo nombre global que usa el script existe de verdad.

    Args:
        name: Nombre del modulo del script.
    """
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    module = importlib.import_module(name)

    missing = sorted(
        used
        for used in global_names_used(module)
        if used not in vars(module) and not hasattr(builtins, used)
    )

    assert not missing, (
        f"scripts/{name}.py usa nombres que no existen: {', '.join(missing)}. "
        "Fallaria con NameError en cuanto se ejecutara esa linea."
    )


@pytest.mark.parametrize("name", script_names())
def test_the_script_can_be_run_as_a_program(name: str) -> None:
    """Cada script tiene punto de entrada y no hace nada al importarlo.

    Args:
        name: Nombre del modulo del script.
    """
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    module = importlib.import_module(name)
    source = (SCRIPTS_DIR / f"{name}.py").read_text(encoding="utf-8")

    assert callable(getattr(module, "main", None)), f"{name} no tiene main()."
    assert 'if __name__ == "__main__":' in source, (
        f"{name} no tiene la guarda de __main__, asi que importarlo lo ejecuta."
    )
