"""Ce qu'est une instruction PRAM, quelle que soit la machine qui l'exécute.

Les règles sont les mêmes pour toutes les machines : une instruction acceptée par
le simulateur l'est aussi par les threads et le GPU.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType
from typing import Any

__all__ = ["Instruction", "parse"]

_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


@dataclass(frozen=True)
class Instruction:
    """Une instruction ``step(pe, ...)`` dont le code respecte les règles."""

    #: arbre syntaxique de la fonction
    tree: ast.FunctionDef
    #: paramètres (le premier est le numéro de PE)
    parameters: tuple[str, ...]
    #: paramètres écrits pendant le pas (des tableaux), dans l'ordre des paramètres
    written: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.tree.name

    @property
    def written_positions(self) -> tuple[int, ...]:
        """Positions (dans les arguments, sans le PE) des tableaux écrits."""
        return tuple(self.parameters.index(name) - 1 for name in self.written)


def parse(step: Callable[..., Any]) -> Instruction:
    """Lit le code de ``step``.

    :raises TypeError: si ce n'est pas une instruction : une fonction simple
        (paramètres positionnels sans valeur par défaut, pas de fonction
        imbriquée...), qui n'écrit que dans ses paramètres et ses variables locales.
    """
    tree = _definition(step)
    _check_signature(tree)
    parameters = tuple(argument.arg for argument in tree.args.args)
    written = _Writes(tree.name, parameters).find(tree)
    return Instruction(tree, parameters, tuple(name for name in parameters if name in written))


def _definition(step: Callable[..., Any]) -> ast.FunctionDef:
    # __wrapped__ : une fonction décorée, dont le code lu ne serait pas celui exécuté
    if not isinstance(step, FunctionType) or hasattr(step, "__wrapped__"):
        raise TypeError(f"{step!r} n'est pas une fonction simple, définie avec def")
    try:
        source = textwrap.dedent(inspect.getsource(step))
    except OSError as error:
        raise TypeError(f"code source de {step!r} introuvable : une instruction PRAM "
                        "doit être une fonction définie avec def dans un fichier") from error
    try:
        statement = ast.parse(source).body[0]
    except SyntaxError:  # un lambda au milieu d'une expression
        statement = None
    if not isinstance(statement, ast.FunctionDef):
        raise TypeError(f"{step!r} n'est pas une fonction simple, définie avec def")
    return statement


def _check_signature(tree: ast.FunctionDef) -> None:
    arguments = tree.args
    if (arguments.vararg or arguments.kwarg or arguments.kwonlyargs
            or arguments.defaults or arguments.posonlyargs):
        raise TypeError(f"{tree.name}() : seuls des paramètres positionnels simples sont permis")
    if not arguments.args:
        raise TypeError(f"{tree.name}() doit recevoir le numéro de PE en premier paramètre")


class _Writes(ast.NodeVisitor):
    """Cherche les tableaux écrits, et refuse les autres effets d'une instruction."""

    def __init__(self, name: str, parameters: tuple[str, ...]) -> None:
        self._name = name
        self._parameters = parameters
        self._written: set[str] = set()

    def find(self, tree: ast.FunctionDef) -> set[str]:
        """Les noms des paramètres qui sont des tableaux écrits."""
        for statement in tree.body:
            self.visit(statement)
        return self._written

    def visit(self, node: ast.AST) -> None:
        if isinstance(node, _NESTED):
            raise self._error("pas de fonction ni de classe imbriquée")
        super().visit(node)

    def visit_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        raise self._error(f"{node.names[0]} est une variable extérieure à l'instruction ; "
                          "utilisez un tableau partagé")

    visit_Nonlocal = visit_Global

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not isinstance(node.ctx, ast.Load):
            raise self._error(f"{ast.unparse(node)} est modifié ; seul un tableau partagé "
                              "peut l'être")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load) and node.id in self._parameters:
            raise self._error(f"le paramètre {node.id} est réaffecté ; "
                              "utilisez une variable locale")

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not isinstance(node.ctx, ast.Load):
            self._write(node.value)
        self.generic_visit(node)

    def _write(self, target: ast.expr) -> None:
        name = ast.unparse(target)
        if name == self._parameters[0]:
            raise self._error("le premier paramètre est le numéro de PE")
        if name not in self._parameters:
            raise self._error(f"{name} est écrit ; ce doit être un paramètre de l'instruction")
        self._written.add(name)

    def _error(self, message: str) -> TypeError:
        return TypeError(f"{self._name}() : {message}")
