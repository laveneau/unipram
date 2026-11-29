"""Réécriture d'une instruction PRAM pour une machine asynchrone (threads, GPU).

Sur la PRAM, un pas est synchrone : toutes les lectures voient la mémoire telle
qu'elle était au début du pas, et les écritures n'ont lieu qu'à la fin. Sur des
threads ou sur un GPU, les processeurs ne sont pas synchrones : un thread peut
lire une case qu'un autre vient d'écrire.

Pour garder la sémantique de la PRAM, chaque tableau écrit pendant le pas est
doublé : on lit dans une copie faite au début du pas (``old_X``), on écrit dans
le tableau lui-même (``X``). Le code de l'instruction est réécrit en ce sens :

.. code-block:: python

    def step(pe, stride, m):                  def step(pe, stride, m, old_m):
        if pe + stride < m.size:       ==>        if pe + stride < m.size:
            m[pe] = max(m[pe], m[pe+stride])          m[pe] = max(old_m[pe], old_m[pe+stride])

C'est la technique du « double tampon » (*ping-pong*) que l'on écrit à la main
en CUDA ; ici elle est faite une fois pour toutes.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from unipram._codegen import compile_function
from unipram.machine import PramArray

__all__ = ["SynchronousStep", "compile_function", "rewrite"]

_OLD = "old_"


@dataclass(frozen=True)
class SynchronousStep:
    """Une instruction PRAM réécrite pour une machine asynchrone."""

    #: nom de l'instruction d'origine
    name: str
    #: paramètres d'origine (le premier est le numéro de PE)
    parameters: tuple[str, ...]
    #: paramètres écrits pendant le pas (des tableaux), dans l'ordre d'origine
    written: tuple[str, ...]
    #: la fonction réécrite ``f(pe, ..., X, ..., old_X, ...)``, exécutable en Python
    function: Callable[..., Any]
    #: arbre syntaxique du corps réécrit (pour produire un noyau GPU)
    body: tuple[ast.stmt, ...]
    #: environnement (variables globales et de fermeture) de l'instruction
    environment: dict[str, Any]

    @property
    def written_positions(self) -> tuple[int, ...]:
        """Positions (dans les arguments, sans le PE) des tableaux écrits."""
        return tuple(self.parameters.index(name) - 1 for name in self.written)

    def written_arrays(self, arguments: tuple[Any, ...]) -> list[PramArray]:
        """Les tableaux écrits, parmi les arguments (sans le PE)."""
        arrays = []
        for position in self.written_positions:
            array = arguments[position]
            if not isinstance(array, PramArray):
                raise TypeError(f"l'argument {position + 1} est écrit : "
                                "ce doit être un tableau partagé")
            arrays.append(array)
        return arrays

    @property
    def rewritten_parameters(self) -> tuple[str, ...]:
        return self.parameters + tuple(_OLD + name for name in self.written)

    def kernel_source(self, kernel_name: str, gpu_name: str, size_name: str) -> str:
        """Code source d'un noyau : un thread par PE, ``pe = grid(1)``."""
        pe = self.parameters[0]
        guarded = ast.If(
            test=ast.Compare(ast.Name(pe, ast.Load()), [ast.Lt()], [ast.Name(size_name, ast.Load())]),
            body=list(self.body),
            orelse=[],
        )
        grid = ast.Assign(
            targets=[ast.Name(pe, ast.Store())],
            value=ast.Call(
                ast.Attribute(ast.Name(gpu_name, ast.Load()), "grid", ast.Load()),
                [ast.Constant(1)], [],
            ),
        )
        arguments = [ast.arg(size_name)] + [ast.arg(p) for p in self.rewritten_parameters[1:]]
        kernel = ast.FunctionDef(
            name=kernel_name,
            args=ast.arguments(posonlyargs=[], args=arguments, kwonlyargs=[],
                               kw_defaults=[], defaults=[]),
            body=[grid, guarded],
            decorator_list=[],
            returns=None,
            type_params=[],
        )
        return ast.unparse(ast.fix_missing_locations(kernel)) + "\n"


def rewrite(step: Callable[..., Any]) -> SynchronousStep:
    """Réécrit ``step(pe, ...)`` pour qu'il lise l'état du début du pas.

    :raises TypeError: si l'instruction n'est pas une fonction simple (paramètres
        positionnels sans valeur par défaut, pas de fonction imbriquée...).
    """
    tree = _parse(step)
    parameters = tuple(a.arg for a in tree.args.args)
    if not parameters:
        raise TypeError(f"{step.__name__}() doit recevoir le numéro de PE en premier paramètre")
    written = _written_arrays(tree, parameters)
    body = [_Rewriter(set(written)).visit(statement) for statement in tree.body]
    body = [ast.fix_missing_locations(statement) for statement in body]

    environment = dict(step.__globals__)
    if step.__closure__:
        for name, cell in zip(step.__code__.co_freevars, step.__closure__):
            environment[name] = cell.cell_contents

    rewritten = ast.FunctionDef(
        name=step.__name__,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(p) for p in parameters + tuple(_OLD + w for w in written)],
            kwonlyargs=[], kw_defaults=[], defaults=[],
        ),
        body=body, decorator_list=[], returns=None, type_params=[],
    )
    function = compile_function(ast.unparse(ast.fix_missing_locations(rewritten)) + "\n",
                                step.__name__, environment)
    return SynchronousStep(step.__name__, parameters, written, function, tuple(body), environment)


def _parse(step: Callable[..., Any]) -> ast.FunctionDef:
    try:
        source = textwrap.dedent(inspect.getsource(step))
    except (OSError, TypeError) as error:
        raise TypeError(f"code source de {step!r} introuvable : une instruction PRAM "
                        "doit être une fonction définie avec def dans un fichier") from error
    functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    if not functions:
        raise TypeError(f"{step!r} n'est pas une fonction définie avec def")
    tree = functions[0]
    arguments = tree.args
    if (arguments.vararg or arguments.kwarg or arguments.kwonlyargs
            or arguments.defaults or arguments.posonlyargs):
        raise TypeError(f"{tree.name}() : seuls des paramètres positionnels simples sont permis")
    for node in ast.walk(tree):
        if node is not tree and isinstance(node, (ast.FunctionDef, ast.Lambda, ast.ClassDef)):
            raise TypeError(f"{tree.name}() : pas de fonction ni de classe imbriquée")
    return tree


def _written_arrays(tree: ast.FunctionDef, parameters: tuple[str, ...]) -> tuple[str, ...]:
    written: set[str] = set()
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        for target in targets:
            for sub in ast.walk(target):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) \
                        and sub.id in parameters:
                    raise TypeError(f"{tree.name}() : le paramètre {sub.id} est réaffecté ; "
                                    "utilisez une variable locale")
                if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) \
                        and isinstance(sub.ctx, ast.Store):
                    if sub.value.id not in parameters:
                        raise TypeError(f"{tree.name}() : {sub.value.id} est écrit ; ce doit "
                                        "être un paramètre de l'instruction")
                    written.add(sub.value.id)
    if parameters[0] in written:
        raise TypeError(f"{tree.name}() : le premier paramètre est le numéro de PE")
    return tuple(p for p in parameters if p in written)


class _Rewriter(ast.NodeTransformer):
    """Lit les tableaux écrits dans leur copie du début de pas (``old_X``)."""

    def __init__(self, written: set[str]) -> None:
        self.written = written

    def _old(self, node: ast.Subscript) -> ast.Subscript:
        assert isinstance(node.value, ast.Name)
        return ast.copy_location(
            ast.Subscript(ast.Name(_OLD + node.value.id, ast.Load()),
                          self.visit(node.slice), ast.Load()),
            node,
        )

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if (isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name)
                and node.value.id in self.written):
            return self._old(node)
        node.slice = self.visit(node.slice)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        # X[i] += v  devient  X[i] = old_X[i] + v
        target = node.target
        if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                and target.value.id in self.written):
            load = ast.Subscript(ast.Name(target.value.id, ast.Load()), target.slice, ast.Load())
            value = ast.BinOp(self._old(load), node.op, self.visit(node.value))
            store = ast.Subscript(ast.Name(target.value.id, ast.Load()),
                                  self.visit(target.slice), ast.Store())
            return ast.copy_location(ast.Assign([store], value), node)
        return self.generic_visit(node)
