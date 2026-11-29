"""Réécriture d'une instruction PRAM pour une machine asynchrone (threads, GPU).

Sur la PRAM, un pas est synchrone : toutes les lectures voient la mémoire telle
qu'elle était au début du pas, et les écritures n'ont lieu qu'à la fin. Sur des
threads ou sur un GPU, les processeurs ne sont pas synchrones : un thread peut
lire une case qu'un autre vient d'écrire.

Pour garder la sémantique de la PRAM, chaque tableau écrit pendant le pas est
doublé : on lit dans une copie faite au début du pas (``old_X``), on écrit dans
le tableau lui-même (``X``). Le code de l'instruction est réécrit en ce sens :

    def step(pe, stride, m):                  def step(pe, stride, m, old_m):
        if pe + stride < m.size:       ==>        if pe + stride < m.size:
            m[pe] = max(m[pe], m[pe+stride])          m[pe] = max(old_m[pe], old_m[pe+stride])

C'est la technique du « double tampon » (*ping-pong*) que l'on écrit à la main
en CUDA ; ici elle est faite une fois pour toutes.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from unipram._codegen import compile_function
from unipram.instruction import Instruction, parse
from unipram.machine import PramArray

__all__ = ["StepCache", "SynchronousStep", "rewrite"]


@dataclass(frozen=True)
class SynchronousStep:
    """Une instruction PRAM réécrite pour une machine asynchrone."""

    #: l'instruction d'origine
    instruction: Instruction
    #: le nom de la copie (``old_X``) de chaque tableau écrit, dans l'ordre d'origine
    copies: tuple[str, ...]
    #: la fonction réécrite ``f(pe, ..., X, ..., old_X, ...)``, exécutable en Python
    function: Callable[..., Any]
    #: arbre syntaxique du corps réécrit (pour produire un noyau GPU)
    body: tuple[ast.stmt, ...]
    #: environnement (variables globales et de fermeture) de l'instruction
    environment: dict[str, Any]

    def written_arrays(self, arguments: tuple[Any, ...]) -> list[PramArray]:
        """Les tableaux écrits, parmi les arguments (sans le PE)."""
        return [arguments[position] for position in self.instruction.written_positions]

    @property
    def rewritten_parameters(self) -> tuple[str, ...]:
        return self.instruction.parameters + self.copies

    def kernel_source(self, kernel_name: str, gpu_name: str, size_name: str) -> str:
        """Code source d'un noyau : un thread par PE, ``pe = grid(1)``."""
        pe = self.instruction.parameters[0]
        guarded = ast.If(
            test=ast.Compare(ast.Name(pe, ast.Load()), [ast.Lt()],
                             [ast.Name(size_name, ast.Load())]),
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

    :raises TypeError: si ``step`` n'est pas une instruction (voir
        ``unipram.instruction.parse``).
    """
    instruction = parse(step)
    tree, parameters = instruction.tree, instruction.parameters
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {*parameters}
    copies = {name: _unused(f"old_{name}", used) for name in instruction.written}
    body = [ast.fix_missing_locations(_Rewriter(copies).visit(statement))
            for statement in tree.body]
    rewritten = ast.FunctionDef(
        name=tree.name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(name) for name in (*parameters, *copies.values())],
            kwonlyargs=[], kw_defaults=[], defaults=[],
        ),
        body=body, decorator_list=[], returns=None, type_params=[],
    )
    environment = {**step.__globals__, **_captured(step)}
    function = compile_function(ast.unparse(ast.fix_missing_locations(rewritten)) + "\n",
                                tree.name, environment)
    return SynchronousStep(instruction, tuple(copies.values()), function, tuple(body),
                           environment)


def _unused(name: str, used: set[str]) -> str:
    """``name``, suivi d'autant de « _ » que nécessaire pour ne pas être dans ``used``."""
    while name in used:
        name += "_"
    used.add(name)
    return name


def _captured(step: Callable[..., Any]) -> dict[str, Any]:
    """La valeur actuelle des variables extérieures que l'instruction utilise."""
    code, variables = step.__code__, step.__globals__
    captured = {name: variables[name] for name in code.co_names if name in variables}
    for name, cell in zip(code.co_freevars, step.__closure__ or (), strict=True):
        captured[name] = cell.cell_contents
    return captured


class StepCache[Built]:
    """Ce que ``build`` construit pour chaque instruction, une seule fois.

    Le code réécrit contient la valeur des variables extérieures que l'instruction
    utilise. Si l'une d'elles a changé depuis, il est donc reconstruit.
    """

    def __init__(self, build: Callable[[SynchronousStep], Built]) -> None:
        self._build = build
        self._built: dict[Callable[..., Any], tuple[dict[str, Any], Built]] = {}

    def get(self, step: Callable[..., Any]) -> Built:
        captured = _captured(step)
        if step in self._built:
            previous, built = self._built[step]
            if captured.keys() == previous.keys() and all(
                    captured[name] is previous[name] for name in captured):
                return built
        built = self._build(rewrite(step))
        self._built[step] = captured, built
        return built


class _Rewriter(ast.NodeTransformer):
    """Lit les tableaux écrits dans leur copie du début de pas (``old_X``)."""

    def __init__(self, copies: dict[str, str]) -> None:
        self._copies = copies

    def _old(self, array: str, index: ast.expr, node: ast.AST) -> ast.Subscript:
        return ast.copy_location(
            ast.Subscript(ast.Name(self._copies[array], ast.Load()),
                          self.visit(index), ast.Load()),
            node,
        )

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if (isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name)
                and node.value.id in self._copies):
            return self._old(node.value.id, node.slice, node)
        return self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        # X[i] += v  devient  X[i] = old_X[i] + v
        target = node.target
        if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                and target.value.id in self._copies):
            # l'indice est utilisé deux fois : chaque visite doit avoir son propre arbre
            index = copy.deepcopy(target.slice)
            value = ast.BinOp(self._old(target.value.id, index, node), node.op,
                              self.visit(node.value))
            store = ast.Subscript(ast.Name(target.value.id, ast.Load()),
                                  self.visit(target.slice), ast.Store())
            return ast.copy_location(ast.Assign([store], value), node)
        return self.generic_visit(node)
