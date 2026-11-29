"""Rewrite a PRAM instruction for an asynchronous machine (threads, GPU).

On a PRAM, a step is synchronous: all the reads see the memory as it was at the start
of the step, and the writes only happen at its end. On threads or on a GPU, the
processors are not synchronous: a thread can read a cell that another thread has just
written.

To keep the semantics of the PRAM, each array written during the step is doubled:
reads use a copy made at the start of the step (``old_X``), and writes use the array
itself (``X``). The code of the instruction is rewritten accordingly:

    def step(pe, stride, m):                  def step(pe, stride, m, old_m):
        if pe + stride < m.size:       ==>        if pe + stride < m.size:
            m[pe] = max(m[pe], m[pe+stride])          m[pe] = max(old_m[pe], old_m[pe+stride])

This is the double buffering (*ping-pong*) that is written by hand in CUDA; here, it is
done once and for all.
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
    """A PRAM instruction rewritten for an asynchronous machine."""

    #: the original instruction
    instruction: Instruction
    #: the name of the copy (``old_X``) of each written array, in the original order
    copies: tuple[str, ...]
    #: the rewritten function ``f(pe, ..., X, ..., old_X, ...)``, which Python can run
    function: Callable[..., Any]
    #: syntax tree of the rewritten body (to generate a GPU kernel)
    body: tuple[ast.stmt, ...]
    #: environment (global and closure variables) of the instruction
    environment: dict[str, Any]

    def written_arrays(self, arguments: tuple[Any, ...]) -> list[PramArray]:
        """The written arrays, among the arguments (without the PE)."""
        return [arguments[position] for position in self.instruction.written_positions]

    @property
    def rewritten_parameters(self) -> tuple[str, ...]:
        return self.instruction.parameters + self.copies

    def kernel_source(self, kernel_name: str, gpu_name: str, size_name: str) -> str:
        """The source code of a kernel: one thread per PE, ``pe = grid(1)``."""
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
    """Rewrite ``step(pe, ...)`` so that it reads the state at the start of the step.

    :raises TypeError: if ``step`` is not an instruction (see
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
    """``name``, followed by as many "_" as needed so that it is not in ``used``."""
    while name in used:
        name += "_"
    used.add(name)
    return name


def _captured(step: Callable[..., Any]) -> dict[str, Any]:
    """The current value of the outer variables that the instruction uses."""
    code, variables = step.__code__, step.__globals__
    captured = {name: variables[name] for name in code.co_names if name in variables}
    for name, cell in zip(code.co_freevars, step.__closure__ or (), strict=True):
        captured[name] = cell.cell_contents
    return captured


class StepCache[Built]:
    """What ``build`` makes for each instruction, only once.

    The rewritten code contains the values of the outer variables that the instruction
    uses. It is therefore rebuilt if one of them has changed since.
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
    """Read the written arrays in their copy from the start of the step (``old_X``)."""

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
        # X[i] += v  becomes  X[i] = old_X[i] + v
        target = node.target
        if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                and target.value.id in self._copies):
            # the index is used twice: each visit needs its own tree
            index = copy.deepcopy(target.slice)
            value = ast.BinOp(self._old(target.value.id, index, node), node.op,
                              self.visit(node.value))
            store = ast.Subscript(ast.Name(target.value.id, ast.Load()),
                                  self.visit(target.slice), ast.Store())
            return ast.copy_location(ast.Assign([store], value), node)
        return self.generic_visit(node)
