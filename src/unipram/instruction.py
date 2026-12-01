"""What a PRAM instruction is, whatever the machine that runs it.

The rules are the same for all machines: threads and GPUs accept every instruction that
the simulator accepts.
"""

from __future__ import annotations

import ast
import inspect
import symtable
import textwrap
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from types import CodeType, FunctionType
from typing import Any

__all__ = ["Instruction", "captured", "parse"]

_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


@dataclass(frozen=True)
class Instruction:
    """An instruction ``step(pe, ...)`` whose code follows the rules."""

    #: syntax tree of the function
    tree: ast.FunctionDef
    #: parameters (the first one is the PE number)
    parameters: tuple[str, ...]
    #: parameters written during the step (arrays), in the order of the parameters
    written: tuple[str, ...]
    #: names that come from outside (variables and functions), in alphabetical order
    outside: tuple[str, ...]

    @property
    def name(self) -> str:
        """The name of the function."""
        return self.tree.name

    @property
    def written_positions(self) -> tuple[int, ...]:
        """The positions (among the arguments, without the PE) of the written arrays."""
        return tuple(self.parameters.index(name) - 1 for name in self.written)


def parse(step: Callable[..., Any]) -> Instruction:
    """Read the code of ``step``.

    :raises TypeError: if it is not an instruction: a plain function (positional
        parameters without default values, no nested function...) that only writes to
        its parameters and its local variables.
    """
    tree = _definition(step)
    _check_signature(tree)
    parameters = tuple(argument.arg for argument in tree.args.args)
    written = _Writes(tree.name, parameters).find(tree)
    return Instruction(tree, parameters, tuple(name for name in parameters if name in written),
                       _outside(tree))


def captured(step: Callable[..., Any]) -> dict[str, Any]:
    """The current value of the outer variables that ``step`` uses.

    A global variable with the same name as an attribute (``size``) is also included.
    """
    variables = step.__globals__
    values = {name: variables[name] for code in _codes(step.__code__)
              for name in code.co_names if name in variables}
    for name, cell in zip(step.__code__.co_freevars, step.__closure__ or (), strict=True):
        with suppress(ValueError):  # it has no value yet: Python says so if it is used
            values[name] = cell.cell_contents
    return values


def _codes(code: CodeType) -> Iterator[CodeType]:
    """This code, and the code of its expressions such as ``sum(... for ...)``."""
    yield code
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _codes(constant)


def _outside(tree: ast.FunctionDef) -> tuple[str, ...]:
    """Return the global names that the instruction uses."""
    module = symtable.symtable(ast.unparse(tree), tree.name, "exec")
    scopes = [scope for scope in module.get_children() if scope.get_name() == tree.name]
    names = set()
    for scope in scopes:  # the list grows: an expression can have its own scope
        names |= {symbol.get_name() for symbol in scope.get_symbols() if symbol.is_global()}
        scopes += scope.get_children()
    return tuple(sorted(names))


def _definition(step: Callable[..., Any]) -> ast.FunctionDef:
    """Read the source code of ``step`` and return its definition."""
    # __wrapped__: for a decorated function, the code read would not be the code that runs
    if not isinstance(step, FunctionType) or hasattr(step, "__wrapped__"):
        raise TypeError(f"{step!r} is not a plain function, defined with def")
    try:
        source = textwrap.dedent(inspect.getsource(step))
    except OSError as error:
        raise TypeError(f"the source code of {step!r} cannot be found: a PRAM instruction "
                        "must be a function defined with def in a file") from error
    try:
        statement = ast.parse(source).body[0]
    except SyntaxError:  # a lambda in the middle of an expression
        statement = None
    if not isinstance(statement, ast.FunctionDef):
        raise TypeError(f"{step!r} is not a plain function, defined with def")
    return statement


def _check_signature(tree: ast.FunctionDef) -> None:
    """Accept only plain positional parameters, starting with the PE number."""
    arguments = tree.args
    if (arguments.vararg or arguments.kwarg or arguments.kwonlyargs
            or arguments.defaults or arguments.posonlyargs):
        raise TypeError(f"{tree.name}(): only plain positional parameters are allowed")
    if not arguments.args:
        raise TypeError(f"{tree.name}(): the first parameter must be the PE number")


class _Writes(ast.NodeVisitor):
    """Find the written arrays, and refuse the other effects of an instruction."""

    def __init__(self, name: str, parameters: tuple[str, ...]) -> None:
        self._name = name
        self._parameters = parameters
        self._written: set[str] = set()

    def find(self, tree: ast.FunctionDef) -> set[str]:
        """The names of the parameters that are written arrays."""
        for statement in tree.body:
            self.visit(statement)
        return self._written

    def visit(self, node: ast.AST) -> None:
        """Refuse nested functions and classes."""
        if isinstance(node, _NESTED):
            raise self._error("nested functions and classes are not allowed")
        super().visit(node)

    def visit_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        """Refuse ``global`` and ``nonlocal``."""
        raise self._error(f"{node.names[0]} is defined outside the instruction; "
                          "use a shared array")

    visit_Nonlocal = visit_Global

    def visit_Attribute(self, node: ast.Attribute) -> None:
        """Refuse a change to an attribute."""
        if not isinstance(node.ctx, ast.Load):
            raise self._error(f"{ast.unparse(node)} is modified; only a shared array "
                              "can be")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        """Refuse a new value for a parameter."""
        if not isinstance(node.ctx, ast.Load) and node.id in self._parameters:
            raise self._error(f"the parameter {node.id} is reassigned; "
                              "use a local variable")

    def visit_Subscript(self, node: ast.Subscript) -> None:
        """Record a write to a cell."""
        if not isinstance(node.ctx, ast.Load):
            self._write(node.value)
        self.generic_visit(node)

    def _write(self, target: ast.expr) -> None:
        """Record the array that is written; it must be a parameter."""
        name = ast.unparse(target)
        if name == self._parameters[0]:
            raise self._error("the first parameter is the PE number")
        if name not in self._parameters:
            raise self._error(f"{name} is written; it must be a parameter of the instruction")
        self._written.add(name)

    def _error(self, message: str) -> TypeError:
        """Build an error that starts with the name of the instruction."""
        return TypeError(f"{self._name}(): {message}")
