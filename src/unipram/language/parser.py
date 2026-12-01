"""Translate the text of an algorithm into nodes that can be run.

The language is a small part of Python, with one more construct:
``for i in range(n) in parallel:``. Python can already read it; the only addition is
the uppercase spelling, ``IN PARALLEL``.
"""

from __future__ import annotations

import ast
import difflib
import io
import itertools
import operator
import tokenize
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NoReturn, TypeGuard

from unipram.language.cells import EMPTY
from unipram.language.errors import PramSyntaxError
from unipram.language.memory import Symbol
from unipram.language.nodes import (
    Allocate,
    Assign,
    Binary,
    Block,
    Call,
    Choice,
    Constant,
    Element,
    Expression,
    If,
    Interval,
    Launch,
    Lazy,
    Name,
    Parallel,
    Pass,
    Procedure,
    Repeat,
    Return,
    Statement,
    Target,
    Unary,
    While,
)
from unipram.language.values import accepted, invert, left_shift, multiply, power
from unipram.source import SourceLine

__all__ = ["MAX_BLOCKS", "MAX_NESTING", "parse"]

#: The largest depth of an expression, and the most blocks inside one another (Python
#: accepts 99; here, an ``elif`` also counts). Beyond this, running the algorithm could
#: exceed the limits of Python.
MAX_NESTING, MAX_BLOCKS = 50, 100

_BINARY: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: multiply,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: power, ast.LShift: left_shift, ast.RShift: operator.rshift,
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}
_UNARY: dict[type[ast.AST], Callable[[Any], Any]] = {
    ast.USub: operator.neg, ast.Not: operator.not_, ast.Invert: invert,
}


#: part of a Python message, and a clearer one; the first match is used
_MESSAGES = {
    "Maybe you meant '=='": "a comparison is written with ==",
    "expected ':'": "':' is missing at the end of the line",
    "expected an indented block": "this block must be indented to the right",
    "unexpected indent": "this line is indented too far to the right",
    "unindent does not match": "this line is not aligned with any block",
    "inconsistent use of tabs": "do not mix tabs and spaces",
    "closing parenthesis": "a parenthesis or bracket is not closed correctly",
    "unmatched": "there is one closing parenthesis or bracket too many",
    "invalid syntax": "this line is not correct",
}

#: the functions that can only be used in one place
_MISPLACED = {
    "array": "an array is created on its own line: T = array(size)",
    "range": "range can only be used in a for loop",
    "product": "product can only be used in a parallel loop: "
               "for i, j in product(range(n), range(n)) in parallel:",
}


def parse(source: str, environment: Mapping[str, Symbol]) -> dict[str, Procedure]:
    """The procedures of ``source``, by name; they also see ``environment``.

    :raises PramSyntaxError: if the text is not an algorithm.
    """
    lines = _Lines(source)
    try:
        module = ast.parse(_lowercase_parallel(source))
        _check_limits(module)
        return _procedures(module, lines, environment)
    except (MemoryError, RecursionError):  # Python does not give the line
        raise PramSyntaxError(lines.longest, _TOO_LONG) from None
    except SyntaxError as error:
        raise PramSyntaxError(lines[error.lineno or 1], _clearer(error.msg)) from error
    except tokenize.TokenError as error:
        raise PramSyntaxError(lines[error.args[1][0]], "parenthesis or text not closed") from error
    except _RefusedError as error:
        raise PramSyntaxError(lines[error.number], str(error)) from error


class _Lines:
    """The lines of a text; the first one has number 1."""

    def __init__(self, source: str) -> None:
        self._texts = dict(enumerate(map(str.strip, source.splitlines()), start=1))

    def __getitem__(self, number: int) -> SourceLine:
        return SourceLine(number, self._texts.get(number, ""))

    @property
    def longest(self) -> SourceLine:
        """The longest line."""
        return self[max(self._texts, key=lambda number: len(self._texts[number]))]


class _RefusedError(Exception):
    """Python accepts line ``number``, but this language does not."""

    def __init__(self, number: int, message: str) -> None:
        super().__init__(message)
        self.number = number


_TOO_LONG = "this expression is too long: write it in several steps"


def _check_limits(module: ast.Module) -> None:
    """Refuse what would exceed the limits of Python; this check is not recursive.

    :raises _RefusedError: if an expression, or the blocks, are nested too deeply, or if an
        integer is too large.
    """
    waiting: list[tuple[ast.AST, int, int]] = [(module, 0, 0)]
    while waiting:
        node, blocks, depth = waiting.pop()
        if isinstance(node, ast.stmt):
            blocks, depth = blocks + hasattr(node, "body"), 0
        elif isinstance(node, ast.expr):
            depth += 1
        if blocks > MAX_BLOCKS + 1:  # the procedure is also one
            _refuse(node, "too many nested blocks, or too many elif")
        if depth > MAX_NESTING:
            _refuse(node, _TOO_LONG)
        if isinstance(node, ast.Constant):
            try:
                accepted(node.value)
            except LookupError as error:
                _refuse(node, str(error))
        waiting += [(child, blocks, depth) for child in ast.iter_child_nodes(node)]


def _procedures(module: ast.Module, lines: _Lines,
                environment: Mapping[str, Symbol]) -> dict[str, Procedure]:
    """Translate all the procedures; each one can call the others."""
    procedures: dict[str, Procedure] = {}
    shared = dict(environment)
    for statement in module.body:
        if isinstance(statement, ast.FunctionDef):
            if statement.name in procedures:
                _refuse(statement, f"there are two procedures named {statement.name}")
            procedures[statement.name] = _procedure(statement, lines, shared)
        elif not _is_text(statement):
            _refuse(statement, "an algorithm is written in a function: def name(parameters):")
    if not procedures:
        raise _RefusedError(1, "there is no algorithm: def name(parameters):")
    shared.update(procedures)  # a procedure can call another one, written further down
    return procedures


def _clearer(message: str) -> str:
    """A clearer text for the most common messages of Python; the others do not change."""
    return next((clear for found, clear in _MESSAGES.items()
                 if found in message), message)


def _lowercase_parallel(source: str) -> str:
    """Write ``IN PARALLEL`` in lowercase, outside texts and comments.

    :raises _RefusedError: if ``parallel`` is misspelled.
    """
    lines = source.splitlines(keepends=True)
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for first, second in itertools.pairwise(tokens):
        if (first.string.lower(), second.string.lower()) == ("in", "parallel"):
            for token in (first, second):
                row, start = token.start
                end = token.end[1]
                line = lines[row - 1]
                lines[row - 1] = line[:start] + token.string.lower() + line[end:]
        elif first.string.lower() == "in" and difflib.get_close_matches(
                second.string.lower(), ["parallel"], cutoff=0.8):
            raise _RefusedError(first.start[0], f'"{second.string}": write IN PARALLEL')
    return "".join(lines)


def _procedure(tree: ast.FunctionDef, lines: _Lines,
               environment: Mapping[str, Symbol]) -> Procedure:
    """Translate a procedure, which must have simple parameters."""
    arguments = tree.args
    if (tree.decorator_list or arguments.vararg or arguments.kwarg or arguments.kwonlyargs
            or arguments.defaults or arguments.posonlyargs):
        _refuse(tree, "a procedure can only have simple parameters")
    parameters = [argument.arg for argument in arguments.args]
    if len(set(parameters)) < len(parameters):
        _refuse(tree, "each parameter needs its own name")
    return Procedure(tree.name, parameters,
                     _Statements(lines, parallel=False).block(tree.body), environment)


def _is_text(statement: ast.stmt) -> bool:
    """Is this line only a text, such as a docstring?"""
    return (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str))


def _refuse(node: ast.AST, message: str = "") -> NoReturn:
    """Refuse this code; by default, the message says that it does not exist in the language."""
    if not message:
        text = ast.unparse(node).splitlines()[0]
        message = f'"{text}" does not exist in this language'
    raise _RefusedError(getattr(node, "lineno", 1), message)


class _Expressions(ast.NodeVisitor):
    """Translates expressions; one method per kind of expression."""

    def visit(self, node: ast.AST) -> Expression:
        """Translate an expression with the method for its type; refuse it if there is none."""
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            _refuse(node)
        result: Expression = method(node)
        return result

    def all(self, nodes: Sequence[ast.expr]) -> list[Expression]:
        """Translate several expressions."""
        return [self.visit(node) for node in nodes]

    def visit_Constant(self, node: ast.Constant) -> Expression:
        """Accept a number, a boolean or ``None``."""
        if not isinstance(node.value, (bool, int, float, type(None))):
            _refuse(node)
        return Constant(node.value)

    def visit_Name(self, node: ast.Name) -> Target:
        """Accept any name but ``parallel``, which belongs to a ``for`` line."""
        if node.id == "parallel":
            _refuse(node, '"in parallel" goes at the end of a for line')
        return Name(node.id)

    def visit_Subscript(self, node: ast.Subscript) -> Target:
        """Accept only ``T[i]``: a named array, with a single index."""
        if not isinstance(node.value, ast.Name):
            _refuse(node, "an array only has one index: T[i]")
        if isinstance(node.slice, (ast.Slice, ast.Tuple)):
            _refuse(node, "a PE accesses one cell at a time, with a single index")
        return Element(node.value.id, self.visit(node.slice))

    def visit_BinOp(self, node: ast.BinOp) -> Expression:
        """Accept the operators of ``_BINARY``."""
        if type(node.op) not in _BINARY:
            _refuse(node)
        return Binary(_BINARY[type(node.op)], self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Expression:
        """Accept the operators of ``_UNARY``."""
        if type(node.op) not in _UNARY:
            _refuse(node)
        return Unary(_UNARY[type(node.op)], self.visit(node.operand))

    def visit_BoolOp(self, node: ast.BoolOp) -> Expression:
        """Translate ``and`` and ``or``."""
        return Lazy(isinstance(node.op, ast.And), self.all(node.values))

    def visit_Compare(self, node: ast.Compare) -> Expression:
        """Translate ``a < b < c`` into ``a < b and b < c``; ``is`` needs ``None``."""
        if any(type(op) not in _BINARY for op in node.ops):
            _refuse(node)
        if any(isinstance(op, (ast.Is, ast.IsNot)) and not _is_none(right)
               for op, right in zip(node.ops, node.comparators, strict=True)):
            _refuse(node, '"is" can only be used with None; to compare, write ==')
        values = self.all([node.left, *node.comparators])
        tests = [Binary(_BINARY[type(op)], left, right) for op, (left, right)
                 in zip(node.ops, itertools.pairwise(values), strict=True)]
        return tests[0] if len(tests) == 1 else Lazy(True, tests)

    def visit_IfExp(self, node: ast.IfExp) -> Expression:
        """Translate ``yes if test else no``."""
        return Choice(self.visit(node.test), self.visit(node.body), self.visit(node.orelse))

    def visit_Call(self, node: ast.Call) -> Call:
        """Accept a call by name, without named arguments."""
        if not isinstance(node.func, ast.Name) or node.keywords:
            _refuse(node)
        if node.func.id in _MISPLACED:
            _refuse(node, _MISPLACED[node.func.id])
        return Call(node.func.id, self.all(node.args))


class _Statements:
    """Translates statements; ``parallel``: in a parallel loop."""

    def __init__(self, lines: _Lines, parallel: bool) -> None:
        self._lines = lines
        self._parallel = parallel
        self._expressions = _Expressions()

    def block(self, statements: Sequence[ast.stmt]) -> Block:
        """Translate several statements."""
        return Block([self._statement(statement) for statement in statements])

    def _statement(self, node: ast.stmt) -> Statement:
        """Translate a statement with the method for its type; refuse it if there is none."""
        method = getattr(self, f"_{type(node).__name__}", None)
        if method is None:
            _refuse(node)
        result: Statement = method(node)
        return result

    def _sequential_only(self, node: ast.stmt, what: str) -> None:
        """Refuse ``what`` in a parallel loop."""
        if self._parallel:
            _refuse(node, f"{what} is not allowed in a parallel loop")

    def _Pass(self, node: ast.Pass) -> Statement:
        """Translate ``pass``."""
        return Pass(self._lines[node.lineno])

    def _Expr(self, node: ast.Expr) -> Statement:
        """Accept a text, which does nothing, or a call."""
        if _is_text(node):
            return Pass(self._lines[node.lineno])
        if not isinstance(node.value, ast.Call):
            _refuse(node, "this line does nothing")
        return Launch(self._lines[node.lineno], None, self._expressions.visit_Call(node.value))

    def _Assign(self, node: ast.Assign) -> Statement:
        """Translate an assignment: a value, a new array or the result of a call."""
        if len(node.targets) != 1:
            _refuse(node, "only one assignment per line")
        target, value = self._target(node.targets[0]), node.value
        if not isinstance(value, ast.Call):
            return Assign(self._lines[node.lineno], target, self._expressions.visit(value))
        if _calls(value, "array"):
            return self._creation(node, target, value)
        return Launch(self._lines[node.lineno], target, self._expressions.visit_Call(value))

    def _creation(self, node: ast.stmt, target: Target, call: ast.Call) -> Statement:
        """Translate ``T = array(size)`` or ``T = array(size, value)``."""
        if not isinstance(target, Name) or call.keywords or len(call.args) not in (1, 2):
            _refuse(node, "write T = array(size) or T = array(size, value)")
        size, value = [*self._expressions.all(call.args), Constant(EMPTY)][:2]
        return Allocate(self._lines[node.lineno], target.name, size, value)

    def _AugAssign(self, node: ast.AugAssign) -> Statement:
        """Translate ``x += v`` into ``x = x + v``."""
        if type(node.op) not in _BINARY:
            _refuse(node)
        target = self._target(node.target)
        return Assign(self._lines[node.lineno], target, Binary(_BINARY[type(node.op)], target,
                                                  self._expressions.visit(node.value)))

    def _If(self, node: ast.If) -> Statement:
        """Translate ``if``, with or without ``else``."""
        return If(self._lines[node.lineno], self._expressions.visit(node.test),
                  self.block(node.body), self.block(node.orelse))

    def _While(self, node: ast.While) -> Statement:
        """Translate ``while``, which cannot have an ``else``."""
        if node.orelse:
            _refuse(node, "while cannot have an else")
        return While(self._lines[node.lineno], self._expressions.visit(node.test),
                     self.block(node.body))

    def _Return(self, node: ast.Return) -> Statement:
        """Translate ``return``, in the sequential part only."""
        self._sequential_only(node, "return")
        value = node.value or ast.Constant(None)
        return Return(self._lines[node.lineno], self._expressions.visit(value))

    def _For(self, node: ast.For) -> Statement:
        """Translate a ``for`` loop, sequential or parallel."""
        if node.orelse:
            _refuse(node, "for cannot have an else")
        source = node.iter
        if (isinstance(source, ast.Compare) and isinstance(source.comparators[-1], ast.Name)
                and source.comparators[-1].id == "parallel"):
            if len(source.ops) != 1 or not isinstance(source.ops[0], ast.In):
                _refuse(node, "write for i in range(n) in parallel:")
            self._sequential_only(node, "a parallel loop")
            return self._parallel_for(node, source.left)
        if not isinstance(node.target, ast.Name):
            _refuse(node, "a sequential loop has only one variable")
        return Repeat(self._lines[node.lineno], node.target.id, self._range(source),
                      self.block(node.body))

    def _parallel_for(self, node: ast.For, source: ast.expr) -> Statement:
        """Translate a parallel loop, with one variable per ``range``."""
        targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
        ranges = source.args if _calls(source, "product") else [source]
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if not len(names) == len(targets) == len(ranges):
            _refuse(node, "there must be as many variables as ranges: "
                          "for i, j in product(range(n), range(n)) in parallel:")
        if len(set(names)) < len(names):
            _refuse(node, "each variable of the loop needs its own name")
        return Parallel(self._lines[node.lineno], names, [self._range(values) for values in ranges],
                        _Statements(self._lines, parallel=True).block(node.body))

    def _range(self, node: ast.expr) -> Interval:
        """Translate ``range``, with one to three arguments."""
        if not _calls(node, "range"):
            _refuse(node, "a for loop goes over a range(...)")
        if node.keywords or len(node.args) not in (1, 2, 3):
            _refuse(node, "write range(stop), range(start, stop) or range(start, stop, step)")
        return Interval(self._expressions.all(node.args))

    def _target(self, node: ast.expr) -> Target:
        """Accept only a variable or a cell."""
        if isinstance(node, ast.Name):
            return self._expressions.visit_Name(node)
        if isinstance(node, ast.Subscript):
            return self._expressions.visit_Subscript(node)
        _refuse(node, "only a variable or a cell can be changed: v = ..., T[i] = ...")


def _is_none(node: ast.expr) -> bool:
    """Is this the constant ``None``?"""
    return isinstance(node, ast.Constant) and node.value is None


def _calls(node: ast.expr, function: str) -> TypeGuard[ast.Call]:
    """Is this a call to ``function``?"""
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == function)
