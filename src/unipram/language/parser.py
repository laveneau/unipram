"""Traduit le texte d'un algorithme en nœuds exécutables.

Le langage est une petite partie de Python, avec une construction en plus :
``for i in range(n) in parallel:``. Python sait déjà la lire ; on ajoute seulement
l'écriture en majuscules, ``IN PARALLEL``.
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
from unipram.source import SourceLine

__all__ = ["parse"]

_BINARY: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}
_UNARY: dict[type[ast.AST], Callable[[Any], Any]] = {
    ast.USub: operator.neg, ast.Not: operator.not_, ast.Invert: operator.invert,
}


#: un extrait des messages de Python ; le premier qui convient est choisi
_MESSAGES = {
    "Maybe you meant '=='": "une comparaison s'écrit avec ==",
    "expected ':'": "il manque « : » à la fin de la ligne",
    "expected an indented block": "il faut décaler ce bloc vers la droite",
    "unexpected indent": "cette ligne est trop décalée vers la droite",
    "unindent does not match": "cette ligne n'est alignée avec aucun bloc",
    "inconsistent use of tabs": "ne mélangez pas les tabulations et les espaces",
    "closing parenthesis": "parenthèse ou crochet mal fermé",
    "unmatched": "parenthèse ou crochet en trop",
    "invalid syntax": "cette ligne n'est pas correcte",
}

#: les fonctions réservées à un endroit précis
_MISPLACED = {
    "array": "un tableau se crée sur sa propre ligne : T = array(taille)",
    "range": "range s'écrit seulement dans une boucle for",
    "product": "product s'écrit seulement dans une boucle parallèle : "
               "for i, j in product(range(n), range(n)) in parallel:",
}


def parse(source: str, environment: Mapping[str, Symbol]) -> dict[str, Procedure]:
    """Les procédures de ``source``, par leur nom ; elles voient aussi ``environment``.

    :raises PramSyntaxError: si le texte n'est pas un algorithme.
    """
    lines = _Lines(source)
    try:
        return _procedures(ast.parse(_lowercase_parallel(source)), lines, environment)
    except SyntaxError as error:
        raise PramSyntaxError(lines[error.lineno or 1], _in_french(error.msg)) from error
    except tokenize.TokenError as error:
        raise PramSyntaxError(lines[error.args[1][0]], "parenthèse ou texte pas fermé") from error
    except _RefusedError as error:
        raise PramSyntaxError(lines[error.number], str(error)) from error


class _Lines:
    """Les lignes d'un texte ; la première porte le numéro 1."""

    def __init__(self, source: str) -> None:
        self._texts = dict(enumerate(map(str.strip, source.splitlines()), start=1))

    def __getitem__(self, number: int) -> SourceLine:
        return SourceLine(number, self._texts.get(number, ""))


class _RefusedError(Exception):
    """Python accepte la ligne ``number``, mais pas ce langage."""

    def __init__(self, number: int, message: str) -> None:
        super().__init__(message)
        self.number = number


def _procedures(module: ast.Module, lines: _Lines,
                environment: Mapping[str, Symbol]) -> dict[str, Procedure]:
    procedures: dict[str, Procedure] = {}
    shared = dict(environment)
    for statement in module.body:
        if isinstance(statement, ast.FunctionDef):
            procedures[statement.name] = _procedure(statement, lines, shared)
        elif not _is_text(statement):
            _refuse(statement, "un algorithme s'écrit dans une fonction : def nom(paramètres):")
    if not procedures:
        raise _RefusedError(1, "il n'y a aucun algorithme : def nom(paramètres):")
    shared.update(procedures)  # une procédure peut en appeler une autre, écrite plus bas
    return procedures


def _in_french(message: str) -> str:
    """Les messages de Python les plus courants, en français ; les autres ne changent pas."""
    return next((french for english, french in _MESSAGES.items()
                 if english in message), message)


def _lowercase_parallel(source: str) -> str:
    """Écrit ``IN PARALLEL`` en minuscules, hors des textes et des commentaires.

    :raises _RefusedError: si ``parallel`` est mal écrit.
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
            raise _RefusedError(first.start[0], f"« {second.string} » : écrivez IN PARALLEL")
    return "".join(lines)


def _procedure(tree: ast.FunctionDef, lines: _Lines,
               environment: Mapping[str, Symbol]) -> Procedure:
    arguments = tree.args
    if (tree.decorator_list or arguments.vararg or arguments.kwarg or arguments.kwonlyargs
            or arguments.defaults or arguments.posonlyargs):
        _refuse(tree, "une procédure n'a que des paramètres simples")
    return Procedure(tree.name, [argument.arg for argument in arguments.args],
                     _Statements(lines, parallel=False).block(tree.body), environment)


def _is_text(statement: ast.stmt) -> bool:
    return (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str))


def _refuse(node: ast.AST, message: str = "") -> NoReturn:
    line = getattr(node, "lineno", 1)
    text = ast.unparse(node).splitlines()[0]
    raise _RefusedError(line, message or f"« {text} » n'existe pas dans ce langage")


class _Expressions(ast.NodeVisitor):
    """Traduit les expressions ; une méthode par sorte d'expression."""

    def visit(self, node: ast.AST) -> Expression:
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            _refuse(node)
        result: Expression = method(node)
        return result

    def all(self, nodes: Sequence[ast.expr]) -> list[Expression]:
        return [self.visit(node) for node in nodes]

    def visit_Constant(self, node: ast.Constant) -> Expression:
        if not isinstance(node.value, (bool, int, float, type(None))):
            _refuse(node)
        return Constant(node.value)

    def visit_Name(self, node: ast.Name) -> Target:
        if node.id == "parallel":
            _refuse(node, "« in parallel » se place à la fin d'une ligne for")
        return Name(node.id)

    def visit_Subscript(self, node: ast.Subscript) -> Target:
        if not isinstance(node.value, ast.Name):
            _refuse(node, "un tableau n'a qu'un indice : T[i]")
        if isinstance(node.slice, (ast.Slice, ast.Tuple)):
            _refuse(node, "un PE accède à une seule case à la fois, avec un seul indice")
        return Element(node.value.id, self.visit(node.slice))

    def visit_BinOp(self, node: ast.BinOp) -> Expression:
        if type(node.op) not in _BINARY:
            _refuse(node)
        return Binary(_BINARY[type(node.op)], self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Expression:
        if type(node.op) not in _UNARY:
            _refuse(node)
        return Unary(_UNARY[type(node.op)], self.visit(node.operand))

    def visit_BoolOp(self, node: ast.BoolOp) -> Expression:
        return Lazy(isinstance(node.op, ast.And), self.all(node.values))

    def visit_Compare(self, node: ast.Compare) -> Expression:
        if any(type(op) not in _BINARY for op in node.ops):
            _refuse(node)
        if any(isinstance(op, (ast.Is, ast.IsNot)) and not _is_none(right)
               for op, right in zip(node.ops, node.comparators, strict=True)):
            _refuse(node, "« is » s'utilise seulement avec None ; pour comparer, écrivez ==")
        values = self.all([node.left, *node.comparators])
        tests = [Binary(_BINARY[type(op)], left, right) for op, (left, right)
                 in zip(node.ops, itertools.pairwise(values), strict=True)]
        return tests[0] if len(tests) == 1 else Lazy(True, tests)

    def visit_IfExp(self, node: ast.IfExp) -> Expression:
        return Choice(self.visit(node.test), self.visit(node.body), self.visit(node.orelse))

    def visit_Call(self, node: ast.Call) -> Call:
        if not isinstance(node.func, ast.Name) or node.keywords:
            _refuse(node)
        if node.func.id in _MISPLACED:
            _refuse(node, _MISPLACED[node.func.id])
        return Call(node.func.id, self.all(node.args))


class _Statements:
    """Traduit les instructions ; ``parallel`` : dans une boucle parallèle."""

    def __init__(self, lines: _Lines, parallel: bool) -> None:
        self._lines = lines
        self._parallel = parallel
        self._expressions = _Expressions()

    def block(self, statements: Sequence[ast.stmt]) -> Block:
        return Block([self._statement(statement) for statement in statements])

    def _statement(self, node: ast.stmt) -> Statement:
        method = getattr(self, f"_{type(node).__name__}", None)
        if method is None:
            _refuse(node)
        result: Statement = method(node)
        return result

    def _sequential_only(self, node: ast.stmt, what: str) -> None:
        if self._parallel:
            _refuse(node, f"pas de {what} dans une boucle parallèle")

    def _Pass(self, node: ast.Pass) -> Statement:
        return Pass(self._lines[node.lineno])

    def _Expr(self, node: ast.Expr) -> Statement:
        if _is_text(node):
            return Pass(self._lines[node.lineno])
        if not isinstance(node.value, ast.Call):
            _refuse(node, "cette ligne ne fait rien")
        return Launch(self._lines[node.lineno], None, self._expressions.visit_Call(node.value))

    def _Assign(self, node: ast.Assign) -> Statement:
        if len(node.targets) != 1:
            _refuse(node, "une seule affectation par ligne")
        target, value = self._target(node.targets[0]), node.value
        if not isinstance(value, ast.Call):
            return Assign(self._lines[node.lineno], target, self._expressions.visit(value))
        if _calls(value, "array"):
            return self._creation(node, target, value)
        return Launch(self._lines[node.lineno], target, self._expressions.visit_Call(value))

    def _creation(self, node: ast.stmt, target: Target, call: ast.Call) -> Statement:
        if not isinstance(target, Name) or call.keywords or len(call.args) not in (1, 2):
            _refuse(node, "écrivez T = array(taille) ou T = array(taille, valeur)")
        size, value = [*self._expressions.all(call.args), Constant(EMPTY)][:2]
        return Allocate(self._lines[node.lineno], target.name, size, value)

    def _AugAssign(self, node: ast.AugAssign) -> Statement:
        if type(node.op) not in _BINARY:
            _refuse(node)
        target = self._target(node.target)
        return Assign(self._lines[node.lineno], target, Binary(_BINARY[type(node.op)], target,
                                                  self._expressions.visit(node.value)))

    def _If(self, node: ast.If) -> Statement:
        return If(self._lines[node.lineno], self._expressions.visit(node.test),
                  self.block(node.body), self.block(node.orelse))

    def _While(self, node: ast.While) -> Statement:
        if node.orelse:
            _refuse(node, "while n'a pas de else")
        return While(self._lines[node.lineno], self._expressions.visit(node.test),
                     self.block(node.body))

    def _Return(self, node: ast.Return) -> Statement:
        self._sequential_only(node, "return")
        value = node.value or ast.Constant(None)
        return Return(self._lines[node.lineno], self._expressions.visit(value))

    def _For(self, node: ast.For) -> Statement:
        if node.orelse:
            _refuse(node, "for n'a pas de else")
        source = node.iter
        if (isinstance(source, ast.Compare) and isinstance(source.comparators[-1], ast.Name)
                and source.comparators[-1].id == "parallel"):
            if len(source.ops) != 1 or not isinstance(source.ops[0], ast.In):
                _refuse(node, "écrivez for i in range(n) in parallel:")
            self._sequential_only(node, "boucle parallèle")
            return self._parallel_for(node, source.left)
        if not isinstance(node.target, ast.Name):
            _refuse(node, "une boucle séquentielle a une seule variable")
        return Repeat(self._lines[node.lineno], node.target.id, self._range(source),
                      self.block(node.body))

    def _parallel_for(self, node: ast.For, source: ast.expr) -> Statement:
        targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
        ranges = source.args if _calls(source, "product") else [source]
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if not len(names) == len(targets) == len(ranges):
            _refuse(node, "il faut autant de variables que de range : "
                          "for i, j in product(range(n), range(n)) in parallel:")
        if len(set(names)) < len(names):
            _refuse(node, "chaque variable de la boucle a son propre nom")
        return Parallel(self._lines[node.lineno], names, [self._range(values) for values in ranges],
                        _Statements(self._lines, parallel=True).block(node.body))

    def _range(self, node: ast.expr) -> Interval:
        if not _calls(node, "range"):
            _refuse(node, "une boucle for parcourt un range(...)")
        if node.keywords or len(node.args) not in (1, 2, 3):
            _refuse(node, "écrivez range(fin), range(début, fin) ou range(début, fin, pas)")
        return Interval(self._expressions.all(node.args))

    def _target(self, node: ast.expr) -> Target:
        if isinstance(node, ast.Name):
            return self._expressions.visit_Name(node)
        if isinstance(node, ast.Subscript):
            return self._expressions.visit_Subscript(node)
        _refuse(node, "on ne peut modifier qu'une variable ou une case : v = ..., T[i] = ...")


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _calls(node: ast.expr, function: str) -> TypeGuard[ast.Call]:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == function)
