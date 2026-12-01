"""The computations of the compiled code: the same results as Python, or a refusal."""

from __future__ import annotations

import operator
from collections.abc import Callable
from functools import reduce
from types import CodeType, FunctionType
from typing import Any

from unipram.language.cells import BOOL, INT, REAL, Kind
from unipram.language.code import Code, UnsupportedError, Value
from unipram.language.values import invert, left_shift, multiply, power

__all__ = ["calculate", "known"]

#: Beyond this, real numbers cannot represent all the integers.
EXACT = 1 << 53

#: A smaller product certainly fits in 64 bits, even when rounded.
SAFE = "9.2e18"


def calculate(code: Code, function: Callable[..., Any], *values: Value) -> Value:
    """The result of a known function.

    :raises UnsupportedError: if it cannot be compiled for these values.
    """
    try:
        return _RULES[function](code, *values)
    except (KeyError, TypeError) as error:  # unknown function, or wrong number of values
        raise UnsupportedError(str(function)) from error


def known(function: Callable[..., Any]) -> Callable[..., Any]:
    """The known function that computes the same: ``lambda a, b: a + b`` is ``add``.

    :raises UnsupportedError: if there is none.
    """
    if isinstance(function, FunctionType) and _is_simple(function.__code__):
        function = _TEMPLATES.get(function.__code__.co_code, function)
    if any(function is rule for rule in _RULES):  # a function may not be hashable
        return function
    raise UnsupportedError(str(function))


def _is_simple(code: CodeType) -> bool:
    """Two parameters, and nothing else?"""
    return (code.co_argcount, code.co_nlocals, code.co_kwonlyargcount,
            code.co_freevars, code.co_cellvars) == (2, 2, 0, (), ())


# ---- integer or real computations ------------------------------------------------------------

def _numbers(code: Code, left: Value, right: Value) -> tuple[Kind, str, str]:
    """Two numbers of the same type: real if one of them is."""
    a, b = code.number(left), code.number(right)
    if a.kind is b.kind is INT:
        return INT, a.text, b.text
    return REAL, _real(code, a), _real(code, b)


def _real(code: Code, value: Value) -> str:
    """The value as a real number."""
    return value.text if value.kind is REAL else code.converted(value, REAL).text


def _integers(code: Code, left: Value, right: Value) -> tuple[str, str]:
    """Both values as integers."""
    return code.integer(left), code.integer(right)


def _sum(symbol: str, too_big: str) -> Callable[..., Value]:
    """The rule of ``+`` or ``-``; ``too_big`` is the test that finds an overflow."""

    def rule(code: Code, left: Value, right: Value) -> Value:
        kind, a, b = _numbers(code, left, right)
        if kind is INT:
            code.refuse(too_big.format(a=a, b=b))
        return Value(kind, code.let(f"{a} {symbol} {b}"))
    return rule


def _multiply(code: Code, left: Value, right: Value) -> Value:
    """``*``: refused if the integer result may be too large."""
    kind, a, b = _numbers(code, left, right)
    if kind is INT:
        code.refuse(f"abs(np.float64({a}) * np.float64({b})) >= {SAFE}")
    return Value(kind, code.let(f"{a} * {b}"))


def _divide(code: Code, left: Value, right: Value) -> Value:
    """``/``: refused for zero, and for integers that a real number cannot hold exactly."""
    a, b = code.number(left), code.number(right)
    code.refuse(f"{b.text} == 0")
    if a.kind is b.kind is INT:
        for value in (a, b):
            code.refuse(f"not (-{EXACT} <= {value.text} <= {EXACT})")
    return Value(REAL, code.let(f"{_real(code, a)} / {_real(code, b)}"))


def _euclidean(symbol: str) -> Callable[..., Value]:
    """The rule of ``//`` or ``%``, between integers."""

    def rule(code: Code, left: Value, right: Value) -> Value:
        a, b = _integers(code, left, right)
        code.refuse(f"{b} == 0 or ({b} == -1 and {a} == MIN)")
        return Value(INT, code.let(f"{a} {symbol} {b}"))
    return rule


def _power(code: Code, left: Value, right: Value) -> Value:
    """``**``, between integers."""
    a, b = _integers(code, left, right)
    code.refuse(f"{b} < 0 or {b} > 62 or abs(np.float64({a})) ** {b} >= {SAFE}")
    return Value(INT, code.let(f"{a} ** {b}"))


def _left_shift(code: Code, left: Value, right: Value) -> Value:
    """``<<``: refused if bits would be lost."""
    a, b = _integers(code, left, right)
    code.refuse(f"{b} < 0 or {b} > 62 or (({a} << {b}) >> {b}) != {a}")
    return Value(INT, code.let(f"{a} << {b}"))


def _right_shift(code: Code, left: Value, right: Value) -> Value:
    """``>>``: a shift of more than 63 bits gives the same result as 63."""
    a, b = _integers(code, left, right)
    code.refuse(f"{b} < 0")
    return Value(INT, code.let(f"{a} >> min({b}, 63)"))


def _bits(symbol: str, logical: str) -> Callable[..., Value]:
    """The rule of a bitwise operator; between booleans, the result is a boolean."""

    def rule(code: Code, left: Value, right: Value) -> Value:
        if left.kind is right.kind is BOOL:
            a, b = code.solid(left).text, code.solid(right).text
            return Value(BOOL, code.let(f"{a} {logical} {b}"))
        a, b = _integers(code, left, right)
        return Value(INT, code.let(f"{a} {symbol} {b}"))
    return rule


def _negate(code: Code, operand: Value) -> Value:
    """``-``: the smallest integer has no opposite."""
    value = code.number(operand)
    if value.kind is INT:
        code.refuse(f"{value.text} == MIN")
    return Value(value.kind, code.let(f"-{value.text}"))


def _absolute(code: Code, operand: Value) -> Value:
    """``abs``: refused for the smallest integer."""
    value = code.number(operand)
    if value.kind is INT:
        code.refuse(f"{value.text} == MIN")
    return Value(value.kind, code.let(f"abs({value.text})"))


def _invert(code: Code, operand: Value) -> Value:
    """``~``, for an integer."""
    if operand.kind is BOOL:  # refused, or deprecated by Python, which shows a warning
        raise UnsupportedError("~ of a boolean")
    return Value(INT, code.let(f"-1 - {code.integer(operand)}"))


def _extremum(symbol: str) -> Callable[..., Value]:
    """``max`` or ``min``: like Python, keep the first value if they are equal."""
    def rule(code: Code, *values: Value) -> Value:
        solid = [code.solid(value) for value in values]
        if len(solid) < 2 or len({value.kind for value in solid}) > 1:
            raise UnsupportedError("max or min")
        text = reduce(lambda best, new: code.let(f"{new} if {new} {symbol} {best} else {best}"),
                      [value.text for value in solid])
        return Value(solid[0].kind, text)
    return rule


# ---- comparisons ----------------------------------------------------------------------------

def _compare(code: Code, symbol: str, left: Value, right: Value) -> str:
    """Compare two numbers; the comparison of an integer and a real number is exact."""
    a, b = (Value(INT, f"np.int64({value.text})") if value.kind is BOOL else value
            for value in (left, right))
    for value, other in ((a, b), (b, a)):
        if value.kind is INT and other.kind is REAL:
            code.refuse(f"not (-{EXACT} <= {value.text} <= {EXACT})")
    return f"({a.text} {symbol} {b.text})"


def _order(symbol: str) -> Callable[..., Value]:
    """The rule of ``<``, ``<=``, ``>`` or ``>=``."""

    def rule(code: Code, left: Value, right: Value) -> Value:
        return Value(BOOL, code.let(_compare(code, symbol, code.solid(left),
                                             code.solid(right))))
    return rule


def _equal(code: Code, left: Value, right: Value) -> str:
    """The text of ``left == right``, where both can be ``None``."""
    if left.kind is None or right.kind is None:
        return f"({code.is_none(left)} and {code.is_none(right)})"
    same = _compare(code, "==", left, right)
    if left.state is right.state is None:
        return same
    return (f"({code.is_none(left)} == {code.is_none(right)} and "
            f"({code.is_none(left)} or {same}))")


def _is_none(code: Code, left: Value, right: Value) -> str:
    """The text of ``left is None``: in this language, ``is`` has no other use."""
    return code.is_none(left)


def _answer(test: Callable[..., str], negated: bool = False) -> Callable[..., Value]:
    """The rule of a test, possibly negated: the result is a boolean."""

    def rule(code: Code, *values: Value) -> Value:
        text = test(code, *values)
        return Value(BOOL, code.let(f"not {text}" if negated else text))
    return rule


_RULES: dict[Callable[..., Any], Callable[..., Value]] = {
    operator.add: _sum("+", "({a} > MAX - {b}) if {b} > 0 else ({a} < MIN - {b})"),
    operator.sub: _sum("-", "({a} < MIN + {b}) if {b} > 0 else ({a} > MAX + {b})"),
    operator.mul: _multiply, operator.truediv: _divide,
    operator.floordiv: _euclidean("//"), operator.mod: _euclidean("%"),
    operator.pow: _power, operator.lshift: _left_shift, operator.rshift: _right_shift,
    operator.and_: _bits("&", "and"), operator.or_: _bits("|", "or"),
    operator.xor: _bits("^", "!="),
    operator.neg: _negate, operator.invert: _invert, abs: _absolute,
    max: _extremum(">"), min: _extremum("<"),
    operator.lt: _order("<"), operator.le: _order("<="),
    operator.gt: _order(">"), operator.ge: _order(">="),
    operator.eq: _answer(_equal), operator.ne: _answer(_equal, negated=True),
    operator.is_: _answer(_is_none), operator.is_not: _answer(_is_none, negated=True),
    operator.not_: _answer(Code.truth, negated=True),
}

#: The operators of the language have a limit; these are the same ones without it, which
#: a function given by the user can be. In both cases, 64 bits are far below the limit.
_RULES |= {limited: _RULES[free] for limited, free in (
    (multiply, operator.mul), (power, operator.pow), (left_shift, operator.lshift),
    (invert, operator.invert))}

_TEMPLATES: dict[bytes, Callable[..., Any]] = {
    template.__code__.co_code: function for template, function in (
        (lambda a, b: a + b, operator.add), (lambda a, b: a * b, operator.mul),
        (lambda a, b: a & b, operator.and_), (lambda a, b: a | b, operator.or_),
        (lambda a, b: a ^ b, operator.xor))}
