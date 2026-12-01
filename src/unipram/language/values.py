"""The values of the language, and the limits that protect the computer.

A mistake in an algorithm must give an error: it must not fill the memory, block the
computer, or create a number that Python cannot display.
"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np

__all__ = ["MAX_BITS", "MAX_CELLS", "MAX_TEXT", "accepted", "count", "invert", "left_shift",
           "multiply", "power"]

#: The largest integers, about 3000 digits: Python does not display more than 4300 digits.
MAX_BITS = 10_000

#: The longest texts (and tuples): an algorithm only receives them from Python.
MAX_TEXT = 1_000_000

#: The largest number of cells created at once.
MAX_CELLS = 1 << 30


def accepted(value: Any) -> Any:
    """This value, where a NumPy number becomes a Python number.

    :raises LookupError: if it is too large.
    """
    if isinstance(value, np.generic):
        value = value.tolist()
    if isinstance(value, int):
        if value.bit_length() > MAX_BITS:
            raise _too_large()
    elif isinstance(value, (str, tuple)) and len(value) > MAX_TEXT:
        raise LookupError(f"this text is too long (at most {MAX_TEXT} characters): was it "
                          "joined too many times?")
    return value


def _too_large() -> LookupError:
    """The error for an integer with too many bits."""
    return LookupError(f"this integer is too large (at most {MAX_BITS} bits)")


def count(values: range) -> int:
    """The number of values: unlike ``len``, it has no limit."""
    return (values[-1] - values[0]) // values.step + 1 if values else 0


def multiply(left: Any, right: Any) -> Any:
    """``left * right``

    :raises LookupError: if the result is too large. A sum is not checked before it is
        written: it is hardly larger than its operands.
    """
    return accepted(left * right)


def power(base: Any, exponent: Any) -> Any:
    """``base ** exponent``

    :raises LookupError: if the result is too large, or is not a real number. A large
        result is not computed: it could take hours.
    """
    if (isinstance(base, int) and isinstance(exponent, int) and exponent > 0
            and (base.bit_length() - 1) * exponent >= MAX_BITS):
        raise _too_large()
    result = base ** exponent
    if isinstance(result, complex):
        raise LookupError(f"{base} ** {exponent} is not a real number")
    return accepted(result)


def left_shift(value: Any, shift: Any) -> Any:
    """``value << shift``

    :raises LookupError: if the result is too large; it is then not computed.
    """
    if value and isinstance(shift, int) and shift > MAX_BITS:
        raise _too_large()
    return accepted(value << shift)


def invert(value: Any) -> Any:
    """``~value``

    :raises LookupError: for a boolean: for Python, ``~True`` is -2, which is also true.
    """
    if isinstance(value, bool):
        raise LookupError("~ changes the bits of an integer: for a test, write not")
    return operator.invert(value)
