"""The arguments given from Python, and what they become in an algorithm.

To accept another type, register a function for it: ``share`` does not change.
"""

from __future__ import annotations

from functools import singledispatch
from typing import Any

import numpy as np

from unipram.language.cells import ListCells, fits, from_array
from unipram.language.memory import Array, Passable, PlainValue
from unipram.language.nodes import Operation
from unipram.language.values import MAX_CELLS, accepted, count

__all__ = ["share"]


@singledispatch
def share(value: Any, name: str) -> Passable:
    """What the parameter ``name`` receives for this Python value.

    :raises TypeError: if it is an array of arrays.
    :raises ValueError: if it is too large.
    """
    return Operation(name, value) if callable(value) else PlainValue(_checked(value, name))


def _checked(value: Any, name: str) -> Any:
    try:
        return accepted(value)
    except LookupError as error:
        raise ValueError(f"{name}: {error}") from None


def _flat(name: str) -> TypeError:
    return TypeError(f"{name}: an array must have only one dimension")


@share.register
def _(value: np.generic, name: str) -> Passable:
    return PlainValue(_checked(value, name))  # a Python number, which does not overflow


@share.register
def _(value: np.ndarray, name: str) -> Passable:
    if value.ndim > 1:
        raise _flat(name)
    if value.ndim == 0 or value.dtype == object:
        return share(value.tolist(), name)
    return Array(name, from_array(value))


@share.register
def _(value: range, name: str) -> Passable:
    if count(value) > MAX_CELLS:
        raise ValueError(f"{name}: the array is too large (at most {MAX_CELLS} cells)")
    if fits(value):
        return share(np.arange(value.start, value.stop, value.step,
                               dtype=np.int64), name)
    return share(list(value), name)


@share.register(list)
@share.register(tuple)
def _(value: list[Any] | tuple[Any, ...], name: str) -> Passable:
    if any(isinstance(element, (list, np.ndarray)) for element in value):
        raise _flat(name)
    return Array(name, ListCells([_checked(element, name) for element in value]))
