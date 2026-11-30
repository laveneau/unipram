"""The arguments given from Python, and what they become in an algorithm.

To accept another type, register a function for it: ``share`` does not change.
"""

from __future__ import annotations

from functools import singledispatch
from typing import Any

import numpy as np

from unipram.language.cells import ListCells, from_array
from unipram.language.memory import Array, Passable, PlainValue
from unipram.language.nodes import Operation

__all__ = ["share"]


@singledispatch
def share(value: Any, name: str) -> Passable:
    """What the parameter ``name`` receives for this Python value."""
    return Operation(name, value) if callable(value) else PlainValue(value)


@share.register
def _(value: np.generic, name: str) -> Passable:
    return PlainValue(value.tolist())  # a Python number, which does not overflow


@share.register
def _(value: np.ndarray, name: str) -> Passable:
    return Array(name, from_array(value)) if value.ndim else PlainValue(value.tolist())


@share.register(list)
@share.register(tuple)
def _(value: list[Any] | tuple[Any, ...], name: str) -> Passable:
    return Array(name, ListCells(value))
