"""Concurrent writes: what does a cell contain if several PEs write to it (CRCW)?

Each answer is a strategy, injected into the simulator. A new one (for example, "the PE
with the largest number") does not change the simulator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import reduce
from random import Random
from typing import Any, Protocol

__all__ = ["ArbitraryWrite", "ConsistentWrite", "MergeWrite", "WriteConflict", "WritePolicy",
           "WriteRules"]


class WriteConflict(ValueError):
    """The values written to the same cell are not compatible."""


class WriteRules[T](Protocol):
    """What a fast engine can do; each policy says which one matches it."""

    def first(self) -> T:
        """Keep the value of the smallest PE."""

    def same(self) -> T:
        """Refuse different values."""

    def merged(self, operator: Callable[[Any, Any], Any]) -> T:
        """Merge the values, in the order of the PEs."""

    def custom(self) -> T:
        """``resolve`` must be called with all the values."""


class WritePolicy(ABC):
    """Choose the value of a cell written by one or several PEs."""

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        if "resolve" in vars(cls) and "rule" not in vars(cls):
            cls.rule = WritePolicy.rule  # type: ignore[method-assign]  # not its parent's one

    def rule[T](self, rules: WriteRules[T]) -> T:
        """For the compiled code of the PRAM language: a faster way to do ``resolve``.

        Your own policies do not need this method: by default, ``resolve`` is called.
        """
        return rules.custom()

    @abstractmethod
    def resolve(self, values: Sequence[Any]) -> Any:
        """The value of the cell; ``values`` (at least one) follows the order of the PEs.

        :raises WriteConflict: if these values are not compatible.
        """


class ArbitraryWrite(WritePolicy):
    """One of the values wins; a real machine does not guarantee which one.

    :param seed: if given, the winner is chosen at random. A correct algorithm works with
        every seed. The same seed always makes the same sequence of choices. Without a
        seed, the smallest PE always wins.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._random = None if seed is None else Random(seed)

    def rule[T](self, rules: WriteRules[T]) -> T:
        """Choose the first PE, or a custom rule if the choice is random."""
        return rules.first() if self._random is None else rules.custom()

    def resolve(self, values: Sequence[Any]) -> Any:
        """Keep the first value, or a random one if there is a seed."""
        return values[0] if self._random is None else self._random.choice(values)


class ConsistentWrite(WritePolicy):
    """All the values must be the same."""

    def rule[T](self, rules: WriteRules[T]) -> T:
        """Ask for equal values."""
        return rules.same()

    def resolve(self, values: Sequence[Any]) -> Any:
        """Return the common value, or refuse different values."""
        if any(value != values[0] for value in values[1:]):
            listed = ", ".join(str(value) for value in values[:8])
            raise WriteConflict(f"consistent mode violated, different values: {listed}"
                                + (", ..." if len(values) > 8 else ""))
        return values[0]


class MergeWrite(WritePolicy):
    """The values are merged, in the order of the PEs.

    :param operator: an associative operation on two values, such as ``max``, ``min`` or
        ``operator.add``.
    """

    def __init__(self, operator: Callable[[Any, Any], Any]) -> None:
        self.operator = operator

    def rule[T](self, rules: WriteRules[T]) -> T:
        """Ask for a merge with the operator."""
        return rules.merged(self.operator)

    def resolve(self, values: Sequence[Any]) -> Any:
        """Merge the values in the order of the PEs."""
        return reduce(self.operator, values)
