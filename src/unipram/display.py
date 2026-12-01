"""How traces are laid out: arrays and lists, shortened with "..."."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

import numpy as np

__all__ = ["CellTable", "counted", "shorten", "text_of"]


def shorten[T](items: Sequence[T], limit: int) -> list[T | None]:
    """The first items and the last one if there are too many; ``None`` means "..."."""
    if len(items) <= limit:
        return list(items)
    return [*items[:limit - 1], None, items[-1]]


def counted(count: int, noun: str) -> str:
    """A number and its noun: "1 PE", "2 PEs"."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def text_of(value: object) -> str:
    """A value as text, with at most 4 significant digits for a real number."""
    return f"{value:.4g}" if isinstance(value, (float, np.floating)) else str(value)


class CellTable:
    """Show an array before and after a step; the changed cells are [in brackets]."""

    def __init__(self, max_cells: int) -> None:
        self.max_cells = max_cells

    def lines(self, label: str, before: Sequence[Any] | np.ndarray,
              after: Sequence[Any] | np.ndarray | None, written: Collection[int]) -> list[str]:
        """The indices, then the array.

        :param after: ``None`` if the step failed; there is then only one state to show.
        :param written: the cells written during the step.
        """
        indices = self._chosen_cells(len(before))
        rows = [("cell", [".." if i is None else str(i) for i in indices])]
        changed: set[int] = set()
        if written and after is not None:
            changed = {i for i in written if before[i] != after[i]}
            rows += [(f"{label} before", _cells(before, indices, set())),
                     (f"{label} after", _cells(after, indices, changed))]
        else:
            rows.append((label, _cells(before, indices, set())))
        widths = [max(len(cells[k]) for _, cells in rows) for k in range(len(indices))]
        title = max(len(name) for name, _ in rows)
        lines = [f"{name:<{title}} | " + " ".join(f"{cell:>{width}}" for cell, width
                                                  in zip(cells, widths, strict=True))
                 for name, cells in rows]
        hidden = len(changed - set(indices))
        return lines + ([f"({hidden} other changed cells)"] if hidden else [])

    def _chosen_cells(self, size: int) -> list[int | None]:
        """Return the indices to show; ``None`` stands for the hidden ones."""
        if size <= self.max_cells:
            return list(range(size))
        half = self.max_cells // 2
        return [*range(half), None, *range(size - half + 1, size)]


def _cells(values: Sequence[Any] | np.ndarray, indices: list[int | None],
           marked: set[int]) -> list[str]:
    """Format the chosen cells, with the marked ones in brackets."""
    return [".." if i is None else f"[{text_of(values[i])}]" if i in marked
            else f" {text_of(values[i])} " for i in indices]
