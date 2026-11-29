"""La mise en forme commune des traces : tableaux et listes abrégés avec « ... »."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

import numpy as np

__all__ = ["CellTable", "shorten", "text_of"]


def shorten[T](items: Sequence[T], limit: int) -> list[T | None]:
    """Les premiers et le dernier élément s'il y en a trop ; ``None`` veut dire « ... »."""
    if len(items) <= limit:
        return list(items)
    return [*items[:limit - 1], None, items[-1]]


def text_of(value: object) -> str:
    """Une valeur en texte, avec au plus 4 chiffres significatifs pour un réel."""
    return f"{value:.4g}" if isinstance(value, (float, np.floating)) else str(value)


class CellTable:
    """Montre un tableau avant et après un pas ; les cases modifiées sont [entourées]."""

    def __init__(self, max_cells: int) -> None:
        self.max_cells = max_cells

    def lines(self, label: str, before: Sequence[Any] | np.ndarray,
              after: Sequence[Any] | np.ndarray | None, written: Collection[int]) -> list[str]:
        """Les indices, puis le tableau.

        :param after: ``None`` si le pas a échoué ; il faut alors un seul état.
        :param written: les cases écrites pendant le pas.
        """
        indices = self._chosen_cells(len(before))
        rows = [("case", [".." if i is None else str(i) for i in indices])]
        changed: set[int] = set()
        if written and after is not None:
            changed = {i for i in written if before[i] != after[i]}
            rows += [(f"{label} avant", _cells(before, indices, set())),
                     (f"{label} après", _cells(after, indices, changed))]
        else:
            rows.append((label, _cells(before, indices, set())))
        widths = [max(len(cells[k]) for _, cells in rows) for k in range(len(indices))]
        title = max(len(name) for name, _ in rows)
        lines = [f"{name:<{title}} | " + " ".join(f"{cell:>{width}}" for cell, width
                                                  in zip(cells, widths, strict=True))
                 for name, cells in rows]
        hidden = len(changed - set(indices))
        return lines + ([f"({hidden} autres cases modifiées)"] if hidden else [])

    def _chosen_cells(self, size: int) -> list[int | None]:
        if size <= self.max_cells:
            return list(range(size))
        half = self.max_cells // 2
        return [*range(half), None, *range(size - half + 1, size)]


def _cells(values: Sequence[Any] | np.ndarray, indices: list[int | None],
           marked: set[int]) -> list[str]:
    return [".." if i is None else f"[{text_of(values[i])}]" if i in marked
            else f" {text_of(values[i])} " for i in indices]
