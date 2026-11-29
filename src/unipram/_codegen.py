"""Compilation de code Python produit par programme (noyaux GPU, instructions PRAM)."""

from __future__ import annotations

import itertools
import linecache
from collections.abc import Callable
from typing import Any

__all__ = ["compile_function"]

_counter = itertools.count()


def compile_function(source: str, name: str, environment: dict[str, Any]) -> Callable[..., Any]:
    """Compile ``source`` (une définition de fonction) et rend son code lisible.

    Le source est enregistré dans ``linecache`` : ``inspect.getsource`` le
    retrouve, ce dont unigpu a besoin pour traduire un noyau.
    """
    filename = f"<unipram {name} {next(_counter)}>"
    lines = source.splitlines(keepends=True)
    linecache.cache[filename] = (len(source), None, lines, filename)
    namespace = dict(environment)
    exec(compile(source, filename, "exec"), namespace)
    function: Callable[..., Any] = namespace[name]
    return function
