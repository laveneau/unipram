"""Compile generated Python code (GPU kernels, PRAM instructions)."""

from __future__ import annotations

import itertools
import linecache
from collections.abc import Callable
from typing import Any

__all__ = ["compile_function"]

_counter = itertools.count()


def compile_function(source: str, name: str, environment: dict[str, Any]) -> Callable[..., Any]:
    """Compile ``source`` (a function definition) and keep its code readable.

    The source is stored in ``linecache``, where ``inspect.getsource`` finds it: unigpu
    needs it to translate a kernel.
    """
    filename = f"<unipram {name} {next(_counter)}>"
    lines = source.splitlines(keepends=True)
    linecache.cache[filename] = (len(source), None, lines, filename)
    namespace = dict(environment)
    exec(compile(source, filename, "exec"), namespace)
    function: Callable[..., Any] = namespace[name]
    return function
