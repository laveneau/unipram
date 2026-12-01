"""The errors of an algorithm written in the PRAM language."""

from __future__ import annotations

from unipram.model import AccessViolation
from unipram.source import SourceLine

__all__ = ["PramError", "PramRuntimeError", "PramSyntaxError", "describe", "explain"]


class PramSyntaxError(ValueError):
    """The text is not an algorithm.

    :ivar line: the faulty line, with its ``number`` and its ``text``.
    """

    def __init__(self, line: SourceLine, message: str) -> None:
        super().__init__(f"{line}: {message}")
        self.line = line


class PramRuntimeError(RuntimeError):
    """A statement cannot be run (an index out of bounds...).

    :ivar line: the faulty line, with its ``number`` and its ``text``.
    """

    def __init__(self, line: SourceLine, message: str) -> None:
        super().__init__(f"{line}: {message}")
        self.line = line


#: Python errors (and their special cases), and a clearer message.
_CLEARER: dict[type[Exception], str] = {
    ZeroDivisionError: "division by zero",
    OverflowError: "this number is too large",
    MemoryError: "not enough memory",
    RecursionError: "too many nested calls",
}


def describe(error: Exception) -> str:
    """The message for a Python error; a ``LookupError`` already has a clear one."""
    if isinstance(error, LookupError):
        return str(error.args[0]) if error.args else type(error).__name__
    return next((message for kind, message in _CLEARER.items() if isinstance(error, kind)),
                f"{type(error).__name__}: {error}")


#: All the errors of an algorithm.
PramError = PramSyntaxError | PramRuntimeError | AccessViolation


def explain(error: PramError) -> str:
    """The error message, then the text of the faulty line."""
    if error.line is None or not error.line.text:
        return str(error)
    return f"{error}\n    {error.line.text}"
