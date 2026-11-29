"""The errors of an algorithm written in the PRAM language."""

from __future__ import annotations

from unipram.model import AccessViolation
from unipram.source import SourceLine

__all__ = ["PramError", "PramRuntimeError", "PramSyntaxError", "explain"]


class PramSyntaxError(ValueError):
    """The text is not an algorithm; ``line`` is the faulty line."""

    def __init__(self, line: SourceLine, message: str) -> None:
        super().__init__(f"{line}: {message}")
        self.line = line


class PramRuntimeError(RuntimeError):
    """A statement cannot be run (an index out of bounds...)."""

    def __init__(self, line: SourceLine, message: str) -> None:
        super().__init__(f"{line}: {message}")
        self.line = line


#: All the errors of an algorithm.
PramError = PramSyntaxError | PramRuntimeError | AccessViolation


def explain(error: PramError) -> str:
    """The error message, then the text of the faulty line."""
    if error.line is None or not error.line.text:
        return str(error)
    return f"{error}\n    {error.line.text}"
