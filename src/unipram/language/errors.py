"""Les erreurs d'un algorithme écrit dans le langage du cours."""

from __future__ import annotations

from unipram.model import AccessViolation
from unipram.source import SourceLine

__all__ = ["PramError", "PramRuntimeError", "PramSyntaxError", "explain"]


class PramSyntaxError(ValueError):
    """Le texte n'est pas un algorithme ; ``line`` est la ligne fautive."""

    def __init__(self, line: SourceLine, message: str) -> None:
        super().__init__(f"{line} : {message}")
        self.line = line


class PramRuntimeError(RuntimeError):
    """Une instruction ne peut pas être exécutée (indice hors d'un tableau...)."""

    def __init__(self, line: SourceLine, message: str) -> None:
        super().__init__(f"{line} : {message}")
        self.line = line


#: Toutes les erreurs d'un algorithme.
PramError = PramSyntaxError | PramRuntimeError | AccessViolation


def explain(error: PramError) -> str:
    """Le message de l'erreur, puis le texte de la ligne fautive."""
    if error.line is None or not error.line.text:
        return str(error)
    return f"{error}\n    {error.line.text}"
