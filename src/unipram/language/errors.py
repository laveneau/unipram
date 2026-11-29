"""Les erreurs d'un algorithme écrit dans le langage du cours."""

from __future__ import annotations

from unipram.model import AccessViolation

__all__ = ["PramError", "PramRuntimeError", "PramSyntaxError", "explain"]


class PramSyntaxError(ValueError):
    """Le texte n'est pas un algorithme ; ``line`` est le numéro de la ligne fautive."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"ligne {line} : {message}")
        self.line = line


class PramRuntimeError(RuntimeError):
    """Une instruction ne peut pas être exécutée (indice hors d'un tableau...)."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"ligne {line} : {message}")
        self.line = line


#: Toutes les erreurs d'un algorithme.
PramError = PramSyntaxError | PramRuntimeError | AccessViolation


def explain(error: PramError, source: str) -> str:
    """Le message de l'erreur, puis la ligne fautive de ``source``, si elle existe."""
    lines = source.splitlines()
    if error.line is None or not 1 <= error.line <= len(lines):
        return str(error)
    return f"{error}\n    {lines[error.line - 1].strip()}"
