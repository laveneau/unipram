"""Les erreurs d'un algorithme écrit dans le langage du cours."""

from __future__ import annotations

__all__ = ["PramRuntimeError", "PramSyntaxError"]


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
