"""Une ligne d'un algorithme écrit dans le langage du cours."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["SourceLine"]


@dataclass(frozen=True)
class SourceLine:
    """Une ligne et son texte : un algorithme peut en appeler un autre, d'un autre fichier."""

    number: int
    text: str = ""

    def __str__(self) -> str:
        return f"ligne {self.number}"
