"""A line of an algorithm written in the PRAM language."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["SourceLine"]


@dataclass(frozen=True)
class SourceLine:
    """A line and its text: an algorithm can call another one, from another file."""

    number: int
    text: str = ""

    def __str__(self) -> str:
        return f"line {self.number}"
