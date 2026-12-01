"""The concurrency models of the PRAM."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar

from unipram.source import SourceLine

__all__ = ["AccessViolation", "Model"]


@dataclass(frozen=True)
class Model:
    """Says whether several PEs can read, or write, the same cell in one step.

    A model is a plain value: the simulator does not know any particular model. New
    ones can be added without any other change, for example
    ``Model("ERCW", concurrent_reads=False, concurrent_writes=True)``.

    The usual models are ``Model.EREW``, ``Model.CREW`` and ``Model.CRCW``.

    :ivar name: its name, in the error messages.
    :ivar concurrent_reads: can several PEs read the same cell?
    :ivar concurrent_writes: can several PEs write to the same cell?
    """

    name: str
    concurrent_reads: bool
    concurrent_writes: bool

    #: exclusive read, exclusive write
    EREW: ClassVar[Model]
    #: concurrent read, exclusive write
    CREW: ClassVar[Model]
    #: concurrent read, concurrent write (see ``unipram.writes``)
    CRCW: ClassVar[Model]

    def allows(self, readers: int, writers: int) -> bool:
        """Can a cell have that many readers and writers in one step?"""
        return ((self.concurrent_reads or readers <= 1)
                and (self.concurrent_writes or writers <= 1))


Model.EREW = Model("EREW", concurrent_reads=False, concurrent_writes=False)
Model.CREW = Model("CREW", concurrent_reads=True, concurrent_writes=False)
Model.CRCW = Model("CRCW", concurrent_reads=True, concurrent_writes=True)


class AccessViolation(RuntimeError):
    """Raised when a step does not respect the model.

    :param message: the error message.
    :param culprits: the PEs that caused it.
    :ivar culprits: these PEs, sorted; sometimes only the first ones, if there are many.
    :ivar line: in the PRAM language, the faulty line; otherwise ``None``.
    """

    line: SourceLine | None = None

    def __init__(self, message: str, culprits: Iterable[Any] = ()) -> None:
        super().__init__(message)
        self.culprits = tuple(sorted(culprits))
