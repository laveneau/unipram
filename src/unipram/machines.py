"""Les machines PRAM que l'on peut choisir par leur nom, en ligne de commande."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from unipram.machine import PRAM
from unipram.simulated import SimulatedPRAM

__all__ = ["MachineFactory", "machine_factories"]

#: Construit une machine neuve.
MachineFactory = Callable[[], PRAM]


def machine_factories(device: str | None = None,
                      nb_threads: int | None = None) -> Mapping[str, MachineFactory]:
    """Une fabrique par machine ; on peut en ajouter sans modifier ceux qui les utilisent."""

    def threads() -> PRAM:
        from unipram.threaded import ThreadedPRAM

        return ThreadedPRAM(nb_threads)

    def gpu() -> PRAM:
        from unipram.gpu import GpuPRAM  # unigpu n'est chargé que si on s'en sert

        return GpuPRAM(device)

    return {"simulateur": SimulatedPRAM, "threads": threads, "gpu": gpu}
