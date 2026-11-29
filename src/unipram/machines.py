"""The PRAM machines that can be chosen by name, on the command line."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from unipram.machine import PRAM
from unipram.simulated import SimulatedPRAM

__all__ = ["MachineFactory", "machine_factories"]

#: Builds a new machine.
MachineFactory = Callable[[], PRAM]


def machine_factories(device: str | None = None,
                      nb_threads: int | None = None) -> Mapping[str, MachineFactory]:
    """One factory per machine; new ones do not change the code that uses them."""

    def threads() -> PRAM:
        from unipram.threaded import ThreadedPRAM

        return ThreadedPRAM(nb_threads)

    def gpu() -> PRAM:
        from unipram.gpu import GpuPRAM  # unigpu is only loaded when it is used

        return GpuPRAM(device)

    return {"simulator": SimulatedPRAM, "threads": threads, "gpu": gpu}
