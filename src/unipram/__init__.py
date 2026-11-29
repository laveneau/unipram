"""Des algorithmes PRAM portables : simulateur vérificateur, threads, GPU.

Voir :mod:`unipram.machine` pour la façon d'écrire un algorithme.
"""

from typing import TYPE_CHECKING, Any

from unipram.machine import NIL, PRAM, PramArray, Step
from unipram.machines import MachineFactory, machine_factories
from unipram.model import AccessViolation, Model
from unipram.observers import FailureRecorder, StepObserver, StepStatistics, TraceRecorder
from unipram.simulated import SimulatedPRAM
from unipram.threaded import ThreadedPRAM
from unipram.trace import TraceView, wait_for_enter
from unipram.writes import ArbitraryWrite, ConsistentWrite, MergeWrite, WritePolicy

if TYPE_CHECKING:
    from unipram.gpu import GpuPRAM

__version__ = "0.1.0"

__all__ = [
    "NIL",
    "PRAM",
    "AccessViolation",
    "ArbitraryWrite",
    "ConsistentWrite",
    "FailureRecorder",
    "GpuPRAM",
    "MachineFactory",
    "MergeWrite",
    "Model",
    "PramArray",
    "SimulatedPRAM",
    "Step",
    "StepObserver",
    "StepStatistics",
    "ThreadedPRAM",
    "TraceRecorder",
    "TraceView",
    "WritePolicy",
    "machine_factories",
    "wait_for_enter",
]


def __getattr__(name: str) -> Any:
    # GpuPRAM n'est chargée qu'à la demande : unigpu n'est utile que pour elle
    if name == "GpuPRAM":
        from unipram.gpu import GpuPRAM

        return GpuPRAM
    raise AttributeError(name)
