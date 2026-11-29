"""Des algorithmes PRAM portables : simulateur vérificateur, threads, GPU.

Voir ``unipram.machine`` pour la façon d'écrire un algorithme.
"""

from typing import TYPE_CHECKING, Any

from unipram.accesses import Access, Cell, StepLog
from unipram.machine import NIL, PRAM, PramArray, Step
from unipram.machines import MachineFactory, machine_factories
from unipram.model import AccessViolation, Model
from unipram.observers import (
    Failure,
    FailureRecorder,
    StepObserver,
    StepRecord,
    StepStatistics,
    StepStats,
    TraceRecorder,
)
from unipram.simulated import SimulatedPRAM
from unipram.threaded import ThreadedPRAM
from unipram.trace import NoTrace, TraceView, Viewer, wait_for_enter
from unipram.writes import (
    ArbitraryWrite,
    ConsistentWrite,
    MergeWrite,
    WriteConflict,
    WritePolicy,
)

if TYPE_CHECKING:
    from unipram.gpu import GpuPRAM as GpuPRAM

__version__ = "0.1.0"

# sans GpuPRAM : "from unipram import *" doit fonctionner sans unigpu
__all__ = [
    "NIL",
    "PRAM",
    "Access",
    "AccessViolation",
    "ArbitraryWrite",
    "Cell",
    "ConsistentWrite",
    "Failure",
    "FailureRecorder",
    "MachineFactory",
    "MergeWrite",
    "Model",
    "NoTrace",
    "PramArray",
    "SimulatedPRAM",
    "Step",
    "StepLog",
    "StepObserver",
    "StepRecord",
    "StepStatistics",
    "StepStats",
    "ThreadedPRAM",
    "TraceRecorder",
    "TraceView",
    "Viewer",
    "WriteConflict",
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
