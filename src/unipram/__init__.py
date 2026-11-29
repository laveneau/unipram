"""Des algorithmes PRAM, vérifiés par un simulateur.

On les écrit dans le langage du cours (``unipram.language``), ou en Python pour les
exécuter aussi sur des threads ou un GPU (``unipram.machine``).
"""

from typing import TYPE_CHECKING, Any

from unipram.accesses import Access, Cell, StepLog
from unipram.language import (
    Algorithm,
    Costs,
    LanguageObserver,
    Outcome,
    PramRuntimeError,
    PramSyntaxError,
    StepPrinter,
    StepReport,
    explain,
)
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

__version__ = "0.2.0"

# sans GpuPRAM : "from unipram import *" doit fonctionner sans unigpu
__all__ = [
    "NIL",
    "PRAM",
    "Access",
    "AccessViolation",
    "Algorithm",
    "ArbitraryWrite",
    "Cell",
    "ConsistentWrite",
    "Costs",
    "Failure",
    "FailureRecorder",
    "LanguageObserver",
    "MachineFactory",
    "MergeWrite",
    "Model",
    "NoTrace",
    "Outcome",
    "PramArray",
    "PramRuntimeError",
    "PramSyntaxError",
    "SimulatedPRAM",
    "Step",
    "StepLog",
    "StepObserver",
    "StepPrinter",
    "StepRecord",
    "StepReport",
    "StepStatistics",
    "StepStats",
    "ThreadedPRAM",
    "TraceRecorder",
    "TraceView",
    "Viewer",
    "WriteConflict",
    "WritePolicy",
    "explain",
    "machine_factories",
    "wait_for_enter",
]


def __getattr__(name: str) -> Any:
    # GpuPRAM n'est chargée qu'à la demande : unigpu n'est utile que pour elle
    if name == "GpuPRAM":
        from unipram.gpu import GpuPRAM

        return GpuPRAM
    raise AttributeError(name)
