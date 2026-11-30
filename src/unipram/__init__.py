"""PRAM algorithms, checked by a simulator.

Write them in the PRAM language (``unipram.language``), or in Python to also run them on
threads or on a GPU (``unipram.machine``).
"""

from typing import TYPE_CHECKING, Any

from unipram.accesses import Access, Cell, StepLog
from unipram.language import (
    Algorithm,
    Costs,
    LanguageObserver,
    LanguageStatistics,
    Outcome,
    PramRuntimeError,
    PramSyntaxError,
    StepPrinter,
    StepReport,
    explain,
)
from unipram.machine import NIL, PRAM, PramArray, Step
from unipram.machines import MachineFactory, machine_factories
from unipram.measures import Statistics, StepStats
from unipram.model import AccessViolation, Model
from unipram.observers import (
    Failure,
    FailureRecorder,
    StepObserver,
    StepRecord,
    StepStatistics,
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

# without GpuPRAM: "from unipram import *" must work without unigpu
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
    "LanguageStatistics",
    "MachineFactory",
    "MergeWrite",
    "Model",
    "NoTrace",
    "Outcome",
    "PramArray",
    "PramRuntimeError",
    "PramSyntaxError",
    "SimulatedPRAM",
    "Statistics",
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
    # GpuPRAM is loaded on demand: nothing else needs unigpu
    if name == "GpuPRAM":
        from unipram.gpu import GpuPRAM

        return GpuPRAM
    raise AttributeError(name)
