# Reference

All these names can be imported from `unipram`, for example
`from unipram import SimulatedPRAM`.

The constant `NIL` is -1 and stands for an empty cell. `Step` is the type of an
instruction, and `MachineFactory` the type of a function that creates a machine.

## The PRAM language

::: unipram.language.algorithm.Algorithm

::: unipram.language.algorithm.Outcome

::: unipram.language.runtime.Costs

::: unipram.language.errors.PramSyntaxError

::: unipram.language.errors.PramRuntimeError

::: unipram.language.errors.explain

::: unipram.language.trace.StepPrinter

::: unipram.language.statistics.LanguageStatistics

::: unipram.language.reports.LanguageObserver

::: unipram.language.reports.StepReport

## Machines

::: unipram.machine.PRAM

::: unipram.machine.PramArray

::: unipram.simulated.SimulatedPRAM

::: unipram.threaded.ThreadedPRAM

::: unipram.gpu.GpuPRAM

::: unipram.machines.machine_factories

## Models

::: unipram.model.Model

::: unipram.model.AccessViolation

## Concurrent writes

::: unipram.writes.WritePolicy

::: unipram.writes.ArbitraryWrite

::: unipram.writes.ConsistentWrite

::: unipram.writes.MergeWrite

::: unipram.writes.WriteConflict

## Observers

::: unipram.observers.StepObserver

::: unipram.observers.StepStatistics

::: unipram.measures.Statistics

::: unipram.measures.StepStats

::: unipram.observers.TraceRecorder

::: unipram.observers.StepRecord

::: unipram.observers.FailureRecorder

::: unipram.observers.Failure

## Displaying the trace

::: unipram.trace.Viewer

::: unipram.trace.TraceView

::: unipram.trace.NoTrace

::: unipram.trace.wait_for_enter

## The log of a step

::: unipram.accesses.StepLog

::: unipram.accesses.Access

::: unipram.accesses.Cell
