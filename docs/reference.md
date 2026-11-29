# Référence

Tous ces noms s'importent depuis `unipram`, par exemple
`from unipram import SimulatedPRAM`.

La constante `NIL` vaut -1 et représente une case vide. `Step` est le type d'une
instruction, et `MachineFactory` celui d'une fonction qui crée une machine.

## Le langage du cours

::: unipram.language.algorithm.Algorithm

::: unipram.language.algorithm.Outcome

::: unipram.language.runtime.Costs

::: unipram.language.errors.PramSyntaxError

::: unipram.language.errors.PramRuntimeError

::: unipram.language.errors.explain

::: unipram.language.trace.StepPrinter

::: unipram.language.reports.LanguageObserver

::: unipram.language.reports.StepReport

## Machines

::: unipram.machine.PRAM

::: unipram.machine.PramArray

::: unipram.simulated.SimulatedPRAM

::: unipram.threaded.ThreadedPRAM

::: unipram.gpu.GpuPRAM

::: unipram.machines.machine_factories

## Modèles

::: unipram.model.Model

::: unipram.model.AccessViolation

## Écritures concurrentes

::: unipram.writes.WritePolicy

::: unipram.writes.ArbitraryWrite

::: unipram.writes.ConsistentWrite

::: unipram.writes.MergeWrite

::: unipram.writes.WriteConflict

## Observateurs

::: unipram.observers.StepObserver

::: unipram.observers.StepStatistics

::: unipram.observers.StepStats

::: unipram.observers.TraceRecorder

::: unipram.observers.StepRecord

::: unipram.observers.FailureRecorder

::: unipram.observers.Failure

## Affichage de la trace

::: unipram.trace.Viewer

::: unipram.trace.TraceView

::: unipram.trace.NoTrace

::: unipram.trace.wait_for_enter

## Journal d'un pas

::: unipram.accesses.StepLog

::: unipram.accesses.Access

::: unipram.accesses.Cell
