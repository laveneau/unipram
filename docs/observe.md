# Measure and observe

This page is about [Python programs](program.md). For the PRAM language, see
[its own page](language.md).

## The costs

All the machines count:

- `machine.steps`: the number of steps, which is the parallel time;
- `machine.work`: the work, which is the sum of the number of PEs of each step;
- `machine.processors`: the largest number of PEs in a step.

`machine.costs()` summarises them. A step counts as 1, even if the instruction
contains a loop. So it is up to you to check that each PE does a constant number of
operations. `accesses_per_step`, below, can help you with this.

## The memory accesses

The measures of the simulator are in `machine.statistics`:

```python
from unipram import Model, SimulatedPRAM


def max_step(pe, jump, t):
    if pe + jump < t.size:
        t[pe] = max(t[pe], t[pe + jump])


def maximum(machine, values):
    t = machine.array(values, name="T")
    jump = 1
    while jump < t.size:
        machine.parallel_for(t.size, max_step, jump, t)
        jump *= 2
    return int(machine.read(t)[0])


machine = SimulatedPRAM(Model.CRCW)
maximum(machine, [3, 9, 4, 1])
print("readers of one cell:", machine.statistics.concurrent_reads)
print("writers of one cell:", machine.statistics.concurrent_writes)
print("accesses of one PE:", machine.statistics.accesses_per_step)
print("sufficient model:", machine.statistics.weakest_model().name)
```

```text
readers of one cell: 2
writers of one cell: 1
accesses of one PE: 3
sufficient model: CREW
```

Each number is the largest one reached in a single step. `weakest_model()` gives
the weakest model that is sufficient **for this run**, not for all data.

## See each step

A `TraceRecorder` keeps the memory before and after each step, and a `TraceView`
displays it. Changed cells are in brackets.

```python
from unipram import TraceRecorder, TraceView

trace = TraceRecorder()
maximum(SimulatedPRAM(Model.CREW, observers=[trace]), [3, 9, 4, 1])
TraceView(lambda line: print(line.expandtabs(2))).show(trace.records)
```

```text
  step 1: max_step, 4 PEs
      PE 0: reads T[0] = 3, T[1] = 9; writes T[0] = 9
      PE 1: reads T[1] = 9, T[2] = 4; writes T[1] = 9
      PE 2: reads T[2] = 4, T[3] = 1; writes T[2] = 4
      PE 3: no memory access
      cell     |   0   1   2   3
      T before |  3   9   4   1 
      T after  | [9]  9   4   1 
  step 2: max_step, 4 PEs
      PE 0: reads T[0] = 9, T[2] = 4; writes T[0] = 9
      PE 1: reads T[1] = 9, T[3] = 1; writes T[1] = 9
      PE 2: no memory access
      PE 3: no memory access
      cell     |   0   1   2   3
      T before |  9   9   4   1 
      T after  |  9   9   4   1 
```

To pause after each step, use `TraceView(print, pause=wait_for_enter)`. The pauses
happen while the trace is displayed: the run is already over. Large arrays and long
lists of PEs are shortened. The options `max_cells` and `max_pe` change these
limits.

A step that fails is also recorded. To display it, put the program in a `try`, and
call `show` in the `finally`.

!!! note
    The trace copies all the arrays at each step: use small data.
