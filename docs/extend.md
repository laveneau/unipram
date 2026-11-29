# Extend unipram

You can add a model, a write policy or an observer **without changing** `unipram`.

## A model

A model is a simple value:

```python
from unipram import Model, SimulatedPRAM

ERCW = Model("ERCW", concurrent_reads=False, concurrent_writes=True)
machine = SimulatedPRAM(ERCW)
```

## A write policy

A policy is a subclass of `WritePolicy`. Its `resolve` method receives the values
written to one cell, in the order of the PEs. There is at least one value. If they
are incompatible, it raises a `WriteConflict`, which the simulator turns into an
`AccessViolation`.

```python
from unipram import AccessViolation, WriteConflict, WritePolicy


class AtMostTwo(WritePolicy):
    """The last value, if at most two PEs write to the cell."""

    def resolve(self, values):
        if len(values) > 2:
            raise WriteConflict(f"{len(values)} values for one cell")
        return values[-1]


def write_step(pe, t):
    t[0] = pe


machine = SimulatedPRAM(Model.CRCW, writes=AtMostTwo())
t = machine.zeros(1, name="T")
machine.parallel_for(2, write_step, t)
print(machine.read(t)[0])
try:
    machine.parallel_for(3, write_step, t)
except AccessViolation as violation:
    print(violation)
```

```text
1
step 2, cell T[0]: 3 values for one cell
```

## An observer

An observer is a subclass of `StepObserver`. It only overrides the methods it
needs. This one counts the reads:

```python
from unipram import StepObserver


class ReadCounter(StepObserver):
    def __init__(self):
        self.reads = 0

    def step_finished(self, log):
        self.reads += len(log.reads)


def copy_step(pe, source, target):
    target[pe] = source[pe]


counter = ReadCounter()
machine = SimulatedPRAM(observers=[counter])
machine.parallel_for(3, copy_step, machine.array([1, 2, 3]), machine.zeros(3))
print(counter.reads)
```

```text
3
```

## A machine

A machine is a subclass of `PRAM`. It implements three methods: `_allocate`,
`_read` and `_execute`. The `PRAM` class checks the instructions and their
arguments, then counts the costs. It calls `_execute` only if there is at least one
PE.

A new machine must be able to replace the others. To check this, add it to
`MACHINES` in `tests/conftest.py`: all the shared tests will also run on it.
