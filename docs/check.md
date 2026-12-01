# Check and debug

This page is about [Python programs](program.md). For the PRAM language, see
[its own page](language.md).

Always debug an algorithm on `SimulatedPRAM` first: **it is the only machine that
checks the memory accesses**.

## Choose a model

| Model | Several PEs can read the same cell | Several PEs can write to the same cell |
|---|:---:|:---:|
| `Model.EREW` | no | no |
| `Model.CREW` | yes | no |
| `Model.CRCW` | yes | yes |

The default model of `SimulatedPRAM` is `Model.CREW` (in the PRAM language, it is
EREW). If a step does not follow the model, the
simulator raises an `AccessViolation`. The message gives the step, the cell and the
PEs:

```python
from unipram import AccessViolation, Model, SimulatedPRAM


def copy_first_step(pe, t, result):
    result[pe] = t[0]


machine = SimulatedPRAM(Model.EREW)
t = machine.array([7, 8, 9], name="T")
result = machine.zeros(3, name="R")
try:
    machine.parallel_for(3, copy_first_step, t, result)
except AccessViolation as violation:
    print(violation)
print(machine.read(result))
```

```text
EREW violated at step 1: cell T[0] is read by 3 PEs (0, 1, 2)
[0 0 0]
```

When a step fails, **none** of its writes take effect.

## Concurrent writes

In CRCW, the `writes` policy chooses the value of the cell:

| Policy | Value of the cell |
|---|---|
| `ArbitraryWrite()` (the default) | one of the written values |
| `ConsistentWrite()` | the written value, which must be the same for all the PEs |
| `MergeWrite(operator)` | all the values, merged with an associative operator |

With `ArbitraryWrite`, the simulator keeps the value of the PE with the smallest
number, so that every run gives the same result. A correct algorithm must not
depend on it.

With `MergeWrite`, a single step is enough to compute a sum:

```python
import operator

from unipram import MergeWrite


def sum_step(pe, t, total):
    total[0] = t[pe]


machine = SimulatedPRAM(Model.CRCW, writes=MergeWrite(operator.add))
t, total = machine.array([1, 2, 3, 4]), machine.zeros(1)
machine.parallel_for(t.size, sum_step, t, total)
print(machine.read(total)[0])
```

```text
10
```

`ThreadedPRAM` and `GpuPRAM` do not have these policies: they keep one of the
written values, and do not say which one.

## The other errors

| Error | Cause |
|---|---|
| `TypeError` | a [rule](program.md#the-rules-of-an-instruction) is not followed, an index is not an integer, or a real number that is not whole is written to an array of integers |
| `ValueError` | an array comes from another machine, or is passed twice; the number of PEs is negative; or an array does not have exactly one dimension |
| `IndexError` | an index is out of bounds; negative indices are refused |
| `OverflowError` | a Python integer does not fit in the type of the array |
| `FloatingPointError` | a NumPy calculation is impossible, for example a division by zero |

Python reports syntax errors before running the program.

!!! warning "What the simulator does not check"
    The simulator checks the accesses to the shared arrays that the instruction
    receives. It does not check the code of the functions that the instruction
    calls, or what it reads through an object or a module. A calculation on NumPy
    integers that overflows is not always an error. Finally, an algorithm that
    follows its model is not always correct: test its result too.
