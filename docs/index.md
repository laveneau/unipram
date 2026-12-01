# unipram

`unipram` is made to **learn parallel algorithms** on the PRAM model (*Parallel
Random Access Machine*). There are two ways to write an algorithm:

1. **in [the PRAM language](language.md)**, close to Python, with
   `for i in range(n) IN PARALLEL:`. An ideal PRAM runs one instruction at a time,
   checks each access and can show every step;
2. **in Python**, with one function per step, to run it on threads or a GPU too.

The second way uses one of these machines:

| Machine | What it does |
|---|---|
| `SimulatedPRAM` | An ideal machine, with as many processors (PEs) as needed. It **checks each access** to the shared memory (EREW, CREW or CRCW), and counts the steps and the work. |
| `ThreadedPRAM` | A few threads share the PEs (Brent's theorem). |
| `GpuPRAM` | Each PE is a GPU thread, with [unigpu](https://pypi.org/project/unigpu/). |

The first one is enough to write and test an algorithm. The other two measure what
a PRAM step costs on a real machine.

## Installation

You need Python 3.12 or later.

```bash
python -m pip install unipram
```

This command also installs NumPy and numba. It is enough for the PRAM language, the
simulator and the threads. You need **no GPU, no driver and no SDK**.

Only `GpuPRAM` needs another package, unigpu, and often a recent GPU driver: see
[Threads and GPU](machines.md#gpu).

## A first Python example

This algorithm finds the maximum of an array. Save it in a file, then run it.

```python
from unipram import Model, SimulatedPRAM


def max_step(pe, jump, t):  # what one PE does during one step
    if pe + jump < t.size:
        t[pe] = max(t[pe], t[pe + jump])


def maximum(machine, values):  # the program, which runs the steps in order
    t = machine.array(values, name="T")
    jump = 1
    while jump < t.size:
        machine.parallel_for(t.size, max_step, jump, t)
        jump *= 2
    return int(machine.read(t)[0])


machine = SimulatedPRAM(Model.CREW)
print(maximum(machine, [3, 9, 4, 1]))
print(machine.costs())
```

```text
9
2 steps, work 8, at most 4 PEs
```

The program does not depend on the machine: `maximum` also works with
`ThreadedPRAM` and `GpuPRAM`.

## What next?

1. [The PRAM language](language.md): how to write and run an algorithm with
   `IN PARALLEL`.
2. [Write a Python program](program.md): the rules of an instruction.
3. [Check and debug](check.md): the models and the error messages.
4. [Measure and observe](observe.md): the costs, and how to see each step.
5. [Threads and GPU](machines.md): the other machines, and what to install for a GPU.
6. [Extend unipram](extend.md): your own models, write policies and observers.

Pages 2 to 5 are about Python programs. The page about the language is complete by
itself.
