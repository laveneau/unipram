# Write a Python program

You do not need this page for an algorithm in [the PRAM language](language.md).

In Python, a PRAM algorithm has two parts.

- An **instruction** is a function `step(pe, ...)`. It describes what PE number
  `pe` does during **one step**.
- The **program** is ordinary Python code. It creates the shared arrays, runs the
  steps, then reads the result.

```python
from unipram import SimulatedPRAM


def add_step(pe, x, y, total):
    total[pe] = x[pe] + y[pe]


def add(machine, a, b):
    x, y = machine.array(a), machine.array(b)
    total = machine.zeros(x.size)
    machine.parallel_for(x.size, add_step, x, y, total)
    return machine.read(total)


print(add(SimulatedPRAM(), [1, 2, 3], [10, 20, 30]))
```

```text
[11 22 33]
```

## The program

| Method | What it does |
|---|---|
| `machine.array(values)` | creates a shared array, a copy of `values` |
| `machine.zeros(size)` | creates an array of integers, all zero |
| `machine.full(size, value)` | creates an array where every cell contains `value` |
| `machine.parallel_for(n, step, ...)` | runs one step with PEs `0` to `n - 1` |
| `machine.read(t)` | returns a copy of the array, between two steps |

The first three accept a NumPy type (`dtype=...`) and a name (`name="T"`), which
appears in the error messages. By default, real numbers are stored as `float32`,
because Apple GPUs do not have `float64`.

## A step is synchronous

During a step:

- each read sees the memory **as it was at the start of the step**;
- the writes take effect **at the end of the step**.

So an array can be shifted without a copy:

```python
from unipram import Model


def rotate_step(pe, t):
    t[pe] = t[(pe + 1) % t.size]


machine = SimulatedPRAM(Model.EREW)
t = machine.array([1, 2, 3, 4])
machine.parallel_for(t.size, rotate_step, t)
print(machine.read(t))
```

```text
[2 3 4 1]
```

Even in EREW, a PE can read a cell that another one writes during the same step,
because all the reads come before the writes. In the same way, if a PE writes to a
cell and then reads it during the same step, it reads the **old** value.

## The rules of an instruction

All the machines check these rules **before** they run the step. If a rule is not
followed, they raise a `TypeError`, or a `ValueError` if the same array is passed
twice.

- It is a plain function, defined with `def` in a file or a notebook: not a
  `lambda`, a method, or a function decorated with `functools.wraps`. With Python
  3.12, the interactive console does not keep the code of functions: use a file.
- Its first parameter is the number of the PE. The others receive numbers or shared
  arrays. They have no default value.
- The same array is passed only once.
- It only writes to its local variables and to the cells of the shared arrays that
  it receives. So it does not assign to its parameters.
- It does not use an array, a list or a dictionary defined outside: nothing would
  check these reads. Pass a shared array as an argument instead.
- It does not contain a function, a class or a `lambda`.

It can read an outside number and call a function. This function must use only its
parameters and constants, and must change nothing other than its local variables:
its code is **not** checked. Do not read an array through an object or a module
either (`data.table[pe]`): this is **not** checked.

```python
BONUS = 5


def with_bonus(value):
    return value + BONUS


def bonus_step(pe, t):
    t[pe] = with_bonus(t[pe])


t = machine.array([1, 2])
machine.parallel_for(t.size, bonus_step, t)
print(machine.read(t))
```

```text
[6 7]
```

!!! tip "Pass what changes as an argument"
    An instruction can also use a variable that changes between two steps. But on
    threads and on the GPU, its code is then built again after each change, which
    is slow. Pass this value as an argument instead, like `jump` in
    [the first example](index.md#a-first-python-example).

To use a GPU too, write instructions only with what a kernel accepts: numbers,
calculations, `if`, `while`, `for i in range(...)`, `min`, `max`, `t[i]` and
`t.size`.

## An empty cell

The constant `NIL` is -1. It stands for an empty cell, for example the end of a
linked list. In an instruction, simply compare the cell with -1.
