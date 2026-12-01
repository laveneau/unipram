# The PRAM language

A PRAM algorithm is written in a **small language close to Python**, with one more
construct: `for i in range(n) IN PARALLEL:`. `unipram` runs it on an ideal PRAM,
**one instruction at a time**, and checks each step.

## A first algorithm

Save this SCAN in a file named `scan.pram`:

```text
def scan(Y, op):
    n = len(Y)
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            tmp = Y[i]
            tmp = op(tmp, Y[i + jump])
            Y[i + jump] = tmp
        jump *= 2
```

Run it with an array and an operation. The default model is EREW:

```bash
unipram scan.pram "[3, 9, 4, 1]" +
```

```text
Y = [3, 12, 16, 17]
result: None
costs: 13 steps, work 22, at most 3 PEs
```

If the `unipram` command is not found, use `python -m unipram`. With `--trace`,
each step is displayed; with `--step`, there is also a pause after each one.
`--stats` measures the concurrency, and `--model` chooses another model (`CREW` or
`CRCW`). `unipram --help` gives all the options.

In Python, the algorithm is read from a file, with `Algorithm.read("scan.pram")`,
or from a string. Here too, the model is EREW unless you give `model=...`:

```python
from unipram import Algorithm, Model

scan = Algorithm("""
def scan(Y, op):
    n = len(Y)
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            tmp = Y[i]
            tmp = op(tmp, Y[i + jump])
            Y[i + jump] = tmp
        jump *= 2
""")
outcome = scan.run([3, 9, 4, 1], lambda a, b: a + b, model=Model.EREW)
print(outcome.arrays["Y"])
print(outcome.costs)
```

```text
[3, 12, 16, 17]
13 steps, work 22, at most 3 PEs
```

## Parallel loops

- `for i in range(n) IN PARALLEL:` activates one processor (PE) for each value of
  `i`, which is also its number. Lower case is accepted too.
- `range(start, stop, step)` goes from `start` to `stop`, **excluded**. Indices
  start at 0.
- `for i, j in product(range(n), range(m)) IN PARALLEL:` activates n × m PEs.
- A parallel loop cannot contain another one.

All the PEs execute **the same instruction at the same time**. With an `if`, the
PEs whose test is true execute the first part. **Then** the others execute the
`else`. In an ordinary `while` or `for`, a PE that has finished waits for the
others.

## Shared or private?

It depends on where the variable or the array is **created**:

| Created... | Visibility |
|---|---|
| in the sequential part | **shared** by all the PEs |
| in a parallel loop | **private**: each PE has its own, until the end of the loop |

The parameters of the algorithm are shared. The index of a parallel loop is
private.

All the PEs can read at the same time a simple variable (`n` or `jump`) written in
the sequential part: its value is sent to them. If a PE changes this variable in a
parallel loop, its reads are **checked**, until it is next written in the
sequential part. The cells of a shared array are always checked.

`T = array(n)` creates an empty array of n cells. `T = array(n, 0)` fills it with
0. Reading an empty cell is an error; the results show it as `?`. Only one cell can
be used at a time: `T[i]`, with no negative index and no slice.

## What counts as a step

**One assignment or one test is one step**, in a parallel loop as in the sequential
part. During a step, all the PEs read, then compute, then write. For each step, the
work increases by the number of active PEs. If there are none, there is no step.

A `for` line, `T = array(n)`, `pass` and `return` are not steps. This is why, in a
parallel loop, the bounds of a `for` and the size of an array cannot read the
shared memory. Copy the value to a private variable first.

## From CREW to EREW

This algorithm finds the maximum. In the first round, PE 0 reads `M[0]` and `M[1]`,
and PE 1 reads `M[1]` and `M[2]`. So `M[1]` is read twice during the same step:

```python
from unipram import AccessViolation

source = """
def maximum(M):
    jump = 1
    while jump < len(M):
        for i in range(len(M) - jump) IN PARALLEL:
            M[i] = max(M[i], M[i + jump])
        jump *= 2
    return M[0]
"""
print(Algorithm(source).run([3, 9, 4, 1], model=Model.CREW).result)
try:
    Algorithm(source).run([3, 9, 4, 1], model=Model.EREW)
except AccessViolation as violation:
    print(violation)
```

```text
9
EREW violated at step 3 (line 6): cell M[1] is read by 2 PEs (0, 1)
```

A **temporary private variable** splits the two reads into two steps, and the
algorithm becomes EREW:

```python
erew = source.replace("M[i] = max(M[i], M[i + jump])",
                      "right = M[i + jump]\n            M[i] = max(M[i], right)")
print(Algorithm(erew).run([3, 9, 4, 1], model=Model.EREW).result)
```

```text
9
```

## Concurrent writes

In CRCW, several PEs can write to the same cell during the same step. `writes`
chooses the value that the cell takes:

- `ArbitraryWrite()` (the default): the value of one of the PEs;
- `ConsistentWrite()`: their value, which must be the same for all of them.
  Otherwise, it is an error;
- `MergeWrite(op)`: their values, merged in the order of the PEs.

```python
from unipram import ArbitraryWrite, ConsistentWrite, MergeWrite

vote = Algorithm("""
def vote(X):
    r = 100
    for i in range(len(X)) IN PARALLEL:
        r = X[i]
    return r
""")
for writes in [ArbitraryWrite(), MergeWrite(max), MergeWrite(lambda a, b: a + b)]:
    print(vote.run([5, 1, 9], model=Model.CRCW, writes=writes).result)
try:
    vote.run([5, 1, 9], model=Model.CRCW, writes=ConsistentWrite())
except AccessViolation as violation:
    print(violation)
```

```text
5
9
15
step 2 (line 5), variable r: consistent mode violated, different values: 5, 1, 9
```

**A merge does not use the old value of the cell**: 100 never appears. So, when
merging with `+`, do not write `r += X[i]`. Each PE would compute `100 + X[i]`, and
merging 105, 101 and 109 would give 315.

In arbitrary mode, an algorithm must be correct **whichever PE wins**. Here, it is
always the PE with the smallest number. To choose the winner at random, give a
seed, for example `ArbitraryWrite(seed=1)`. The same seed always gives the same
choices. Try several.

In a terminal, choose the policy with `--writes` (`arbitrary`, `consistent`, `+`,
`max`...) and the seed with `--seed`:

```bash
unipram vote.pram "[5, 1, 9]" --model CRCW --seed 1
```

## See each step

`--trace` and `--step` show the current line, the accesses of each PE, its private
variables and the shared arrays. Changed cells are in brackets. In Python, give a
`StepPrinter` to `run`:

```python
from unipram import StepPrinter

double = Algorithm("""
def double_odd(X):
    for i in range(len(X)) IN PARALLEL:
        if X[i] % 2 == 1:
            X[i] *= 2
""")
double.run([3, 4, 5], observers=[StepPrinter()])
```

```text
step 1, line 4, 3 PEs: if X[i] % 2 == 1:
    PE 0: reads X[0] = 3; answer: yes
    PE 1: reads X[1] = 4; answer: no
    PE 2: reads X[2] = 5; answer: yes
    cell |   0   1   2
    X    |  3   4   5 
step 2, line 5, 2 PEs: X[i] *= 2
    PE 0: reads X[0] = 3; writes X[0] = 6
    PE 2: reads X[2] = 5; writes X[2] = 10
    cell     |   0   1    2
    X before |  3   4    5 
    X after  | [6]  4  [10]
```

## Measure the concurrency

How many PEs use the same cell in one step? With `--stats`, the command gives the
worst case of the run, and the weakest model that is sufficient. In Python, give a
`LanguageStatistics` to `run`:

```python
from unipram import LanguageStatistics, Model

maximum = Algorithm("""
def maximum(M):
    n = len(M)
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            M[i] = max(M[i], M[i + jump])
        jump *= 2
    return M[0]
""")
statistics = LanguageStatistics()
maximum.run([3, 9, 4, 1], model=Model.CRCW, observers=[statistics])
print(statistics)
print("writes:", sum(step.writes for step in statistics.history))
```

```text
at most 2 readers and 1 writer of one cell: CREW is enough
writes: 9
```

- `concurrent_reads` and `concurrent_writes` are the largest numbers of readers and
  writers of one cell in one step.
- `history` has one `StepStats` per step, with its total numbers of `reads` and
  `writes`. Here, 4 of the 9 writes change the variables `n` and `jump`.
- The weakest model is given **for this run**, not for all data.
- Run with the `CRCW` model: otherwise, the run stops at the first refused access.
- Only the shared memory counts. A PE that reads the same cell twice in a step counts
  once; so does a PE that writes it twice.

## Procedures

A text can contain several `def`. The **last one** is the algorithm to run. The
others can only be called from the sequential part, each one alone on its line:
`scan(T, op)` or `total = reduce(T, op)`.

- A procedure changes the arrays it receives directly. The other values are copied.
- `return` ends the procedure; it is not allowed in a parallel loop.
- An algorithm can receive another one: `blocks.run(values, 4, add, scan)`.
- Two procedures of the same text cannot have the same name, nor can two parameters
  of the same procedure.
- In an expression, a PE can call `abs`, `len`, `max`, `min` and the operations
  received as parameters.

## The rest of the language

It also has:

- numbers, `True`, `False` and `None`;
- calculations (`+ - * / // % **`, `<< >> & | ^ ~`) and comparisons; `is` and
  `is not` can only be used with `None`;
- `and`, `or`, `not` and `a if test else b`;
- the assignments `=`, `+=`, `*=`... of only one variable or cell.

`~` changes the bits of an integer: for a test, write `not`.

From Python, an algorithm receives an array as a list, a tuple, a `range` or a NumPy
array. It must have only one dimension.

The rest of Python is refused, with the line number: lists, `print`, `import`,
`break`... Texts can only be used as comments.

## Large sizes

`unipram` interprets small computations. For large ones, it **compiles with
[numba](https://numba.pydata.org/)** the instructions executed by many PEs. There
is nothing to set, and the results, the costs and the checks do not change. The
compiled code uses only one core of the processor.

For example, here are the times and the memory of two algorithms on a MacBook Pro
M5 Max. Each line is measured in its own program. The first run compiles the code,
and the second one uses it again. The times will be different on another machine:
measure your own.

| Algorithm | PEs at most | First run | Second run | Memory |
|---|---:|---:|---:|---:|
| maximum with n² PEs (consistent CRCW), n = 1,024 | 2²⁰ | 0.9 s | 0.01 s | 0.1 GB |
| the same, n = 8,192 | 2²⁶ | 0.8 s | 0.3 s | 0.3 GB |
| the same, n = 32,768 | 2³⁰ | 5.3 s | 4.4 s | 2.4 GB |
| SCAN (EREW), n = 2²⁰ | nearly 2²⁰ | 1.5 s | 0.2 s | 0.2 GB |
| the same, n = 2²⁴ | nearly 2²⁴ | 4.2 s | 3.3 s | 1.9 GB |

`unipram` also interprets the instructions that numba cannot execute exactly like
Python. This is much slower. It happens:

- with an observer, so with `--trace`, `--step` and `--stats`;
- with a private array, or an operation other than `min`, `max` or a simple
  calculation such as `lambda a, b: a + b`;
- if an array or a variable mixes several types, or contains anything other than
  64-bit integers, real numbers and booleans (`None` is allowed);
- if an integer calculation could exceed 64 bits;
- if a name is private for some PEs and shared for the others;
- in CRCW, with `ArbitraryWrite(seed=...)`, with your own `WritePolicy`, or if the
  numbers of the PEs are in decreasing order.

## Limits

A mistake in an algorithm must not block the computer or fill its memory. Beyond
these limits, `unipram` stops with a message. It also gives the line number, or the
name of the parameter if one of the arguments is refused:

| What | Limit |
|---|---:|
| steps (`max_steps` or `--max-steps` changes this limit) | 1,000,000 |
| turns of `for` loops in a row without any step | the same number |
| PEs of a parallel loop | 2³² |
| PEs of an instruction that is interpreted | 2²² |
| cells created by `array`, for all the PEs of the instruction | 2³⁰ |
| size of an integer (about 3,000 digits) | 10,000 bits |
| size of a text or a tuple given from Python, or of their sums | 1,000,000 |
| procedure calls inside one another | 50 |
| calculations inside one another, in an expression | 50 |
| blocks inside one another (each `elif` counts too) | 100 |

- Python accepts only 99 levels of indentation.
- With many blocks around each call, the limit on procedure calls is lower.
- A large algorithm can still need more memory than the computer has.
- In a terminal, Ctrl+C stops the algorithm.

## What about Python programs?

The next pages present **another** way to write an algorithm: one Python function
per step, started with `parallel_for`. `ThreadedPRAM` and `GpuPRAM` need it, as
they do not run this language. With it, **the whole function is a single step**. So
the same algorithm can have other costs, or follow another model.
