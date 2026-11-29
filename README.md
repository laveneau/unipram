# unipram: write PRAM algorithms, check them, see every step

`unipram` is made to **teach parallel algorithms**, in two ways:

1. **A small Python-like language with `IN PARALLEL`.** An ideal PRAM runs it one
   instruction at a time, checks every access and can show every step.
2. **Plain Python functions**, one per step. The same code runs on the simulator,
   on threads and on a GPU.

**[Documentation](https://laveneau.github.io/unipram/)** (in French, like the
error messages and the docstrings).

## Install

```bash
python -m pip install unipram            # everything except the GPU (needs NumPy and numba)
python -m pip install "unipram[metal]"   # with a GPU: metal, cuda, cuda13 or opencl
```

## The language

```text
def scan(Y, op):
    n = len(Y)                              # created outside a parallel loop: shared
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            tmp = Y[i]                      # created inside: private
            tmp = op(tmp, Y[i + jump])
            Y[i + jump] = tmp
        jump *= 2
```

Save it as `scan.pram`, then run it:

```bash
unipram scan.pram "[3, 9, 4, 1]" + --model EREW          # or python -m unipram ...
unipram scan.pram "[3, 9, 4, 1]" + --model EREW --step   # shows each step, then pauses
```

Each assignment and each test is one step, executed by all active processors
together. Large runs are compiled with [numba](https://numba.pydata.org), with
the same checks and results. In Python, use `Algorithm.read("scan.pram").run(values, operation)`, or
give the text to `Algorithm(...)`.

## Plain Python

Here, one function call is one step. The same code runs on three machines:

| Machine | What it does |
|---|---|
| `SimulatedPRAM(model, writes)` | an ideal machine, with as many processors as you need: it **checks every memory access** against EREW, CREW or CRCW, and counts steps and work |
| `ThreadedPRAM(nb_threads)` | runs each step on a few threads (Brent's theorem); use free-threaded Python for a real speed-up |
| `GpuPRAM(device)` | runs each step as a GPU kernel, with [unigpu](https://pypi.org/project/unigpu/) |

```python
from unipram import Model, SimulatedPRAM


def max_step(pe, jump, t):                # one processor, during one step
    if pe + jump < t.size:
        t[pe] = max(t[pe], t[pe + jump])


def maximum(machine, values):             # the program
    t = machine.array(values, name="T")
    jump = 1
    while jump < t.size:
        machine.parallel_for(t.size, max_step, jump, t)
        jump *= 2
    return int(machine.read(t)[0])


machine = SimulatedPRAM(Model.CREW)
print(maximum(machine, [3, 9, 4, 1]), machine.costs())
# 9 2 pas, travail 8, 4 PE au plus
```

During a step, every read sees the memory as it was at the start of the step,
and writes take effect at its end. This algorithm is not EREW, and the
simulator says so:

```python
maximum(SimulatedPRAM(Model.EREW), [3, 9, 4, 1])
# AccessViolation: EREW violé au pas 1 : la case T[1] est lue par 2 PE (0, 1)
```

Only the simulator checks the accesses: debug there first. An instruction must
be a plain function, defined with `def` in a file or a notebook. It takes the
number of its processor, then numbers and shared arrays, and writes only to
these arrays and its local variables. Every machine refuses anything else.

### See every step

```python
from unipram import TraceRecorder, TraceView, wait_for_enter

trace = TraceRecorder()
maximum(SimulatedPRAM(Model.CREW, observers=[trace]), [3, 9, 4, 1])
TraceView(print, pause=wait_for_enter).show(trace.records)
```

This shows what each processor reads and writes, then the arrays before and
after the step. Changed cells are in brackets, and large data are shortened.

### Extend it without changing it

- **Another model:** `Model("ERCW", concurrent_reads=False, concurrent_writes=True)`.
- **Another rule for concurrent writes:** a subclass of `WritePolicy`, like
  `ArbitraryWrite`, `ConsistentWrite` and `MergeWrite(operator)`.
- **Another measure:** a subclass of `StepObserver`, given to the simulator.
- **Another machine:** a subclass of `PRAM`.

To raise an error when the written values are incompatible, a `WritePolicy`
raises `WriteConflict`.

## Develop

```bash
python -m pip install -e ".[test]"
python -m ruff check .
python -m mypy
python -m pytest --cov

python -m pip install -e ".[docs]"
python -m mkdocs serve
```

## License

MIT
