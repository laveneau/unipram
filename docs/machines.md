# Threads and GPU

These machines run the same program as the simulator. They refuse the same
instructions and count the same costs, but **they check neither the model nor the
indices**. Always use the simulator first.

If a step fails on one of them, some writes may already have been done.

## Threads

Use `with`: the machine stops its threads at the end of the block.

```python
from unipram import ThreadedPRAM


def square_step(pe, t):
    t[pe] = t[pe] * t[pe]


def squares(machine, values):
    t = machine.array(values)
    machine.parallel_for(t.size, square_step, t)
    return machine.read(t)


with ThreadedPRAM(nb_threads=4) as machine:
    print(squares(machine, [1, 2, 3, 4]))
```

```text
[ 1  4  9 16]
```

Without `nb_threads`, the machine uses as many threads as there are cores. At each
step, the threads share the PEs, and the end of the step is a barrier.

With ordinary Python, the global lock (GIL) prevents the threads from computing at
the same time: the result is correct, but it does not arrive sooner. The machine
then displays a warning. For a real gain, use a Python without the GIL, such as
Python 3.14t.

## GPU

`GpuPRAM` uses another package, [unigpu](https://pypi.org/project/unigpu/). Choose
the option for your GPU:

```bash
python -m pip install "unipram[metal]"    # Mac
python -m pip install "unipram[cuda]"     # NVIDIA, with CUDA 12
python -m pip install "unipram[cuda13]"   # NVIDIA, with CUDA 13
python -m pip install "unipram[opencl]"   # AMD, Intel..., with an OpenCL driver
python -m pip install "unipram[gpu]"      # without a GPU: the unigpu simulator
```

```python
from unipram import GpuPRAM

print(squares(GpuPRAM("sim"), [1, 2, 3, 4]))
```

```text
[ 1  4  9 16]
```

Replace `"sim"` with `"metal"`, `"cuda"` or `"opencl"`. Without an argument, the
machine uses the current unigpu device. Each step is a kernel, with one thread per
PE.

!!! warning "Two different simulators"
    `SimulatedPRAM` **checks a PRAM algorithm** and does not use unigpu.
    `GpuPRAM("sim")` runs kernels on the unigpu simulator, without a GPU: it does
    not check the PRAM model.

## Why is the result the same?

Threads and GPUs are not synchronous. So, before each step, the machine copies each
array that the instruction writes to. It also rewrites the instruction, so that it
reads the copy and writes to the array:

```text
t[pe] = max(t[pe], t[pe + jump])            # your instruction
t[pe] = max(old_t[pe], old_t[pe + jump])    # what is executed
```

So each step costs a full copy of these arrays, even if it uses only a few PEs.

## Choose a machine by its name

`machine_factories()` gives a name to each machine. This is useful for a
command-line option:

```python
from unipram import machine_factories

factories = machine_factories(device="sim", nb_threads=2)
print(list(factories))
with factories["simulator"]() as machine:
    print(squares(machine, [1, 2, 3, 4]))
```

```text
['simulator', 'threads', 'gpu']
[ 1  4  9 16]
```
