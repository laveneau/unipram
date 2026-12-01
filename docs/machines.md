# Threads and GPU

These machines run the same [Python program](program.md) as the simulator. They do
not run the [PRAM language](language.md). They refuse the same instructions and
count the same costs, but **they check neither the model nor the indices**. Always
use the simulator first.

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

`GpuPRAM` uses another package, [unigpu](https://pypi.org/project/unigpu/). Install
it in the same Python environment as `unipram`, with the option for your GPU. Run
**one** of these commands:

```bash
python -m pip install unigpu              # without a GPU: the unigpu simulator
python -m pip install "unigpu[metal]"     # Mac
python -m pip install "unigpu[cuda]"      # NVIDIA, with the CUDA 12 libraries
python -m pip install "unigpu[cuda13]"    # NVIDIA, with the CUDA 13 libraries
python -m pip install "unigpu[opencl]"    # AMD, Intel or NVIDIA, with OpenCL
```

pip cannot install a **driver**: see [Drivers and SDK](#drivers-and-sdk) first.
For the other options, such as AMD with ROCm, read
[unigpu's installation guide](https://laveneau.github.io/unigpu/INSTALL.html).
`GpuPRAM` was tested on the unigpu simulator and on Metal.

Here is the example with the unigpu simulator:

```python
from unipram import GpuPRAM

print(squares(GpuPRAM("sim"), [1, 2, 3, 4]))
```

```text
[ 1  4  9 16]
```

For a GPU, replace `"sim"` with `"metal"`, `"cuda"` or `"opencl"`. Without an
argument, the machine uses the current unigpu device. Each step is a kernel, with
one thread per PE.

!!! warning "Two different simulators"
    `SimulatedPRAM` **checks a PRAM algorithm** and does not use unigpu.
    `GpuPRAM("sim")` runs kernels on the unigpu simulator, without a GPU: it does
    not check the PRAM model.

### Drivers and SDK

| GPU | What you install before the pip command |
|---|---|
| none (simulator) | nothing |
| Mac (Metal) | nothing: Metal is part of macOS |
| NVIDIA (CUDA) | a **recent NVIDIA driver**, but no SDK: pip installs the CUDA libraries |
| OpenCL | an OpenCL driver for the GPU, often included in its graphics driver |
| AMD (HIP) | ROCm, on Linux only |

Installing a driver or ROCm usually requires administrator rights.

With an NVIDIA GPU, run `nvidia-smi` first. Its `CUDA Version` is **the newest
version that the driver supports**. It does not show which CUDA libraries are
installed.

| `CUDA Version` | NVIDIA driver | Option |
|---|---|---|
| lower than 12.0 | older than 525 | update the driver |
| 12.x | from 525 to 579 | `cuda` |
| 13.0 or higher | 580 or later | `cuda13` for a GeForce 16, an RTX 20 or a newer GPU; otherwise `cuda` |

Even with a recent GPU, an old driver can cause errors. Sometimes the GPU is
detected, and the error comes only **when a kernel starts**. So run unigpu's test,
which runs real kernels:

```bash
python -m unigpu.selftest cuda    # or metal, opencl, sim, all
```

If it fails:

- The command `python -c "import unigpu; unigpu.detect()"` lists the devices. For
  each missing one, it gives the reason.
- If you have the `cuda13` option but `nvidia-smi` shows 12.x, make a new Python
  environment and install the `cuda` option.
- With a version such as 12.2, an error can also come from CUDA libraries that are
  newer than the driver. NVIDIA calls this
  [minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html),
  and it does not cover every program. Update the driver, then restart the computer.
- If you cannot update the driver, try the `opencl` option, or use the simulator.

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
