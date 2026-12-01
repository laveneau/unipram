"""The contract of :class:`unipram.PRAM`: each test runs on all the machines.

A machine that passes these tests can replace the others (Liskov substitution).
"""

import gc
import time
import weakref

import numpy as np
import pytest

from unipram import NIL, GpuPRAM, SimulatedPRAM, ThreadedPRAM

SIZES = [1, 2, 7, 255, 256, 257, 1000]


def larger(a, b):
    return a if a > b else b


def rotate(pe, t):
    t[pe] = t[(pe + 1) % t.size]


def add_scalars(pe, offset, scale, flag, t):
    if flag:
        t[pe] = t[pe] * scale + offset


def sum_of_three(pe, bound, x, y):
    total = x[pe]
    if pe > 0:
        total += x[pe - 1]
    if pe + 1 < x.size:
        total += x[pe + 1]
    y[pe] = min(total, bound)


def jump_step(pe, value, successor):
    if successor[pe] != -1:
        value[pe] += value[successor[pe]]
        successor[pe] = successor[successor[pe]]


def larger_step(pe, jump, t):
    if pe + jump < t.size:
        t[pe] = larger(t[pe], t[pe + jump])


def write_seven(pe, t):
    t[0] = 7


def write_number(pe, t):
    t[0] = pe + 1


def only_first(pe, t):
    t[pe] = 1


def name_like_a_copy(pe, t):
    old_t = t[pe]
    t[pe] = old_t + t[(pe + 1) % t.size]


TABLE = [0]


def write_outside(pe, t):
    TABLE[0] = t[pe]


OUTSIDE: object = None  # replaced by the tests


def read_outside(pe, t):
    t[pe] = OUTSIDE[pe]


def read_outside_in_an_expression(pe, t):
    t[pe] = sum(OUTSIDE[i] for i in range(2))


def outside_is_also_an_attribute(pe, t):
    t[pe] = t.size


def make_reader(array):
    def read_closure(pe, t):
        t[pe] = array[pe]

    return read_closure


@pytest.mark.parametrize("step", [read_outside, read_outside_in_an_expression])
@pytest.mark.parametrize("outside", [np.array([1, 2]), [1, 2], {0: 1, 1: 2}, bytearray(2)],
                         ids=lambda outside: type(outside).__name__)
def test_the_reads_of_an_outside_array_would_not_be_checked(machine, monkeypatch, outside,
                                                            step):
    t = machine.zeros(2)
    monkeypatch.setitem(globals(), "OUTSIDE", outside)
    with pytest.raises(TypeError, match=r"\(\): OUTSIDE is an array, a list or a dictionary "
                                        "defined outside; pass a shared array"):
        machine.parallel_for(2, step, t)
    assert (machine.steps, machine.read(t).tolist()) == (0, [0, 0])


def test_a_shared_array_must_also_be_an_argument(machine):
    t, other = machine.zeros(2), machine.array([5, 6])
    with pytest.raises(TypeError, match=r"^read_closure\(\): array is an array"):
        machine.parallel_for(2, make_reader(other), t)
    assert machine.steps == 0


def test_an_outside_array_with_the_name_of_an_attribute(machine, monkeypatch):
    monkeypatch.setitem(globals(), "size", [1, 2])
    t = machine.zeros(2)
    machine.parallel_for(2, outside_is_also_an_attribute, t)
    assert machine.read(t).tolist() == [2, 2]


@pytest.mark.parametrize("size", SIZES)
def test_reads_see_the_start_of_the_step(machine, size):
    values = np.arange(size, dtype=np.int32)
    t = machine.array(values)
    machine.parallel_for(size, rotate, t)
    assert machine.read(t).tolist() == np.roll(values, -1).tolist()


@pytest.mark.parametrize("size", SIZES)
def test_several_written_arrays_stay_synchronous(machine, size):
    value = machine.full(size, 1)
    successor = machine.array([*range(1, size), NIL], np.int32)
    for _ in range(size.bit_length()):
        machine.parallel_for(size, jump_step, value, successor)
    assert machine.read(value).tolist() == list(range(size, 0, -1))


def test_scalar_arguments(machine):
    t = machine.array([1.0, 2.0])
    machine.parallel_for(2, add_scalars, 1, 0.5, True, t)
    machine.parallel_for(2, add_scalars, 1, 0.5, False, t)
    assert machine.read(t).tolist() == [1.5, 2.0]
    assert t.dtype == np.float32  # Apple GPUs do not have float64


def test_local_variables_and_numpy_scalars(machine):
    x, y = machine.array([1, 2, 3, 4], np.int32), machine.zeros(4)
    machine.parallel_for(4, sum_of_three, np.int32(8), x, y)
    assert machine.read(y).tolist() == [3, 6, 8, 7]
    assert machine.read(x).tolist() == [1, 2, 3, 4]


def test_an_instruction_can_call_a_function(machine):
    t = machine.array([3, 9, 4, 1], np.int32)
    for jump in (1, 2):
        machine.parallel_for(4, larger_step, jump, t)
    assert machine.read(t)[0] == 9


def test_captured_variables_may_change_between_two_steps(machine):
    t, jump = machine.zeros(4), 1

    def add_jump(pe, t):
        t[pe] = t[pe] + jump

    for _ in range(3):
        machine.parallel_for(4, add_jump, t)
        jump *= 2
    assert machine.read(t).tolist() == [7, 7, 7, 7]


def test_any_name_of_local_variable(machine):
    t = machine.array([1, 2, 3], np.int32)
    machine.parallel_for(3, name_like_a_copy, t)
    assert machine.read(t).tolist() == [3, 5, 4]


def test_concurrent_writes(machine):
    t = machine.zeros(2)
    machine.parallel_for(100, write_seven, t)
    assert machine.read(t).tolist() == [7, 0]
    machine.parallel_for(100, write_number, t)
    assert 1 <= machine.read(t)[0] <= 100  # one of the written values


def test_costs_do_not_depend_on_the_machine(machine):
    t = machine.zeros(8)
    for processors in (8, 3, 0):
        machine.parallel_for(processors, only_first, t)
    assert (machine.steps, machine.work, machine.processors) == (3, 11, 8)
    assert machine.costs() == "3 steps, work 11, at most 8 PEs"


def test_read_returns_a_copy(machine):
    source = np.array([1, 2], np.int32)
    t = machine.array(source)
    source[0] = 99
    machine.read(t)[1] = 99
    assert machine.read(t).tolist() == [1, 2]


def test_arrays(machine):
    assert machine.read(machine.zeros(3)).tolist() == [0, 0, 0]
    assert machine.read(machine.full(2, 5, name="five")).tolist() == [5, 5]
    named = machine.full(2, 5, name="five")
    assert (named.name, len(named), named.size) == ("five", 2, 2)
    assert "five" in repr(named)
    assert machine.zeros(1).name != machine.zeros(1).name


def test_misuses_are_refused_by_every_machine(machine):
    t, other = machine.zeros(2), SimulatedPRAM().zeros(2)
    with pytest.raises(ValueError, match="one-dimensional"):
        machine.array([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="cannot be negative"):
        machine.parallel_for(-1, only_first, t)
    with pytest.raises(ValueError, match="twice"):
        machine.parallel_for(2, jump_step, t, t)
    with pytest.raises(ValueError, match="another machine"):
        machine.parallel_for(2, only_first, other)
    with pytest.raises(ValueError, match="another machine"):
        machine.read(other)
    with pytest.raises(TypeError, match="expects 1 argument"):
        machine.parallel_for(2, only_first)
    with pytest.raises(TypeError, match="argument 1 is written"):
        machine.parallel_for(2, only_first, 3)
    for shared in ([0, 0], np.zeros(2, np.int32)):  # its accesses would not be checked
        with pytest.raises(TypeError, match="a number or a shared array"):
            machine.parallel_for(2, only_first, shared)
    with pytest.raises(TypeError, match="TABLE is written"):
        machine.parallel_for(2, write_outside, t)
    assert TABLE == [0]
    assert (machine.steps, machine.work) == (0, 0)  # nothing was counted


def slow(value):
    time.sleep(0.05)
    return value


def fail_first(pe, t):
    t[pe] = slow(1) if pe > 0 else t[t.size]


def add_outside_in_an_expression(pe, t):
    t[pe] = t[pe] + sum(OUTSIDE for _ in range(2))


@pytest.mark.filterwarnings("ignore:The GIL is enabled")
def test_a_variable_in_an_expression_may_change_too(monkeypatch):
    with ThreadedPRAM(2) as machine:
        t = machine.zeros(3)
        for value in (1, 10):
            monkeypatch.setitem(globals(), "OUTSIDE", value)
            machine.parallel_for(3, add_outside_in_an_expression, t)
        assert machine.read(t).tolist() == [22, 22, 22]


@pytest.mark.filterwarnings("ignore:The GIL is enabled")
def test_an_error_does_not_break_the_barrier():
    with ThreadedPRAM(4) as machine:
        t = machine.zeros(4)
        with pytest.raises(IndexError):
            machine.parallel_for(4, fail_first, t)
        assert machine.read(t).tolist() == [0, 1, 1, 1]  # all the threads have finished


def test_the_memory_of_dropped_arrays_is_freed(machine):
    t = machine.zeros(4)
    machine.parallel_for(4, only_first, t)
    reference = weakref.ref(t)
    del t
    gc.collect()
    assert reference() is None


def test_a_gpu_machine_keeps_its_device():
    machine = GpuPRAM("sim")
    used = []

    class Spy:
        def __init__(self, device):
            used.append(device)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("unipram.gpu.gpu.device_scope", Spy)
        t = machine.zeros(2)
        machine.parallel_for(2, only_first, t)
        assert machine.read(t).tolist() == [1, 1]
    assert used == [machine.device] * 3


def test_threads_warn_about_the_gil(monkeypatch):
    monkeypatch.setattr("sys._is_gil_enabled", lambda: True, raising=False)
    with pytest.warns(RuntimeWarning, match="GIL"), ThreadedPRAM(1):
        pass
    monkeypatch.setattr("sys._is_gil_enabled", lambda: False)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ThreadedPRAM(1).close()
