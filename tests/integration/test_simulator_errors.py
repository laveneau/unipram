"""Un pas qui échoue ne modifie pas la mémoire, et les observateurs sont prévenus."""

import numpy as np
import pytest

from unipram import ConsistentWrite, FailureRecorder, MergeWrite, Model, SimulatedPRAM


def last_one_overflows(pe, t):
    t[pe] = 1 if pe < 3 else 2**40


def write_text(pe, t):
    t[pe] = "un"


def write_next_to_shared_cell(pe, t):
    t[1 + pe] = 1
    t[0] = 100 + pe


def fail(a, b):
    raise ZeroDivisionError


@pytest.mark.parametrize("step, writes, error, culprits", [
    (last_one_overflows, None, OverflowError, (3,)),
    (write_text, None, ValueError, (0,)),
    (write_next_to_shared_cell, ConsistentWrite(), RuntimeError, (0, 1, 2, 3)),
    # la somme ne tient pas dans un octet ; aucun PE n'est responsable à lui seul
    (write_next_to_shared_cell, MergeWrite(lambda a, b: int(a) + int(b)), OverflowError, ()),
    (write_next_to_shared_cell, MergeWrite(fail), ZeroDivisionError, ()),
])
def test_nothing_is_written_when_a_step_fails(step, writes, error, culprits):
    recorder = FailureRecorder()
    machine = SimulatedPRAM(Model.CRCW, writes, observers=[recorder])
    t = machine.array([0] * 5, np.int8)
    with pytest.raises(error):
        machine.parallel_for(4, step, t)
    assert machine.read(t).tolist() == [0] * 5
    assert recorder.failure.culprits == culprits
