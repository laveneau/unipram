"""La réécriture des instructions pour les machines asynchrones."""

import inspect

import pytest

from unipram import SimulatedPRAM
from unipram.synchronous import rewrite


def add_next(pe, jump, t):
    t[pe] += t[pe + jump]


def no_parameter():
    pass


def default_value(pe, t, jump=1):
    t[pe] = jump


def nested(pe, t):
    f = lambda: 1  # noqa: E731
    t[pe] = f()


def reassigned(pe, jump, t):
    jump = jump + 1
    t[pe] = jump


TABLE = [0]


def writes_to_a_global(pe, t):
    TABLE[0] = t[pe]


def writes_to_pe(pe, t):
    pe[0] = t[0]


def test_reads_use_the_copy_made_at_the_start_of_the_step():
    step = rewrite(add_next)
    assert step.parameters == ("pe", "jump", "t")
    assert (step.written, step.written_positions) == (("t",), (1,))
    assert "t[pe] = old_t[pe] + old_t[pe + jump]" in inspect.getsource(step.function)
    new, old = [0, 0, 0], [1, 2, 3]
    step.function(0, 2, new, old)
    assert (new, old) == ([4, 0, 0], [1, 2, 3])


def test_variables_of_a_closure_are_kept():
    increment = 5

    def add_increment(pe, t):
        t[pe] = t[pe] + increment

    new = [0]
    rewrite(add_increment).function(0, new, [1])
    assert new == [6]


@pytest.mark.parametrize("step, message", [
    (no_parameter, "numéro de PE"),
    (default_value, "paramètres positionnels simples"),
    (nested, "pas de fonction ni de classe imbriquée"),
    (reassigned, "réaffecté"),
    (writes_to_a_global, "TABLE est écrit"),
    (writes_to_pe, "premier paramètre est le numéro de PE"),
    (len, "introuvable"),
    (SimulatedPRAM, "n'est pas une fonction"),
])
def test_unsupported_instructions_are_refused(step, message):
    with pytest.raises(TypeError, match=message):
        rewrite(step)


def test_only_a_shared_array_can_be_written():
    array = SimulatedPRAM().array([1])
    step = rewrite(add_next)
    assert step.written_arrays((1, array)) == [array]
    with pytest.raises(TypeError, match="argument 2 est écrit"):
        step.written_arrays((1, [1]))
