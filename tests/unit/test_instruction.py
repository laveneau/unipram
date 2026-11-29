"""Les règles d'une instruction, communes à toutes les machines."""

import functools

import pytest

from unipram import SimulatedPRAM
from unipram.instruction import parse

TABLE = [0]
COUNT = 0


def valid(pe, x, y, limit):
    """Une instruction avec tout ce qui est permis."""
    total = 0
    for i in range(limit):
        total += x[i]
    first, second = total, TABLE[0]
    y[pe], x[pe] = first, second


def no_parameter():
    pass


def default_value(pe, t, jump=1):
    t[pe] = jump


def nested_lambda(pe, t):
    f = lambda: 1  # noqa: E731 (c'est ce qui est testé)
    t[pe] = f()


def nested_function(pe, t):
    def f():
        return 1
    t[pe] = f()


def reassigned(pe, jump, t):
    jump = jump + 1
    t[pe] = jump


def loop_on_a_parameter(pe, jump, t):
    for jump in range(3):
        t[pe] = jump


def writes_to_a_global(pe, t):
    TABLE[0] = t[pe]


def writes_to_pe(pe, t):
    pe[0] = t[0]


def writes_in_two_dimensions(pe, t):
    t[pe][0] = 1


def deletes_a_cell(pe, t):
    del TABLE[0]


def changes_a_global(pe, t):
    global COUNT
    COUNT = t[pe]


def changes_an_attribute(pe, t):
    valid.count = t[pe]


def make_nonlocal():
    count = 0

    def changes_a_nonlocal(pe, t):
        nonlocal count
        count = t[pe]

    return changes_a_nonlocal, count


@functools.wraps(valid)
def decorated(*arguments):
    valid(*arguments)


class Steps:
    def method(self, pe, t):
        t[pe] = 1


WITHOUT_SOURCE = {}
exec("def step(pe, t):\n    t[pe] = 1\n", WITHOUT_SOURCE)

UNREADABLE = [
    1, lambda pe, t: None]


def test_a_valid_instruction():
    instruction = parse(valid)
    assert instruction.name == "valid"
    assert instruction.parameters == ("pe", "x", "y", "limit")
    assert (instruction.written, instruction.written_positions) == (("x", "y"), (0, 1))


@pytest.mark.parametrize("step, message", [
    (no_parameter, "numéro de PE"),
    (default_value, "paramètres positionnels simples"),
    (nested_lambda, "pas de fonction ni de classe imbriquée"),
    (nested_function, "pas de fonction ni de classe imbriquée"),
    (reassigned, "jump est réaffecté"),
    (loop_on_a_parameter, "jump est réaffecté"),
    (writes_to_a_global, "TABLE est écrit"),
    (writes_to_pe, "premier paramètre est le numéro de PE"),
    (writes_in_two_dimensions, r"t\[pe\] est écrit"),
    (deletes_a_cell, "TABLE est écrit"),
    (changes_a_global, "COUNT est une variable extérieure"),
    (make_nonlocal()[0], "count est une variable extérieure"),
    (changes_an_attribute, "valid.count est modifié"),
    (decorated, "n'est pas une fonction simple"),
    (Steps().method, "n'est pas une fonction simple"),
    (functools.partial(valid, 0), "n'est pas une fonction simple"),
    (WITHOUT_SOURCE["step"], "introuvable"),
    (UNREADABLE[1], "n'est pas une fonction"),
    (len, "n'est pas une fonction"),
    (SimulatedPRAM, "n'est pas une fonction"),
    (lambda pe, t: None, "n'est pas une fonction"),
])
def test_everything_else_is_refused(step, message):
    with pytest.raises(TypeError, match=message):
        parse(step)
