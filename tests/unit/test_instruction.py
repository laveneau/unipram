"""The rules of an instruction, the same for all machines."""

import functools

import pytest

from unipram import SimulatedPRAM
from unipram.instruction import parse

TABLE = [0]
COUNT = 0


def valid(pe, x, y, limit):
    """An instruction with everything that is allowed."""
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
    f = lambda: 1  # noqa: E731 (this is what is tested)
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
    (no_parameter, "PE number"),
    (default_value, "plain positional parameters"),
    (nested_lambda, "nested functions and classes"),
    (nested_function, "nested functions and classes"),
    (reassigned, "jump is reassigned"),
    (loop_on_a_parameter, "jump is reassigned"),
    (writes_to_a_global, "TABLE is written"),
    (writes_to_pe, "first parameter is the PE number"),
    (writes_in_two_dimensions, r"t\[pe\] is written"),
    (deletes_a_cell, "TABLE is written"),
    (changes_a_global, "COUNT is defined outside"),
    (make_nonlocal()[0], "count is defined outside"),
    (changes_an_attribute, "valid.count is modified"),
    (decorated, "is not a plain function"),
    (Steps().method, "is not a plain function"),
    (functools.partial(valid, 0), "is not a plain function"),
    (WITHOUT_SOURCE["step"], "cannot be found"),
    (UNREADABLE[1], "is not a plain function"),
    (len, "is not a plain function"),
    (SimulatedPRAM, "is not a plain function"),
    (lambda pe, t: None, "is not a plain function"),
])
def test_everything_else_is_refused(step, message):
    with pytest.raises(TypeError, match=message):
        parse(step)
