"""What procedures receive and return, and the arguments given from Python."""

from collections import deque

import numpy as np
import pytest

from unipram import Algorithm
from unipram.language.cells import ListCells
from unipram.language.inputs import share
from unipram.language.memory import Array, PlainValue, SharedSlot, Variable
from unipram.language.nodes import Length, Operation


def content(cell):
    return cell.value


class Receiver:
    def __init__(self):
        self.received = None

    def bind(self, found):
        self.received = ("bound", found)

    def assign(self, value):
        self.received = ("assigned", value)


def test_an_array_is_passed_itself():
    array, receiver = Array("T", ListCells([1, 2])), Receiver()
    assert array.named("X") is array
    array.give(receiver)
    assert receiver.received == ("bound", array)
    assert array.result() == [1, 2]
    assert array.contents() == {"T": [1, 2]}
    assert array.size() == 2


def test_a_function_is_passed_itself():
    function, receiver = Operation("abs", abs), Receiver()
    assert function.named("op") is function
    function.give(receiver)
    assert receiver.received == ("bound", function)
    assert function.result() is function
    assert function.contents() == {}
    assert function.function("abs") is function


def test_a_value_is_copied_to_a_new_variable():
    value, receiver = PlainValue(7), Receiver()
    variable = value.named("n")
    assert variable.value(content) == 7
    assert value.named("n") is not variable
    value.give(receiver)
    assert receiver.received == ("assigned", 7)
    assert value.result() == 7
    assert value.contents() == {}


def test_the_value_of_a_variable_is_passed_not_the_variable():
    passed = Variable(SharedSlot("v", 3)).argument(content)
    assert passed.result() == 3
    assert passed.named("w").describe() == "w is a variable"


@pytest.mark.parametrize("found", [Array("T", ListCells([1])), Variable(SharedSlot("T", 1))])
def test_only_a_function_can_be_called(found):
    with pytest.raises(LookupError, match="^T is not a function$"):
        found.function("T")


@pytest.mark.parametrize("found", [Length(), Variable(SharedSlot("T", 1))])
def test_only_an_array_has_a_size(found):
    with pytest.raises(LookupError, match="len expects an array"):
        found.size()


@pytest.mark.parametrize("value, expected", [
    ([1, 2], [1, 2]), ((1, 2), [1, 2]), (np.array([1, 2]), [1, 2]), (np.array(5), 5),
    (np.float64(0.5), 0.5), (None, None), (3, 3),
])
def test_python_values_are_shared(value, expected):
    assert share(value, "X").result() == expected


def test_a_numpy_number_becomes_a_python_number():
    assert type(share(np.int32(3), "n").result()) is int
    assert type(share(np.array(3), "n").result()) is int


def test_an_algorithm_and_a_function_can_be_called():
    algorithm = Algorithm("def f(X):\n    pass\n")
    assert share(algorithm, "scan") is algorithm.main
    assert share(max, "op").function("op").name == "op"


def test_a_new_type_of_argument_does_not_change_share():
    @share.register
    def _(values: deque, name: str):
        return share(list(values), name)

    outcome = Algorithm("def f(X):\n    X[0] = 9\n").run(deque([1, 2]))
    assert outcome.arrays == {"X": [9, 2]}
