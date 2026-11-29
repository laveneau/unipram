"""Les variables et les tableaux du langage."""

import numpy as np
import pytest

from unipram.language.memory import EMPTY, Array, Cell, Variable, symbol


def test_empty_is_shown_as_a_question_mark():
    assert repr(EMPTY) == "?"


def test_a_shared_variable_is_free_to_read_until_a_pe_changes_it():
    variable = Variable("v", 1)
    assert not variable.counted
    variable.write(0, 2, parallel=True)
    assert variable.counted and variable.values == [2]
    variable.write(0, 3, parallel=False)
    assert not variable.counted


def test_private_memory_is_never_counted():
    variable, array = Variable("v", 1, private=True), Array("T", [1], private=True)
    variable.write(0, 2, parallel=True)
    assert not variable.counted and not array.counted
    assert Array("T", [1]).counted


@pytest.mark.parametrize("index", [0, 2, np.int32(2)])
def test_an_array_gives_its_cells(index):
    cell = Array("T", [10, 11, 12]).element(index)
    assert cell.value == 10 + index and str(cell) == f"T[{index}]"


@pytest.mark.parametrize("index, message", [
    (3, r"T\[3\] est hors du tableau \(taille 3\)"),
    (-1, r"T\[-1\] est hors du tableau"),
    (1.0, r"T\[1.0\] : un indice est un entier"),
    (None, r"T\[None\] : un indice est un entier"),
])
def test_a_wrong_index_is_refused(index, message):
    with pytest.raises(LookupError, match=message):
        Array("T", [1, 2, 3]).element(index)


def test_an_array_is_not_a_value():
    array = Array("T", [1, 2])
    with pytest.raises(LookupError, match="T est un tableau, pas une valeur"):
        array.value(lambda cell: cell.value)
    with pytest.raises(LookupError, match="il manque un indice"):
        array.target()
    assert array.argument(lambda cell: cell.value) is array


def test_a_variable_is_not_an_array():
    variable = Variable("v", 7)
    assert str(variable.target()) == "v" and variable.target() == Cell(variable, 0)
    assert variable.value(lambda cell: cell.value + 1) == 8
    assert variable.argument(lambda cell: cell.value) == 7
    with pytest.raises(LookupError, match="v est une variable, pas un tableau"):
        variable.element(0)


def test_two_arrays_with_the_same_values_have_different_cells():
    assert Cell(Array("T", [1]), 0) != Cell(Array("T", [1]), 0)


def test_symbol_keeps_arrays_and_makes_variables():
    array = Array("T", [1])
    assert symbol("X", array) is array
    assert symbol("X", 3).value(lambda cell: cell.value) == 3
