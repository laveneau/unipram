"""Les cases : une liste ou des tableaux typés, avec les mêmes valeurs."""

import numpy as np
import pytest

from unipram.language.cells import (
    EMPTY,
    INT,
    IS_NONE,
    IS_VALUE,
    LARGE,
    REAL,
    AxisCells,
    BlankCells,
    ListCells,
    Patch,
    filled,
    fits,
    from_array,
    kind_of,
)


def shown(cells):
    """Les valeurs avec leurs types : 1, 1.0 et True sont différents."""
    return [(type(value), value) for value in cells.to_list()]


def changes(kind, indices, values, states=None):
    states = [IS_VALUE] * len(indices) if states is None else states
    return Patch(kind, [(np.array(indices), np.array(values, kind.dtype),
                         np.array(states, np.uint8))])


def test_an_empty_cell_is_shown_as_a_question_mark():
    assert repr(EMPTY) == "?"


@pytest.mark.parametrize("value, kind", [
    (1, "int"), (-2**63, "int"), (2**63, None), (1.5, "float"), (True, "bool"), ("a", None),
    (None, None), (np.int64(1), None)])
def test_each_value_has_a_kind_or_none(value, kind):
    found = kind_of(value)
    assert kind == (found and found.python.__name__)


@pytest.mark.parametrize("values", [
    [1, 2, 3], [1.5, float("inf")], [True, False], [1, None, 2], [EMPTY, 4], [2**63 - 1]])
def test_values_of_one_kind_can_be_typed(values):
    cells = ListCells(values)
    typed = cells.typed()
    assert shown(typed) == shown(cells) and typed.typed() is typed
    assert len(typed) == len(values)
    assert [typed.get(index) for index in range(len(values))] == values


@pytest.mark.parametrize("values", [
    [1, 2.5], [1, True], ["a", "b"], [None, None], [EMPTY], [2**63], []])
def test_the_other_values_stay_in_a_list(values):
    assert ListCells(values).typed() is None


def test_a_failed_conversion_is_not_tried_again_at_each_step():
    cells = ListCells([1, 2.5])
    assert cells.typed() is None
    cells.put(1, 2)
    assert cells.typed() is None  # une seule modification pour deux cases
    cells.put(1, 3)
    assert shown(cells.typed()) == [(int, 1), (int, 3)]


@pytest.mark.parametrize("value", [7, None, 2.5, True, 2**70, "a"])
@pytest.mark.parametrize("make", [
    lambda: ListCells([1, 2, 3]), lambda: ListCells([1, 2, 3]).typed(),
    lambda: AxisCells(range(1, 4), 1, 3)])
def test_any_value_can_be_put_in_any_cells(make, value):
    expected = [(int, 1), (type(value), value), (int, 3)]
    assert shown(make().put(1, value)) == expected


def test_blank_cells_become_those_of_the_first_value():
    blank = BlankCells(3)
    assert blank.is_blank and not blank.is_full and blank.typed() is None
    assert blank.to_list() == [EMPTY] * len(blank)
    assert blank.put(2, "a").to_list() == [EMPTY, EMPTY, "a"]
    typed = blank.patch(changes(REAL, [0], [2.0]))
    assert typed.to_list() == [2.0, EMPTY, EMPTY] and typed.typed().kind is REAL
    assert not typed.is_full and typed.put(1, None).put(2, 3.0).is_full


@pytest.mark.parametrize("make", [
    lambda: ListCells([1, 2, 3]), lambda: ListCells([1, 2, 3]).typed(),
    lambda: AxisCells(range(1, 4), 1, 3)])
@pytest.mark.parametrize("kind, value", [(INT, 9), (REAL, 9.0)])
def test_a_patch_changes_some_cells(make, kind, value):
    cells = make().patch(changes(kind, [2, 0], [value, 0], [IS_VALUE, IS_NONE]))
    assert shown(cells) == [(type(None), None), (int, 2), (type(value), value)]


def test_a_whole_patch_replaces_everything():
    values, states = np.array([4, 5]), np.full(2, IS_VALUE, np.uint8)
    cells = ListCells(["a", "b"]).patch(Patch(INT, (), (values, states)))
    assert cells.typed().values is values


def test_axis_cells_are_computed():
    cells = AxisCells(range(5, 0, -2), 2, 12)
    assert cells.is_full and not cells.is_blank and len(cells) == 12
    assert cells.to_list() == [5, 5, 3, 3, 1, 1] * 2 == cells.typed().to_list()
    assert AxisCells(range(2**70, 2**70 + 2), 1, 2).typed() is None


def test_fits_checks_every_number():
    assert fits(range(0, 10, 3))
    assert not fits(range(0, 10, 2**70)) and not fits(range(2**63, 2**63 + 1))


@pytest.mark.parametrize("size", [0, 3, LARGE])
@pytest.mark.parametrize("value", [0, 1.5, False, None, EMPTY, 2**70])
def test_filled_repeats_one_value(size, value):
    assert shown(filled(size, value)) == [(type(value), value)] * size


@pytest.mark.parametrize("array", [
    np.arange(3), np.arange(LARGE), np.ones(LARGE), np.zeros(LARGE, bool),
    np.arange(LARGE, dtype=np.int32), np.zeros((2, 2)), np.array(["a"])])
def test_a_numpy_array_becomes_python_values_without_changing_it(array):
    cells = from_array(array)
    assert shown(cells) == [(type(value), value) for value in array.tolist()]
    before = array.copy()
    cells.put(0, 5)
    assert np.array_equal(array, before)
