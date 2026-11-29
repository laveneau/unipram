"""Les variables et les tableaux du langage, et les noms qui les désignent."""

import numpy as np
import pytest

from unipram.language.cells import EMPTY, INT, AxisCells, ListCells
from unipram.language.code import UnsupportedError
from unipram.language.memory import (
    Array,
    Cell,
    PrivateNames,
    PrivateSlots,
    SharedNames,
    SharedSlot,
    Variable,
    symbol,
)
from unipram.language.operands import (
    AxisOperand,
    BroadcastOperand,
    PrivateVariable,
    SharedArray,
    SharedVariable,
)


def array_of(*values, private=False):
    return Array("T", ListCells(values), private)


def content(cell):
    return cell.value


@pytest.fixture
def shared():
    return SharedNames({"T": array_of(1, 2), "n": symbol("n", 2)})


@pytest.fixture
def private(shared):
    return PrivateNames({"i": range(3)}, shared)


# ---- variables et tableaux -------------------------------------------------------------

def test_a_shared_variable_is_free_to_read_until_a_pe_changes_it():
    slot = SharedSlot("v", 1)
    assert not slot.counted
    slot.write(0, 2, parallel=True)
    assert slot.counted and slot.cells.to_list() == [2]
    slot.write(0, 3, parallel=False)
    assert not slot.counted


def test_private_memory_is_never_counted():
    slots, array = PrivateSlots("v", ListCells([1])), array_of(1, private=True)
    slots.write(0, 2, parallel=True)
    assert not slots.counted and not array.counted
    assert array_of(1).counted


@pytest.mark.parametrize("index", [0, 2, np.int32(2)])
def test_an_array_gives_its_cells(index):
    cell = array_of(10, 11, 12).element(index)
    assert cell.value == 10 + index and str(cell) == f"T[{index}]"
    assert cell.title == f"case T[{index}]"


@pytest.mark.parametrize("index, message", [
    (3, r"T\[3\] est hors du tableau \(taille 3\)"),
    (-1, r"T\[-1\] est hors du tableau"),
    (1.0, r"T\[1.0\] : un indice est un entier"),
    (None, r"T\[None\] : un indice est un entier"),
])
def test_a_wrong_index_is_refused(index, message):
    with pytest.raises(LookupError, match=message):
        array_of(1, 2, 3).element(index)


def test_an_array_is_not_a_value():
    array = array_of(1, 2)
    with pytest.raises(LookupError, match="T est un tableau, pas une valeur"):
        array.value(content)
    with pytest.raises(LookupError, match="il manque un indice"):
        array.target()
    assert array.argument(content) is array


def test_a_variable_is_not_an_array():
    slot = SharedSlot("v", 7)
    variable = Variable(slot)
    assert variable.target() == Cell(slot, 0)
    assert str(variable.target()) == "v" and variable.target().title == "variable v"
    assert variable.value(lambda cell: cell.value + 1) == 8
    assert variable.argument(content) == 7
    with pytest.raises(LookupError, match="v est une variable, pas un tableau"):
        variable.element(0)


def test_two_arrays_with_the_same_values_have_different_cells():
    assert Cell(array_of(1), 0) != Cell(array_of(1), 0)


def test_symbol_keeps_arrays_and_makes_variables():
    array = array_of(1)
    assert symbol("X", array) is array
    assert symbol("X", 3).value(content) == 3


# ---- noms ------------------------------------------------------------------------------

def test_a_private_variable_hides_the_shared_one_only_for_its_pe(private):
    private.assign("n", 1, 7)
    assert [private.find("n", pe).value(content) for pe in range(3)] == [2, 7, 2]


def test_a_new_array_hides_a_variable_and_the_other_way_round(private):
    array = array_of(5, private=True)
    private.assign("t", 0, 3)
    private.bind("t", 0, array)
    assert private.find("t", 0) is array and private.find("t", 1) is None
    private.assign("t", 0, 4)
    assert private.find("t", 0).value(content) == 4


def test_a_created_variable_is_found_only_once_it_has_a_value(private):
    assert private.create("t", 1).target().value is EMPTY
    assert private.find("t", 1) is None


@pytest.mark.parametrize("has_array", [False, True])
def test_assign_all_gives_one_value_to_each_pe(private, has_array):
    if has_array:
        private.bind("k", 0, array_of(5, private=True))
    private.assign_all("k", [(np.array([0, 2]), np.array([10, 12]))])
    found = [private.find("k", pe) for pe in range(3)]
    assert [found[0].value(content), found[1], found[2].value(content)] == [10, None, 12]


def test_the_numbers_of_the_pes_follow_the_ranges(shared):
    one = PrivateNames({"i": range(6, 0, -2)}, shared)
    two = PrivateNames({"i": range(2), "j": range(5, 8)}, shared)
    assert [one.number(pe) for pe in range(one.size)] == [6, 4, 2] and not one.ascending
    assert [two.number(pe) for pe in range(two.size)] == [
        (0, 5), (0, 6), (0, 7), (1, 5), (1, 6), (1, 7)]
    assert two.ascending and shared.ascending and shared.number(0) == 0


def test_lost_private_names_have_their_own_message(shared, private):
    private.create("t", 0)
    private.bind("U", 0, array_of(1, private=True))
    assert private.own == {"i", "t", "U"}
    private.forget(private.own)
    assert "elle était privée" in private.missing("U", "inconnu")
    assert "elle était privée" in shared.missing("t", "inconnu")
    assert shared.missing("z", "inconnu") == "inconnu"


def test_names_are_shared_unless_one_is_private(shared, private):
    assert shared.shares({"n", "T"}) and private.shares({"n", "T"})
    assert not private.shares({"n", "i"})


# ---- pour le code compilé ----------------------------------------------------------------

def test_compiled_code_receives_the_right_operands(private):
    private.assign("t", 0, 1.5)
    operands = private.operands(["T", "i", "n", "t", "new"], "new")
    assert [type(operand) for operand in operands.values()] == [
        SharedArray, AxisOperand, BroadcastOperand, PrivateVariable, PrivateVariable]
    assert type(private.operands(["n"], "n")["n"]) is SharedVariable
    assert type(private.operands(["i"], "i")["i"]) is PrivateVariable


def test_a_changed_shared_variable_is_no_longer_broadcast(private):
    private.find("n", 0).target().store.write(0, 3, parallel=True)
    assert type(private.operands(["n"], None)["n"]) is SharedVariable


@pytest.mark.parametrize("prepare, name", [
    (lambda names: names.assign("n", 0, 1), "n"),                     # privée pour un seul PE
    (lambda names: names.bind("t", 0, array_of(1, private=True)), "t"),
    (lambda names: None, "inconnu"),
])
def test_the_interpreter_is_needed_when_the_name_is_not_the_same_for_all(
        private, prepare, name):
    prepare(private)
    with pytest.raises(UnsupportedError, match=name):
        private.operands([name], None)


def test_the_sequential_part_is_not_compiled(shared):
    with pytest.raises(UnsupportedError):
        shared.operands(["n"], None)


@pytest.mark.parametrize("found", [
    array_of("a", "b"), array_of(1, private=True), symbol("v", "a"), symbol("v", 2**63)])
def test_values_without_a_type_need_the_interpreter(found):
    with pytest.raises(UnsupportedError):
        found.operand(written=False)


def test_an_index_too_large_needs_the_interpreter():
    with pytest.raises(UnsupportedError, match="trop grand"):
        AxisOperand(AxisCells(range(2**70, 2**70 + 1), 1, 1))


@pytest.mark.parametrize("use", [
    lambda operand: operand.call(None, "i", []),
    lambda operand: operand.length(None, "i"),
    lambda operand: operand.element(None, "i", None),
    lambda operand: operand.assign(None, "i", None),
    lambda operand: operand.assign_element(None, "i", None, None),
    lambda operand: operand.commit(INT, 1, [], True),
])
def test_an_operand_refuses_what_it_does_not_know(use):
    with pytest.raises(UnsupportedError):
        use(AxisOperand(AxisCells(range(3), 1, 3)))
