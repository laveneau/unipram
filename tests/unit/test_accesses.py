"""Le journal d'un pas, la vue d'un tableau et l'arbitre, sans aucune machine."""

import numpy as np
import pytest

from unipram import AccessViolation, ArbitraryWrite, ConsistentWrite, MergeWrite, Model
from unipram.accesses import Access, Cell, Referee, SharedView, StepLog
from unipram.machine import PramArray


def make_array(values, name="X"):
    data = np.array(values)
    array = PramArray(None, name, data.size, data.dtype)
    array.storage = data
    return array


@pytest.fixture
def array():
    return make_array([10, 20, 30])


@pytest.fixture
def log():
    return StepLog(4, "step", 3)


def test_log_groups_accesses(array, log):
    first, second = Cell(array, 0), Cell(array, 1)
    log.reads += [Access(0, first, 10), Access(0, first, 10), Access(1, first, 10)]
    log.writes += [Access(2, second, 5), Access(2, second, 6)]
    assert log.readers() == {first: {0, 1}}
    assert log.written_values() == {second: {2: 6}}  # la dernière valeur d'un PE l'emporte
    assert log.accesses_per_pe() == {0: 2, 1: 1, 2: 2}


def test_view_reads_now_and_delays_writes(array, log):
    view = SharedView(array, 1, log)
    assert view[2] == 30
    view[np.int32(0)] = 99
    assert (view.size, len(view)) == (3, 3)
    assert array.storage.tolist() == [10, 20, 30]
    assert log.reads == [Access(1, Cell(array, 2), 30)]
    assert log.writes == [Access(1, Cell(array, 0), 99)]


@pytest.mark.parametrize("index", [-1, 3])
def test_view_refuses_an_index_out_of_bounds(array, log, index):
    with pytest.raises(IndexError, match=rf"pas 4, PE 1 : X\[{index}\].*taille 3"):
        SharedView(array, 1, log)[index]


@pytest.mark.parametrize("index", [0.0, True, np.True_, slice(0, 2), "0", None])
def test_view_refuses_an_index_that_is_not_an_integer(array, log, index):
    view = SharedView(array, 1, log)
    with pytest.raises(TypeError, match="un indice est un entier"):
        view[index]
    with pytest.raises(TypeError, match="un indice est un entier"):
        view[index] = 1


@pytest.mark.parametrize("value", [0.5, np.float32(1.5), float("nan"), float("inf")])
def test_view_never_truncates_a_real_number(array, log, value):
    with pytest.raises(TypeError, match="contient des entiers"):
        SharedView(array, 0, log)[0] = value
    SharedView(make_array([0.0]), 0, log)[0] = value


def test_view_accepts_a_whole_real_number(array, log):
    SharedView(array, 0, log)[0] = 4.0
    assert len(log.writes) == 1


# ---- l'arbitre ------------------------------------------------------------------------

def shared_read(log, cell):
    log.reads += [Access(pe, cell, 10) for pe in (2, 0)]


def shared_write(log, cell):
    log.writes += [Access(2, cell, 7), Access(0, cell, 5)]


@pytest.mark.parametrize("model, fill, message", [
    (Model.EREW, shared_read, r"EREW violé au pas 4 : la case X\[1\] est lue par 2 PE \(0, 2\)"),
    (Model.EREW, shared_write, r"EREW violé .* est écrite par 2 PE \(0, 2\)"),
    (Model.CREW, shared_write, r"CREW violé .* est écrite par 2 PE"),
    (Model("ERCW", False, True), shared_read, r"ERCW violé .* est lue par 2 PE"),
])
def test_referee_refuses(array, log, model, fill, message):
    fill(log, Cell(array, 1))
    with pytest.raises(AccessViolation, match=message) as caught:
        Referee(model, ArbitraryWrite()).settle(log)
    assert caught.value.culprits == (0, 2)


def test_referee_accepts_what_the_model_allows(array, log):
    cell = Cell(array, 1)
    shared_read(log, cell)
    assert Referee(Model.CREW, ArbitraryWrite()).settle(log) == {}
    shared_write(log, cell)
    assert Referee(Model.CRCW, ArbitraryWrite()).settle(log) == {cell: 5}  # plus petit PE
    assert Referee(Model.CRCW, MergeWrite(max)).settle(log) == {cell: 7}


def test_referee_reports_a_conflict(array, log):
    shared_write(log, Cell(array, 1))
    with pytest.raises(AccessViolation, match=r"pas 4, case X\[1\] : mode consistant") as caught:
        Referee(Model.CRCW, ConsistentWrite()).settle(log)
    assert caught.value.culprits == (0, 2)


def test_long_lists_of_processors_are_shortened(array, log):
    log.reads += [Access(pe, Cell(array, 0), 10) for pe in range(20)]
    with pytest.raises(AccessViolation, match=r"20 PE \(0, 1, 2, 3, 4, 5, 6, 7, \.\.\.\)"):
        Referee(Model.EREW, ArbitraryWrite()).settle(log)


def test_one_processor_may_use_the_same_cell_several_times(array, log):
    view = SharedView(array, 0, log)
    view[0] = view[0] + view[0]
    view[0] = 1
    assert Referee(Model.EREW, ArbitraryWrite()).settle(log) == {Cell(array, 0): 1}
