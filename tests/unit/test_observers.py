"""The observers, called by hand."""

import numpy as np
import pytest

from unipram import FailureRecorder, Model, SimulatedPRAM, StepObserver, StepStatistics
from unipram.accesses import Access, Cell, StepLog
from unipram.observers import Failure


def log_with(readers=0, writers=0):
    array = SimulatedPRAM().array([0])
    log = StepLog(1, "step", max(readers, writers))
    log.reads += [Access(pe, Cell(array, 0), 0) for pe in range(readers)]
    log.writes += [Access(pe, Cell(array, 0), 1) for pe in range(writers)]
    return log


@pytest.mark.parametrize("readers, writers, model", [
    (0, 0, Model.EREW), (1, 1, Model.EREW), (2, 1, Model.CREW), (1, 2, Model.CRCW),
    (3, 2, Model.CRCW),
])
def test_statistics_find_the_weakest_model(readers, writers, model):
    statistics = StepStatistics()
    assert statistics.weakest_model() is Model.EREW
    statistics.step_finished(log_with(readers, writers))
    statistics.step_finished(log_with())  # the worst step counts
    assert (statistics.concurrent_reads, statistics.concurrent_writes) == (readers, writers)
    assert statistics.weakest_model() is model


def test_statistics_count_accesses_of_one_processor():
    statistics = StepStatistics()
    assert statistics.accesses_per_step == 0
    statistics.step_finished(log_with(3, 2))
    assert statistics.accesses_per_step == 2


def test_statistics_count_all_the_accesses():
    statistics = StepStatistics()
    statistics.step_finished(log_with(3, 2))
    assert (statistics.history[0].reads, statistics.history[0].writes) == (3, 2)


def test_failure_recorder():
    recorder = FailureRecorder()
    assert recorder.failure is None
    failure = Failure(2, "step", (1,))
    recorder.step_failed(log_with(), failure)
    assert recorder.failure is failure


class Spy(StepObserver):
    def __init__(self):
        self.events = []

    def array_created(self, array):
        self.events.append(("array", array.name))

    def step_started(self, log):
        self.events.append(("start", log.number, len(log.reads)))

    def step_finished(self, log):
        self.events.append(("finish", log.number, len(log.reads)))

    def step_failed(self, log, failure):
        self.events.append(("fail", failure.step, failure.culprits))


def copy_step(pe, x, y):
    y[pe] = x[pe]


def broken_step(pe, x):
    if pe == 1:
        raise ValueError("panne")


def test_the_simulator_tells_every_event_in_order():
    spy = Spy()
    machine = SimulatedPRAM(Model.EREW, observers=[StepObserver(), spy])
    x, y = machine.array([1, 2], name="X"), machine.zeros(2, name="Y")
    machine.parallel_for(2, copy_step, x, y)
    with pytest.raises(ValueError, match="panne"):
        machine.parallel_for(2, broken_step, x)
    assert spy.events == [("array", "X"), ("array", "Y"), ("start", 1, 0), ("finish", 1, 2),
                          ("start", 2, 0), ("fail", 2, (1,))]
    assert np.array_equal(machine.read(y), [1, 2])
