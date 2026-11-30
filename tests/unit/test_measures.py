"""The measures of a run, for Python steps and for the PRAM language."""

import pytest

from unipram import (
    AccessViolation,
    Algorithm,
    ConsistentWrite,
    LanguageStatistics,
    Model,
    StepStats,
)
from unipram.measures import Statistics


def test_a_step_is_measured_from_its_counts():
    stats = StepStats.measure(readers=[1, 3, 2], writers=[2, 1], accesses=[4, 5])
    assert stats == StepStats(readers_of_one_cell=3, writers_of_one_cell=2,
                              accesses_of_one_pe=5, reads=6, writes=3)


def test_a_step_without_access_is_measured():
    assert StepStats.measure([], [], []) == StepStats(0, 0, 0, 0, 0)


@pytest.mark.parametrize("readers, writers, text", [
    (0, 0, "at most 0 readers and 0 writers of one cell: EREW is enough"),
    (1, 1, "at most 1 reader and 1 writer of one cell: EREW is enough"),
    (2, 1, "at most 2 readers and 1 writer of one cell: CREW is enough"),
    (1, 3, "at most 1 reader and 3 writers of one cell: CRCW is enough"),
])
def test_statistics_are_summed_up_in_one_line(readers, writers, text):
    statistics = Statistics()
    statistics.history.append(StepStats.measure([readers], [writers], []))
    statistics.history.append(StepStats.measure([], [], []))  # the worst step counts
    assert str(statistics) == text


def measured(source, *arguments, model=Model.CRCW, **options):
    statistics = LanguageStatistics()
    outcome = Algorithm(source).run(*arguments, model=model, observers=[statistics], **options)
    assert len(statistics.history) == outcome.costs.steps
    return statistics


MAXIMUM = """
def maximum(M):
    n = len(M)
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            M[i] = max(M[i], M[i + jump])
        jump *= 2
    return M[0]
"""


def test_the_readers_of_one_cell_are_counted_in_each_step():
    statistics = measured(MAXIMUM, [3, 9, 4, 1], model=Model.CREW)
    assert (statistics.concurrent_reads, statistics.concurrent_writes) == (2, 1)
    assert statistics.weakest_model() is Model.CREW
    first = statistics.history[3]  # after n, jump and the test
    assert first == StepStats(2, 1, 3, reads=6, writes=3)


def test_a_private_variable_is_not_an_access():
    statistics = measured("def f(X):\n"
                          "    for i in range(len(X)) IN PARALLEL:\n"
                          "        t = X[i]\n"
                          "        t = t + 1\n"
                          "        X[i] = t\n", [1, 2, 3], model=Model.EREW)
    assert [(stats.reads, stats.writes) for stats in statistics.history] == [
        (3, 0), (0, 0), (0, 3)]
    assert statistics.weakest_model() is Model.EREW


def test_a_cell_read_twice_by_one_pe_has_one_reader():
    statistics = measured("def f(X):\n"
                          "    for i in range(len(X)) IN PARALLEL:\n"
                          "        X[i] = X[i] + X[i]\n", [1, 2], model=Model.EREW)
    assert statistics.history == [StepStats(1, 1, 2, reads=2, writes=2)]


def test_a_shared_variable_is_one_cell():
    statistics = measured("def f(X):\n"
                          "    r = 0\n"
                          "    for i in range(len(X)) IN PARALLEL:\n"
                          "        r = X[0]\n"
                          "    for i in range(len(X)) IN PARALLEL:\n"
                          "        X[i] = r\n"
                          "    return r\n", [5, 6, 7], writes=ConsistentWrite())
    assert (statistics.concurrent_reads, statistics.concurrent_writes) == (3, 3)
    assert statistics.history[1] == StepStats(3, 3, 2, reads=3, writes=3)
    assert statistics.history[2] == StepStats(3, 1, 2, reads=3, writes=3)


def test_two_loop_variables_make_different_pes():
    statistics = measured("def f(X):\n"
                          "    n = len(X)\n"
                          "    for i, j in product(range(n), range(n)) IN PARALLEL:\n"
                          "        X[i] = 0\n", [1, 2, 3])
    assert statistics.history[-1] == StepStats(0, 3, 1, reads=0, writes=9)


def test_a_test_has_readers_too():
    statistics = measured("def f(X):\n"
                          "    for i in range(len(X)) IN PARALLEL:\n"
                          "        if X[0] > 0:\n"
                          "            pass\n", [1, 2, 3, 4], model=Model.CREW)
    assert statistics.concurrent_reads == 4


def test_a_failed_step_is_not_measured():
    statistics = LanguageStatistics()
    with pytest.raises(AccessViolation):
        Algorithm(MAXIMUM).run([3, 9, 4, 1], observers=[statistics])
    assert len(statistics.history) == 3
    assert statistics.concurrent_reads <= 1
