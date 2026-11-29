"""L'affichage des pas."""

import numpy as np
import pytest

from unipram import (
    ConsistentWrite, Model, SimulatedPRAM, TraceRecorder, TraceView, wait_for_enter)
from unipram.trace import NoTrace


def shift(pe, x, y):
    y[pe] = x[pe + 1]


def same_cell(pe, x, y):
    y[pe] = x[0]


def failing(pe, x, y):
    if pe == 1:
        raise ValueError("panne")


def many_reads(pe, x, y):
    for k in range(x.size):
        y[pe] = x[k]


def traced(step, size=4, processors=None, dtype=np.int64):
    trace = TraceRecorder()
    machine = SimulatedPRAM(Model.EREW, ConsistentWrite(), [trace])
    x = machine.array(np.arange(10, 10 + size, dtype=dtype), name="X")
    y = machine.zeros(size, dtype, name="Y")
    try:
        machine.parallel_for(size if processors is None else processors, step, x, y)
    except Exception:
        pass  # la trace montre l'erreur
    return trace


def shown(trace, **options):
    lines = []
    TraceView(lines.append, **options).show(trace.records)
    return [line.strip() for line in lines]


def test_a_step_shows_accesses_and_arrays():
    assert shown(traced(shift, processors=3)) == [
        "pas 1 : shift, 3 PE",
        "PE 0 : lit X[1] = 11 ; écrit Y[0] = 11",
        "PE 1 : lit X[2] = 12 ; écrit Y[1] = 12",
        "PE 2 : lit X[3] = 13 ; écrit Y[2] = 13",
        "case |    0    1    2    3",
        "X    |  10   11   12   13",
        "case    |    0    1    2   3",
        "Y avant |   0    0    0   0",
        "Y après | [11] [12] [13]  0",
    ]


def test_large_data_are_shortened():
    lines = shown(traced(shift, size=1000, processors=999))
    assert len(lines) < 20 and max(map(len, lines)) < 140
    assert "..." in lines and any(line.startswith("PE 998 :") for line in lines)
    assert not any(line.startswith("PE 500 :") for line in lines)
    assert any(".." in line and line.startswith("Y après") for line in lines)
    assert any(line.endswith("autres cases modifiées)") for line in lines)


def test_a_failed_step_shows_its_culprits_and_no_new_value():
    lines = shown(traced(same_cell, size=20))
    assert lines[0].endswith("ERREUR pendant ce pas")
    assert lines[8].startswith("PE 7 :") and lines[9] == "..."
    assert not any("après" in line for line in lines)


def test_an_error_before_any_access():
    assert shown(traced(failing)) == ["pas 1 : failing, 4 PE  <- ERREUR pendant ce pas",
                                      "PE 1 : aucun accès à la mémoire"]


def test_many_accesses_of_one_processor_are_shortened():
    line = shown(traced(many_reads, size=20, processors=1))[1]
    assert line.count("X[") == 8 and ", ... ;" in line


def test_real_numbers_are_rounded():
    trace = TraceRecorder()
    machine = SimulatedPRAM(Model.EREW, observers=[trace])
    x, y = machine.array([1 / 3, 2 / 3]), machine.array([0.0, 0.0])
    machine.parallel_for(1, shift, x, y)
    assert "0.6667" in "\n".join(shown(trace)) and "0.66667" not in "\n".join(shown(trace))


def test_arrays_with_the_same_name_stay_distinct():
    trace = TraceRecorder()
    machine = SimulatedPRAM(Model.EREW, observers=[trace])
    arrays = [machine.array([1, 2], name="A") for _ in range(3)]
    machine.parallel_for(1, shift, *arrays[:2])
    assert set(trace.records[0].before) == {"A", "A#2", "A#3"}
    assert {array.name for array in arrays} == {"A"}  # la machine n'est pas modifiée
    assert "PE 0 : lit A[1] = 2 ; écrit A#2[0] = 2" in shown(trace)


@pytest.mark.parametrize("answers, pauses", [([True] * 4, 4), ([True, False], 2)])
def test_pause_after_each_step_except_the_last_until_the_user_stops(answers, pauses):
    trace = TraceRecorder()
    machine = SimulatedPRAM(Model.EREW, observers=[trace])
    x, y = machine.array([1, 2, 3]), machine.zeros(3)
    for _ in range(5):
        machine.parallel_for(2, shift, x, y)
    remaining = list(answers)
    lines = shown(trace, pause=lambda: remaining.pop(0))
    assert sum(line.startswith("pas ") for line in lines) == 5
    assert len(answers) - len(remaining) == pauses


def test_no_trace_shows_nothing(capsys):
    NoTrace().show(traced(shift, processors=3).records)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("answer, expected", [("", True), ("q", False), (" Q ", False)])
def test_wait_for_enter(monkeypatch, answer, expected):
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    assert wait_for_enter() is expected


def test_wait_for_enter_without_keyboard(monkeypatch):
    def closed(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)
    assert wait_for_enter() is False
