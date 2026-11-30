"""The ``unipram`` command."""

import errno
import io
import os
import runpy
import subprocess
import sys

import pytest

from unipram.cli import main

SCAN = """\
def scan(Y, op):
    n = len(Y)
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            tmp = Y[i]
            tmp = op(tmp, Y[i + jump])
            Y[i + jump] = tmp
        jump *= 2
"""


@pytest.fixture
def scan(tmp_path):
    path = tmp_path / "scan.pram"
    path.write_text(SCAN, encoding="utf-8")
    return str(path)


def written(tmp_path, source):
    path = tmp_path / "algorithm.pram"
    path.write_text(source, encoding="utf-8")
    return str(path)


def test_the_arrays_the_result_and_the_costs_are_printed(scan, capsys):
    assert main([scan, "[3, 9, 4, 1]", "+"]) == 0
    assert capsys.readouterr().out == (
        "Y = [3, 12, 16, 17]\nresult: None\ncosts: 13 steps, work 22, at most 3 PEs\n")


def test_the_concurrency_is_printed_on_demand(scan, capsys):
    assert main([scan, "[3, 9, 4, 1]", "+", "--stats"]) == 0
    assert capsys.readouterr().out.endswith(
        "costs: 13 steps, work 22, at most 3 PEs\n"
        "concurrency: at most 1 reader and 1 writer of one cell: EREW is enough\n")


def test_the_concurrency_is_printed_after_the_trace(scan, capsys):
    assert main([scan, "[3, 9]", "+", "--trace", "--stats"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("step 1")
    assert lines[-1].startswith("concurrency: ")


@pytest.mark.parametrize("operation, expected", [
    ("max", "[3, 9, 9]"), ("min", "[3, 3, 3]"), ("*", "[3, 27, 108]"), ("&", "[3, 1, 0]"),
    ("|", "[3, 11, 15]"), ("^", "[3, 10, 14]"),
])
def test_each_operation_has_a_name(scan, capsys, operation, expected):
    main([scan, "[3, 9, 4]", operation])
    assert capsys.readouterr().out.startswith(f"Y = {expected}\n")


def test_another_file_can_be_an_argument(scan, tmp_path, capsys):
    path = written(tmp_path, "def f(X, n, scan, op):\n    scan(X, op)\n    return X[n]\n")
    assert main([path, "[1, 2, 3]", "-1", scan, "+"]) == 1
    assert "X[-1] is out of bounds" in capsys.readouterr().out
    assert main([path, "['a', 'b']", "1", scan, "+"]) == 0
    assert "result: ab\n" in capsys.readouterr().out


def test_the_seed_chooses_the_winner(tmp_path, capsys):
    path = written(tmp_path, "def winner(X):\n    r = 0\n    for i in range(len(X)) "
                             "IN PARALLEL:\n        r = X[i]\n    return r\n")

    def shown(*options):
        assert main([path, "[3, 9, 4, 8]", "--model", "CRCW", *options]) == 0
        return capsys.readouterr().out

    assert shown("--seed", "5") == shown("--seed", "5")
    assert len({shown("--seed", str(seed)) for seed in range(20)}) > 1
    assert shown() == shown()  # without a seed, always the same PE


def test_the_model_and_the_writes_can_be_chosen(tmp_path, capsys):
    path = written(tmp_path, "def f(X):\n    top = 0\n    for i in range(len(X)) IN PARALLEL:\n"
                             "        top = X[i]\n    return top\n")
    assert main([path, "[3, 9, 4]"]) == 1
    assert capsys.readouterr().out == (f"{path}: EREW violated at step 2 (line 4): variable top "
                                       "is written by 3 PEs (0, 1, 2)\n    top = X[i]\n")
    assert main([path, "[3, 9, 4]", "--model", "CRCW", "--writes", "max"]) == 0
    assert "result: 9\n" in capsys.readouterr().out
    assert main([path, "[3, 9, 4]", "--model", "CRCW", "--writes", "consistent"]) == 1
    assert "consistent mode violated" in capsys.readouterr().out


def test_each_step_can_be_shown(scan, capsys):
    assert main([scan, "[3, 9]", "+", "--trace"]) == 0
    out = capsys.readouterr().out
    assert "step 4, line 6, 1 PE: tmp = Y[i]\n    PE 0: reads Y[0] = 3; tmp = 3\n" in out


def test_there_can_be_a_pause_after_each_step(scan, capsys, monkeypatch):
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "")
    assert main([scan, "[3, 9]", "+", "--step"]) == 0
    assert len(prompts) == capsys.readouterr().out.count(", line ") == 8


def test_a_syntax_error_is_printed(tmp_path, capsys):
    path = written(tmp_path, "def f(X):\n    X[0] = [1]\n")
    assert main([path, "[1]"]) == 1
    assert capsys.readouterr().out == (f'{path}: line 2: "[1]" does not exist in this '
                                       "language\n    X[0] = [1]\n")


def test_an_endless_loop_is_stopped(tmp_path, capsys):
    path = written(tmp_path, "def f(X):\n    while True:\n        X[0] = 1\n")
    assert main([path, "[1]", "--max-steps", "9"]) == 1
    assert "stopped after 9 steps" in capsys.readouterr().out


@pytest.mark.parametrize("arguments, message", [
    (["absent.pram"], "absent.pram"),
    (["SCAN", "[1]"], "scan expects 2 argument(s)"),
    (["SCAN", "[1]", "plus"], "plus is not a value"),
    (["SCAN", "[1", "+"], "[1 is not a value"),
    (["SCAN", "(" * 5000, "+"], "is not a value"),
    (["SCAN", f"({'-' * 5000}1)", "+"], "is not a value"),
    (["SCAN", f"[0x{'f' * 6000}]", "+"], "Y: this integer is too large"),
    (["SCAN", "[1]", "absent.pram"], "absent.pram: "),
    (["SCAN", "[1]", "+", "--model", "ERCW"], "invalid choice"),
])
def test_a_wrong_command_is_refused(scan, capsys, arguments, message):
    with pytest.raises(SystemExit) as stopped:
        main([scan if argument == "SCAN" else argument for argument in arguments])
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-5", "many"])
def test_the_number_of_steps_must_be_positive(scan, capsys, value):
    with pytest.raises(SystemExit) as caught:
        main([scan, "[1]", "+", "--max-steps", value])
    assert caught.value.code == 2
    assert f"{value} is not a positive integer" in capsys.readouterr().err


def test_a_matrix_is_refused(scan, capsys):
    with pytest.raises(SystemExit) as caught:
        main([scan, "[[1, 2], [3, 4]]", "+"])
    assert caught.value.code == 2
    assert "Y: an array must have only one dimension" in capsys.readouterr().err


def test_ctrl_c_stops_the_algorithm(scan, capsys, monkeypatch):
    def interrupted(*arguments, **options):
        raise KeyboardInterrupt

    monkeypatch.setattr("unipram.cli.Algorithm.run", interrupted)
    assert main([scan, "[1]", "+"]) == 130
    assert capsys.readouterr().err == "interrupted\n"


def test_the_reader_of_the_output_can_stop_first(tmp_path):
    """As in ``unipram file.pram "[0]" --trace | head``."""
    path = written(tmp_path, "def f(X):\n    for k in range(5000):\n        X[0] = k\n")
    command = [sys.executable, "-m", "unipram", path, "[0]", "--trace"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdout.readline().startswith(b"step 1")
        process.stdout.close()
        assert process.stderr.read() == b""
    assert process.returncode == 1


def test_an_output_that_nobody_reads_is_not_an_error(scan, capsys, monkeypatch):
    reader, writer = os.pipe()
    os.close(reader)
    with open(writer, "w") as closed:
        monkeypatch.setattr("sys.stdout", closed)
        assert main([scan, "[1]", "+"]) == 1
    assert capsys.readouterr().err == ""


def test_an_output_that_cannot_be_written_is_an_error(scan, capsys, monkeypatch):
    def full(*arguments, **options):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("unipram.cli.Algorithm.run", full)
    with open(os.devnull, "w") as output:
        monkeypatch.setattr("sys.stdout", output)
        assert main([scan, "[1]", "+"]) == 1
    assert "No space left on device" in capsys.readouterr().err


def test_the_output_can_be_a_text(scan, monkeypatch):
    monkeypatch.setattr("sys.stdout", io.StringIO())
    assert main([scan, "[1, 2]", "+"]) == 0
    assert sys.stdout.getvalue().startswith("Y = [1, 3]\n")


def test_the_output_accepts_all_the_characters(tmp_path):
    """A redirected output does not always use UTF-8, for example on Windows."""
    path = written(tmp_path, "def f(X):\n    X[0] = X[5]  # x \u2264 5\n")
    finished = subprocess.run(
        [sys.executable, "-m", "unipram", path, "[1]"], capture_output=True, text=True,
        env={**os.environ, "PYTHONIOENCODING": "ascii"}, check=False)
    assert (finished.returncode, finished.stderr) == (1, "")
    assert finished.stdout.endswith("# x \\u2264 5\n")


def test_python_dash_m_unipram(scan, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["unipram", scan, "[1, 2]", "+"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("unipram", run_name="__main__")
    assert stopped.value.code == 0
    assert capsys.readouterr().out.startswith("Y = [1, 3]\n")
