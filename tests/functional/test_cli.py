"""La commande ``unipram``."""

import runpy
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
    path = tmp_path / "algorithme.pram"
    path.write_text(source, encoding="utf-8")
    return str(path)


def test_the_arrays_the_result_and_the_costs_are_printed(scan, capsys):
    assert main([scan, "[3, 9, 4, 1]", "+"]) == 0
    assert capsys.readouterr().out == (
        "Y = [3, 12, 16, 17]\nrésultat : None\ncoûts : 13 pas, travail 22, 3 PE au plus\n")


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
    assert "X[-1] est hors du tableau" in capsys.readouterr().out
    assert main([path, "['a', 'b']", "1", scan, "+"]) == 0
    assert "résultat : ab\n" in capsys.readouterr().out


def test_the_seed_chooses_the_winner(tmp_path, capsys):
    path = written(tmp_path, "def winner(X):\n    r = 0\n    for i in range(len(X)) "
                             "IN PARALLEL:\n        r = X[i]\n    return r\n")

    def shown(*options):
        assert main([path, "[3, 9, 4, 8]", "--model", "CRCW", *options]) == 0
        return capsys.readouterr().out

    assert shown("--seed", "5") == shown("--seed", "5")
    assert len({shown("--seed", str(seed)) for seed in range(20)}) > 1
    assert shown() == shown()  # sans graine, toujours le même PE


def test_the_model_and_the_writes_can_be_chosen(tmp_path, capsys):
    path = written(tmp_path, "def f(X):\n    top = 0\n    for i in range(len(X)) IN PARALLEL:\n"
                             "        top = X[i]\n    return top\n")
    assert main([path, "[3, 9, 4]"]) == 1
    assert capsys.readouterr().out == (f"{path} : EREW violé au pas 2 (ligne 4) : la variable top "
                                       "est écrite par 3 PE (0, 1, 2)\n    top = X[i]\n")
    assert main([path, "[3, 9, 4]", "--model", "CRCW", "--writes", "max"]) == 0
    assert "résultat : 9\n" in capsys.readouterr().out
    assert main([path, "[3, 9, 4]", "--model", "CRCW", "--writes", "consistant"]) == 1
    assert "mode consistant violé" in capsys.readouterr().out


def test_each_step_can_be_shown(scan, capsys):
    assert main([scan, "[3, 9]", "+", "--trace"]) == 0
    out = capsys.readouterr().out
    assert "pas 4, ligne 6, 1 PE : tmp = Y[i]\n    PE 0 : lit Y[0] = 3 ; tmp = 3\n" in out


def test_there_can_be_a_pause_after_each_step(scan, capsys, monkeypatch):
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "")
    assert main([scan, "[3, 9]", "+", "--step"]) == 0
    assert len(prompts) == capsys.readouterr().out.count(", ligne ") == 8


def test_a_syntax_error_is_printed(tmp_path, capsys):
    path = written(tmp_path, "def f(X):\n    X[0] = [1]\n")
    assert main([path, "[1]"]) == 1
    assert capsys.readouterr().out == (f"{path} : ligne 2 : « [1] » n'existe pas dans ce "
                                       "langage\n    X[0] = [1]\n")


def test_an_endless_loop_is_stopped(tmp_path, capsys):
    path = written(tmp_path, "def f(X):\n    while True:\n        X[0] = 1\n")
    assert main([path, "[1]", "--max-steps", "9"]) == 1
    assert "arrêt après 9 pas" in capsys.readouterr().out


@pytest.mark.parametrize("arguments, message", [
    (["absent.pram"], "absent.pram"),
    (["SCAN", "[1]"], "scan attend 2 argument(s)"),
    (["SCAN", "[1]", "plus"], "plus n'est ni une valeur"),
    (["SCAN", "[1", "+"], "[1 n'est ni une valeur"),
    (["SCAN", "[1]", "absent.pram"], "absent.pram : "),
    (["SCAN", "[1]", "+", "--model", "ERCW"], "invalid choice"),
])
def test_a_wrong_command_is_refused(scan, capsys, arguments, message):
    with pytest.raises(SystemExit) as stopped:
        main([scan if argument == "SCAN" else argument for argument in arguments])
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


def test_python_dash_m_unipram(scan, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["unipram", scan, "[1, 2]", "+"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("unipram", run_name="__main__")
    assert stopped.value.code == 0
    assert capsys.readouterr().out.startswith("Y = [1, 3]\n")
