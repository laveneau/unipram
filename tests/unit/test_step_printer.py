"""Le suivi pas à pas d'un algorithme."""

import pytest

from unipram import AccessViolation, Algorithm, PramRuntimeError, StepPrinter


def shown(source, *arguments, **options):
    """Les lignes affichées, et l'erreur s'il y en a une."""
    lines = []
    algorithm = Algorithm(source)
    printer = StepPrinter(lines.append, **options)
    try:
        algorithm.run(*arguments, observers=[printer])
    except (AccessViolation, PramRuntimeError) as error:
        lines.append(str(error))
    return [line.strip() for line in lines]


def test_each_step_shows_its_line_its_accesses_and_the_shared_arrays():
    source = """\
def f(X):
    n = len(X) - 1
    for i in range(n) IN PARALLEL:
        t = X[i]
        if t > 1:
            X[i] = t / 3
"""
    assert shown(source, [1, 2, 3]) == [
        "pas 1, ligne 2, séquentiel : n = len(X) - 1",
        "écrit n = 2",
        "pas 2, ligne 4, 2 PE : t = X[i]",
        "PE 0 : lit X[0] = 1 ; t = 1",
        "PE 1 : lit X[1] = 2 ; t = 2",
        "case |   0   1   2",
        "X    |  1   2   3",
        "pas 3, ligne 5, 2 PE : if t > 1:",
        "PE 0 : réponse : non",
        "PE 1 : réponse : oui",
        "pas 4, ligne 6, 1 PE : X[i] = t / 3",
        "PE 1 : écrit X[1] = 0.6667",
        "case    |   0        1   2",
        "X avant |  1        2   3",
        "X après |  1  [0.6667]  3",
    ]


def test_private_arrays_are_not_shown_as_tables():
    source = ("def f(X):\n    for i in range(1) IN PARALLEL:\n"
              "        t = array(1)\n        t[0] = 5\n")
    assert shown(source, [1]) == ["pas 1, ligne 4, 1 PE : t[0] = 5", "PE 0 : t[0] = 5"]


def test_a_violation_shows_the_culprits_and_the_memory_before_the_step():
    source = "def f(X):\n    for i in range(20) IN PARALLEL:\n        X[i // 12] = i\n"
    lines = shown(source, [0, 0])
    assert lines[0] == "pas 1, ligne 3, 20 PE : X[i // 12] = i  <- ERREUR pendant ce pas"
    assert lines[1:9] == [*(f"PE {pe} : écrit X[0] = {pe}" for pe in range(7)), "..."]
    assert lines[9:12] == ["PE 11 : écrit X[0] = 11", "case |   0   1", "X    |  0   0"]
    assert lines[12].startswith("EREW violé au pas 1 (ligne 3)")


def test_an_error_shows_the_pe_and_what_it_read():
    source = ("def f(X):\n    X[0] = 3\n    for i in range(2) IN PARALLEL:\n"
              "        X[i] = X[i + 1]\n")
    assert shown(source, [0, 1])[-5:] == [
        "pas 2, ligne 4, 2 PE : X[i] = X[i + 1]  <- ERREUR pendant ce pas",
        "PE 1 : aucun accès à la mémoire partagée",
        "case |   0   1",
        "X    |  3   1",
        "ligne 4 : PE 1 : X[2] est hors du tableau (taille 2)",
    ]


def test_a_step_shows_the_line_of_the_called_algorithm():
    called = Algorithm("# une ligne de plus\n\n\ndef g(X):\n    X[0] = 1\n")
    lines = []
    Algorithm("def f(X, g):\n    g(X)\n").run([0], called,
                                             observers=[StepPrinter(lines.append)])
    assert lines[0] == "pas 1, ligne 5, séquentiel : X[0] = 1"


def test_an_error_before_a_step_is_shown_too():
    source = "def f(X):\n    X[0] = 3\n    for k in range(1 / 2):\n        pass\n"
    assert shown(source, [0])[-3:-1] == [
        "pas 2, ligne 3, séquentiel : for k in range(1 / 2):  <- ERREUR pendant ce pas",
        "aucun accès à la mémoire partagée"]


THREE_STEPS = "def f(X):\n    X[0] = 1\n    X[0] = 2\n    X[0] = 3\n"


@pytest.mark.parametrize("answers, pauses", [([True, True, True], 3), ([True, False], 2)])
def test_there_is_a_pause_after_each_step_until_the_answer_is_no(answers, pauses):
    asked = []

    def pause():
        asked.append(None)
        return answers[len(asked) - 1]

    assert sum(line.startswith("pas") for line in shown(THREE_STEPS, [0], pause=pause)) == 3
    assert len(asked) == pauses


def test_large_arrays_are_shortened():
    source = "def f(X):\n    for i in range(len(X)) IN PARALLEL:\n        X[i] = 1\n"
    lines = shown(source, [0] * 1000, max_cells=4, max_pe=2)
    assert lines[1:4] == ["PE 0 : écrit X[0] = 1", "...", "PE 999 : écrit X[999] = 1"]
    assert lines[-1] == "(997 autres cases modifiées)"
