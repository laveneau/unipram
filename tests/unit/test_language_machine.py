"""L'exécution : une instruction est un pas, et chaque PE a ses variables privées."""

import numpy as np
import pytest

from unipram import (
    AccessViolation,
    Algorithm,
    ConsistentWrite,
    LanguageObserver,
    MergeWrite,
    Model,
    PramRuntimeError,
    PramSyntaxError,
    explain,
)


def body(*lines, header="def f(X):"):
    return Algorithm("\n".join([header, *("    " + line for line in lines)]))


def result_of(*lines, values=(5, 1, 2), **options):
    return body(*lines).run(list(values), **options)


# ---- calculs ---------------------------------------------------------------------------

@pytest.mark.parametrize("expression, expected", [
    ("7 + 2 * 3", 13), ("7 // 2 - 7 % 4", 0), ("7 / 2", 3.5), ("2 ** 3", 8),
    ("1 << 3 >> 1", 4), ("6 & 3 | 8 ^ 1", 11), ("-X[0]", -5), ("~0", -1), ("not X[0]", False),
    ("X[0] > X[1] >= 1", True), ("1 < 2 < 2 <= 0", False), ("1 == 1", True), ("1 != 1", False),
    ("X[1] and X[2]", 2), ("0 and X[9]", 0), ("0 or X[1]", 1), ("X[1] or X[9]", 1),
    ("X[0] if X[1] < 1 else X[2]", 2), ("3 if True else X[9]", 3), ("None is None", True),
    ("X[0] is not None", True), ("min(X[0], X[1]) + max(1, 2) + abs(-4)", 7),
    ("len(X)", 3), ("X[X[1]]", 1),
])
def test_expressions(expression, expected):
    assert result_of(f"return {expression}").result == expected


def test_a_procedure_without_return_gives_none():
    assert result_of("pass").result is None
    assert result_of("return").result is None


def test_return_stops_the_algorithm():
    assert result_of("while True:", "    X[0] = 1", "    return X").result == [1, 1, 2]


# ---- pas et coûts ----------------------------------------------------------------------

def test_each_assignment_and_each_test_is_one_step():
    costs = result_of(
        "n = len(X)",                        # 1 pas
        "for i in range(n) in parallel:",
        "    t = X[i]",                      # 1 pas, 3 PE
        "    if t > 1:",                     # 1 pas, 3 PE
        "        X[i] += 1",                 # 1 pas, 2 PE
        "    else:",
        "        X[i] = 0",                  # 1 pas, 1 PE
    ).costs
    assert (costs.steps, costs.work, costs.processors) == (5, 10, 3)
    assert str(costs) == "5 pas, travail 10, 3 PE au plus"


def test_what_is_not_an_instruction_costs_nothing():
    costs = result_of('"""Un texte."""', "pass", "t = array(len(X), 0)",
                      "for i in range(0) in parallel:", "    X[i] = 0",
                      "for k in range(2):", "    pass",
                      "return t").costs
    assert (costs.steps, costs.work, costs.processors) == (0, 0, 0)


def test_a_branch_without_pe_costs_nothing():
    outcome = result_of("for i in range(3) in parallel:", "    if X[i] > 0:", "        X[i] = 0",
                        "    else:", "        X[i] = 1")
    assert outcome.costs.steps == 2 and outcome.arrays["X"] == [0, 0, 0]


def test_both_branches_run_one_after_the_other():
    """Le PE 1 lit dans la seconde branche ce que le PE 0 a écrit dans la première."""
    outcome = result_of("for i in range(2) in parallel:", "    if i == 0:", "        X[2] = 8",
                        "    else:", "        X[0] = X[2]")
    assert outcome.arrays["X"] == [8, 1, 8]


def test_all_reads_come_before_all_writes():
    outcome = result_of("for i in range(len(X)) in parallel:", "    X[i] = X[(i + 1) % len(X)]")
    assert outcome.arrays["X"] == [1, 2, 5]


# ---- boucles ---------------------------------------------------------------------------

def test_a_pe_waits_for_the_others_in_a_while():
    outcome = result_of("for i in range(len(X)) in parallel:", "    k = i", "    while k > 0:",
                        "        X[i] += 10", "        k -= 1", "    X[i] += 100")
    assert outcome.arrays["X"] == [105, 111, 122]
    assert outcome.costs.steps == 1 + 3 + 2 * 2 + 1  # k, les tests, les deux tours, la fin


def test_each_pe_has_its_own_sequential_loop():
    outcome = result_of("for i in range(len(X)) in parallel:", "    for k in range(i):",
                        "        X[i] += k + 1")
    assert outcome.arrays["X"] == [5, 2, 5] and outcome.costs.steps == 2


@pytest.mark.parametrize("bounds, expected", [
    ("4", [0, 1, 2, 3]), ("1, 4", [1, 2, 3]), ("0, 8, 3", [0, 3, 6]), ("7, 0, -3", [7, 4, 1]),
    ("3, 3", []),
])
@pytest.mark.parametrize("parallel", ["", " IN PARALLEL"])
def test_range_has_a_start_an_excluded_end_and_a_step(bounds, expected, parallel):
    outcome = result_of(f"for i in range({bounds}){parallel}:", "    X[i] = 1", values=[0] * 8)
    assert [i for i, value in enumerate(outcome.arrays["X"]) if value] == sorted(expected)


def test_product_gives_one_pe_per_pair():
    outcome = result_of("for i, j in product(range(2), range(1, 4)) IN PARALLEL:",
                        "    X[3 * i + j - 1] = 10 * i + j", values=[0] * 6)
    assert outcome.arrays["X"] == [1, 2, 3, 11, 12, 13] and outcome.costs.processors == 6


def test_product_accepts_three_ranges():
    outcome = result_of("for i, j, k in product(range(2), range(2), range(2)) in parallel:",
                        "    X[4 * i + 2 * j + k] = 1", values=[0] * 8)
    assert outcome.arrays["X"] == [1] * 8


# ---- mémoire partagée ou privée --------------------------------------------------------

SPREAD = ("v = 0", "for i in range(1) in parallel:", "    v = X[0]",
          "for i in range(len(X)) in parallel:", "    X[i] = v")


def test_what_is_created_in_a_parallel_loop_is_private():
    outcome = result_of("for i in range(len(X)) in parallel:", "    t = X[i]", "    X[i] = t + i")
    assert outcome.arrays["X"] == [5, 2, 4]


def test_what_is_created_in_the_sequential_part_is_shared():
    with pytest.raises(AccessViolation, match=r"pas 2 \(ligne 4\) : la variable total est écrite "
                                              r"par 3 PE \(0, 1, 2\)"):
        result_of("total = 0", "for i in range(len(X)) in parallel:", "    total = X[i]")


def test_all_pes_can_read_what_the_sequential_part_wrote():
    outcome = result_of("v = 7", "for i in range(len(X)) in parallel:", "    X[i] = v")
    assert outcome.arrays["X"] == [7, 7, 7]


def test_reading_what_a_pe_wrote_is_checked():
    with pytest.raises(AccessViolation, match="la variable v est lue par 3 PE"):
        result_of(*SPREAD)
    assert result_of(*SPREAD, model=Model.CREW).arrays["X"] == [5, 5, 5]


def test_a_sequential_write_makes_a_variable_free_again():
    lines = [*SPREAD[:3], "v = v + 1", *SPREAD[3:]]
    assert result_of(*lines).arrays["X"] == [6, 6, 6]


def test_a_private_variable_hides_nothing_after_the_loop():
    outcome = result_of("i = 10", "for i in range(len(X)) in parallel:", "    X[i] = i",
                        "return i")
    assert outcome.result == 10


def test_a_private_variable_disappears_after_the_loop():
    with pytest.raises(PramRuntimeError, match="ligne 4 : t n'existe plus : créée dans une "
                                               "boucle parallèle, elle était privée"):
        result_of("for i in range(len(X)) in parallel:", "    t = X[i]", "return t")


def test_the_next_loop_does_not_see_it_either():
    loop = "for i in range(len(X)) in parallel:"
    with pytest.raises(PramRuntimeError, match="ligne 5 : PE 0 : t n'existe plus"):
        result_of(loop, "    t = X[i]", loop, "    X[i] = t")
    assert result_of(loop, "    t = 1", loop, "    t = 2", "    X[i] = t").result is None
    assert result_of(loop, "    t = 1", "t = 2", "return t").result == 2


def test_a_pe_can_have_a_private_array():
    outcome = result_of("for i in range(0, 4, 2) in parallel:", "    t = array(2)",
                        "    t[0] = X[i]", "    t[1] = X[i + 1]", "    X[i] = t[1]",
                        "    X[i + 1] = t[0]", values=[1, 2, 3, 4])
    assert outcome.arrays["X"] == [2, 1, 4, 3]


def test_a_shared_array_is_empty_until_it_is_written():
    assert repr(result_of("t = array(2)", "t[1] = 3", "return t").result) == "[?, 3]"
    with pytest.raises(PramRuntimeError, match=r"t\[0\] n'a pas encore de valeur"):
        result_of("t = array(2)", "X[0] = t[0]")


def test_bounds_and_sizes_cannot_read_the_shared_memory_in_parallel():
    for line in ("for k in range(X[0]): pass", "t = array(X[0])"):
        with pytest.raises(PramRuntimeError, match=r"PE 0 : copiez d'abord X\[0\] dans"):
            result_of("for i in range(3) in parallel:", "    " + line)


def test_bounds_can_read_the_shared_memory_in_the_sequential_part():
    outcome = result_of("for i in range(X[2]) in parallel:", "    X[i] = 0")
    assert outcome.arrays["X"] == [0, 0, 2]


# ---- erreurs ---------------------------------------------------------------------------

@pytest.mark.parametrize("line, message", [
    ("X[0] = Y", "Y n'a pas encore de valeur"),
    ("X[0] = Y[0]", r"le tableau Y n'existe pas. Pour le créer : Y = array\(taille\)"),
    ("X[0] = X", "X est un tableau, pas une valeur"),
    ("X = 3", "X est un tableau : il manque un indice"),
    ("if X == X: pass", "X est un tableau, pas une valeur"),
    ("X[0] = len", "len est une fonction, pas une valeur"),
    ("max = 3", "max est une fonction : choisissez un autre nom"),
    ("X[0] = 1 // 0", "division par zéro"),
    ("X[0] = 1 + None", "TypeError : "),
    ("X[0] = abs(X)", "abs : X est un tableau, pas une valeur"),
    ("X[0] = 1 + len(3)", "len attend un tableau"),
    ("X[0] = len(X, X)", "len attend un tableau"),
    ("X[0] = 1 + foo(2)", "foo n'est pas une fonction"),
    ("X[0] = X(2)", "X n'est pas une fonction"),
    ("foo(2)", "foo n'est pas une fonction"),
    ("min(1, 2)", "le résultat de min n'est pas utilisé"),
    ("f(X, 2)", r"f attend 1 argument\(s\), 2 reçu\(s\)"),
    ("f(X)", "f s'appelle sans fin"),
    ("X[0] = 1 + f(X)", "f est une procédure : appelez-la seule"),
    ("t = array(1.5)", r"t = array\(1.5\) : la taille est un entier"),
    ("t = array(-1)", r"t = array\(-1\) : la taille est négative"),
    ("for i in range(3 / 2): pass", r"range\(1.5\) : il faut des entiers"),
    ("for i in range(0, 4, 0): pass", r"range\(0, 4, 0\) : le pas ne peut pas être nul"),
])
def test_a_wrong_instruction_is_refused_with_its_line(line, message):
    with pytest.raises(PramRuntimeError, match=f"^ligne 2 : {message}") as caught:
        result_of(line)
    assert caught.value.line.number == 2


def test_an_error_names_the_pe():
    with pytest.raises(PramRuntimeError, match=r"^ligne 3 : PE 2 : X\[3\] est hors du tableau"):
        result_of("for i in range(len(X)) in parallel:", "    X[i] = X[i + 1]")
    with pytest.raises(PramRuntimeError, match=r"^ligne 3 : PE \(0, 1\) : division par zéro"):
        result_of("for i, j in product(range(2), range(2)) in parallel:", "    a = 1 // (1 - j)")


def test_the_operation_of_the_user_can_fail():
    def fails(a):
        raise KeyError

    def refuses(a):
        raise KeyError("raison")

    algorithm = body("X[0] = op(1)", header="def f(X, op):")
    with pytest.raises(PramRuntimeError, match="ligne 2 : KeyError$"):
        algorithm.run([1], fails)
    with pytest.raises(PramRuntimeError, match="ligne 2 : raison$"):
        algorithm.run([1], refuses)


def test_an_endless_loop_is_stopped():
    with pytest.raises(PramRuntimeError, match="arrêt après 50 pas"):
        result_of("while True:", "    X[0] = 1", max_steps=50)


def test_nothing_is_written_when_a_step_fails():
    seen = []

    class Watcher(LanguageObserver):
        def step_failed(self, report, culprits):
            seen.append((report.number, report.line.number, culprits, report.changes))

    with pytest.raises(AccessViolation):
        result_of("for i in range(2) in parallel:", "    X[i // 2] = 9", observers=[Watcher()])
    with pytest.raises(PramRuntimeError):
        result_of("X[0] = 3", "X[0] = X[7]", observers=[Watcher()])
    assert seen == [(1, 3, (0, 1), {}), (2, 3, (0,), {})]


def test_an_observer_can_ignore_every_event():
    observer = LanguageObserver()
    assert result_of("X[0] = 1", observers=[observer]).arrays["X"] == [1, 1, 2]
    with pytest.raises(PramRuntimeError):
        result_of("X[9] = 1", observers=[observer])


def test_pairs_of_pes_are_named_in_a_violation():
    with pytest.raises(AccessViolation, match=r"la case X\[0\] est lue par 2 PE "
                                              r"\(\(0, 0\), \(0, 1\)\)"):
        result_of("for i, j in product(range(1), range(2)) in parallel:", "    a = X[0]")


def test_the_write_policy_is_used():
    lines = ("total = 0", "for i in range(len(X)) in parallel:", "    total = X[i]",
             "return total")
    assert result_of(*lines, model=Model.CRCW).result == 5
    with pytest.raises(AccessViolation, match="mode consistant violé"):
        result_of(*lines, model=Model.CRCW, writes=ConsistentWrite())


# ---- procédures et arguments -----------------------------------------------------------

def test_a_procedure_changes_the_arrays_it_receives():
    algorithm = Algorithm("""
def main(X):
    last = shift(X, 1)
    shift(X, last)
    return last

def shift(T, value):
    for i in range(len(T)) in parallel:
        T[i] += value
    return T[len(T) - 1]
""")
    assert algorithm.main.name == "shift"  # la dernière
    main = Algorithm(algorithm.source + "\ndef run(X):\n    last = main(X)\n    return last\n")
    outcome = main.run([1, 2])
    assert outcome.arrays["X"] == [5, 6] and outcome.result == 3


def test_a_procedure_can_call_itself():
    source = """
def fill(X, n):
    if n > 0:
        X[n - 1] = n
        fill(X, n - 1)
"""
    assert Algorithm(source).run([0] * 40, 40).arrays["X"] == list(range(1, 41))


def test_a_value_received_by_a_procedure_is_shared():
    algorithm = Algorithm("""
def g(X, v):
    for i in range(1) in parallel:
        v = X[0]
    X[1] = v

def f(X):
    g(X, 7)
""")
    assert algorithm.run([5, 1]).arrays["X"] == [5, 5]


def test_a_procedure_can_return_an_array_or_fill_a_cell():
    source = """
def build(n):
    t = array(n, 4)
    return t

def total(T):
    return T[0] + T[1]

def f(X):
    t = build(2)
    t[0] = 1
    X[0] = total(t)
    return t
"""
    outcome = Algorithm(source).run([0])
    assert outcome.arrays["X"] == [5] and outcome.result == [1, 4]
    with pytest.raises(PramRuntimeError, match="ligne 7 : t est un tableau : une case ne peut"):
        Algorithm(source.replace("\n    t = build(2)", "\n    X[0] = build(2)")
                  .replace("def total(T):\n    return T[0] + T[1]\n\n", "")).run([0])


def test_a_pe_cannot_call_a_procedure():
    with pytest.raises(PramRuntimeError, match="ligne 3 : f est une procédure : un PE ne peut"):
        result_of("for i in range(2) in parallel:", "    f(X)")


def test_a_pe_can_call_an_operation():
    algorithm = body("for i in range(len(X)) in parallel:", "    X[i] = op(X[i], 1)",
                     header="def f(X, op):")
    assert algorithm.run([1, 2], lambda a, b: a + b).arrays["X"] == [2, 3]


def test_an_algorithm_can_be_given_to_another():
    double = body("for i in range(len(T)) in parallel:", "    T[i] *= 2", header="def double(T):")
    twice = body("step(X)", "step(X)", header="def twice(X, step):")
    assert twice.run([1, 2], double).arrays["X"] == [4, 8]


@pytest.mark.parametrize("values", [[1, 2], (1, 2), np.array([1, 2])])
def test_lists_tuples_and_numpy_arrays_become_shared_arrays(values):
    outcome = body("X[0] = X[0] * 2 ** 70", header="def f(X):").run(values)
    assert outcome.arrays["X"] == [2 ** 70, 2]  # des entiers Python : pas de débordement
    assert list(values) == [1, 2]  # les données de départ ne changent pas


def test_a_numpy_number_becomes_a_number():
    assert type(body("return v", header="def f(v):").run(np.int32(3)).result) is int


def test_the_number_of_arguments_is_checked():
    with pytest.raises(TypeError, match=r"f attend 2 argument\(s\) \(X, op\), 1 reçu\(s\)"):
        body("pass", header="def f(X, op):").run([1])


def test_an_algorithm_is_read_from_a_file(tmp_path):
    path = tmp_path / "été.pram"
    path.write_text("# été\ndef f(X):\n    return len(X)\n", encoding="utf-8")
    assert Algorithm.read(path).run([1, 2]).result == 2
    assert Algorithm.read(str(path)).source.startswith("# été")


@pytest.mark.parametrize("lines, empty", [
    (["pass"], True), (['"""À écrire."""', "# rien", "pass"], True),
    (["return"], False), (["pass", "X[0] = 1"], False),
])
def test_an_algorithm_to_write_is_empty(lines, empty):
    assert body(*lines).is_empty is empty


def test_explain_shows_the_wrong_line():
    source = "def f(X):\n    for i in range(2) in parallel:\n        X[0] = i\n"
    with pytest.raises(AccessViolation) as caught:
        Algorithm(source).run([1])
    assert explain(caught.value).endswith(" (0, 1)\n    X[0] = i")
    assert explain(AccessViolation("violation")) == "violation"


def test_an_error_shows_the_line_of_the_called_algorithm():
    called = Algorithm("# une ligne de plus\n\n\ndef g(X):\n    X[5] = 1\n")
    with pytest.raises(PramRuntimeError) as caught:
        Algorithm("def f(X, g):\n    g(X)\n").run([1], called)
    assert explain(caught.value).startswith("ligne 5 : ")
    assert explain(caught.value).endswith("\n    X[5] = 1")


def test_explain_accepts_a_line_that_does_not_exist():
    with pytest.raises(PramSyntaxError) as caught:
        Algorithm("")
    assert explain(caught.value) == "ligne 1 : il n'y a aucun algorithme : def nom(paramètres):"


def test_an_algorithm_can_be_run_twice():
    algorithm = body("t = 1", "X[0] += t", "return t")
    assert [algorithm.run([1]).arrays["X"], algorithm.run([5]).arrays["X"]] == [[2], [6]]


def test_a_failed_merge_gives_its_line():
    with pytest.raises(PramRuntimeError,
                       match="^ligne 3 : écritures concurrentes : TypeError") as caught:
        result_of("for i in range(len(X)) in parallel:", "    X[0] = None if i == 1 else i",
                  model=Model.CRCW, writes=MergeWrite(max))
    assert caught.value.line.number == 3
