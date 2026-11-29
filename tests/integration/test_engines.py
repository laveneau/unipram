"""Les moteurs donnent exactement les mêmes résultats, coûts et erreurs.

Chaque algorithme est exécuté par l'interpréteur, puis par les boucles générées : en Python
pur, sans numba, et parfois avec numba.
"""

import gc
import operator
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from unipram import (
    AccessViolation,
    Algorithm,
    ArbitraryWrite,
    ConsistentWrite,
    LanguageObserver,
    MergeWrite,
    Model,
    PramRuntimeError,
)
from unipram.language import accelerator, teams
from unipram.language.accelerator import Accelerator, Kernel, NoAccelerator, Run, compiled

BIG = 2**62


class Spy(Accelerator):
    """Compile tout ce qui peut l'être, et note ce qui l'a été."""

    def __init__(self, compiler):
        super().__init__(start=1, work=1, team=1, compiler=compiler)
        self.done = []

    def step(self, step, interpreter):
        split = super().step(step, interpreter)
        if step.team.names.parallel:
            self.done.append(split is not None)
        return split

    def turns(self, place, action):
        turns = super().turns(place, action)
        self.done.append(turns is not None)
        return turns


def unchanged(loop):
    return loop


def typed(value):
    """La valeur avec son type : 1, 1.0 et True sont différents."""
    if isinstance(value, list):
        return [typed(item) for item in value]
    return type(value), repr(value)


def outcome(algorithm, arguments, engine, **options):
    """Tout ce que l'utilisateur peut voir d'une exécution."""
    copies = [value.copy() if isinstance(value, list) else value for value in arguments]
    try:
        with warnings.catch_warnings():  # en Python pur, NumPy signale les dépassements
            warnings.simplefilter("ignore", RuntimeWarning)
            result = algorithm.run(*copies, engine=engine, **options)
    except (AccessViolation, PramRuntimeError) as error:
        return type(error), str(error), error.line, getattr(error, "culprits", None)
    arrays = {name: typed(values) for name, values in result.arrays.items()}
    return typed(result.result), arrays, str(result.costs)


def check(algorithm, *arguments, compiler=unchanged, **options):
    """Compare les deux moteurs ; retourne ce qu'on voit, et ce qui a été compilé."""
    spy = Spy(compiler)
    expected = outcome(algorithm, arguments, NoAccelerator(), **options)
    assert outcome(algorithm, arguments, spy, **options) == expected
    return expected, spy.done


def loop(*lines, header="for i in range(len(X)) in parallel:", before=(), after=()):
    """Un algorithme dont ``lines`` sont les instructions d'une boucle parallèle."""
    return Algorithm("\n".join([
        "def f(X, Y, op):", *(f"    {line}" for line in before), f"    {header}",
        *(f"        {line}" for line in lines), *(f"    {line}" for line in after)]))


# ---- calculs ---------------------------------------------------------------------------

BINARY = ["+", "-", "*", "/", "//", "%", "&", "|", "^", "<", "<=", ">", ">=", "==", "!="]
INTEGERS = [0, 1, -1, 2, -3, 7, 2**53, 2**53 + 1, BIG, -BIG, 2**63 - 1, -2**63]
REALS = [0.0, -0.0, 1.0, 0.5, -2.5, 1e300, float("inf"), float("nan"), 2.0**53]
KINDS = {"entiers": INTEGERS, "réels": REALS, "booléens": [True, False],
         "None": [None, 0, 3]}


@pytest.mark.parametrize("right", KINDS)
@pytest.mark.parametrize("left", KINDS)
@pytest.mark.parametrize("symbol", BINARY)
def test_an_operator_gives_the_same_result_or_the_same_error(symbol, left, right):
    algorithm = loop(f"t = X[i] {symbol} Y[i]", "X[i] = t")
    for a in KINDS[left]:
        for b in KINDS[right]:
            check(algorithm, [a], [b], None, model=Model.CREW)


@pytest.mark.parametrize("symbol, numbers", [
    ("**", [-1, 0, 1, 2, 62, 63]), ("<<", [-1, 0, 1, 62, 63]), (">>", [-1, 0, 1, 63, 100])])
def test_powers_and_shifts(symbol, numbers):
    algorithm = loop(f"X[i] = X[i] {symbol} Y[i]")
    for a in [*INTEGERS, True, 1.5]:
        for b in [*numbers, True, 2.0]:
            check(algorithm, [a], [b], None)


@pytest.mark.parametrize("expression", [
    "-X[i]", "~X[i]", "not X[i]", "abs(X[i])", "max(X[i], Y[i])", "min(X[i], Y[i])",
    "max(X[i], Y[i], X[i])", "max(X[i])", "abs(X[i], X[i])", "X[i] is None",
    "X[i] is not None", "i is None", "X[i] == None", "None != X[i]", "None is None",
    "X[i] and Y[i]", "X[i] or Y[i]", "X[i] and Y[i] and 5", "X[i] or None",
    "None if X[i] else None", "X[i] if Y[i] else None", "X[i] if Y[i] else 2",
    "1 if X[i] is None or X[i] > 0 else 0", "1 if None else 2",
    "1 if (X[i] if Y[i] else 2.5) else 3", "1 if X[i] and not Y[i] else 3",
    "0 <= X[i] < 3", "op(X[i], Y[i])", "len(X) + i", "len(X, Y)", "len(i)", "len(3)", "len",
    "X", "X(1)", "i[0]", "Y[X[i]]", "Z[i]", "z", "10 ** 30", "1e400", "9223372036854775808",
    "f(X)", "f",
])
@pytest.mark.parametrize("x, y", [
    ([1, 0, 2], [0, 5, 2]), ([1.5, 0.0], [2.5, 0.0]), ([True, False], [True, True]),
    ([None, 1], [2, None]), ([None, None], [1, 2]), ([-2**63, 4], [1, 1]),
    ([1, 1], [2.5, 0.0]), (["a", "b"], ["c", ""]), ([1, 2.5], [3, 4])])
def test_an_expression_gives_the_same_result_or_the_same_error(expression, x, y):
    algorithm = loop(f"t = {expression}", "X[i] = t")
    check(algorithm, x, y, operator.add, model=Model.CREW)


@pytest.mark.parametrize("function, is_compiled", [
    (operator.add, True), (max, True), (lambda a, b: a + b, True), (lambda x, y: x * y, True),
    (lambda a, b: b + a, False), (lambda a, b: a + b + 1, False), (lambda a, b=2: a, False),
    (np.add, False)])
def test_only_known_functions_are_compiled(function, is_compiled):
    _, done = check(loop("X[i] = op(X[i], Y[i])"), [1, 2], [3, 4], function)
    assert done == [is_compiled]


def test_a_function_with_its_own_constant_is_not_confused_with_another():
    offset = 3
    _, done = check(loop("X[i] = op(X[i], Y[i])"), [1], [3], lambda a, b: a + b + offset)
    assert done == [False]


# ---- mémoire ---------------------------------------------------------------------------

@pytest.mark.parametrize("lines, is_compiled", [
    (["t = X[i]", "X[i] = t"], [True] * 2),
    (["t = i", "t = 1.5", "X[i] = t"], [True] * 3),                    # t change de type
    (["if i % 2 == 0:", "    t = i", "else:", "    t = None", "X[i] = t"], [True] * 4),
    (["if i % 2 == 0:", "    t = i", "else:", "    t = 0.5", "X[i] = t"],
     [True, True, True, False]),                                      # deux types
    (["i = i + 1", "X[i - 1] = i"], [True] * 2),
    (["if i > 0:", "    i = 0.5", "X[0 if i else 1] = 7"], [True, True, False]),
    (["if i == 1:", "    X[i] = 2.5"], [True] * 2),
    (["if i == 1:", "    X[i] = None"], [True] * 2),
    (["T = array(2, i)", "X[i] = T[1]"], [False]),                    # un tableau privé
    (["for n in range(1):", "    X[i] = n"], [True]),                 # n devient privée
    (["if i == 0:", "    for n in range(1):", "        X[i] = n", "X[i] = n"],
     [True, False, False]),
    (["X[i] = n + len(X)"], [True]), (["X[i] = word"], [False]), (["X[i] = nothing"], [True]),
    (["if i == 0:", "    n = 7", "X[i] = 1"], [True] * 3),
    (["Z[i] = X[i]", "X[i] = Z[i] + 1"], [True] * 2),
    (["if i == 0:", "    Z[i] = 4", "X[i] = 2 if i else Z[i]"], [True] * 3),
])
def test_memory_is_the_same(lines, is_compiled):
    algorithm = loop(*lines, before=["n = 3", "nothing = None", "word = op", "Z = array(n)"]
                     if "word" not in "".join(lines) else ["word = Y[0]"], after=["return X"])
    _, done = check(algorithm, [5, 6, 7], ["a"], None, model=Model.CREW)
    assert done == is_compiled


@pytest.mark.parametrize("line", [
    "X[i + 1] = 1", "X[-i] = 1", "X[1.5] = 1", "X[i] = X[i + 1]", "X[i] = Z[i]", "X[i] = t",
    "X = 1", "len = 1", "n[0] = 1", "Z[i] = X[i] / (i - 1)", "X[i] = None + 1"])
def test_errors_are_the_same(line):
    (kind, message, *_), _ = check(
        loop(line, before=["n = 3", "Z = array(n)"]), [5, 6, 7], [1], None)
    assert kind is PramRuntimeError and message.startswith("ligne 5 : PE ")


def test_the_same_array_can_have_two_names():
    algorithm = Algorithm("""
def swap(A, B):
    for i in range(len(A) - 1) in parallel:
        A[i + 1] = B[i]
def f(X):
    swap(X, X)
""")
    (_, arrays, _), done = check(algorithm, [1, 2, 3])
    assert arrays == {"X": typed([1, 1, 2])} and done == [True]


def test_two_names_of_the_same_array_make_one_read_each():
    algorithm = Algorithm("""
def both(A, B):
    for i in range(2) in parallel:
        t = A[0] if i == 0 else B[0]
def f(X):
    both(X, X)
""")
    (_, message, *_), done = check(algorithm, [1, 2])
    assert "la case X[0] est lue par 2 PE (0, 1)" in message and done == []


# ---- modèles ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", [Model.EREW, Model.CREW, Model.CRCW])
@pytest.mark.parametrize("header", [
    "for i in range(len(X)) in parallel:", "for i in range(len(X) - 1, -1, -1) in parallel:",
    "for i, j in product(range(len(X)), range(2)) in parallel:"])
@pytest.mark.parametrize("line", [
    "X[i] = X[i] + X[i]", "t = X[i // 2]", "t = X[(i + 3) % 10] + X[2 * i % 10]",
    "X[i // 3] = i", "X[9 - i // 2] = X[0]", "v = i", "t = v", "v = v + i", "X[i % 4] = 1",
    "if X[i // 5]: X[i] = 1"])
def test_each_model_allows_or_refuses_the_same_accesses(line, header, model):
    algorithm = loop(line, "v = 1", "t = v", header=header, before=["v = 2"],
                     after=["return v"])
    for size in (1, 10):
        check(algorithm, list(range(size)) * (10 // size), [], None, model=model)


WRITES = {
    "arbitraire": ArbitraryWrite, "consistant": ConsistentWrite,
    "max": lambda: MergeWrite(max), "somme": lambda: MergeWrite(lambda a, b: a + b),
    "différence": lambda: MergeWrite(operator.sub), "division": lambda: MergeWrite(
        operator.truediv), "inconnue": lambda: MergeWrite(lambda a, b: 2 * a + b),
    "au hasard": lambda: ArbitraryWrite(seed=3)}


@pytest.mark.parametrize("values", [
    [3, 1, 2, 5, 5, 5], [1.5, 2.5, 0.0, 1.0, 1.0, 1.0], [True, False, True, True, True, True],
    [None, 1, 2, 3, 3, 3], [4, 4, 4, None, None, None], [BIG, BIG, 1, 1, 1, 1],
    ["a", "b", "c", "d", "d", "d"]])
@pytest.mark.parametrize("header", ["for i in range(len(X)) in parallel:",
                                    "for i in range(len(X) - 1, -1, -1) in parallel:"])
@pytest.mark.parametrize("writes", WRITES)
def test_concurrent_writes_are_the_same(writes, header, values):
    try:
        for target in ("Y[i // 3]", "v", "Y[0]", "X[i]"):
            algorithm = loop(f"{target} = X[i]", header=header, before=["v = 0"],
                             after=["return v"])
            # une politique au hasard ne doit pas être partagée : chaque moteur a la sienne
            expected = outcome(algorithm, [values, [7, 7], None], NoAccelerator(),
                               model=Model.CRCW, writes=WRITES[writes]())
            assert expected == outcome(algorithm, [values, [7, 7], None], Spy(unchanged),
                                       model=Model.CRCW, writes=WRITES[writes]())
    finally:
        gc.collect()


def test_a_refused_step_changes_nothing_and_signs_again():
    """Un pas peut échouer après avoir signé des cases : l'exécution suivante réussit."""
    algorithm = loop("X[i % len(Y)] = i")
    spy = Spy(unchanged)
    with pytest.raises(AccessViolation):
        algorithm.run([1, 2, 3], [0, 0], None, engine=spy)
    assert algorithm.run([1, 2, 3], [0] * 3, None, engine=spy).arrays["X"] == [0, 1, 2]


# ---- boucles ---------------------------------------------------------------------------

@pytest.mark.parametrize("bounds, is_compiled", [
    ("i", True), ("1, i + 1", True), ("i, 0, -1", True), ("0, 5, i + 1", True),
    ("5, i, -2", True), ("True, i", True), ("2 * i, 1", True),
    ("0, 4, i", False), ("1.5 * i", False), ("X[i]", False),
    ("4611686018427387904, 4611686018427387904 + i", False)])
def test_the_bounds_of_each_pe_are_the_same(bounds, is_compiled):
    algorithm = loop(f"for k in range({bounds}):", "    s = s * 10 + k", "X[i] = s")
    algorithm = Algorithm(algorithm.source.replace("        for k", "        s = 0\n        for k"))
    _, done = check(algorithm, [1, 1, 1, 1], [], None)
    assert done[1] is is_compiled


@pytest.mark.parametrize("size", [3, 300])
@pytest.mark.parametrize("bounds", [
    "n", "3", "0", "0, n, 2", "X[0]", "1 // 0", "9223372036854775808, 9223372036854775810"])
def test_common_bounds_are_evaluated_once(bounds, size):
    algorithm = loop(f"for k in range({bounds}):", "    X[i] = k", before=["n = 3"])
    check(algorithm, [1] * size, [], None)


def test_while_loops_wait_for_the_slowest():
    algorithm = loop("c = i", "while c > 0 and X[i] < 100:", "    X[i] = X[i] * 2",
                     "    c = c - 1")
    _, done = check(algorithm, [1, 1, 60, 1, 1], [], None)
    assert all(done)


# ---- blocs -----------------------------------------------------------------------------

@pytest.fixture
def small_blocks(monkeypatch):
    """Des blocs de 3 PE."""
    for module in (accelerator, teams):
        monkeypatch.setattr(module, "BLOCK", 3)
    monkeypatch.setattr(teams, "_FULL", np.arange(3, dtype=np.uint16))


@pytest.mark.parametrize("lines", [
    ["if X[i] % 2 == 0:", "    X[i] = i", "else:", "    t = X[i]", "    X[i] = -t"],
    ["X[0] = i"], ["t = X[i // 5]"], ["t = X[0] + X[i // 2]"], ["t = 1 // (9 - i)"],
    ["if i > 7:", "    t = 1", "if i > 6:", "    X[i] = t"],
    ["for k in range(i % 4):", "    X[i] = X[i] + k"], ["X[i // 2] = X[i] + 1"],
])
@pytest.mark.parametrize("model", [Model.EREW, Model.CREW, Model.CRCW])
@pytest.mark.parametrize("writes", [ConsistentWrite(), MergeWrite(operator.add)])
def test_blocks_do_not_change_anything(small_blocks, lines, model, writes):
    check(loop(*lines), [5, 2, 4, 4, 7, 1, 3, 8, 6, 9, 10], [], None,
          model=model, writes=writes)


def test_an_error_gives_the_first_pes_and_the_true_number(monkeypatch):
    monkeypatch.setattr(accelerator, "MAX_CULPRITS", 4)
    with pytest.raises(AccessViolation, match=r"est lue par 20 PE \(0, 1, 2, 3, \.\.\.\)"
                       ) as caught:
        loop("t = X[0]").run([1] * 20, [], None, engine=Spy(unchanged))
    assert caught.value.culprits == (0, 1, 2, 3)


# ---- le moteur lui-même ----------------------------------------------------------------

def test_small_teams_and_rare_actions_are_not_compiled():
    sizes = []

    def compiler(function):
        sizes.append(size)
        return function

    engine = Accelerator(start=60, work=20, team=4, compiler=compiler)
    algorithm = loop("X[i] = X[i] + 1")
    for size in (3, 3, 3, 3, 3, 3, 3, 10, 10, 10, 10, 10, 10, 10):
        algorithm.run([1] * size, [], None, engine=engine)
    assert sizes == [10] and engine._total == 70


def test_an_action_that_cannot_be_compiled_is_tried_only_once(monkeypatch):
    sources = []

    def kernel(action, *rest):
        sources.append(action)
        return Kernel(action, *rest)

    monkeypatch.setattr(accelerator, "Kernel", kernel)
    algorithm, spy = loop("X[i] = 2.5 if X[i] else 1"), Spy(unchanged)
    for _ in range(3):
        algorithm.run([1], [], None, engine=spy)
    assert spy.done == [False] * 3 and len(sources) == 1


def test_the_interpreter_decides_if_the_violation_is_not_found(monkeypatch):
    monkeypatch.setattr(Run, "users", lambda *_: ([], 0))
    (kind, message, _, culprits), done = check(loop("t = X[0]"), [1, 2, 3], [], None)
    assert kind is AccessViolation and culprits == (0, 1, 2) and done == [False]


def test_an_observer_sees_every_step():
    class Counter(LanguageObserver):
        steps = 0

        def step_finished(self, report):
            self.steps += 1

    counter, spy = Counter(), Spy(unchanged)
    loop("X[i] = 1", "t = i").run([1, 2], [], None, observers=[counter], engine=spy)
    assert counter.steps == 2 and spy.done == [False, False]


def test_the_compiled_code_is_kept_but_not_the_data():
    kernels = []

    def compiler(function):
        kernels.append(function)
        return function

    engine = Accelerator(start=1, work=1, team=1, compiler=compiler)
    algorithm = loop("X[i] = X[i] + 1")
    for values in ([1, 2], [3, 4, 5], [1.5]):
        algorithm.run(values, [], None, engine=engine)
    assert len(kernels) == 2  # un pour les entiers, un pour les réels
    reference = weakref.ref(algorithm.main)
    del algorithm
    gc.collect()
    assert reference() is None and not engine._kernels and not engine._work


def test_several_threads_can_use_the_same_engine():
    algorithm, engine = loop("X[i] = X[i] + 1"), Spy(unchanged)

    def run(size):
        x = [0] * size
        for _ in range(30):
            x = algorithm.run(x, [], None, engine=engine).arrays["X"]
        return x == [30] * size

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(run, range(1, 17)))


def test_numba_gives_the_same_results():
    """Quelques instructions de chaque sorte : compiler prend du temps."""
    algorithm = loop(
        "t = X[i]", "r = t / 2 if t > 2 else None", "big = (t * t - 1) // (abs(t) + 1) % 7",
        "if r is not None and r >= 1.5 or t == 1:",
        "    for k in range(1, i + 1):", "        Y[i] = max(Y[i], op(t, k) << 1)",
        "v = t ^ 1", "X[i] = X[(i + 1) % len(X)]", before=["v = 0"], after=["return v"])
    expected, done = check(algorithm, [3, 1, 4, 1, 5, 9, 2, 6], [0] * 8, operator.add,
                           compiler=compiled, model=Model.CRCW, writes=MergeWrite(operator.or_))
    assert all(done) and expected[0] == typed(15)


@pytest.mark.parametrize("symbol", ["+", "-", "*", "//", "%"])
def test_numba_refuses_integers_that_do_not_fit(symbol):
    algorithm, spy = loop(f"X[i] = X[i] {symbol} Y[i]"), Spy(compiled)
    for a in INTEGERS:
        for b in INTEGERS:
            assert (outcome(algorithm, [[a], [b], None], spy)
                    == outcome(algorithm, [[a], [b], None], NoAccelerator()))
    assert {True, False} == set(spy.done)


@pytest.mark.parametrize("line", ["X[0] = i", "t = X[0]"])
def test_numba_finds_the_same_culprits(line):
    (kind, message, *_), _ = check(loop(line), list(range(12)), [], None, compiler=compiled)
    assert kind is AccessViolation and "par 12 PE (0, 1, 2, 3, 4, 5, 6, 7, ...)" in message
