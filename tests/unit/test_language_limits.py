"""Mistakes that could block the computer, fill its memory, or stop Python itself."""

import sys

import numpy as np
import pytest

from unipram import Algorithm, MergeWrite, Model, PramRuntimeError, PramSyntaxError
from unipram.language.accelerator import Accelerator, NoAccelerator
from unipram.language.parser import MAX_BLOCKS, MAX_NESTING
from unipram.language.runtime import MAX_DEPTH, MAX_PROCESSORS
from unipram.language.values import MAX_BITS, MAX_CELLS, MAX_TEXT

PARALLEL = "def f(X):\n    for i in range(len(X)) IN PARALLEL:\n        "


def value_of(expression):
    return Algorithm(f"def f():\n    x = {expression}\n    return x").run().result


# ---- large integers ---------------------------------------------------------------------

@pytest.mark.parametrize("expression", [
    "9 ** 9 ** 9", "(-9) ** 9 ** 9", "1 << 10 ** 20", "-1 << 10 ** 20", "2 ** 10000",
    "3 ** 9999", "1 << 10000",
])
def test_an_integer_that_is_too_large_is_refused_at_once(expression):
    with pytest.raises(PramRuntimeError, match="line 2: this integer is too large"):
        value_of(expression)


@pytest.mark.parametrize("expression, expected", [
    ("2 ** 9999", 2 ** 9999), ("1 << 9999", 2 ** 9999), ("-2 ** 9999", -2 ** 9999),
    ("1 ** 10 ** 20", 1), ("(-1) ** 10 ** 20", 1), ("0 ** 10 ** 20", 0), ("0 << 10 ** 20", 0),
    ("8 >> 10 ** 20", 0), ("True << 3", 8), ("2 ** -1", 0.5), ("4 ** 0.5", 2.0),
    ("2.0 ** 3", 8.0),
])
def test_the_other_powers_and_shifts_are_those_of_python(expression, expected):
    result = value_of(expression)
    assert result == expected and type(result) is type(expected)


@pytest.mark.parametrize("line", ["T = array(x * x)", "T = array(1, x * x)", "X[x * x] = 1",
                                  "X[x] = x * x", "for i in range(x * x):"])
def test_an_integer_that_is_too_large_is_refused_everywhere(line):
    body = line + ("\n        pass" if line.endswith(":") else "")
    with pytest.raises(PramRuntimeError, match="line 2: this integer is too large"):
        Algorithm(f"def f(X, x):\n    {body}").run([0], 2 ** 9000)


def test_an_integer_that_is_too_large_is_refused_in_the_text():
    with pytest.raises(PramSyntaxError, match="line 3: this integer is too large"):
        Algorithm(f"def f(X):\n    X[0] = 1\n    X[0] = [0x{'f' * 6000}]")


@pytest.mark.parametrize("value", [
    1 << MAX_BITS, [1, -1 << MAX_BITS], (1 << MAX_BITS,), np.array([1 << MAX_BITS]),
    np.array(1 << MAX_BITS), "a" * (MAX_TEXT + 1), ["a" * (MAX_TEXT + 1)],
])
def test_an_argument_that_is_too_large_is_refused(value):
    with pytest.raises(ValueError, match="^X: this (integer|text) is too"):
        Algorithm("def f(X):\n    pass").run(value)


@pytest.mark.parametrize("value", ["ab", ("a", "b")])
def test_a_text_that_doubles_at_each_turn_is_stopped(value):
    with pytest.raises(PramRuntimeError, match="line 3: this text is too long .* too many times"):
        Algorithm("def f(X):\n    while True:\n        X[0] += X[0]").run([value])


@pytest.mark.parametrize("expression", ["2.0 ** 5000", "(1 << 5000) / 3", "(1 << 5000) * 1.0"])
def test_a_real_number_that_is_too_large_gives_a_clear_error(expression):
    with pytest.raises(PramRuntimeError, match="line 2: this number is too large"):
        value_of(expression)


@pytest.mark.parametrize("function, expected", [
    (np.add, 3), (lambda a, b: np.float64(a), 1.0), (np.less, True)])
def test_the_numbers_of_numpy_become_those_of_python(function, expected):
    outcome = Algorithm("def f(X, op):\n    X[0] = op(X[0], X[1])").run([1, 2], function)
    value = outcome.arrays["X"][0]
    assert value == expected and type(value) is type(expected)


def test_a_merge_gives_the_numbers_of_python():
    outcome = Algorithm(PARALLEL + "X[0] = i + 1").run(
        [0, 0], model=Model.CRCW, writes=MergeWrite(np.add))
    assert type(outcome.arrays["X"][0]) is int


def test_the_largest_integer_can_be_displayed():
    assert str(2 ** MAX_BITS)  # Python refuses to display more than 4300 digits


@pytest.mark.parametrize("line", ["x *= x", "x **= x", "x += x", "x = x - x * x"])
def test_an_integer_that_grows_at_each_turn_is_stopped(line):
    algorithm = Algorithm(f"def f(x):\n    while True:\n        {line}")
    with pytest.raises(PramRuntimeError, match="line 3: this integer is too large"):
        algorithm.run(3)


def test_a_result_that_is_not_written_is_checked_too():
    with pytest.raises(PramRuntimeError, match="line 2: this integer is too large"):
        Algorithm("def f(x, op):\n    return op(x, x)").run(2 ** 6000, lambda a, b: a * b)


def test_a_merge_that_is_too_large_is_refused():
    algorithm = Algorithm("def f(X):\n    r = 0\n    for i in range(len(X)) IN PARALLEL:\n"
                          "        r = X[i]")
    with pytest.raises(PramRuntimeError, match="line 4: concurrent writes: this integer is"):
        algorithm.run([2 ** 6000, 2 ** 6000], model=Model.CRCW,
                      writes=MergeWrite(lambda a, b: a * b))


def test_a_power_that_is_not_a_real_number_is_refused():
    with pytest.raises(PramRuntimeError, match="not a real number"):
        value_of("(-8) ** 0.5")


def test_invert_is_not_used_for_a_test():
    with pytest.raises(PramRuntimeError, match="PE 0: .* write not"):
        Algorithm(PARALLEL + "X[i] = ~(X[i] > 0)").run([1])


# ---- too many PEs, turns or calls -------------------------------------------------------

@pytest.mark.parametrize("loop", [
    "for i in range(10 ** 12)", "for i in range(10 ** 30)", "for i in range(0, -10 ** 30, -1)",
    "for i, j in product(range(10 ** 6), range(10 ** 6))",
    f"for i in range({MAX_PROCESSORS + 1})",
])
def test_too_many_pes_are_refused(loop):
    with pytest.raises(PramRuntimeError, match="line 2: too many PEs"):
        Algorithm(f"def f():\n    {loop} IN PARALLEL:\n        x = 1").run()


def test_the_largest_number_of_pes_is_accepted():
    source = f"def f():\n    for i in range({MAX_PROCESSORS}) IN PARALLEL:\n        pass"
    assert Algorithm(source).run().costs.steps == 0
    assert MAX_PROCESSORS >= 1 << 30


def test_without_pes_the_other_range_can_be_large():
    source = ("def f():\n    for i, j in product(range(0), range(10 ** 30)) IN PARALLEL:\n"
              "        x = 1")
    assert Algorithm(source).run().costs.steps == 0


@pytest.mark.parametrize("lines", [
    ["for k in range(10 ** 12):", "    pass"],
    ["for k in range(10 ** 30):", "    pass"],
    ["for k in range(10 ** 12):", "    for i in range(0) IN PARALLEL:", "        pass"],
    ["for i in range(2) IN PARALLEL:", "    for k in range(10 ** 12):", "        pass"],
    ["for i in range(2) IN PARALLEL:", "    for k in range(i * 10 ** 30):", "        pass"],
    ["for i in range(300) IN PARALLEL:", "    for k in range(10 ** 12):", "        pass"],
])
def test_a_for_loop_that_does_nothing_for_too_long_is_stopped(lines):
    algorithm = Algorithm("\n".join(["def f():", *(f"    {line}" for line in lines)]))
    with pytest.raises(PramRuntimeError, match="stopped after 100 turns without any step"):
        algorithm.run(max_steps=100)


def test_the_turns_with_steps_are_not_limited():
    source = ("def f():\n    x = 0\n    for k in range(30):\n        for j in range(k % 2):\n"
              "            x += 1\n    return x")
    outcome = Algorithm(source).run(max_steps=16)
    assert (outcome.result, outcome.costs.steps) == (15, 16)


@pytest.mark.parametrize("max_steps", [0, -5])
def test_max_steps_must_be_positive(max_steps):
    with pytest.raises(ValueError, match="max_steps must be at least 1"):
        Algorithm("def f():\n    x = 1").run(max_steps=max_steps)


@pytest.mark.parametrize("levels", [1, 8, 30, 90])
def test_too_many_nested_calls_give_a_clear_error(levels):
    lines = ["def f(n):"]
    lines += [f"{' ' * (k + 1)}if n >= 0:" for k in range(levels)]
    lines += [f"{' ' * (levels + 1)}f(n + 1)"]
    with pytest.raises(PramRuntimeError, match="nested calls") as caught:
        Algorithm("\n".join(lines)).run(0)
    assert "RecursionError" not in str(caught.value)


def test_the_nested_calls_allowed_do_not_depend_on_ordinary_blocks():
    source = ("def f(n):\n    if n > 0:\n        while n > 0:\n            f(n - 1)\n"
              "            n = 0")
    assert Algorithm(source).run(MAX_DEPTH).costs.steps > MAX_DEPTH


def test_an_operation_that_calls_itself_gives_a_clear_error():
    def forever(a, b):
        return forever(a, b)

    with pytest.raises(PramRuntimeError, match="line 2: too many nested calls"):
        Algorithm("def f(op):\n    return op(1, 2)").run(forever)


@pytest.mark.parametrize("size", [f"{MAX_CELLS + 1}", "10 ** 20", "10 ** 10, 0"])
def test_an_array_that_is_too_large_is_refused(size):
    with pytest.raises(PramRuntimeError, match="line 2: T: too many cells"):
        Algorithm(f"def f():\n    T = array({size})").run()


def test_the_cells_of_all_the_pes_are_counted():
    source = f"def f(n):\n    for i in range(n) IN PARALLEL:\n        T = array({MAX_CELLS // 4})"
    assert Algorithm(source).run(4).costs.steps == 0
    with pytest.raises(PramRuntimeError, match="line 3: T: too many cells"):
        Algorithm(source).run(5)


@pytest.mark.parametrize("line", [
    "x = i", "if i == 0:", "T = array(1)", "for k in range(i):", "for k in range(10 ** 20):"])
def test_the_interpreter_refuses_too_many_pes(monkeypatch, line):
    monkeypatch.setattr("unipram.language.runtime.MAX_INTERPRETED", 300)
    body = line + ("\n            pass" if line.endswith(":") else "")
    source = f"def f(n):\n    for i in range(n) IN PARALLEL:\n        {body}"
    for size, stopped in ((300, "turns without any step"), (301, "line 3: too many PEs")):
        if "20" in line or size == 301:
            with pytest.raises(PramRuntimeError, match=stopped):
                Algorithm(source).run(size, engine=NoAccelerator(), max_steps=5)
        else:
            Algorithm(source).run(size, engine=NoAccelerator())


def test_the_compiled_code_accepts_more_pes_than_the_interpreter(monkeypatch):
    monkeypatch.setattr("unipram.language.runtime.MAX_INTERPRETED", 10)
    engine = Accelerator(start=1, work=1, team=1, compiler=lambda loop: loop)
    algorithm = Algorithm(PARALLEL + "for k in range(i % 2):\n            X[i] += k + 1")
    assert algorithm.run([0] * 12, engine=engine).arrays == {"X": [0, 1] * 6}
    with pytest.raises(PramRuntimeError, match="line 3: too many PEs"):
        algorithm.run([0] * 12, engine=NoAccelerator())


def test_a_lack_of_memory_gives_its_line():
    class Full(NoAccelerator):
        def step(self, step, interpreter):
            raise MemoryError

    with pytest.raises(PramRuntimeError, match="line 4: not enough memory"):
        Algorithm("def f(X):\n    for k in range(2):\n        pass\n        X[0] = 1").run(
            [0], engine=Full())


def test_a_function_without_enough_memory_gives_a_clear_error():
    def full(a, b):
        raise MemoryError("12 TB")

    with pytest.raises(PramRuntimeError, match="line 2: not enough memory$"):
        Algorithm("def f(op):\n    return op(1, 2)").run(full)


# ---- texts that are too complex ---------------------------------------------------------

@pytest.mark.parametrize("expression", [
    "+".join(["1"] * 3000), "-" * 3000 + "1", "(" * 150 + "1" + ")" * 150 + "+ 1" * 3000,
    "+".join(["X.y"] * 3000), "X[" * 150 + "0" + "]" * 150,
])
def test_a_long_expression_gives_its_line(expression):
    with pytest.raises(PramSyntaxError, match="^line 3: ") as caught:
        Algorithm(f"def f(X):\n    X[0] = 1\n    X[0] = {expression}")
    assert caught.value.line.number == 3


def test_python_itself_cannot_read_a_longer_expression(monkeypatch):
    def parse(source):
        raise RecursionError

    monkeypatch.setattr("ast.parse", parse)
    with pytest.raises(PramSyntaxError, match="line 2: this expression is too long"):
        Algorithm("def f(X):\n    X[0] = 1 + 1 + 1\n    X[1] = 2")


@pytest.mark.parametrize("nest", [
    lambda inside, k: f"({inside} + {k})",
    lambda inside, k: f"({inside} if X[i] > {k} else {k})",
    lambda inside, k: f"({inside} and {k} or {k})",
])
@pytest.mark.parametrize("line", ["X[i] = {}", "if {}:\n            X[i] = 1"])
def test_an_expression_that_is_accepted_can_be_compiled(line, nest):
    expression = "X[i]"
    levels = 0
    algorithm = None
    while True:
        try:
            longer = Algorithm(PARALLEL + line.format(expression))
        except PramSyntaxError:
            break
        algorithm, levels = longer, levels + 1
        expression = nest(expression, levels)
    assert MAX_NESTING / 3 <= levels <= MAX_NESTING
    compiled = algorithm.run([0, 200], model=Model.CREW, engine=Accelerator(
        start=1, work=1, team=1, compiler=lambda loop: loop))
    assert compiled.arrays == algorithm.run([0, 200], model=Model.CREW).arrays


def elifs(count):
    tests = "".join(f"    elif x == {k}:\n        x = {k}\n" for k in range(1, count))
    return f"def f(x):\n    if x == 0:\n        x = 0\n{tests}    else:\n        x = -1\n"


def test_many_elif_are_accepted():
    assert Algorithm(elifs(MAX_BLOCKS)).run(-5).costs.steps == MAX_BLOCKS + 1


@pytest.mark.parametrize("count", [MAX_BLOCKS + 1, 400, 2000])
def test_too_many_elif_give_a_line(count):
    with pytest.raises(PramSyntaxError, match="too many nested blocks, or too many elif") as e:
        Algorithm(elifs(count))
    assert e.value.line.text == f"elif x == {MAX_BLOCKS}:"


def test_the_deepest_blocks_of_python_are_accepted():
    lines = [f"{' ' * (k + 1)}if x >= {k}:" for k in range(97)]
    algorithm = Algorithm("\n".join(["def f(x):", *lines, " " * 98 + "x = -1"]))
    assert algorithm.run(200).costs.steps == 98


def test_the_limit_does_not_depend_on_the_number_of_lines():
    lines = "\n".join(["    X[0] = X[0] + 1"] * 3 * MAX_NESTING)
    assert Algorithm(f"def f(X):\n{lines}").run([0]).result is None


# ---- names used twice -------------------------------------------------------------------

@pytest.mark.parametrize("source, message", [
    ("def f(X, X):\n    pass", "line 1: each parameter needs its own name"),
    ("def f(X):\n    pass\ndef f(X):\n    X[0] = 1", "line 3: there are two procedures"),
])
def test_a_name_cannot_be_defined_twice(source, message):
    with pytest.raises(PramSyntaxError, match=message):
        Algorithm(source)


# ---- arguments --------------------------------------------------------------------------

def test_a_matrix_is_refused():
    with pytest.raises(TypeError, match="X: an array must have only one dimension"):
        Algorithm("def f(X):\n    pass").run(np.zeros((2, 2)))


@pytest.mark.parametrize("value", [[[1, 2], [3, 4]], ([1], 2), [1, np.zeros(2)]])
def test_a_list_of_lists_is_refused(value):
    with pytest.raises(TypeError, match="X: an array must have only one dimension"):
        Algorithm("def f(X):\n    pass").run(value)


def test_a_cell_can_contain_a_text_or_a_tuple():
    outcome = Algorithm("def f(X):\n    X[0] = X[0] + X[1]").run([(1, 2), (3,)])
    assert outcome.arrays == {"X": [(1, 2, 3), (3,)]}


def test_a_range_that_is_too_large_is_refused():
    with pytest.raises(ValueError, match="X: the array is too large"):
        Algorithm("def f(X):\n    pass").run(range(10 ** 30))


@pytest.mark.parametrize("value, expected", [
    (range(3), [7, 1, 2]), (range(9, 0, -4), [7, 5, 1]),
    (range(10 ** 20, 10 ** 20 + 2), [7, 10 ** 20 + 1])])
def test_a_range_becomes_an_array(value, expected):
    assert Algorithm("def f(X):\n    X[0] = 7").run(value).arrays == {"X": expected}


def test_python_keeps_its_own_limit():
    assert sys.getrecursionlimit() >= 1000  # unipram never changes it
