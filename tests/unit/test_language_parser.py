"""The refused texts: the message and the line number."""

import pytest

from unipram import Algorithm, PramSyntaxError

LOOP = "def f(X):\n    for i in range(3) IN PARALLEL:\n"


@pytest.mark.parametrize("source, line, message", [
    ("", 1, "no algorithm"),
    ('"""A text."""', 1, "no algorithm"),
    ("x = 1", 1, "is written in a function"),
    ("import os", 1, "is written in a function"),
    ("def f(X, n=3):\n    pass", 1, "simple parameters"),
    ("def f(*X):\n    pass", 1, "simple parameters"),
    ("@decorated\ndef f(X):\n    pass", 2, "simple parameters"),
    ("def f(X):\n    X[0] = (1", 2, "parenthesis or text"),
    ("def f(X):\n    X[0] = 'a", 2, "parenthesis or text"),
    ("def f(X):\n    X[0] =", 2, "this line is not correct"),
    ("def f(X):\n        a = 1\n    b = 2", 3, "aligned with any block"),
    ("def f(X):\n    a = 1\n        b = 2", 3, "too far to the right"),
    ("def f(X):\n    if X[0] = 1:\n        pass", 2, "is written with =="),
    ("def f(X):\n    X[0) = 1", 2, "not closed correctly"),
    ("def f(X):\n    X[0]) = 1", 2, "too many"),
    ("def f(X):\n    X[0] ≤ 1", 2, "invalid character"),
    (LOOP + "    X[i] = 0", 3, "must be indented"),
    ("def f(X):\n    for i in range(3) IN PARALLEL\n        X[i] = 0", 2, "':' is missing"),
    ("def f(X):\n    for i in range(3) in Y in parallel:\n        pass", 2, "write for i in"),
    ("def f(X):\n    for i in range(3) < parallel:\n        pass", 2, "write for i in"),
    ("def f(X):\n    for i in range(3) == 2:\n        pass", 2, "goes over a range"),
    ("def f(X):\n    for i in 1 < Y:\n        pass", 2, "goes over a range"),
    ("def f(X):\n    for i in X IN PARALLEL:\n        pass", 2, "goes over a range"),
    ("def f(X):\n    for i in range():\n        pass", 2, "write range"),
    ("def f(X):\n    for i in range(stop=3):\n        pass", 2, "write range"),
    ("def f(X):\n    for i, j in range(3):\n        pass", 2, "only one variable"),
    ("def f(X):\n    for i, j in range(3) in parallel:\n        pass", 2, "as many variables"),
    ("def f(X):\n    for X[0] in range(3) in parallel:\n        pass", 2, "as many variables"),
    ("def f(X):\n    for i in range(3):\n        pass\n    else:\n        pass", 2,
     "for cannot have an else"),
    ("def f(X):\n    while 0:\n        pass\n    else:\n        pass", 2,
     "while cannot have an else"),
    (LOOP + "        for j in range(3) in parallel:\n            pass", 3,
     "a parallel loop is not allowed in"),
    (LOOP + "        return X[i]", 3, "return is not allowed in"),
    (LOOP + "        X[i], X[0] = X[0], X[i]", 3, "can be changed"),
    ("def f(X):\n    X.y = 1", 2, "can be changed"),
    ("def f(X):\n    X.append(1)", 2, "does not exist in this language"),
    ("def f(X):\n    X[0] = X.y", 2, "does not exist in this language"),
    ("def f(X):\n    X[0] = min(1, key=2)", 2, "does not exist in this language"),
    ("def f(X):\n    X[0] = 'text'", 2, "does not exist in this language"),
    ("def f(X):\n    X[0] = X @ X", 2, "does not exist in this language"),
    ("def f(X):\n    X[0] @= X", 2, "does not exist in this language"),
    ("def f(X):\n    X[0] = +X[1]", 2, "does not exist in this language"),
    ("def f(X):\n    X[0] = 1 in X", 2, "does not exist in this language"),
    ("def f(X):\n    break", 2, "does not exist in this language"),
    ("def f(X):\n    a = b = 1", 2, "only one assignment"),
    ("def f(X):\n    1 + 1", 2, "this line does nothing"),
    ("def f(X):\n    X[0:2] = 0", 2, "one cell at a time"),
    ("def f(X):\n    X[0, 1] = 0", 2, "one cell at a time"),
    ("def f(X):\n    X[0][1] = 0", 2, "an array only has one index"),
    ("def f(X):\n    a = parallel", 2, "goes at the end"),
    ("def f(X):\n    a = range(3)", 2, "only be used in a for loop"),
    ("def f(X):\n    a = 1 + array(3)", 2, "on its own line"),
    ("def f(X):\n    array(3)", 2, "on its own line"),
    ("def f(X):\n    X[0] = array(3)", 2, r"write T = array"),
    ("def f(X):\n    a = array()", 2, r"write T = array"),
    ("def f(X):\n    a = array(1, 2, 3)", 2, r"write T = array"),
    ("def f(X):\n    a = array(size=3)", 2, r"write T = array"),
    ("def f(X):\n    for i, j in product(range(2), range(2)):\n        pass", 2,
     "only one variable"),
    ("def f(X):\n    a = product(1, 2)", 2, "only be used in a parallel loop"),
    ("def f(X):\n    for i, i in product(range(2), range(2)) in parallel:\n        pass", 2,
     "its own name"),
    ("def f(X):\n    for i in range(3) IN PARALEL:\n        pass", 2,
     '"PARALEL": write IN PARALLEL'),
    ("def f(X):\n    for i in range(3) in parralel:\n        pass", 2, "write IN PARALLEL"),
    ("def f(X):\n    return X[0] is X[1]", 2, "only be used with None"),
    ("def f(X):\n    return None is not 1", 2, "only be used with None"),
])
def test_a_wrong_text_is_refused_with_its_line(source, line, message):
    with pytest.raises(PramSyntaxError, match=message) as caught:
        Algorithm(source)
    assert caught.value.line.number == line
    assert str(caught.value).startswith(f"line {line}: ")


@pytest.mark.parametrize("words", ["IN PARALLEL", "in parallel", "In Parallel", "IN   PARALLEL"])
def test_in_parallel_can_be_written_in_any_case(words):
    source = f"def f(X):\n    for i in range(3) {words}:  # IN PARALLEL\n        X[i] = i\n"
    assert Algorithm(source).run([9, 9, 9]).arrays == {"X": [0, 1, 2]}


def test_in_parallel_is_not_changed_in_a_text():
    algorithm = Algorithm('def f(X):\n    """IN PARALLEL"""\n    return len(X)\n')
    assert "IN PARALLEL" in algorithm.source and algorithm.run([1, 2]).result == 2
