"""The classic algorithms, for several sizes, with a non-commutative operation."""

import random

import pytest

from unipram import (
    AccessViolation,
    Algorithm,
    ConsistentWrite,
    MergeWrite,
    Model,
)

MAX_CRCW = """
def maximum(X):
    result = 0
    for i in range(len(X)) IN PARALLEL:
        result = X[i]
    return result
"""
MAX_CONSISTENT = """
def maximum(X):
    n = len(X)
    is_max = array(n, True)
    result = 0
    for i, j in product(range(n), range(n)) IN PARALLEL:
        if X[i] < X[j]:
            is_max[i] = False
    for i in range(n) IN PARALLEL:
        if is_max[i]:
            result = X[i]
    return result
"""
MAX_CREW = """
def maximum(M):
    n = len(M)
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            M[i] = max(M[i], M[i + jump])
        jump *= 2
    return M[0]
"""
MAX_EREW = MAX_CREW.replace("M[i] = max(M[i], M[i + jump])",
                            "right = M[i + jump]\n            M[i] = max(M[i], right)")
REDUCE = """
def reduce(X, op):
    n = len(X)
    jump = 1
    while jump < n:
        for i in range(0, n - jump, 2 * jump) IN PARALLEL:
            X[i] = op(X[i], X[i + jump])
        jump *= 2
    return X[0]
"""
SCAN = """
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
SEGMENTED = """
def segmented_scan(Y, S, op):
    n = len(Y)
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            s = S[i]
            if s == S[i + jump]:
                tmp = Y[i]
                tmp = op(tmp, Y[i + jump])
                Y[i + jump] = tmp
        jump *= 2
"""
BLOCKS = """
def block_scan(Y, p, op, scan):
    n = len(Y)
    size = (n + p - 1) // p
    totals = array(p)
    for pe in range(p) IN PARALLEL:
        for k in range(pe * size + 1, min((pe + 1) * size, n)):
            Y[k] = op(Y[k - 1], Y[k])
        totals[pe] = Y[min((pe + 1) * size, n) - 1]
    scan(totals, op)
    for pe in range(1, p) IN PARALLEL:
        before = totals[pe - 1]
        for k in range(pe * size, min((pe + 1) * size, n)):
            Y[k] = op(before, Y[k])
"""
DISTANCE = """
def distance(next):
    n = len(next)
    dist = array(n, 1)
    jump = 1
    while jump < n:
        for i in range(n) IN PARALLEL:
            if next[i] != None:
                d = dist[next[i]]
                dist[i] = dist[i] + d
                k = next[i]
                next[i] = next[k]
        jump *= 2
    return dist
"""
SEGMENTED_CREW = (SEGMENTED.replace("            s = S[i]\n", "")
                  .replace("if s ==", "if S[i] =="))
SIZES = [*range(1, 18), 31, 32, 33, 64]


@pytest.fixture
def rng():
    return random.Random(1)


def words(rng, size):
    return [rng.choice("abcdefgh") for _ in range(size)]


def prefixes(values):
    return ["".join(values[:end]) for end in range(1, len(values) + 1)]


def concat(a, b):
    return a + b


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("source, options", [
    (MAX_CRCW, {"model": Model.CRCW, "writes": MergeWrite(max)}),
    (MAX_CONSISTENT, {"model": Model.CRCW, "writes": ConsistentWrite()}),
    (MAX_CREW, {"model": Model.CREW}),
    (MAX_EREW, {"model": Model.EREW}),
])
def test_maximum(rng, source, options, size):
    values = [rng.randrange(1, 100) for _ in range(size)]
    assert Algorithm(source).run(values, **options).result == max(values)


@pytest.mark.parametrize("size", SIZES)
def test_reduce_and_scan(rng, size):
    values = words(rng, size)
    assert Algorithm(REDUCE).run(values, concat).result == "".join(values)
    assert Algorithm(SCAN).run(values, concat).arrays["Y"] == prefixes(values)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("source, model", [(SEGMENTED, Model.EREW), (SEGMENTED_CREW, Model.CREW)])
def test_segmented_scan(rng, source, model, size):
    values, segments, expected = words(rng, size), [0], []
    while len(segments) < size:
        segments.append(segments[-1] + (rng.random() < 0.3))
    for i, value in enumerate(values):
        same = i > 0 and segments[i] == segments[i - 1]
        expected.append(expected[-1] + value if same else value)
    outcome = Algorithm(source).run(values, segments, concat, model=model)
    assert outcome.arrays["Y"] == expected


@pytest.mark.parametrize("size", SIZES)
def test_scan_by_blocks_receives_the_scan_of_the_totals(rng, size):
    values = words(rng, 4 * size)
    outcome = Algorithm(BLOCKS).run(values, 4, concat, Algorithm(SCAN))
    assert outcome.arrays["Y"] == prefixes(values) and outcome.costs.processors == 4


@pytest.mark.parametrize("size", SIZES)
def test_distance_to_the_end_of_a_list(rng, size):
    order = list(range(size))
    rng.shuffle(order)
    following = [None] * size
    for cell, after in zip(order, order[1:], strict=False):
        following[cell] = after
    assert Algorithm(DISTANCE).run(following).result == [size - order.index(i) for i in range(size)]


@pytest.mark.parametrize("source, arguments", [
    (MAX_CREW, [[1, 2, 3]]),
    (SEGMENTED_CREW, [["a", "b", "c"], [0, 0, 0], concat]),
])
def test_without_the_temporary_variable_it_is_not_erew(source, arguments):
    with pytest.raises(AccessViolation, match="EREW violated .* is read by 2 PEs"):
        Algorithm(source).run(*arguments)


def test_different_values_are_not_consistent():
    with pytest.raises(AccessViolation, match="consistent mode violated"):
        Algorithm(MAX_CRCW).run([1, 2], model=Model.CRCW, writes=ConsistentWrite())
