"""La mise en forme commune des traces."""

import numpy as np
import pytest

from unipram.display import CellTable, shorten, text_of


@pytest.mark.parametrize("items, expected", [
    ([], []), ([1, 2, 3], [1, 2, 3]), ([1, 2, 3, 4], [1, 2, None, 4]),
    (range(9), [0, 1, None, 8]),
])
def test_shorten_keeps_the_first_items_and_the_last(items, expected):
    assert shorten(items, 3) == expected


@pytest.mark.parametrize("value, expected", [
    (1 / 3, "0.3333"), (np.float32(2.5), "2.5"), (12345678, "12345678"), (None, "None"),
])
def test_text_of(value, expected):
    assert text_of(value) == expected


def test_a_table_marks_the_cells_that_changed():
    assert CellTable(16).lines("X", [1, 2, 3], [1, 20, 3], {1, 2}) == [
        "case    |   0    1   2",
        "X avant |  1    2   3 ",
        "X après |  1  [20]  3 ",
    ]


@pytest.mark.parametrize("after, written", [(None, {1}), ([1, 2], set())])
def test_a_table_shows_one_state_when_nothing_changed(after, written):
    assert CellTable(16).lines("X", [1, 2], after, written) == ["case |   0   1", "X    |  1   2 "]


def test_a_large_table_is_shortened():
    lines = CellTable(4).lines("X", [0] * 9, [5] * 9, set(range(9)))
    assert lines[0].split() == ["case", "|", "0", "1", "..", "8"]
    assert lines[-1] == "(6 autres cases modifiées)"
