"""Les PE actifs, et les tours de leurs boucles ``for``."""

import numpy as np
import pytest

from unipram.language.cells import INT
from unipram.language.code import BLOCK
from unipram.language.ledger import Ledger
from unipram.language.memory import PrivateNames, SharedNames
from unipram.language.teams import Everyone, Listed, Packed, Team
from unipram.language.turns import BlockRanges, BlockTurns, ListedTurns, UniformTurns

FAR = 3 * BLOCK


@pytest.mark.parametrize("members, expected", [
    (Everyone(3), [0, 1, 2]), (Everyone(0), []), (Everyone(BLOCK + 2), range(BLOCK + 2)),
    (Listed([]), []), (Listed([1, 5, FAR, FAR + 2]), [1, 5, FAR, FAR + 2]),
    (Packed([]), []),
    (Packed([(0, np.array([4], np.uint16)), (BLOCK, np.array([], np.uint16)),
             (FAR, np.array([0, 7], np.uint16))]), [4, FAR, FAR + 7]),
])
def test_members_give_the_same_positions_in_every_form(members, expected):
    expected = list(expected)
    assert list(members) == expected and len(members) == len(expected)
    assert [pe for positions in members.positions() for pe in positions] == expected
    assert all(start % BLOCK == 0 and offsets.size for start, offsets in members.blocks())


def test_only_keeps_the_names():
    team = Team(SharedNames({}), Everyone(5))
    assert list(team.only(Listed([2])).members) == [2] and team.only(Listed([])).names is team.names


def played(turns, names):
    """Pour chaque tour, la valeur de ``k`` de chaque PE actif."""
    return [{pe: names.find("k", pe).value(lambda cell: cell.value) for pe in members}
            for members in turns.play("k")]


def test_each_pe_has_its_own_turns():
    expected = [{0: 0, 2: 5, 3: 1}, {0: 1, 2: 3}, {2: 1}]
    ranges = {0: range(2), 1: range(0), 2: range(5, 0, -2), 3: range(1, 2)}
    names = PrivateNames({"i": range(4)}, SharedNames({}))
    assert played(ListedTurns(names, list(ranges.items())), names) == expected
    first, step, length = (np.array(column) for column in zip(
        *((values.start, values.step, len(values)) for values in ranges.values()),
        strict=True))
    blocks = [BlockRanges(0, np.arange(4, dtype=np.uint16), first, step, length)]
    names = PrivateNames({"i": range(4)}, SharedNames({}))
    assert played(BlockTurns(names, blocks), names) == expected


def test_all_the_pes_can_have_the_same_turns():
    names = PrivateNames({"i": range(3)}, SharedNames({}))
    turns = UniformTurns(names, Listed([0, 2]), range(4, 0, -3))
    assert played(turns, names) == [{0: 4, 2: 4}, {0: 1, 2: 1}]


def test_the_ledger_reuses_its_arrays_until_they_are_released():
    ledger = Ledger(2)
    pending = ledger.pending(INT)
    assert ledger.pending(INT) is pending and ledger.release(INT) is pending
    assert ledger.pending(INT) is not pending
