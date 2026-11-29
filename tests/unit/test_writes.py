"""Les écritures concurrentes. Toutes les stratégies respectent le même contrat."""

import operator

import pytest

from unipram import ArbitraryWrite, ConsistentWrite, MergeWrite
from unipram.writes import WriteConflict


@pytest.mark.parametrize("policy", [ArbitraryWrite(), ConsistentWrite(), MergeWrite(max)])
def test_contract_identical_values_never_conflict(policy):
    assert policy.resolve([7]) == 7
    assert policy.resolve([7, 7, 7]) == 7


def test_arbitrary_write_is_reproducible():
    assert ArbitraryWrite().resolve([3, 9, 1]) == 3


def test_an_arbitrary_winner_can_be_drawn_at_random():
    def draws(seed):
        policy = ArbitraryWrite(seed)
        return [policy.resolve([3, 9, 1]) for _ in range(50)]

    assert draws(1) == draws(1) != draws(2) and set(draws(1)) == {1, 3, 9}


def test_a_new_policy_does_not_keep_the_fast_rule_of_its_parent():
    class Last(ArbitraryWrite):
        def resolve(self, values):
            return values[-1]

    class Same(ArbitraryWrite):
        """Ne change rien."""

    class Fast(ArbitraryWrite):
        def resolve(self, values):
            return values[0]

        def rule(self, rules):
            return rules.first()

    class Rules:
        def first(self):
            return "premier"

        def custom(self):
            return "resolve"

    policies = [ArbitraryWrite(), Last(), Same(), Fast(), ArbitraryWrite(1)]
    assert [policy.rule(Rules()) for policy in policies] == [
        "premier", "resolve", "premier", "premier", "resolve"]


def test_consistent_write_refuses_different_values():
    with pytest.raises(WriteConflict, match="1, 2$"):
        ConsistentWrite().resolve([1, 2])
    with pytest.raises(WriteConflict, match=r"\.\.\.$"):
        ConsistentWrite().resolve(list(range(20)))


def test_merge_write_applies_its_operator_in_order():
    assert MergeWrite(operator.add).resolve([1, 2, 3]) == 6
    assert MergeWrite(operator.sub).resolve([10, 2, 3]) == 5
