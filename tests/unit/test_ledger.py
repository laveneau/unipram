"""How compiled code records its accesses."""

from concurrent.futures import ThreadPoolExecutor

from unipram.language.cells import BOOL, INT
from unipram.language.ledger import Ledger, Signatures


def test_signatures_follow_each_other():
    signatures = Signatures()
    assert [signatures.take(count) for count in (3, 1, 5)] == [1, 4, 5]
    assert signatures.take(1) == 10


def test_two_threads_never_receive_the_same_signature():
    signatures = Signatures()
    with ThreadPoolExecutor(8) as pool:
        firsts = list(pool.map(lambda _: signatures.take(2), range(2000)))
    assert sorted(firsts) == list(range(1, 4000, 2))


def test_released_values_are_not_used_again():
    ledger = Ledger(3)
    values = ledger.pending(INT)
    assert len(values) == 3 and ledger.pending(INT) is values
    assert ledger.pending(BOOL) is not values
    assert ledger.release(INT) is values and ledger.pending(INT) is not values
