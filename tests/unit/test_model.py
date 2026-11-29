"""Les modèles de concurrence."""

import pytest

from unipram import AccessViolation, Model


@pytest.mark.parametrize("model, shared_read, shared_write", [
    (Model.EREW, False, False),
    (Model.CREW, True, False),
    (Model.CRCW, True, True),
    (Model("ERCW", concurrent_reads=False, concurrent_writes=True), False, True),
])
def test_allows(model, shared_read, shared_write):
    assert model.allows(1, 1)
    assert model.allows(0, 0)
    assert model.allows(2, 1) is shared_read
    assert model.allows(1, 2) is shared_write


def test_violation_sorts_its_culprits():
    assert AccessViolation("message", {5, 2, 9}).culprits == (2, 5, 9)
    assert AccessViolation("message").culprits == ()
