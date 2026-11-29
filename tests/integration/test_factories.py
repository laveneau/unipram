"""Choisir une machine par son nom."""

import pytest

import unipram
from unipram import GpuPRAM, SimulatedPRAM, ThreadedPRAM, machine_factories


@pytest.mark.filterwarnings("ignore:Le GIL est actif")
def test_each_factory_builds_its_machine():
    factories = machine_factories(device="sim", nb_threads=2)
    expected = {"simulateur": SimulatedPRAM, "threads": ThreadedPRAM, "gpu": GpuPRAM}
    assert list(factories) == list(expected)
    for name, kind in expected.items():
        with factories[name]() as machine:
            assert type(machine) is kind


def test_every_public_name_exists():
    for name in unipram.__all__:
        assert getattr(unipram, name) is not None
    with pytest.raises(AttributeError):
        unipram.unknown  # noqa: B018
