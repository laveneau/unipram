"""Choisir une machine par son nom, avec ou sans unigpu."""

import sys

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


@pytest.fixture
def without_unigpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "unigpu", None)  # son import échoue
    monkeypatch.delitem(sys.modules, "unipram.gpu", raising=False)


def test_everything_else_is_imported_without_unigpu(without_unigpu):
    names = {}
    exec("from unipram import *", names)
    assert names["SimulatedPRAM"] is SimulatedPRAM


@pytest.mark.parametrize("build", [lambda: unipram.GpuPRAM("sim"), machine_factories("sim")["gpu"]],
                         ids=["GpuPRAM", "machine_factories"])
def test_the_gpu_machine_says_what_to_install(without_unigpu, build):
    with pytest.raises(ImportError, match=r'pip install "unipram\[gpu\]"'):
        build()
