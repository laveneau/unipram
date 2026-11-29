"""Les machines réelles disponibles ici (``UNIPRAM_GPU=metal pytest`` en choisit une)."""

from __future__ import annotations

import os

import pytest

from unipram import GpuPRAM, Model, SimulatedPRAM, ThreadedPRAM


def _gpu_devices() -> list[str]:
    import unigpu as gpu

    wanted = os.environ.get("UNIPRAM_GPU")
    candidates = wanted.split(",") if wanted else ["sim", "metal", "cuda", "opencl"]
    found = []
    for device in candidates:
        try:
            gpu.select_device(device)
        except Exception:
            if wanted:
                raise
            continue
        found.append(device)
    return found


MACHINES = {
    "simulateur": lambda: SimulatedPRAM(Model.CRCW),
    "un thread": lambda: ThreadedPRAM(1),
    "quatre threads": lambda: ThreadedPRAM(4),
    **{f"gpu-{name}": (lambda name=name: GpuPRAM(name)) for name in _gpu_devices()},
}


@pytest.fixture(params=MACHINES)
def machine(request):
    """Chaque machine, l'une après l'autre : elles sont interchangeables."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # GIL
        created = MACHINES[request.param]()
    with created:
        yield created
