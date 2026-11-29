"""The README, run as a user would."""

import re
from pathlib import Path

import pytest

from unipram import AccessViolation

README = Path(__file__).resolve().parents[2] / "README.md"


def test_readme_examples(capsys, monkeypatch, tmp_path):
    example, violation, trace = re.findall(r"```python\n(.*?)```", README.read_text("utf-8"),
                                           flags=re.DOTALL)
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    path = tmp_path / "example.py"
    path.write_text(example, encoding="utf-8")
    names = {"__name__": "example"}
    exec(compile(example, str(path), "exec"), names)
    assert capsys.readouterr().out == "9 2 steps, work 8, at most 4 PEs\n"

    with pytest.raises(AccessViolation) as caught:
        exec(violation, names)
    assert f"# AccessViolation: {caught.value}" in violation

    exec(trace, names)
    output = capsys.readouterr().out
    assert "step 1: max_step, 4 PEs" in output and "step 2: max_step, 4 PEs" in output
    assert "T after" in output
