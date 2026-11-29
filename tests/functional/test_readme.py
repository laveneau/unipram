"""Le README, exécuté comme le ferait un utilisateur."""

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
    assert capsys.readouterr().out == "9 2 pas, travail 8, 4 PE au plus\n"

    with pytest.raises(AccessViolation) as caught:
        exec(violation, names)
    assert f"# AccessViolation: {caught.value}" in violation

    exec(trace, names)
    output = capsys.readouterr().out
    assert "pas 1 : max_step, 4 PE" in output and "pas 2 : max_step, 4 PE" in output
    assert "T après" in output
