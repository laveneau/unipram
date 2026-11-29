"""Les exemples du site, exécutés page par page, avec leur résultat."""

import re
from pathlib import Path

import pytest

import unipram

DOCS = Path(__file__).resolve().parents[2] / "docs"
BLOCK = re.compile(r"^```(python|text)\n(.*?)^```$", re.DOTALL | re.MULTILINE)
PAGES = sorted(path.name for path in DOCS.glob("*.md"))


@pytest.mark.filterwarnings("ignore:Le GIL est actif")
@pytest.mark.parametrize("page", PAGES)
def test_examples_print_what_the_page_says(page, tmp_path, capsys):
    blocks = BLOCK.findall((DOCS / page).read_text(encoding="utf-8"))
    names = {"__name__": "example"}
    printed = ""
    for number, (language, content) in enumerate(blocks):
        if language == "python":
            assert not printed, f"{page} : un résultat n'est pas montré"
            path = tmp_path / f"{page}-{number}.py"
            path.write_text(content, encoding="utf-8")
            exec(compile(content, str(path), "exec"), names)
            printed = capsys.readouterr().out
        elif printed:  # sinon, c'est un texte qui ne vient pas d'un exemple
            assert content == printed
            printed = ""
    assert not printed, f"{page} : un résultat n'est pas montré"


def test_every_public_name_is_in_the_reference():
    reference = (DOCS / "reference.md").read_text(encoding="utf-8")
    for name in [*unipram.__all__, "GpuPRAM"]:
        assert re.search(rf"(::: unipram(\.\w+)+\.{name}$|`{name}`)", reference, re.MULTILINE), name
