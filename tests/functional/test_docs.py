"""The examples of the site, run page by page, with their output."""

import re
from pathlib import Path

import pytest

import unipram

DOCS = Path(__file__).resolve().parents[2] / "docs"
BLOCK = re.compile(r"^```(python|text)\n(.*?)^```$", re.DOTALL | re.MULTILINE)
PAGES = sorted(path.name for path in DOCS.glob("*.md"))


@pytest.mark.filterwarnings("ignore:The GIL is enabled")
@pytest.mark.parametrize("page", PAGES)
def test_examples_print_what_the_page_says(page, tmp_path, capsys):
    blocks = BLOCK.findall((DOCS / page).read_text(encoding="utf-8"))
    names = {"__name__": "example"}
    printed = ""
    for number, (language, content) in enumerate(blocks):
        if language == "python":
            assert not printed, f"{page}: an output is not shown"
            path = tmp_path / f"{page}-{number}.py"
            path.write_text(content, encoding="utf-8")
            exec(compile(content, str(path), "exec"), names)
            printed = capsys.readouterr().out
        elif printed:  # otherwise, this text does not come from an example
            assert content == printed
            printed = ""
    assert not printed, f"{page}: an output is not shown"


def test_every_public_name_is_in_the_reference():
    reference = (DOCS / "reference.md").read_text(encoding="utf-8")
    for name in [*unipram.__all__, "GpuPRAM"]:
        assert re.search(rf"(::: unipram(\.\w+)+\.{name}$|`{name}`)", reference, re.MULTILINE), name
