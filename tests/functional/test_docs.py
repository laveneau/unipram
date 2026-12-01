"""The examples of the site, run page by page, with their output, and its reference."""

import dataclasses
import inspect
import re
import tomllib
from pathlib import Path

import pytest

import unipram

DOCS = Path(__file__).resolve().parents[2] / "docs"
BLOCK = re.compile(r"^```(python|text)\n(.*?)^```$", re.DOTALL | re.MULTILINE)
#: the attributes that a user can read, besides the fields of the dataclasses
ATTRIBUTES = {
    "AccessViolation": ["culprits", "line"],
    "Algorithm": ["source"],
    "FailureRecorder": ["failure"],
    "PRAM": ["steps", "work", "processors"],
    "PramArray": ["name", "size", "dtype"],
    "PramRuntimeError": ["line"],
    "PramSyntaxError": ["line"],
    "SimulatedPRAM": ["statistics"],
    "Statistics": ["history"],
    "TraceRecorder": ["records"],
}
CLASSES = [name for name in [*unipram.__all__, "GpuPRAM"]
           if inspect.isclass(getattr(unipram, name))]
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


def test_unigpu_is_installed_with_its_own_options():
    """unigpu is another project: the options of unipram are only for its developers."""
    project = tomllib.loads((DOCS.parent / "pyproject.toml").read_text(encoding="utf-8"))
    assert set(project["project"]["optional-dependencies"]) == {"test", "docs"}


@pytest.mark.parametrize("name", CLASSES)
def test_the_reference_explains_the_attributes_of_a_class(name):
    described = getattr(unipram, name)
    fields = ([field.name for field in dataclasses.fields(described)]
              if dataclasses.is_dataclass(described) else getattr(described, "_fields", ()))
    for attribute in [*fields, *ATTRIBUTES.get(name, [])]:
        assert f":ivar {attribute}: " in inspect.getdoc(described), attribute


@pytest.mark.parametrize("name", [  # PRAM.array creates the PramArray objects
    name for name in CLASSES if name != "PramArray"])
def test_the_reference_explains_the_parameters_of_a_class(name):
    described = getattr(unipram, name)
    if "__init__" not in vars(described) or dataclasses.is_dataclass(described):
        return  # its fields are its attributes
    for parameter in list(inspect.signature(described).parameters):
        if not (issubclass(described, Exception) and parameter in ("line", "message")):
            assert f":param {parameter}: " in inspect.getdoc(described), parameter


@pytest.mark.parametrize("function", [
    unipram.Algorithm.run, unipram.PRAM.array, unipram.PRAM.parallel_for,
    unipram.machine_factories])
def test_the_reference_explains_the_parameters_of_a_function(function):
    for parameter in inspect.signature(function).parameters:
        assert parameter == "self" or f":param {parameter}: " in inspect.getdoc(function)


@pytest.mark.parametrize("name", CLASSES)
def test_the_reference_only_uses_what_the_site_can_display(name):
    described = getattr(unipram, name)
    members = [member for member, _ in inspect.getmembers(described)
               if not member.startswith("_") and member in vars(described)]
    for text in map(inspect.getdoc, [described, *(getattr(described, m) for m in members)]):
        assert not re.search(r":(class|meth|func|mod):|``unipram\.\w+(\.\w+)?``", text or "")
