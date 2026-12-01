"""Every definition of the package has a docstring (PEP 257), even a private one.

There are two exceptions: special methods, which their class describes, and nested
functions, which the function around them explains.
"""

import ast
from pathlib import Path

import pytest

import unipram

PACKAGE = Path(unipram.__file__).parent
FILES = sorted(PACKAGE.rglob("*.py"))


def definitions(tree, name="module"):
    """The documented kinds of definitions in ``tree``, with their names."""
    yield name, tree
    if isinstance(tree, ast.Module | ast.ClassDef):
        for child in tree.body:
            if isinstance(child, ast.ClassDef | ast.FunctionDef):
                yield from definitions(child, child.name)


def undocumented(source):
    """The names of the definitions that need a docstring but have none."""
    return [name for name, tree in definitions(ast.parse(source))
            if not (name.startswith("__") and name.endswith("__"))
            and not (ast.get_docstring(tree) or "").strip()]


def test_what_must_be_documented():
    source = '''
class Robot:
    def __init__(self): ...
    def walk(self):
        """   """
        def step(): ...
    def _fall(self): ...
    def stop(self):
        """Stop."""
'''
    assert undocumented(source) == ["module", "Robot", "walk", "_fall"]


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.relative_to(PACKAGE).as_posix())
def test_everything_is_documented(path):
    assert undocumented(path.read_text(encoding="utf-8")) == []
