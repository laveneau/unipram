"""The package installed alone: without unigpu, the README example, and the threads.

The continuous integration runs it outside the repository, with a Python that only has the wheel.
"""

import contextlib
import importlib.util
import io
import re
import sys
import tempfile
import warnings
from pathlib import Path

import unipram

README = Path(__file__).resolve().parents[1] / "README.md"


def main() -> None:
    if importlib.util.find_spec("unigpu") is not None:
        sys.exit("unigpu is installed: this test proves nothing")
    if "site-packages" not in Path(unipram.__file__).parts:
        sys.exit("unipram does not come from the wheel")
    code = re.findall(r"^```python\n(.*?)^```$", README.read_text(encoding="utf-8"),
                      re.DOTALL | re.MULTILINE)[0]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "example.py"
        path.write_text(code, encoding="utf-8")
        names = {"__name__": "example"}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(code, str(path), "exec"), names)
        printed = output.getvalue()
        if f"# {printed}" not in code:
            sys.exit(f"the README example prints: {printed}")
        warnings.filterwarnings("ignore", message="The GIL is enabled")
        with unipram.ThreadedPRAM(nb_threads=2) as machine:
            if names["maximum"](machine, [3, 9, 4, 1]) != 9:
                sys.exit("ThreadedPRAM: wrong result")
    exec("from unipram import *", {})
    try:
        unipram.GpuPRAM  # noqa: B018
    except ImportError as error:
        print("without unigpu, GpuPRAM says:", error)
    else:
        sys.exit("GpuPRAM works without unigpu?")
    print("the package works alone, version", unipram.__version__)


if __name__ == "__main__":
    main()
