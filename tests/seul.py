"""Le paquet installé seul : sans unigpu, l'exemple du README, et les threads.

Lancé par l'intégration continue, hors du dépôt, avec un Python qui n'a que le wheel.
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
        sys.exit("unigpu est installé : ce test ne prouve rien")
    if "site-packages" not in Path(unipram.__file__).parts:
        sys.exit("unipram n'est pas celui du wheel")
    code = re.findall(r"^```python\n(.*?)^```$", README.read_text(encoding="utf-8"),
                      re.DOTALL | re.MULTILINE)[0]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "exemple.py"
        path.write_text(code, encoding="utf-8")
        names = {"__name__": "example"}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(code, str(path), "exec"), names)
        printed = output.getvalue()
        if f"# {printed}" not in code:
            sys.exit(f"l'exemple du README affiche : {printed}")
        warnings.filterwarnings("ignore", message="Le GIL est actif")
        with unipram.ThreadedPRAM(nb_threads=2) as machine:
            if names["maximum"](machine, [3, 9, 4, 1]) != 9:
                sys.exit("ThreadedPRAM : mauvais résultat")
    exec("from unipram import *", {})
    try:
        unipram.GpuPRAM  # noqa: B018
    except ImportError as error:
        print("sans unigpu, GpuPRAM dit :", error)
    else:
        sys.exit("GpuPRAM fonctionne sans unigpu ?")
    print("le paquet fonctionne seul, version", unipram.__version__)


if __name__ == "__main__":
    main()
