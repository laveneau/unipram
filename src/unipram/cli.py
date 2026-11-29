"""La commande ``unipram`` : exécuter un algorithme écrit dans un fichier.

    unipram scan.pram "[3, 9, 4, 1]" + --model EREW --trace
"""

from __future__ import annotations

import argparse
import ast
import operator
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from unipram.language import Algorithm, LanguageObserver, StepPrinter
from unipram.language.errors import PramRuntimeError, PramSyntaxError, explain
from unipram.model import AccessViolation, Model
from unipram.trace import wait_for_enter
from unipram.writes import ArbitraryWrite, ConsistentWrite, MergeWrite, WritePolicy

__all__ = ["main"]

_MODELS = {model.name: model for model in (Model.EREW, Model.CREW, Model.CRCW)}

_OPERATIONS: dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add, "*": operator.mul, "max": max, "min": min,
    "&": operator.and_, "|": operator.or_, "^": operator.xor,
}


def _merge(function: Callable[[Any, Any], Any], seed: int | None) -> WritePolicy:
    return MergeWrite(function)


#: pour chaque politique d'écriture, ce qui la crée à partir de ``--seed``
_WRITES: dict[str, Callable[[int | None], WritePolicy]] = {
    "arbitraire": ArbitraryWrite, "consistant": lambda seed: ConsistentWrite(),
    **{name: partial(_merge, function) for name, function in _OPERATIONS.items()},
}


def main(arguments: Sequence[str] | None = None) -> int:
    """Exécute la commande ; retourne 0 si tout va bien, 1 si l'algorithme a une erreur."""
    parser = _parser()
    options = parser.parse_args(arguments)
    try:
        outcome = Algorithm.read(options.algorithm).run(
            *options.arguments, model=_MODELS[options.model],
            writes=_WRITES[options.writes](options.seed), observers=_observers(options),
            max_steps=options.max_steps)
    except (OSError, UnicodeDecodeError, TypeError) as error:  # fichier, nombre d'arguments
        parser.error(str(error))
    except (PramSyntaxError, PramRuntimeError, AccessViolation) as error:
        print(f"{options.algorithm} : {explain(error)}")
        return 1
    for name, values in outcome.arrays.items():
        print(f"{name} = {values}")
    print(f"résultat : {outcome.result}")
    print(f"coûts : {outcome.costs}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unipram", description="Exécute un algorithme PRAM et contrôle chaque pas.")
    parser.add_argument("algorithm", type=Path, metavar="fichier",
                        help="l'algorithme : la dernière procédure du fichier")
    parser.add_argument("arguments", type=_argument, nargs="*", metavar="argument",
                        help='une valeur ("[3, 9, 4]", 5, None...), une opération '
                             f"({' '.join(_OPERATIONS)}) ou un autre fichier .pram")
    parser.add_argument("--model", choices=_MODELS, default="EREW", help="EREW par défaut")
    parser.add_argument("--writes", choices=_WRITES, default="arbitraire",
                        help="la valeur d'une case écrite par plusieurs PE (CRCW)")
    parser.add_argument("--seed", type=int, metavar="N",
                        help="écriture arbitraire : tire au hasard le PE qui gagne "
                             "(la même graine donne les mêmes tirages)")
    parser.add_argument("--trace", action="store_true", help="affiche chaque pas")
    parser.add_argument("--step", action="store_true",
                        help="affiche chaque pas, avec une pause après chacun")
    parser.add_argument("--max-steps", type=int, default=1_000_000, metavar="N",
                        help="arrête l'algorithme après N pas (%(default)s par défaut)")
    return parser


def _argument(text: str) -> Any:
    if text in _OPERATIONS:
        return _OPERATIONS[text]
    if text.endswith(".pram"):
        try:
            return Algorithm.read(text)
        except (OSError, ValueError) as error:
            raise argparse.ArgumentTypeError(f"{text} : {error}") from error
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError) as error:
        raise argparse.ArgumentTypeError(
            f"{text} n'est ni une valeur, ni une opération, ni un fichier .pram") from error


def _observers(options: argparse.Namespace) -> list[LanguageObserver]:
    if options.step:
        return [StepPrinter(pause=wait_for_enter)]
    return [StepPrinter()] if options.trace else []
