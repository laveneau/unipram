"""The ``unipram`` command: run an algorithm written in a file.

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

from unipram.language import Algorithm, LanguageObserver, LanguageStatistics, StepPrinter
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


#: for each write policy, what creates it from ``--seed``
_WRITES: dict[str, Callable[[int | None], WritePolicy]] = {
    "arbitrary": ArbitraryWrite, "consistent": lambda seed: ConsistentWrite(),
    **{name: partial(_merge, function) for name, function in _OPERATIONS.items()},
}


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command; return 0 if all goes well, 1 if the algorithm has an error."""
    parser = _parser()
    options = parser.parse_args(arguments)
    statistics = [LanguageStatistics()] if options.stats else []
    try:
        outcome = Algorithm.read(options.algorithm).run(
            *options.arguments, model=_MODELS[options.model],
            writes=_WRITES[options.writes](options.seed),
            observers=[*_observers(options), *statistics], max_steps=options.max_steps)
    except (OSError, UnicodeDecodeError, TypeError) as error:  # file, number of arguments
        parser.error(str(error))
    except (PramSyntaxError, PramRuntimeError, AccessViolation) as error:
        print(f"{options.algorithm}: {explain(error)}")
        return 1
    for name, values in outcome.arrays.items():
        print(f"{name} = {values}")
    print(f"result: {outcome.result}")
    print(f"costs: {outcome.costs}")
    for measures in statistics:
        print(f"concurrency: {measures}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unipram", description="Run a PRAM algorithm and check every step.")
    parser.add_argument("algorithm", type=Path, metavar="file",
                        help="the algorithm: the last procedure of the file")
    parser.add_argument("arguments", type=_argument, nargs="*", metavar="argument",
                        help='a value ("[3, 9, 4]", 5, None...), an operation '
                             f"({' '.join(_OPERATIONS)}) or another .pram file")
    parser.add_argument("--model", choices=_MODELS, default="EREW", help="EREW by default")
    parser.add_argument("--writes", choices=_WRITES, default="arbitrary",
                        help="the value of a cell written by several PEs (CRCW)")
    parser.add_argument("--seed", type=int, metavar="N",
                        help="arbitrary writes: choose the winning PE at random "
                             "(the same seed makes the same choices)")
    parser.add_argument("--stats", action="store_true",
                        help="show how many PEs use the same cell, and the sufficient model")
    parser.add_argument("--trace", action="store_true", help="show every step")
    parser.add_argument("--step", action="store_true",
                        help="show every step, with a pause after each one")
    parser.add_argument("--max-steps", type=int, default=1_000_000, metavar="N",
                        help="stop the algorithm after N steps (%(default)s by default)")
    return parser


def _argument(text: str) -> Any:
    if text in _OPERATIONS:
        return _OPERATIONS[text]
    if text.endswith(".pram"):
        try:
            return Algorithm.read(text)
        except (OSError, ValueError) as error:
            raise argparse.ArgumentTypeError(f"{text}: {error}") from error
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError) as error:
        raise argparse.ArgumentTypeError(
            f"{text} is not a value, an operation or a .pram file") from error


def _observers(options: argparse.Namespace) -> list[LanguageObserver]:
    if options.step:
        return [StepPrinter(pause=wait_for_enter)]
    return [StepPrinter()] if options.trace else []
