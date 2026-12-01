"""The ``unipram`` command: run an algorithm written in a file.

    unipram scan.pram "[3, 9, 4, 1]" + --model EREW --trace
"""

from __future__ import annotations

import argparse
import ast
import errno
import io
import operator
import os
import sys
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
    """Build the merge mode; it does not use the seed."""
    return MergeWrite(function)


#: for each write policy, what creates it from ``--seed``
_WRITES: dict[str, Callable[[int | None], WritePolicy]] = {
    "arbitrary": ArbitraryWrite, "consistent": lambda seed: ConsistentWrite(),
    **{name: partial(_merge, function) for name, function in _OPERATIONS.items()},
}


#: How a system says that nobody reads the output any more; the second one is for Windows.
_CLOSED = (errno.EPIPE, errno.EINVAL)


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command.

    :return: 0 if all goes well, 1 if the algorithm has an error or if the output cannot be
        written, 130 after Ctrl+C.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):  # it may not accept all the characters
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = _parser()
    options = parser.parse_args(arguments)
    try:
        code = _interruptible(parser, options)
        sys.stdout.flush()
    except OSError as error:
        if error.errno not in _CLOSED:
            print(f"the output cannot be written: {error}", file=sys.stderr)
        _drop_output()
        return 1
    return code


def _drop_output() -> None:
    """Python writes what is left when it exits, and would fail again: send it nowhere."""
    with open(os.devnull, "w") as nowhere:
        os.dup2(nowhere.fileno(), sys.stdout.fileno())


def _interruptible(parser: argparse.ArgumentParser, options: argparse.Namespace) -> int:
    """Run the command; Ctrl+C stops it without a traceback."""
    try:
        return _run(parser, options)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


def _run(parser: argparse.ArgumentParser, options: argparse.Namespace) -> int:
    """Run the algorithm, print its result and return the exit code."""
    statistics = [LanguageStatistics()] if options.stats else []
    try:
        algorithm = _read(parser, options.algorithm)
        outcome = algorithm.run(
            *options.arguments, model=_MODELS[options.model],
            writes=_WRITES[options.writes](options.seed),
            observers=[*_observers(options), *statistics], max_steps=options.max_steps)
    except (PramSyntaxError, PramRuntimeError, AccessViolation) as error:
        print(f"{options.algorithm}: {explain(error)}")
        return 1
    except (TypeError, ValueError) as error:  # the arguments
        parser.error(str(error))
    for name, values in outcome.arrays.items():
        print(f"{name} = {values}")
    print(f"result: {outcome.result}")
    print(f"costs: {outcome.costs}")
    for measures in statistics:
        print(f"concurrency: {measures}")
    return 0


def _read(parser: argparse.ArgumentParser, path: Path) -> Algorithm:
    """Read the algorithm; an unreadable file is a usage error."""
    try:
        return Algorithm.read(path)
    except (OSError, UnicodeDecodeError) as error:
        parser.error(str(error))


def _parser() -> argparse.ArgumentParser:
    """Describe the arguments and options of the command."""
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
    parser.add_argument("--max-steps", type=_positive, default=1_000_000, metavar="N",
                        help="stop the algorithm after N steps, or N turns of for loops in a "
                             "row without any step (%(default)s by default)")
    return parser


def _positive(text: str) -> int:
    """Convert an option to an integer greater than 0."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _argument(text: str) -> Any:
    """Convert an argument of the algorithm: an operation, a file or a value."""
    if text in _OPERATIONS:
        return _OPERATIONS[text]
    if text.endswith(".pram"):
        try:
            return Algorithm.read(text)
        except (OSError, ValueError) as error:
            raise argparse.ArgumentTypeError(f"{text}: {error}") from error
    try:
        return ast.literal_eval(text)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as error:
        raise argparse.ArgumentTypeError(
            f"{text} is not a value, an operation or a .pram file") from error


def _observers(options: argparse.Namespace) -> list[LanguageObserver]:
    """Choose the observer that shows the steps, if one was requested."""
    if options.step:
        return [StepPrinter(pause=wait_for_enter)]
    return [StepPrinter()] if options.trace else []
