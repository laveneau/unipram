"""Les expressions et les instructions d'un algorithme (patron « interprète »).

Chaque nœud sait s'évaluer ou s'exécuter : en ajouter un ne modifie pas les autres.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from operator import index as to_integer
from typing import Any

from unipram.language.errors import PramRuntimeError
from unipram.language.memory import Array, Cell, Names, Symbol, Variable, symbol
from unipram.language.runtime import Machine, Scope, Team
from unipram.source import SourceLine

__all__ = ["Allocate", "Assign", "Binary", "Block", "Call", "Choice", "Constant", "Element",
           "Expression", "Function", "If", "Interval", "Launch", "Lazy", "Length", "Name",
           "Operation", "Parallel", "Pass", "Procedure", "Repeat", "Return", "Statement",
           "Target", "Unary", "While"]


# ---- expressions : évaluées par un PE, pendant un pas --------------------------------------

class Expression(ABC):
    @abstractmethod
    def evaluate(self, scope: Scope) -> Any:
        """La valeur de l'expression pour un PE."""

    def argument(self, scope: Scope) -> Any:
        """Ce que reçoit une fonction ou une procédure : aussi un tableau ou une fonction."""
        return self.evaluate(scope)


class Target(Expression):
    """Une expression que l'on peut aussi modifier."""

    @abstractmethod
    def cell(self, scope: Scope) -> Cell:
        """La case à modifier."""

    @abstractmethod
    def bind(self, scope: Scope, found: Symbol) -> None:
        """Désigne maintenant ce tableau, retourné par une procédure."""


@dataclass(frozen=True)
class Constant(Expression):
    value: Any

    def evaluate(self, scope: Scope) -> Any:
        return self.value


@dataclass(frozen=True)
class Name(Target):
    name: str

    def evaluate(self, scope: Scope) -> Any:
        return scope.value(self.name)

    def argument(self, scope: Scope) -> Any:
        return scope.argument(self.name)

    def cell(self, scope: Scope) -> Cell:
        return scope.target(self.name)

    def bind(self, scope: Scope, found: Symbol) -> None:
        scope.bind(self.name, found)


@dataclass(frozen=True)
class Element(Target):
    array: str
    index: Expression

    def evaluate(self, scope: Scope) -> Any:
        return scope.read(self.cell(scope))

    def cell(self, scope: Scope) -> Cell:
        return scope.element(self.array, self.index.evaluate(scope))

    def bind(self, scope: Scope, found: Symbol) -> None:
        raise LookupError(f"{found.describe()} : une case ne peut pas le contenir")


@dataclass(frozen=True)
class Unary(Expression):
    operator: Callable[[Any], Any]
    operand: Expression

    def evaluate(self, scope: Scope) -> Any:
        return self.operator(self.operand.evaluate(scope))


@dataclass(frozen=True)
class Binary(Expression):
    operator: Callable[[Any, Any], Any]
    left: Expression
    right: Expression

    def evaluate(self, scope: Scope) -> Any:
        return self.operator(self.left.evaluate(scope), self.right.evaluate(scope))


@dataclass(frozen=True)
class Lazy(Expression):
    """``and`` et ``or`` : la suite n'est évaluée que si la valeur vaut encore ``goes_on``."""

    goes_on: bool
    operands: Sequence[Expression]

    def evaluate(self, scope: Scope) -> Any:
        value: Any = self.goes_on
        for operand in self.operands:
            value = operand.evaluate(scope)
            if bool(value) is not self.goes_on:
                return value
        return value


@dataclass(frozen=True)
class Choice(Expression):
    """``yes if test else no``"""

    test: Expression
    yes: Expression
    no: Expression

    def evaluate(self, scope: Scope) -> Any:
        return (self.yes if self.test.evaluate(scope) else self.no).evaluate(scope)


@dataclass(frozen=True)
class Call(Expression):
    """L'appel d'une fonction : ``min``, ``len``, ou l'opération reçue par l'algorithme."""

    function: str
    arguments: Sequence[Expression]

    def evaluate(self, scope: Scope) -> Any:
        function = scope.function(self.function)
        return function(*(argument.argument(scope) for argument in self.arguments))


@dataclass(frozen=True)
class Interval(Expression):
    """``range(fin)``, ``range(début, fin)`` ou ``range(début, fin, pas)``"""

    bounds: Sequence[Expression]

    def evaluate(self, scope: Scope) -> range:
        bounds = [bound.evaluate(scope) for bound in self.bounds]
        shown = f"range({', '.join(map(str, bounds))})"
        try:
            return range(*map(to_integer, bounds))
        except TypeError:
            raise LookupError(f"{shown} : il faut des entiers "
                              "(// est la division entière)") from None
        except ValueError:
            raise LookupError(f"{shown} : le pas ne peut pas être nul") from None


# ---- instructions : exécutées par tous les PE actifs, au même rythme ------------------------

@dataclass(frozen=True)
class Statement(ABC):
    line: SourceLine

    @property
    def is_empty(self) -> bool:
        """Cette instruction ne fait-elle rien ?"""
        return False

    @abstractmethod
    def execute(self, machine: Machine, team: Team) -> None:
        """Fait exécuter l'instruction par les PE de ``team``."""


@dataclass(frozen=True)
class Block:
    """Des instructions à la suite ; sans PE actif, aucune n'est exécutée."""

    statements: Sequence[Statement]

    @property
    def is_empty(self) -> bool:
        return all(statement.is_empty for statement in self.statements)

    def execute(self, machine: Machine, team: Team) -> None:
        if team.processors:
            for statement in self.statements:
                statement.execute(machine, team)


@dataclass(frozen=True)
class Pass(Statement):
    """``pass``, ou un texte seul : ne coûte rien."""

    @property
    def is_empty(self) -> bool:
        return True

    def execute(self, machine: Machine, team: Team) -> None:
        pass


@dataclass(frozen=True)
class Assign(Statement):
    target: Target
    value: Expression

    def execute(self, machine: Machine, team: Team) -> None:
        machine.step(self.line, team, self._assign)

    def _assign(self, scope: Scope) -> None:
        value = self.value.evaluate(scope)
        scope.write(self.target.cell(scope), value)


@dataclass(frozen=True)
class If(Statement):
    """Les PE dont le test est vrai exécutent une branche, **puis** les autres la seconde."""

    test: Expression
    yes: Block
    no: Block

    def execute(self, machine: Machine, team: Team) -> None:
        chosen, others = machine.test(self.line, team, self.test.evaluate)
        self.yes.execute(machine, chosen)
        self.no.execute(machine, others)


@dataclass(frozen=True)
class While(Statement):
    """Un PE dont le test devient faux attend que les autres aient fini."""

    test: Expression
    body: Block

    def execute(self, machine: Machine, team: Team) -> None:
        while team.processors:
            team, _ = machine.test(self.line, team, self.test.evaluate)
            self.body.execute(machine, team)


@dataclass(frozen=True)
class Repeat(Statement):
    """``for i in range(...)`` : une boucle séquentielle, aussi permise pour chaque PE."""

    variable: str
    values: Interval
    body: Block

    def execute(self, machine: Machine, team: Team) -> None:
        ranges = machine.evaluate(self.line, team, self.values.evaluate)
        for turn in range(max(len(values) for _, values in ranges)):
            active = [(pe, values[turn]) for pe, values in ranges if turn < len(values)]
            for pe, value in active:
                pe.names.bind(self.variable,
                              Variable(self.variable, value, team.parallel))
            self.body.execute(machine, team.only(pe for pe, _ in active))


@dataclass(frozen=True)
class Parallel(Statement):
    """``for i in range(...) in parallel`` : un PE par valeur, avec ses variables privées."""

    variables: Sequence[str]
    ranges: Sequence[Interval]
    body: Block

    def execute(self, machine: Machine, team: Team) -> None:
        numbers = product(*(machine.evaluate_once(self.line, team, values.evaluate)
                            for values in self.ranges))
        workers = team.spread(self.variables, numbers)
        self.body.execute(machine, workers)
        team.join(workers)


@dataclass(frozen=True)
class Allocate(Statement):
    """``aux = array(n)`` ou ``aux = array(n, valeur)`` : ce n'est pas un pas.

    Le tableau est partagé dans la partie séquentielle. Dans une boucle parallèle, chaque
    PE a le sien.
    """

    name: str
    size: Expression
    value: Expression

    def execute(self, machine: Machine, team: Team) -> None:
        for pe, values in machine.evaluate(self.line, team, self._values):
            pe.names.bind(self.name, Array(self.name, values, team.parallel))

    def _values(self, scope: Scope) -> list[Any]:
        size, value = self.size.evaluate(scope), self.value.evaluate(scope)
        try:
            cells = range(to_integer(size))
        except TypeError:
            raise LookupError(f"{self.name} = array({size}) : la taille est un entier "
                              "(// est la division entière)") from None
        if size < 0:
            raise LookupError(f"{self.name} = array({size}) : la taille est négative")
        return [value for _ in cells]


class ReturnSignal(Exception):  # noqa: N818 (ce n'est pas une erreur)
    """Interrompt une procédure et transmet son résultat."""

    def __init__(self, value: Any) -> None:
        super().__init__()
        self.value = value


@dataclass(frozen=True)
class Return(Statement):
    """``return``, dans la partie séquentielle : ce n'est pas un pas."""

    value: Expression

    def execute(self, machine: Machine, team: Team) -> None:
        raise ReturnSignal(machine.evaluate_once(self.line, team, self.value.argument))


@dataclass(frozen=True)
class Launch(Statement):
    """Un appel qui forme toute l'instruction : ``scan(X)``, ou ``total = reduce(X)``."""

    target: Target | None
    call: Call

    def execute(self, machine: Machine, team: Team) -> None:
        function = team.processors[0].names.find(self.call.function)
        if not isinstance(function, Function):
            raise PramRuntimeError(self.line, f"{self.call.function} n'est pas une fonction")
        function.launch(self, machine, team)


class Function(Symbol):
    """Ce que l'on peut appeler : une fonction de calcul ou une procédure."""

    def __init__(self, name: str) -> None:
        self.name = name

    def describe(self) -> str:
        return f"{self.name} est une fonction"

    def target(self) -> Cell:
        raise LookupError(f"{self.describe()} : choisissez un autre nom")

    @abstractmethod
    def __call__(self, *arguments: Any) -> Any:
        """Le résultat, quand un PE appelle la fonction dans une expression."""

    @abstractmethod
    def launch(self, statement: Launch, machine: Machine, team: Team) -> None:
        """Exécute un appel qui forme toute une instruction."""


class Operation(Function):
    """Une fonction de calcul (``min``, l'opération d'un SCAN...) : un PE l'appelle."""

    def __init__(self, name: str, function: Callable[..., Any]) -> None:
        super().__init__(name)
        self._function = function

    def __call__(self, *arguments: Any) -> Any:
        for argument in arguments:
            if isinstance(argument, Symbol):
                raise LookupError(f"{self.name} : {argument.describe()}, pas une valeur")
        return self._function(*arguments)

    def launch(self, statement: Launch, machine: Machine, team: Team) -> None:
        if statement.target is None:
            raise PramRuntimeError(statement.line,
                                   f"le résultat de {self.name} n'est pas utilisé")
        Assign(statement.line, statement.target, statement.call).execute(machine, team)


class Length(Operation):
    """``len`` : la taille d'un tableau, que tous les PE connaissent."""

    def __init__(self) -> None:
        super().__init__("len", len)

    def __call__(self, *arguments: Any) -> Any:
        if [type(argument) for argument in arguments] != [Array]:
            raise LookupError("len attend un tableau : len(T)")
        return self._function(*arguments)


class Procedure(Function):
    """``def nom(paramètres)`` ; elle modifie les tableaux qu'elle reçoit.

    :param environment: les procédures du même texte et les fonctions de calcul.
    """

    def __init__(self, name: str, parameters: Sequence[str], body: Block,
                 environment: Mapping[str, Symbol]) -> None:
        super().__init__(name)
        self.parameters = parameters
        self._body = body
        self._environment = environment

    @property
    def is_empty(self) -> bool:
        """Ne contient-elle que ``pass`` et des textes ?"""
        return self._body.is_empty

    def __call__(self, *arguments: Any) -> Any:
        raise LookupError(f"{self.name} est une procédure : appelez-la seule, sur sa propre "
                          "ligne, dans la partie séquentielle")

    def launch(self, statement: Launch, machine: Machine, team: Team) -> None:
        line, target = statement.line, statement.target
        if team.parallel:
            raise PramRuntimeError(line, f"{self.name} est une procédure : un PE ne peut pas "
                                         "l'appeler")
        arguments = [machine.evaluate_once(line, team, argument.argument)
                     for argument in statement.call.arguments]
        if len(arguments) != len(self.parameters):
            raise PramRuntimeError(line, f"{self.name} attend {len(self.parameters)} "
                                         f"argument(s), {len(arguments)} reçu(s)")
        with machine.call(line, self.name):
            value = self.run(machine, arguments)
        if target is None:
            return
        if isinstance(value, Symbol):
            machine.evaluate_once(line, team, lambda scope: target.bind(scope, value))
        else:
            Assign(line, target, Constant(value)).execute(machine, team)

    def run(self, machine: Machine, arguments: Sequence[Any]) -> Any:
        """Exécute la procédure et retourne son résultat."""
        names = dict(self._environment)
        names.update((name, symbol(name, value))
                     for name, value in zip(self.parameters, arguments, strict=True))
        try:
            self._body.execute(machine, Team.sequential(Names(names)))
        except ReturnSignal as signal:
            return signal.value
        return None
