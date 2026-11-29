"""Les expressions et les instructions d'un algorithme (patron « interprète »).

Chaque nœud sait s'évaluer ou s'exécuter : en ajouter un ne modifie pas les autres.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, reduce
from operator import index as to_integer
from typing import Any

from unipram.language.arithmetic import calculate
from unipram.language.cells import Cells, filled
from unipram.language.code import Code, UnsupportedError, Value
from unipram.language.errors import PramRuntimeError
from unipram.language.memory import Array, Cell, PrivateNames, SharedNames, Symbol, symbol
from unipram.language.operands import FunctionOperand, LengthOperand, Operand
from unipram.language.runtime import Machine
from unipram.language.steps import Action, Scope
from unipram.language.teams import Everyone, Team
from unipram.source import SourceLine

__all__ = ["Allocate", "Assign", "Binary", "Block", "Call", "Choice", "Constant", "Element",
           "Expression", "Function", "If", "Interval", "Launch", "Lazy", "Length", "Name",
           "Operation", "Parallel", "Pass", "Procedure", "Repeat", "Return", "Statement",
           "Target", "Unary", "While"]


# ---- expressions : évaluées par un PE, pendant un pas --------------------------------------

def _names(*expressions: Expression) -> frozenset[str]:
    return frozenset().union(*(expression.names for expression in expressions))


class Expression(ABC):
    """Une expression peut être évaluée, ou traduite en code compilé.

    La traduction lève ``UnsupportedError`` s'il faut l'interpréteur.
    """

    @property
    @abstractmethod
    def names(self) -> frozenset[str]:
        """Tous les noms utilisés."""

    @abstractmethod
    def evaluate(self, scope: Scope) -> Any:
        """La valeur de l'expression pour un PE."""

    def argument(self, scope: Scope) -> Any:
        """Ce que reçoit une fonction ou une procédure : aussi un tableau ou une fonction."""
        return self.evaluate(scope)

    @abstractmethod
    def lower(self, code: Code) -> Value:
        """La valeur de l'expression, en code compilé."""

    def truth(self, code: Code) -> str:
        """Est-elle vraie ? C'est le texte d'un test, en code compilé."""
        return code.truth(self.lower(code))

    def length(self, code: Code) -> Value:
        """La taille du tableau désigné par l'expression, en code compilé."""
        raise UnsupportedError("ce n'est pas le nom d'un tableau")


@dataclass(frozen=True)
class Target(Expression):
    """Une expression que l'on peut aussi modifier.

    :param name: la variable, ou le tableau.
    """

    name: str

    @abstractmethod
    def assign(self, code: Code, value: Value) -> None:
        """Modifie la case, en code compilé."""

    @abstractmethod
    def cell(self, scope: Scope) -> Cell:
        """La case à modifier."""

    @abstractmethod
    def bind(self, scope: Scope, found: Symbol) -> None:
        """Désigne maintenant ce tableau, retourné par une procédure."""


@dataclass(frozen=True)
class Constant(Expression):
    value: Any

    @property
    def names(self) -> frozenset[str]:
        return _names()

    def evaluate(self, scope: Scope) -> Any:
        return self.value

    def lower(self, code: Code) -> Value:
        return code.constant(self.value)


@dataclass(frozen=True)
class Name(Target):
    @property
    def names(self) -> frozenset[str]:
        return frozenset({self.name})

    def evaluate(self, scope: Scope) -> Any:
        return scope.value(self.name)

    def argument(self, scope: Scope) -> Any:
        return scope.argument(self.name)

    def cell(self, scope: Scope) -> Cell:
        return scope.target(self.name)

    def bind(self, scope: Scope, found: Symbol) -> None:
        scope.bind(self.name, found)

    def lower(self, code: Code) -> Value:
        return code.operand(self.name).load(code, self.name)

    def length(self, code: Code) -> Value:
        return code.operand(self.name).length(code, self.name)

    def assign(self, code: Code, value: Value) -> None:
        code.operand(self.name).assign(code, self.name, value)


@dataclass(frozen=True)
class Element(Target):
    index: Expression

    @property
    def names(self) -> frozenset[str]:
        return _names(self.index) | {self.name}

    def evaluate(self, scope: Scope) -> Any:
        return scope.read(self.cell(scope))

    def cell(self, scope: Scope) -> Cell:
        return scope.element(self.name, self.index.evaluate(scope))

    def bind(self, scope: Scope, found: Symbol) -> None:
        raise LookupError(f"{found.describe()} : une case ne peut pas le contenir")

    def lower(self, code: Code) -> Value:
        return code.operand(self.name).element(code, self.name, self.index.lower(code))

    def assign(self, code: Code, value: Value) -> None:
        index = self.index.lower(code)
        code.operand(self.name).assign_element(code, self.name, index, value)


@dataclass(frozen=True)
class Unary(Expression):
    operator: Callable[[Any], Any]
    operand: Expression

    @property
    def names(self) -> frozenset[str]:
        return _names(self.operand)

    def evaluate(self, scope: Scope) -> Any:
        return self.operator(self.operand.evaluate(scope))

    def lower(self, code: Code) -> Value:
        return calculate(code, self.operator, self.operand.lower(code))


@dataclass(frozen=True)
class Binary(Expression):
    operator: Callable[[Any, Any], Any]
    left: Expression
    right: Expression

    @property
    def names(self) -> frozenset[str]:
        return _names(self.left, self.right)

    def evaluate(self, scope: Scope) -> Any:
        return self.operator(self.left.evaluate(scope), self.right.evaluate(scope))

    def lower(self, code: Code) -> Value:
        return calculate(code, self.operator, self.left.lower(code), self.right.lower(code))


@dataclass(frozen=True)
class Lazy(Expression):
    """``and`` et ``or`` : la suite n'est évaluée que si la valeur vaut encore ``goes_on``."""

    goes_on: bool
    operands: Sequence[Expression]

    @property
    def names(self) -> frozenset[str]:
        return _names(*self.operands)

    def evaluate(self, scope: Scope) -> Any:
        value: Any = self.goes_on
        for operand in self.operands:
            value = operand.evaluate(scope)
            if bool(value) is not self.goes_on:
                return value
        return value

    def lower(self, code: Code) -> Value:
        def then(value: Value, operand: Expression) -> Value:
            branches = (lambda: operand.lower(code)), (lambda: value)
            return code.choose(code.truth(value), *branches[::1 if self.goes_on else -1])

        first, *others = self.operands
        return reduce(then, others, first.lower(code))

    def truth(self, code: Code) -> str:
        first, *others = self.operands
        result = code.let(first.truth(code))
        for operand in others:
            with code.block(f"if {result} == {self.goes_on}:"):
                code.line(f"{result} = {operand.truth(code)}")
        return result


@dataclass(frozen=True)
class Choice(Expression):
    """``yes if test else no``"""

    test: Expression
    yes: Expression
    no: Expression

    @property
    def names(self) -> frozenset[str]:
        return _names(self.test, self.yes, self.no)

    def evaluate(self, scope: Scope) -> Any:
        return (self.yes if self.test.evaluate(scope) else self.no).evaluate(scope)

    def lower(self, code: Code) -> Value:
        return code.choose(self.test.truth(code), lambda: self.yes.lower(code),
                           lambda: self.no.lower(code))

    def truth(self, code: Code) -> str:
        result = code.fresh()
        for header, branch in ((f"if {self.test.truth(code)}:", self.yes), ("else:", self.no)):
            with code.block(header):
                code.line(f"{result} = {branch.truth(code)}")
        return result


@dataclass(frozen=True)
class Call(Expression):
    """L'appel d'une fonction : ``min``, ``len``, ou l'opération reçue par l'algorithme."""

    function: str
    arguments: Sequence[Expression]

    @property
    def names(self) -> frozenset[str]:
        return _names(*self.arguments) | {self.function}

    def evaluate(self, scope: Scope) -> Any:
        function = scope.function(self.function)
        return function(*(argument.argument(scope) for argument in self.arguments))

    def lower(self, code: Code) -> Value:
        return code.operand(self.function).call(code, self.function, self.arguments)


# ---- actions : ce que fait chaque PE pendant un pas, ou pour une boucle --------------------

class Assignment(Action):
    """``cible = valeur``"""

    def __init__(self, target: Target, value: Expression) -> None:
        super().__init__(_names(target, value), target.name)
        self._cell = target
        self._value = value

    def act(self, scope: Scope) -> None:
        value = self._value.evaluate(scope)
        scope.write(self._cell.cell(scope), value)

    def lower(self, code: Code) -> None:
        self._cell.assign(code, self._value.lower(code))


class Question(Action):
    """Le test d'un ``if`` ou d'un ``while``."""

    def __init__(self, test: Expression) -> None:
        super().__init__(_names(test))
        self._test = test

    def act(self, scope: Scope) -> None:
        scope.answer(self._test.evaluate(scope))

    def lower(self, code: Code) -> None:
        code.answer(self._test.truth(code))


class Interval(Action):
    """``range(fin)``, ``range(début, fin)`` ou ``range(début, fin, pas)``"""

    def __init__(self, bounds: Sequence[Expression]) -> None:
        super().__init__(_names(*bounds))
        self._bounds = bounds

    def act(self, scope: Scope) -> range:
        bounds = [bound.evaluate(scope) for bound in self._bounds]
        shown = f"range({', '.join(map(str, bounds))})"
        try:
            return range(*map(to_integer, bounds))
        except TypeError:
            raise LookupError(f"{shown} : il faut des entiers "
                              "(// est la division entière)") from None
        except ValueError:
            raise LookupError(f"{shown} : le pas ne peut pas être nul") from None

    def lower(self, code: Code) -> None:
        bounds = [code.integer(bound.lower(code)) for bound in self._bounds]
        if len(bounds) == 1:
            bounds.insert(0, "0")
        code.turns(*[*bounds, "1"][:3])  # le pas vaut 1 par défaut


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
        if team.members:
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

    @cached_property
    def _action(self) -> Action:
        return Assignment(self.target, self.value)

    def execute(self, machine: Machine, team: Team) -> None:
        machine.step(self.line, team, self._action)


@dataclass(frozen=True)
class If(Statement):
    """Les PE dont le test est vrai exécutent une branche, **puis** les autres la seconde."""

    test: Expression
    yes: Block
    no: Block

    @cached_property
    def _action(self) -> Action:
        return Question(self.test)

    def execute(self, machine: Machine, team: Team) -> None:
        split = machine.step(self.line, team, self._action)
        self.yes.execute(machine, team.only(split.yes))
        self.no.execute(machine, team.only(split.no))


@dataclass(frozen=True)
class While(Statement):
    """Un PE dont le test devient faux attend que les autres aient fini."""

    test: Expression
    body: Block

    @cached_property
    def _action(self) -> Action:
        return Question(self.test)

    def execute(self, machine: Machine, team: Team) -> None:
        while team.members:
            team = team.only(machine.step(self.line, team, self._action).yes)
            self.body.execute(machine, team)


@dataclass(frozen=True)
class Repeat(Statement):
    """``for i in range(...)`` : une boucle séquentielle, aussi permise pour chaque PE."""

    variable: str
    values: Interval
    body: Block

    def execute(self, machine: Machine, team: Team) -> None:
        for members in machine.turns(self.line, team, self.values).play(self.variable):
            self.body.execute(machine, team.only(members))


@dataclass(frozen=True)
class Parallel(Statement):
    """``for i in range(...) in parallel`` : un PE par valeur, avec ses variables privées."""

    variables: Sequence[str]
    ranges: Sequence[Interval]
    body: Block

    def execute(self, machine: Machine, team: Team) -> None:
        ranges = [machine.evaluate_once(self.line, team, values.act) for values in self.ranges]
        names = PrivateNames(dict(zip(self.variables, ranges, strict=True)), team.names)
        self.body.execute(machine, Team(names, Everyone(names.size)))
        team.names.forget(names.own)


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
        names = team.names
        for pe, cells in machine.evaluate(self.line, team, self._cells):
            names.bind(self.name, pe, Array(self.name, cells, names.parallel))

    def _cells(self, scope: Scope) -> Cells:
        size, value = self.size.evaluate(scope), self.value.evaluate(scope)
        try:
            length = to_integer(size)
        except TypeError:
            raise LookupError(f"{self.name} = array({size}) : la taille est un entier "
                              "(// est la division entière)") from None
        if length < 0:
            raise LookupError(f"{self.name} = array({size}) : la taille est négative")
        return filled(length, value)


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

    @cached_property
    def assign(self) -> Assign | None:
        """L'affectation, si la fonction est une simple fonction de calcul."""
        return Assign(self.line, self.target, self.call) if self.target else None

    def execute(self, machine: Machine, team: Team) -> None:
        function = team.names.find(self.call.function, next(iter(team.members)))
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
        if statement.assign is None:
            raise PramRuntimeError(statement.line,
                                   f"le résultat de {self.name} n'est pas utilisé")
        statement.assign.execute(machine, team)

    def operand(self, written: bool) -> Operand:
        return FunctionOperand(self._function)


class Length(Operation):
    """``len`` : la taille d'un tableau, que tous les PE connaissent."""

    def __init__(self) -> None:
        super().__init__("len", len)

    def __call__(self, *arguments: Any) -> Any:
        if [type(argument) for argument in arguments] != [Array]:
            raise LookupError("len attend un tableau : len(T)")
        return self._function(*arguments)

    def operand(self, written: bool) -> Operand:
        return LengthOperand()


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
        if team.names.parallel:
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
            self._body.execute(machine, Team(SharedNames(names), Everyone(1)))
        except ReturnSignal as signal:
            return signal.value
        return None
