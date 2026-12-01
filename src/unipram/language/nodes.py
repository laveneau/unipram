"""The expressions and the statements of an algorithm (the interpreter pattern).

Each node can evaluate or run itself: adding one does not change the others.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, reduce
from operator import index as to_integer
from typing import Any

from unipram.language.arithmetic import calculate
from unipram.language.cells import filled
from unipram.language.code import Code, UnsupportedError, Value
from unipram.language.errors import PramRuntimeError, describe
from unipram.language.memory import (
    Array,
    Cell,
    Passable,
    PlainValue,
    PrivateNames,
    SharedNames,
    Symbol,
)
from unipram.language.operands import FunctionOperand, LengthOperand, Operand
from unipram.language.runtime import MAX_PROCESSORS, Machine
from unipram.language.steps import Action, Scope
from unipram.language.teams import Everyone, Team
from unipram.language.values import MAX_CELLS, accepted
from unipram.source import SourceLine

__all__ = ["Allocate", "Assign", "Binary", "Block", "Call", "Choice", "Constant", "Element",
           "Expression", "Function", "If", "Interval", "Launch", "Lazy", "Length", "Name",
           "Operation", "Parallel", "Pass", "Procedure", "Repeat", "Return", "Statement",
           "Target", "Unary", "While"]


# ---- expressions: evaluated by a PE, during a step ------------------------------------------

def _names(*expressions: Expression) -> frozenset[str]:
    """All the names used by these expressions."""
    return frozenset().union(*(expression.names for expression in expressions))


class Expression(ABC):
    """An expression can be evaluated, or translated to compiled code.

    The translation raises ``UnsupportedError`` if the interpreter is needed.
    """

    @property
    @abstractmethod
    def names(self) -> frozenset[str]:
        """All the names it uses."""

    @abstractmethod
    def evaluate(self, scope: Scope) -> Any:
        """The value of the expression for a PE."""

    def argument(self, scope: Scope) -> Passable:
        """What a procedure receives: possibly an array or a function."""
        return PlainValue(self.evaluate(scope))

    def size(self, scope: Scope) -> int:
        """The size of the array that the expression refers to."""
        raise LookupError("len expects an array: len(T)")

    @abstractmethod
    def lower(self, code: Code) -> Value:
        """The value of the expression, in compiled code."""

    def truth(self, code: Code) -> str:
        """Is it true? This is the text of a test, in compiled code."""
        return code.truth(self.lower(code))

    def length(self, code: Code) -> Value:
        """The size of the array that the expression refers to, in compiled code."""
        raise UnsupportedError("this is not the name of an array")


@dataclass(frozen=True)
class Target(Expression):
    """An expression that can also be changed.

    :param name: the variable, or the array.
    """

    name: str

    @abstractmethod
    def assign(self, code: Code, value: Value) -> None:
        """Change the cell, in compiled code."""

    @abstractmethod
    def cell(self, scope: Scope) -> Cell:
        """The cell to change."""

    @abstractmethod
    def bind(self, scope: Scope, found: Symbol) -> None:
        """Now refer to this array, returned by a procedure."""


@dataclass(frozen=True)
class Constant(Expression):
    """A number, a boolean or ``None``."""

    value: Any

    @property
    def names(self) -> frozenset[str]:
        """A constant uses no name."""
        return _names()

    def evaluate(self, scope: Scope) -> Any:
        """The constant itself."""
        return self.value

    def lower(self, code: Code) -> Value:
        """Write the constant in the compiled code."""
        return code.constant(self.value)


@dataclass(frozen=True)
class Name(Target):
    """A name: a variable, an array or a function."""

    @property
    def names(self) -> frozenset[str]:
        """Only this name."""
        return frozenset({self.name})

    def evaluate(self, scope: Scope) -> Any:
        """Read the variable."""
        return scope.value(self.name)

    def argument(self, scope: Scope) -> Passable:
        """A copy of the variable, or the array (or function) itself."""
        return scope.argument(self.name)

    def size(self, scope: Scope) -> int:
        """The size of this array."""
        return scope.size(self.name)

    def cell(self, scope: Scope) -> Cell:
        """The cell of the variable, created if needed."""
        return scope.target(self.name)

    def bind(self, scope: Scope, found: Symbol) -> None:
        """The name now refers to the array."""
        scope.bind(self.name, found)

    def lower(self, code: Code) -> Value:
        """Read the variable, in compiled code."""
        return code.operand(self.name).load(code, self.name)

    def length(self, code: Code) -> Value:
        """The size of this array, in compiled code."""
        return code.operand(self.name).length(code, self.name)

    def assign(self, code: Code, value: Value) -> None:
        """Change the variable, in compiled code."""
        code.operand(self.name).assign(code, self.name, value)


@dataclass(frozen=True)
class Element(Target):
    """A cell of an array: ``name[index]``."""

    index: Expression

    @property
    def names(self) -> frozenset[str]:
        """The array, and the names used by the index."""
        return _names(self.index) | {self.name}

    def evaluate(self, scope: Scope) -> Any:
        """Read the cell."""
        return scope.read(self.cell(scope))

    def cell(self, scope: Scope) -> Cell:
        """Evaluate the index, then find the cell."""
        return scope.element(self.name, self.index.evaluate(scope))

    def bind(self, scope: Scope, found: Symbol) -> None:
        """Refused: a cell only contains a value."""
        raise LookupError(f"{found.describe()}: a cell cannot contain it")

    def lower(self, code: Code) -> Value:
        """Read the cell, in compiled code."""
        return code.operand(self.name).element(code, self.name, self.index.lower(code))

    def assign(self, code: Code, value: Value) -> None:
        """Change the cell, in compiled code."""
        index = self.index.lower(code)
        code.operand(self.name).assign_element(code, self.name, index, value)


@dataclass(frozen=True)
class Unary(Expression):
    """An operator with one operand, for example ``-x``."""

    operator: Callable[[Any], Any]
    operand: Expression

    @property
    def names(self) -> frozenset[str]:
        """The names used by the operand."""
        return _names(self.operand)

    def evaluate(self, scope: Scope) -> Any:
        """Apply the operator to the value of the operand."""
        return self.operator(self.operand.evaluate(scope))

    def lower(self, code: Code) -> Value:
        """Compute the operand, then the result, in compiled code."""
        return calculate(code, self.operator, self.operand.lower(code))


@dataclass(frozen=True)
class Binary(Expression):
    """An operator with two operands, or a comparison of two values."""

    operator: Callable[[Any, Any], Any]
    left: Expression
    right: Expression

    @property
    def names(self) -> frozenset[str]:
        """The names used by both operands."""
        return _names(self.left, self.right)

    def evaluate(self, scope: Scope) -> Any:
        """Apply the operator to both values, the left one first."""
        return self.operator(self.left.evaluate(scope), self.right.evaluate(scope))

    def lower(self, code: Code) -> Value:
        """Compute both operands, then the result, in compiled code."""
        return calculate(code, self.operator, self.left.lower(code), self.right.lower(code))


@dataclass(frozen=True)
class Lazy(Expression):
    """``and`` and ``or``: the next value is evaluated only if this one is ``goes_on``."""

    goes_on: bool
    operands: Sequence[Expression]

    @property
    def names(self) -> frozenset[str]:
        """The names used by all the operands, even those that are not evaluated."""
        return _names(*self.operands)

    def evaluate(self, scope: Scope) -> Any:
        """Evaluate the operands until one gives the answer, and return its value."""
        value: Any = self.goes_on
        for operand in self.operands:
            value = operand.evaluate(scope)
            if bool(value) is not self.goes_on:
                return value
        return value

    def lower(self, code: Code) -> Value:
        """Compute each operand only if the previous ones do not give the answer."""

        def then(value: Value, operand: Expression) -> Value:
            branches = (lambda: operand.lower(code)), (lambda: value)
            return code.choose(code.truth(value), *branches[::1 if self.goes_on else -1])

        first, *others = self.operands
        return reduce(then, others, first.lower(code))

    def truth(self, code: Code) -> str:
        """The same tests, but only true or false is kept: the types can differ."""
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
        """The names used by the test and by both values."""
        return _names(self.test, self.yes, self.no)

    def evaluate(self, scope: Scope) -> Any:
        """Evaluate the test, then only the chosen value."""
        return (self.yes if self.test.evaluate(scope) else self.no).evaluate(scope)

    def lower(self, code: Code) -> Value:
        """Compute only the chosen value; both must have the same type."""
        return code.choose(self.test.truth(code), lambda: self.yes.lower(code),
                           lambda: self.no.lower(code))

    def truth(self, code: Code) -> str:
        """The same choice, but only true or false is kept: the types can differ."""
        result = code.fresh()
        for header, branch in ((f"if {self.test.truth(code)}:", self.yes), ("else:", self.no)):
            with code.block(header):
                code.line(f"{result} = {branch.truth(code)}")
        return result


@dataclass(frozen=True)
class Call(Expression):
    """A call to a function: ``min``, ``len``, or the operation given to the algorithm."""

    function: str
    arguments: Sequence[Expression]

    @property
    def names(self) -> frozenset[str]:
        """The function, and the names used by the arguments."""
        return _names(*self.arguments) | {self.function}

    def evaluate(self, scope: Scope) -> Any:
        """Find the function, which then evaluates its arguments."""
        return scope.function(self.function).call(scope, self.arguments)

    def lower(self, code: Code) -> Value:
        """Call the function, in compiled code."""
        return code.operand(self.function).call(code, self.function, self.arguments)


# ---- actions: what each PE does during a step, or for a loop --------------------------------

class Assignment(Action):
    """``target = value``"""

    def __init__(self, target: Target, value: Expression) -> None:
        super().__init__(_names(target, value), target.name)
        self._cell = target
        self._value = value

    def act(self, scope: Scope) -> None:
        """Compute the value, then write it."""
        value = self._value.evaluate(scope)
        scope.write(self._cell.cell(scope), value)

    def lower(self, code: Code) -> None:
        """Do the same, in compiled code."""
        self._cell.assign(code, self._value.lower(code))


class Question(Action):
    """The test of an ``if`` or a ``while``."""

    def __init__(self, test: Expression) -> None:
        super().__init__(_names(test))
        self._test = test

    def act(self, scope: Scope) -> None:
        """Evaluate the test, then record the answer."""
        scope.answer(self._test.evaluate(scope))

    def lower(self, code: Code) -> None:
        """Do the same, in compiled code."""
        code.answer(self._test.truth(code))


class Interval(Action):
    """``range(stop)``, ``range(start, stop)`` or ``range(start, stop, step)``"""

    def __init__(self, bounds: Sequence[Expression]) -> None:
        super().__init__(_names(*bounds))
        self._bounds = bounds

    def act(self, scope: Scope) -> range:
        """The ``range`` of this PE; its bounds must be integers."""
        bounds = [bound.evaluate(scope) for bound in self._bounds]
        shown = f"range({', '.join(map(str, bounds))})"
        try:
            return range(*map(to_integer, bounds))
        except TypeError:
            raise LookupError(f"{shown}: integers are needed "
                              "(// is the integer division)") from None
        except ValueError:
            raise LookupError(f"{shown}: the step cannot be zero") from None

    def lower(self, code: Code) -> None:
        """Compute the start, stop and step of each PE."""
        bounds = [code.integer(bound.lower(code)) for bound in self._bounds]
        if len(bounds) == 1:
            bounds.insert(0, "0")
        code.turns(*[*bounds, "1"][:3])  # the default step is 1


# ---- statements: run by all the active PEs, in lockstep --------------------------------------

@dataclass(frozen=True)
class Statement(ABC):
    """A statement, which all the active PEs run together."""

    line: SourceLine

    @property
    def is_empty(self) -> bool:
        """Does this statement do nothing?"""
        return False

    @abstractmethod
    def execute(self, machine: Machine, team: Team) -> None:
        """Have the PEs of ``team`` run the statement."""


@dataclass(frozen=True)
class Block:
    """Consecutive statements; without any active PE, none of them is run."""

    statements: Sequence[Statement]

    @property
    def is_empty(self) -> bool:
        """True if all its statements are empty."""
        return all(statement.is_empty for statement in self.statements)

    def execute(self, machine: Machine, team: Team) -> None:
        """Run the statements one after another, unless no PE is active."""
        if not team.members:
            return
        for statement in self.statements:
            try:
                statement.execute(machine, team)
            except (MemoryError, RecursionError) as error:
                raise PramRuntimeError(statement.line, describe(error)) from None


@dataclass(frozen=True)
class Pass(Statement):
    """``pass``, or a text on its own: costs nothing."""

    @property
    def is_empty(self) -> bool:
        """Always true."""
        return True

    def execute(self, machine: Machine, team: Team) -> None:
        """Do nothing: this is not a step."""
        pass


@dataclass(frozen=True)
class Assign(Statement):
    """``target = value``: one step."""

    target: Target
    value: Expression

    @cached_property
    def _action(self) -> Action:
        """What each PE does during the step."""
        return Assignment(self.target, self.value)

    def execute(self, machine: Machine, team: Team) -> None:
        """Do the step."""
        machine.step(self.line, team, self._action)


@dataclass(frozen=True)
class If(Statement):
    """The PEs whose test is true run one branch, **then** the others run the second one."""

    test: Expression
    yes: Block
    no: Block

    @cached_property
    def _action(self) -> Action:
        """The test of each PE."""
        return Question(self.test)

    def execute(self, machine: Machine, team: Team) -> None:
        """Do the step of the test, then run one branch after the other."""
        split = machine.step(self.line, team, self._action)
        self.yes.execute(machine, team.only(split.yes))
        self.no.execute(machine, team.only(split.no))


@dataclass(frozen=True)
class While(Statement):
    """A PE whose test becomes false waits until the others have finished."""

    test: Expression
    body: Block

    @cached_property
    def _action(self) -> Action:
        """The test of each PE."""
        return Question(self.test)

    def execute(self, machine: Machine, team: Team) -> None:
        """A PE stops when its test is false; the others go on, one step per test."""
        while team.members:
            team = team.only(machine.step(self.line, team, self._action).yes)
            self.body.execute(machine, team)


@dataclass(frozen=True)
class Repeat(Statement):
    """``for i in range(...)``: a sequential loop, which each PE can also use."""

    variable: str
    values: Interval
    body: Block

    def execute(self, machine: Machine, team: Team) -> None:
        """Run the body once per turn; a PE stops when its ``range`` is finished."""
        for members in machine.turns(self.line, team, self.values).play(self.variable):
            machine.turn(self.line)
            self.body.execute(machine, team.only(members))


@dataclass(frozen=True)
class Parallel(Statement):
    """``for i in range(...) in parallel``: one PE per value, with its private variables."""

    variables: Sequence[str]
    ranges: Sequence[Interval]
    body: Block

    def execute(self, machine: Machine, team: Team) -> None:
        """Create the PEs, run the body, then forget the private names."""
        ranges = [machine.evaluate_once(self.line, team, values.act) for values in self.ranges]
        names = PrivateNames(dict(zip(self.variables, ranges, strict=True)), team.names)
        if names.size > MAX_PROCESSORS:
            raise PramRuntimeError(self.line, f"too many PEs (at most {MAX_PROCESSORS})")
        self.body.execute(machine, Team(names, Everyone(names.size)))
        team.names.forget(names.own)


@dataclass(frozen=True)
class Allocate(Statement):
    """``aux = array(n)`` or ``aux = array(n, value)``: this is not a step.

    In the sequential part, the array is shared. In a parallel loop, each PE has its own.
    """

    name: str
    size: Expression
    value: Expression

    def execute(self, machine: Machine, team: Team) -> None:
        """Create the array of each PE: this is not a step."""
        names = team.names
        contents = machine.evaluate(self.line, team, self._content)
        if sum(size for _, (size, _) in contents) > MAX_CELLS:
            raise PramRuntimeError(self.line,
                                   f"{self.name}: too many cells (at most {MAX_CELLS})")
        for pe, (size, value) in contents:
            names.bind(self.name, pe, Array(self.name, filled(size, value), names.parallel))

    def _content(self, scope: Scope) -> tuple[int, Any]:
        """The size of the array, and the first value of its cells."""
        size, value = self.size.evaluate(scope), self.value.evaluate(scope)
        try:
            length = to_integer(size)
        except TypeError:
            raise LookupError(f"{self.name} = array({size}): the size must be an integer "
                              "(// is the integer division)") from None
        if length < 0:
            raise LookupError(f"{self.name} = array({size}): the size is negative")
        return length, accepted(value)


class ReturnSignal(Exception):  # noqa: N818 (this is not an error)
    """Stops a procedure and carries its result."""

    def __init__(self, value: Passable) -> None:
        super().__init__()
        self.value = value


@dataclass(frozen=True)
class Return(Statement):
    """``return``, in the sequential part: this is not a step."""

    value: Expression

    def execute(self, machine: Machine, team: Team) -> None:
        """Stop the procedure; its caller receives the result."""
        raise ReturnSignal(machine.evaluate_once(self.line, team, self.value.argument))


@dataclass(frozen=True)
class Launch(Statement):
    """A call that is a whole statement: ``scan(X)``, or ``total = reduce(X)``."""

    target: Target | None
    call: Call

    @cached_property
    def assign(self) -> Assign | None:
        """The assignment, if the function is a simple computation."""
        return Assign(self.line, self.target, self.call) if self.target else None

    def execute(self, machine: Machine, team: Team) -> None:
        """Find the function and let it decide how to run the call."""
        try:
            function = team.names.function(self.call.function, next(iter(team.members)))
        except LookupError as error:
            raise PramRuntimeError(self.line, str(error)) from None
        function.launch(self, machine, team)


@dataclass(frozen=True)
class _Result:
    """Puts the result of a procedure in ``target``."""

    target: Target
    line: SourceLine
    machine: Machine
    team: Team

    def bind(self, found: Symbol) -> None:
        """The target now refers to the array or the function."""
        self.machine.evaluate_once(self.line, self.team,
                                   lambda scope: self.target.bind(scope, found))

    def assign(self, value: Any) -> None:
        """Assign the value to the target, as in an ordinary line."""
        Assign(self.line, self.target, Constant(value)).execute(self.machine, self.team)


class Function(Symbol):
    """What can be called: a computation or a procedure."""

    def __init__(self, name: str) -> None:
        self.name = name

    def describe(self) -> str:
        """"f is a function"."""
        return f"{self.name} is a function"

    def target(self) -> Cell:
        """Refused: a function cannot be replaced by a value."""
        raise LookupError(f"{self.describe()}: choose another name")

    def function(self, name: str) -> Function:
        """The function itself."""
        return self

    @abstractmethod
    def call(self, scope: Scope, arguments: Sequence[Expression]) -> Any:
        """The result, when a PE calls the function in an expression."""

    @abstractmethod
    def launch(self, statement: Launch, machine: Machine, team: Team) -> None:
        """Run a call that is a whole statement."""


class Operation(Function):
    """A computation (``min``, the operation of a SCAN...): one PE calls it."""

    def __init__(self, name: str, function: Callable[..., Any]) -> None:
        super().__init__(name)
        self._function = function

    def call(self, scope: Scope, arguments: Sequence[Expression]) -> Any:
        """Evaluate the arguments, then compute the result."""
        return accepted(self._function(*(argument.evaluate(scope)
                                         for argument in arguments)))

    def launch(self, statement: Launch, machine: Machine, team: Team) -> None:
        """An ordinary assignment; without one, the result would be lost."""
        if statement.assign is None:
            raise PramRuntimeError(statement.line,
                                   f"the result of {self.name} is not used")
        statement.assign.execute(machine, team)

    def operand(self, written: bool) -> Operand:
        """A computation."""
        return FunctionOperand(self._function)


class Length(Operation):
    """``len``: the size of an array, which all the PEs know."""

    def __init__(self) -> None:
        super().__init__("len", len)

    def call(self, scope: Scope, arguments: Sequence[Expression]) -> Any:
        """The size of the array, which must be the only argument."""
        if len(arguments) != 1:
            raise LookupError("len expects an array: len(T)")
        return arguments[0].size(scope)

    def operand(self, written: bool) -> Operand:
        """``len`` itself."""
        return LengthOperand()


class Procedure(Function):
    """``def name(parameters)``; it changes the arrays it receives.

    :param environment: the procedures of the same text and the computations.
    """

    def __init__(self, name: str, parameters: Sequence[str], body: Block,
                 environment: Mapping[str, Symbol]) -> None:
        super().__init__(name)
        self.parameters = parameters
        self._body = body
        self._environment = environment

    @property
    def is_empty(self) -> bool:
        """Does it only contain ``pass`` and texts?"""
        return self._body.is_empty

    def call(self, scope: Scope, arguments: Sequence[Expression]) -> Any:
        """Refused: an expression cannot call a procedure."""
        raise LookupError(f"{self.name} is a procedure: call it alone, on its own line, "
                          "in the sequential part")

    def launch(self, statement: Launch, machine: Machine, team: Team) -> None:
        """Run the procedure with its arguments, then give its result to the target."""
        line, target = statement.line, statement.target
        if team.names.parallel:
            raise PramRuntimeError(line, f"{self.name} is a procedure: a PE cannot "
                                         "call it")
        arguments = [machine.evaluate_once(line, team, argument.argument)
                     for argument in statement.call.arguments]
        if len(arguments) != len(self.parameters):
            raise PramRuntimeError(line, f"{self.name} expects {len(self.parameters)} "
                                         f"argument(s), got {len(arguments)}")
        with machine.call(line, self.name):
            result = self.run(machine, arguments)
        if target is not None:
            result.give(_Result(target, line, machine, team))

    def run(self, machine: Machine, arguments: Sequence[Passable]) -> Passable:
        """Run the procedure and return its result."""
        names = dict(self._environment)
        names.update((name, argument.named(name))
                     for name, argument in zip(self.parameters, arguments, strict=True))
        try:
            self._body.execute(machine, Team(SharedNames(names), Everyone(1)))
        except ReturnSignal as signal:
            return signal.value
        return PlainValue(None)
