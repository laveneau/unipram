# Étendre unipram

On ajoute un modèle, une stratégie ou un observateur **sans modifier** `unipram`.

## Un modèle

Un modèle est une simple valeur :

```python
from unipram import Model, SimulatedPRAM

ERCW = Model("ERCW", concurrent_reads=False, concurrent_writes=True)
machine = SimulatedPRAM(ERCW)
```

## Une stratégie d'écriture

Une stratégie est une sous-classe de `WritePolicy`. Sa méthode `resolve` reçoit les
valeurs écrites dans une case, dans l'ordre des PE. Il y en a au moins une. Si
elles sont incompatibles, elle lève une `WriteConflict`, que le simulateur
transforme en `AccessViolation`.

```python
from unipram import AccessViolation, WriteConflict, WritePolicy


class AtMostTwo(WritePolicy):
    """La dernière valeur, si deux PE au plus écrivent la case."""

    def resolve(self, values):
        if len(values) > 2:
            raise WriteConflict(f"{len(values)} valeurs pour une case")
        return values[-1]


def write_step(pe, t):
    t[0] = pe


machine = SimulatedPRAM(Model.CRCW, writes=AtMostTwo())
t = machine.zeros(1, name="T")
machine.parallel_for(2, write_step, t)
print(machine.read(t)[0])
try:
    machine.parallel_for(3, write_step, t)
except AccessViolation as violation:
    print(violation)
```

```text
1
pas 2, case T[0] : 3 valeurs pour une case
```

## Un observateur

Un observateur est une sous-classe de `StepObserver`. Il redéfinit seulement les
méthodes dont il a besoin. Celui-ci compte les lectures :

```python
from unipram import StepObserver


class ReadCounter(StepObserver):
    def __init__(self):
        self.reads = 0

    def step_finished(self, log):
        self.reads += len(log.reads)


def copy_step(pe, source, target):
    target[pe] = source[pe]


counter = ReadCounter()
machine = SimulatedPRAM(observers=[counter])
machine.parallel_for(3, copy_step, machine.array([1, 2, 3]), machine.zeros(3))
print(counter.reads)
```

```text
3
```

## Une machine

Une machine est une sous-classe de `PRAM`. Elle écrit trois méthodes : `_allocate`,
`_read` et `_execute`. La classe `PRAM` vérifie les instructions et leurs
arguments, puis compte les coûts. Elle n'appelle `_execute` que s'il y a au moins
un PE.

Une nouvelle machine doit pouvoir remplacer les autres. Pour le vérifier,
ajoutez-la à `MACHINES` dans `tests/conftest.py` : tous les tests communs seront
aussi lancés sur elle.
