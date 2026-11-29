# Vérifier et corriger

Mettez toujours un algorithme au point sur `SimulatedPRAM` : **c'est la seule
machine qui vérifie les accès à la mémoire**.

## Choisir un modèle

| Modèle | Plusieurs PE peuvent lire la même case | Plusieurs PE peuvent écrire la même case |
|---|:---:|:---:|
| `Model.EREW` | non | non |
| `Model.CREW` | oui | non |
| `Model.CRCW` | oui | oui |

Le modèle par défaut est `Model.CREW`. Si un pas ne le respecte pas, le simulateur
lève une `AccessViolation`. Le message donne le pas, la case et les PE :

```python
from unipram import AccessViolation, Model, SimulatedPRAM


def copy_first_step(pe, t, result):
    result[pe] = t[0]


machine = SimulatedPRAM(Model.EREW)
t = machine.array([7, 8, 9], name="T")
result = machine.zeros(3, name="R")
try:
    machine.parallel_for(3, copy_first_step, t, result)
except AccessViolation as violation:
    print(violation)
print(machine.read(result))
```

```text
EREW violé au pas 1 : la case T[0] est lue par 3 PE (0, 1, 2)
[0 0 0]
```

Quand un pas échoue, **aucune** de ses écritures n'a lieu.

## Écritures concurrentes

En CRCW, la stratégie `writes` choisit la valeur de la case :

| Stratégie | Valeur de la case |
|---|---|
| `ArbitraryWrite()` (par défaut) | une des valeurs écrites |
| `ConsistentWrite()` | la valeur écrite, qui doit être la même pour tous les PE |
| `MergeWrite(operator)` | toutes les valeurs, fusionnées par un opérateur associatif |

Avec `ArbitraryWrite`, le simulateur garde la valeur du plus petit PE, pour que
les exécutions soient reproductibles. Un algorithme juste ne doit pas en dépendre.

Avec `MergeWrite`, un seul pas suffit pour faire une somme :

```python
import operator

from unipram import MergeWrite


def sum_step(pe, t, total):
    total[0] = t[pe]


machine = SimulatedPRAM(Model.CRCW, writes=MergeWrite(operator.add))
t, total = machine.array([1, 2, 3, 4]), machine.zeros(1)
machine.parallel_for(t.size, sum_step, t, total)
print(machine.read(total)[0])
```

```text
10
```

`ThreadedPRAM` et `GpuPRAM` n'ont pas ces stratégies : elles gardent une des
valeurs écrites, sans préciser laquelle.

## Les autres erreurs

| Erreur | Cause |
|---|---|
| `TypeError` | une [règle](programme.md#les-regles-dune-instruction) n'est pas respectée, un indice n'est pas un entier, ou un réel non entier est écrit dans un tableau d'entiers |
| `ValueError` | un tableau vient d'une autre machine, ou est passé deux fois ; le nombre de PE est négatif ; ou un tableau n'a pas exactement une dimension |
| `IndexError` | un indice est hors du tableau ; les indices négatifs sont refusés |
| `OverflowError` | un entier Python ne tient pas dans le type du tableau |
| `FloatingPointError` | un calcul NumPy, par exemple une division par zéro, est impossible |

Les erreurs de syntaxe sont signalées par Python, avant l'exécution.

!!! warning "Ce que le simulateur ne vérifie pas"
    Le simulateur contrôle les accès aux tableaux partagés, mais pas le code des
    fonctions appelées par une instruction. Un calcul entre entiers NumPy qui
    dépasse leur capacité n'est pas toujours une erreur. Enfin, un algorithme qui
    respecte son modèle n'est pas forcément juste : testez aussi son résultat.
