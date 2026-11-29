# Écrire un programme Python

Pour un algorithme dans [le langage du cours](langage.md), cette page ne sert pas.

En Python, un algorithme PRAM s'écrit en deux parties.

- Une **instruction** est une fonction `step(pe, ...)`. Elle décrit ce que fait le
  PE numéro `pe` pendant **un pas**.
- Le **programme** est du code Python ordinaire. Il crée les tableaux partagés,
  lance les pas, puis lit le résultat.

```python
from unipram import SimulatedPRAM


def add_step(pe, x, y, total):
    total[pe] = x[pe] + y[pe]


def add(machine, a, b):
    x, y = machine.array(a), machine.array(b)
    total = machine.zeros(x.size)
    machine.parallel_for(x.size, add_step, x, y, total)
    return machine.read(total)


print(add(SimulatedPRAM(), [1, 2, 3], [10, 20, 30]))
```

```text
[11 22 33]
```

## Le programme

| Méthode | Rôle |
|---|---|
| `machine.array(values)` | crée un tableau partagé, copie de `values` |
| `machine.zeros(size)` | crée un tableau d'entiers nuls |
| `machine.full(size, value)` | crée un tableau dont toutes les cases valent `value` |
| `machine.parallel_for(n, step, ...)` | exécute un pas avec les PE `0` à `n - 1` |
| `machine.read(t)` | retourne une copie du tableau, entre deux pas |

Les trois premières acceptent un type NumPy (`dtype=...`) et un nom (`name="T"`),
qui apparaît dans les messages d'erreur. Les réels sont rangés par défaut en
`float32`, car les GPU d'Apple n'ont pas de `float64`.

## Un pas est synchrone

Pendant un pas :

- chaque lecture voit la mémoire **du début du pas** ;
- les écritures ont lieu **à la fin du pas**.

On peut donc décaler un tableau sans copie :

```python
from unipram import Model


def rotate_step(pe, t):
    t[pe] = t[(pe + 1) % t.size]


machine = SimulatedPRAM(Model.EREW)
t = machine.array([1, 2, 3, 4])
machine.parallel_for(t.size, rotate_step, t)
print(machine.read(t))
```

```text
[2 3 4 1]
```

Même en EREW, un PE peut lire une case qu'un autre écrit pendant le même pas,
puisque toutes les lectures ont lieu avant les écritures. De même, si un PE écrit
une case puis la relit pendant le même pas, il lit **l'ancienne** valeur.

## Les règles d'une instruction

Toutes les machines vérifient ces règles **avant** d'exécuter le pas. Si l'une
d'elles n'est pas respectée, elles lèvent une `TypeError`.

- C'est une fonction simple, définie avec `def` dans un fichier ou un notebook :
  ni `lambda`, ni méthode, ni fonction décorée avec `functools.wraps`. Avec
  Python 3.12, la console interactive ne garde pas le code des fonctions : utilisez
  un fichier.
- Son premier paramètre est le numéro du PE. Les autres reçoivent des nombres ou
  des tableaux partagés. Ils n'ont pas de valeur par défaut.
- Un même tableau n'est passé qu'une seule fois.
- Elle n'écrit que dans ses variables locales et dans les cases des tableaux
  partagés qu'elle reçoit. Elle ne réaffecte donc pas ses paramètres.
- Elle ne contient ni fonction, ni classe, ni `lambda`.

Elle peut lire une variable extérieure, si ce n'est pas un tableau, et appeler une
fonction. Cette fonction ne doit utiliser que ses paramètres et des constantes, et
ne rien modifier d'autre que ses variables locales : son code n'est **pas**
vérifié.

```python
BONUS = 5


def with_bonus(value):
    return value + BONUS


def bonus_step(pe, t):
    t[pe] = with_bonus(t[pe])


t = machine.array([1, 2])
machine.parallel_for(t.size, bonus_step, t)
print(machine.read(t))
```

```text
[6 7]
```

!!! tip "Passez en argument ce qui change"
    Une instruction peut aussi utiliser une variable qui change entre deux pas.
    Mais sur les threads et le GPU, son code est alors reconstruit à chaque
    changement, ce qui est lent. Passez plutôt cette valeur en argument, comme
    `jump` dans [le premier exemple](index.md#premier-exemple-en-python).

Pour utiliser aussi un GPU, n'employez dans une instruction que ce qu'un noyau
accepte : des nombres, des calculs, `if`, `while`, `for i in range(...)`, `min`,
`max`, `t[i]` et `t.size`.

## Une case vide

La constante `NIL` vaut -1. Elle représente une case vide, par exemple la fin
d'une liste chaînée. Dans une instruction, comparez simplement la case à -1.
