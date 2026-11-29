# unipram

`unipram` sert à **apprendre l'algorithmique parallèle** sur le modèle PRAM
(*Parallel Random Access Machine*). Il y a deux façons d'écrire un algorithme :

1. **dans [le langage du cours](langage.md)**, proche de Python, avec
   `for i in range(n) IN PARALLEL:`. Une PRAM idéale exécute une instruction à la
   fois, vérifie chaque accès et peut tout afficher pas à pas ;
2. **en Python**, avec une fonction par pas, pour l'exécuter aussi sur des threads
   ou un GPU.

La suite de cette page présente la seconde. Elle utilise trois machines :

| Machine | Rôle |
|---|---|
| `SimulatedPRAM` | Une machine idéale, avec autant de processeurs (PE) qu'il faut. Elle **vérifie chaque accès** à la mémoire partagée (EREW, CREW ou CRCW), et compte les pas et le travail. |
| `ThreadedPRAM` | Quelques threads se partagent les PE (théorème de Brent). |
| `GpuPRAM` | Chaque PE est un thread du GPU, avec [unigpu](https://pypi.org/project/unigpu/). |

La première suffit pour écrire et tester un algorithme. Les deux autres servent à
mesurer ce que coûte un pas PRAM sur une vraie machine.

## Installation

Il faut Python 3.12 ou plus récent.

```bash
python -m pip install unipram
```

Cette commande installe seulement `unipram` et NumPy. Elle suffit pour le
simulateur et les threads. Pour un GPU, voir [Threads et GPU](machines.md#gpu).

## Premier exemple en Python

Cet algorithme cherche le maximum d'un tableau. Enregistrez-le dans un fichier,
puis lancez-le.

```python
from unipram import Model, SimulatedPRAM


def max_step(pe, jump, t):  # ce que fait un PE pendant un pas
    if pe + jump < t.size:
        t[pe] = max(t[pe], t[pe + jump])


def maximum(machine, values):  # le programme, qui enchaîne les pas
    t = machine.array(values, name="T")
    jump = 1
    while jump < t.size:
        machine.parallel_for(t.size, max_step, jump, t)
        jump *= 2
    return int(machine.read(t)[0])


machine = SimulatedPRAM(Model.CREW)
print(maximum(machine, [3, 9, 4, 1]))
print(machine.costs())
```

```text
9
2 pas, travail 8, 4 PE au plus
```

Le programme ne dépend pas de la machine : `maximum` fonctionne aussi avec
`ThreadedPRAM` et `GpuPRAM`.

## Et ensuite ?

1. [Le langage du cours](langage.md) : tout ce qu'il faut pour les TP sur la PRAM.
2. [Écrire un programme Python](programme.md) : les règles d'une instruction.
3. [Vérifier et corriger](verifier.md) : les modèles, et les messages d'erreur.
4. [Mesurer et observer](observer.md) : les coûts, et l'exécution pas à pas.
