# Mesurer et observer

## Les coûts

Toutes les machines comptent :

- `machine.steps` : le nombre de pas, c'est-à-dire le temps parallèle ;
- `machine.work` : le travail, c'est-à-dire la somme des nombres de PE de chaque
  pas ;
- `machine.processors` : le plus grand nombre de PE dans un pas.

`machine.costs()` les résume. Un pas compte pour 1, même si l'instruction contient
une boucle. C'est donc à vous de vérifier que chaque PE fait un nombre constant
d'opérations. Le simulateur vous y aide, avec `accesses_per_step` ci-dessous.

## Les accès à la mémoire

Les mesures du simulateur sont dans `machine.statistics` :

```python
from unipram import Model, SimulatedPRAM


def max_step(pe, jump, t):
    if pe + jump < t.size:
        t[pe] = max(t[pe], t[pe + jump])


def maximum(machine, values):
    t = machine.array(values, name="T")
    jump = 1
    while jump < t.size:
        machine.parallel_for(t.size, max_step, jump, t)
        jump *= 2
    return int(machine.read(t)[0])


machine = SimulatedPRAM(Model.CRCW)
maximum(machine, [3, 9, 4, 1])
print("lecteurs d'une case :", machine.statistics.concurrent_reads)
print("écrivains d'une case :", machine.statistics.concurrent_writes)
print("accès d'un PE :", machine.statistics.accesses_per_step)
print("modèle suffisant :", machine.statistics.weakest_model().name)
```

```text
lecteurs d'une case : 2
écrivains d'une case : 1
accès d'un PE : 3
modèle suffisant : CREW
```

Ces nombres sont les plus grands atteints dans un même pas. `weakest_model()`
indique le modèle le plus faible qui suffit **pour cette exécution**, pas pour
toutes les données.

## L'exécution pas à pas

Un `TraceRecorder` garde la mémoire avant et après chaque pas, et un `TraceView`
l'affiche. Les cases modifiées sont entre crochets.

```python
from unipram import TraceRecorder, TraceView

trace = TraceRecorder()
maximum(SimulatedPRAM(Model.CREW, observers=[trace]), [3, 9, 4, 1])
TraceView(lambda line: print(line.expandtabs(2))).show(trace.records)
```

```text
  pas 1 : max_step, 4 PE
      PE 0 : lit T[0] = 3, T[1] = 9 ; écrit T[0] = 9
      PE 1 : lit T[1] = 9, T[2] = 4 ; écrit T[1] = 9
      PE 2 : lit T[2] = 4, T[3] = 1 ; écrit T[2] = 4
      PE 3 : aucun accès à la mémoire
      case    |   0   1   2   3
      T avant |  3   9   4   1 
      T après | [9]  9   4   1 
  pas 2 : max_step, 4 PE
      PE 0 : lit T[0] = 9, T[2] = 4 ; écrit T[0] = 9
      PE 1 : lit T[1] = 9, T[3] = 1 ; écrit T[1] = 9
      PE 2 : aucun accès à la mémoire
      PE 3 : aucun accès à la mémoire
      case    |   0   1   2   3
      T avant |  9   9   4   1 
      T après |  9   9   4   1 
```

Pour faire une pause après chaque pas, utilisez
`TraceView(print, pause=wait_for_enter)`. Les pauses ont lieu pendant l'affichage :
l'exécution est déjà terminée. Les grands tableaux et les longues listes de PE
sont abrégés. Les options `max_cells` et `max_pe` changent ces limites.

Si un pas échoue, il est aussi enregistré. Pour l'afficher, entourez le programme
d'un `try`, et appelez `show` dans le `finally`.

!!! note
    La trace copie tous les tableaux à chaque pas : utilisez de petites données.
