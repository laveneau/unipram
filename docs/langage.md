# Le langage du cours

Un algorithme PRAM s'écrit dans un **petit langage proche de Python**, avec une
construction en plus : `for i in range(n) IN PARALLEL:`. `unipram` l'exécute sur
une PRAM idéale, **une instruction à la fois**, et contrôle chaque pas.

## Premier algorithme

Enregistrez ce SCAN dans un fichier `scan.pram` :

```text
def scan(Y, op):
    n = len(Y)
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            tmp = Y[i]
            tmp = op(tmp, Y[i + jump])
            Y[i + jump] = tmp
        jump *= 2
```

Lancez-le en EREW, avec un tableau et une opération :

```bash
unipram scan.pram "[3, 9, 4, 1]" + --model EREW
```

```text
Y = [3, 12, 16, 17]
résultat : None
coûts : 13 pas, travail 22, 3 PE au plus
```

Si la commande `unipram` est introuvable, utilisez `python -m unipram`. Avec
`--trace`, chaque pas est affiché ; avec `--step`, il y a aussi une pause après
chacun. `unipram --help` donne toutes les options.

En Python, l'algorithme est lu dans un fichier, avec `Algorithm.read("scan.pram")`,
ou dans une chaîne :

```python
from unipram import Algorithm, Model

scan = Algorithm("""
def scan(Y, op):
    n = len(Y)
    jump = 1
    while jump < n:
        for i in range(n - jump) IN PARALLEL:
            tmp = Y[i]
            tmp = op(tmp, Y[i + jump])
            Y[i + jump] = tmp
        jump *= 2
""")
outcome = scan.run([3, 9, 4, 1], lambda a, b: a + b, model=Model.EREW)
print(outcome.arrays["Y"])
print(outcome.costs)
```

```text
[3, 12, 16, 17]
13 pas, travail 22, 3 PE au plus
```

## Les boucles parallèles

- `for i in range(n) IN PARALLEL:` active un PE par valeur de `i`, qui est aussi
  son numéro. On peut l'écrire en minuscules.
- `range(début, fin, pas)` va de `début` à `fin`, **exclue**. Les indices
  commencent à 0.
- `for i, j in product(range(n), range(m)) IN PARALLEL:` active n × m PE.
- Une boucle parallèle ne peut pas en contenir une autre.

Tous les PE exécutent **la même instruction en même temps**. Avec un `if`, les PE
dont le test est vrai exécutent la première partie. **Ensuite**, les autres
exécutent le `else`. Dans un `while` ou un `for` ordinaire, un PE qui a fini
attend les autres.

## Partagé ou privé ?

Tout dépend de l'endroit où la variable ou le tableau est **créé** :

| Créé... | Visibilité |
|---|---|
| dans la partie séquentielle | **partagé** par tous les PE |
| dans une boucle parallèle | **privé** : chaque PE a le sien, jusqu'à la fin de la boucle |

Les paramètres de l'algorithme sont partagés. L'indice d'une boucle parallèle est
privé.

Tous les PE peuvent lire en même temps une variable simple (`n` ou `jump`) écrite
dans la partie séquentielle : sa valeur leur est transmise. Si un PE modifie cette
variable dans une boucle parallèle, ses lectures sont **contrôlées**, jusqu'à sa
prochaine écriture dans la partie séquentielle. Les cases d'un tableau partagé,
elles, sont toujours contrôlées.

`T = array(n)` crée un tableau vide de n cases. `T = array(n, 0)` le remplit
de 0. Lire une case vide est une erreur ; les résultats l'affichent avec un `?`.
On accède à une case à la fois :
`T[i]`, sans indice négatif ni tranche.

## Ce qui compte comme un pas

**Une affectation ou un test est un pas**, dans une boucle parallèle comme dans la
partie séquentielle. Pendant un pas, tous les PE lisent, puis calculent, puis
écrivent. Le travail ajoute, pour chaque pas, le nombre de PE actifs. S'il n'y en
a aucun, il n'y a pas de pas.

Une ligne `for`, `T = array(n)`, `pass` et `return` ne sont pas des pas. Dans une
boucle parallèle, les bornes d'un `for` et la taille d'un tableau ne peuvent donc
pas lire la mémoire partagée. Copiez d'abord la valeur dans une variable privée.

## De CREW à EREW

Cet algorithme cherche le maximum. Au premier tour, le PE 0 lit `M[0]` et
`M[1]`, et le PE 1 lit `M[1]` et `M[2]`. La case `M[1]` est donc lue deux fois
pendant le même pas :

```python
from unipram import AccessViolation

source = """
def maximum(M):
    jump = 1
    while jump < len(M):
        for i in range(len(M) - jump) IN PARALLEL:
            M[i] = max(M[i], M[i + jump])
        jump *= 2
    return M[0]
"""
print(Algorithm(source).run([3, 9, 4, 1], model=Model.CREW).result)
try:
    Algorithm(source).run([3, 9, 4, 1], model=Model.EREW)
except AccessViolation as violation:
    print(violation)
```

```text
9
EREW violé au pas 3 (ligne 6) : la case M[1] est lue par 2 PE (0, 1)
```

Une **variable privée temporaire** sépare les deux lectures en deux pas, et
l'algorithme devient EREW :

```python
erew = source.replace("M[i] = max(M[i], M[i + jump])",
                      "right = M[i + jump]\n            M[i] = max(M[i], right)")
print(Algorithm(erew).run([3, 9, 4, 1], model=Model.EREW).result)
```

```text
9
```

## Les écritures concurrentes

En CRCW, plusieurs PE peuvent écrire dans la même case pendant le même pas.
`writes` choisit la valeur qu'elle prend :

- `ArbitraryWrite()` (par défaut) : la valeur d'un des PE ;
- `ConsistentWrite()` : leur valeur, qui doit être la même pour tous. Sinon, c'est
  une erreur ;
- `MergeWrite(op)` : la fusion de leurs valeurs, dans l'ordre des PE.

```python
from unipram import ArbitraryWrite, ConsistentWrite, MergeWrite

vote = Algorithm("""
def vote(X):
    r = 100
    for i in range(len(X)) IN PARALLEL:
        r = X[i]
    return r
""")
for writes in [ArbitraryWrite(), MergeWrite(max), MergeWrite(lambda a, b: a + b)]:
    print(vote.run([5, 1, 9], model=Model.CRCW, writes=writes).result)
try:
    vote.run([5, 1, 9], model=Model.CRCW, writes=ConsistentWrite())
except AccessViolation as violation:
    print(violation)
```

```text
5
9
15
pas 2 (ligne 5), variable r : mode consistant violé, valeurs différentes : 5, 1, 9
```

**La fusion n'utilise pas l'ancienne valeur de la case** : 100 n'apparaît jamais.
Avec la fusion `+`, n'écrivez donc pas `r += X[i]`. Chaque PE calculerait
`100 + X[i]`, et la fusion de 105, 101 et 109 donnerait 315.

En mode arbitraire, un algorithme doit être juste **quel que soit le gagnant**.
Ici, c'est toujours le PE de plus petit numéro. Pour que le gagnant soit tiré au
hasard, donnez une graine, par exemple `ArbitraryWrite(seed=1)`. La même graine
redonne les mêmes tirages. Essayez-en plusieurs.

Dans un terminal, choisissez la politique avec `--writes` (`arbitraire`,
`consistant`, `+`, `max`...) et la graine avec `--seed` :

```bash
unipram vote.pram "[5, 1, 9]" --model CRCW --seed 1
```

## Suivre chaque pas

`--trace` et `--step` affichent la ligne exécutée, les accès de chaque PE, ses
variables privées et les tableaux partagés. Les cases modifiées sont entre
crochets. En Python, donnez un `StepPrinter` à `run` :

```python
from unipram import StepPrinter

double = Algorithm("""
def double_odd(X):
    for i in range(len(X)) IN PARALLEL:
        if X[i] % 2 == 1:
            X[i] *= 2
""")
double.run([3, 4, 5], observers=[StepPrinter()])
```

```text
pas 1, ligne 4, 3 PE : if X[i] % 2 == 1:
    PE 0 : lit X[0] = 3 ; réponse : oui
    PE 1 : lit X[1] = 4 ; réponse : non
    PE 2 : lit X[2] = 5 ; réponse : oui
    case |   0   1   2
    X    |  3   4   5 
pas 2, ligne 5, 2 PE : X[i] *= 2
    PE 0 : lit X[0] = 3 ; écrit X[0] = 6
    PE 2 : lit X[2] = 5 ; écrit X[2] = 10
    case    |   0   1    2
    X avant |  3   4    5 
    X après | [6]  4  [10]
```

## Les procédures

Un texte peut contenir plusieurs `def`. La **dernière** est l'algorithme à lancer.
Les autres s'appellent seulement depuis la partie séquentielle, chacune sur sa
propre ligne : `scan(T, op)` ou `total = reduce(T, op)`.

- Une procédure modifie directement les tableaux qu'elle reçoit. Les autres
  valeurs sont copiées.
- `return` termine la procédure ; il est interdit dans une boucle parallèle.
- Un algorithme peut en recevoir un autre : `blocks.run(values, 4, add, scan)`.
- Dans une expression, un PE peut appeler `abs`, `len`, `max`, `min` et les
  opérations reçues en paramètre.

## Le reste du langage

Il contient aussi :

- les nombres, `True`, `False` et `None` ;
- les calculs (`+ - * / // % **`, `<< >> & | ^ ~`) et les comparaisons ; `is` et
  `is not` s'utilisent seulement avec `None` ;
- `and`, `or`, `not` et `a if test else b` ;
- les affectations `=`, `+=`, `*=`... d'une seule variable ou d'une seule case.

Le reste de Python est refusé avec le numéro de la ligne : listes, `print`,
`import`, `break`... Les textes ne servent que de commentaires. Quelques messages
de syntaxe, plus rares, viennent de Python et sont en anglais.

## Les grandes tailles

`unipram` interprète les petits calculs. Pour les grands, il **compile avec
[numba](https://numba.pydata.org/)** les instructions exécutées par beaucoup de PE.
Il n'y a rien à régler, et les résultats, les coûts et les contrôles ne changent
pas. Le code compilé utilise un seul cœur du processeur.

Voici par exemple les temps de deux algorithmes, sur un MacBook Pro M5 Max. Le
premier essai compile le code et le second le réutilise, dans le même programme.
Sur une autre machine, les temps seront différents : mesurez les vôtres.

| Algorithme | PE au plus | Premier essai | Second essai | Mémoire |
|---|---:|---:|---:|---:|
| maximum avec n² PE (CRCW consistant), n = 1 024 | 2²⁰ | 0,98 s | 0,01 s | 0,1 Go |
| le même, n = 8 192 | 2²⁶ | 0,88 s | 0,31 s | 0,3 Go |
| le même, n = 32 768 | 2³⁰ | 5,4 s | 4,3 s | 2,6 Go |
| SCAN (EREW), n = 2²⁰ | presque 2²⁰ | 0,91 s | 0,17 s | 0,3 Go |
| le même, n = 2²⁴ | presque 2²⁴ | 4,5 s | 3,3 s | 2,7 Go |

`unipram` interprète aussi les instructions que numba ne peut pas exécuter exactement
comme Python. C'est beaucoup plus lent. Cela arrive :

- avec un observateur, donc avec `--trace` et `--step` ;
- avec un tableau privé, ou une opération autre que `min`, `max` ou un simple calcul
  comme `lambda a, b: a + b` ;
- si un tableau ou une variable mélange plusieurs types, ou contient autre chose que
  des entiers sur 64 bits, des réels et des booléens (`None` est permis) ;
- si un calcul sur des entiers risque de dépasser 64 bits ;
- si un nom est privé pour certains PE et partagé pour les autres ;
- en CRCW, avec `ArbitraryWrite(seed=...)`, avec votre propre `WritePolicy`, ou si
  les numéros des PE sont dans l'ordre décroissant.

## Et l'écriture en Python ?

Les pages suivantes présentent une **autre** façon d'écrire un algorithme : une
fonction Python par pas, lancée avec `parallel_for`. Il en faut une pour
`ThreadedPRAM` et `GpuPRAM`, qui n'exécutent pas ce langage. Avec elle, **toute
la fonction est un seul pas**. Un même algorithme peut donc avoir d'autres coûts,
ou respecter un autre modèle.
