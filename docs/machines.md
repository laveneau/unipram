# Threads et GPU

Ces machines exécutent le même programme que le simulateur. Elles refusent les
mêmes instructions et comptent les mêmes coûts, mais **elles ne vérifient ni le
modèle ni les indices**. Passez toujours par le simulateur d'abord.

Si un pas échoue sur l'une d'elles, des écritures ont pu avoir lieu.

## Threads

Utilisez `with` : la machine arrête ses threads à la fin du bloc.

```python
from unipram import ThreadedPRAM


def square_step(pe, t):
    t[pe] = t[pe] * t[pe]


def squares(machine, values):
    t = machine.array(values)
    machine.parallel_for(t.size, square_step, t)
    return machine.read(t)


with ThreadedPRAM(nb_threads=4) as machine:
    print(squares(machine, [1, 2, 3, 4]))
```

```text
[ 1  4  9 16]
```

Sans `nb_threads`, la machine utilise autant de threads qu'il y a de cœurs. À
chaque pas, les PE sont répartis entre les threads, et la fin du pas est une
barrière.

Avec un Python ordinaire, le verrou global (GIL) empêche les threads de calculer
en même temps : le résultat est juste, mais il n'arrive pas plus vite. La machine
affiche alors un avertissement. Pour un vrai gain, utilisez un Python sans GIL,
comme Python 3.14t.

## GPU

`GpuPRAM` utilise un autre paquet, [unigpu](https://pypi.org/project/unigpu/).
Choisissez l'option qui correspond à votre GPU :

```bash
python -m pip install "unipram[metal]"    # Mac
python -m pip install "unipram[cuda]"     # NVIDIA, avec CUDA 12
python -m pip install "unipram[cuda13]"   # NVIDIA, avec CUDA 13
python -m pip install "unipram[opencl]"   # AMD, Intel..., avec un pilote OpenCL
python -m pip install "unipram[gpu]"      # sans GPU : le simulateur d'unigpu
```

```python
from unipram import GpuPRAM

print(squares(GpuPRAM("sim"), [1, 2, 3, 4]))
```

```text
[ 1  4  9 16]
```

Remplacez `"sim"` par `"metal"`, `"cuda"` ou `"opencl"`. Sans argument, la machine
utilise le périphérique courant d'unigpu. Chaque pas est un noyau, avec un thread
par PE.

!!! warning "Deux simulateurs différents"
    `SimulatedPRAM` **vérifie un algorithme PRAM** et n'utilise pas unigpu.
    `GpuPRAM("sim")` exécute des noyaux avec le simulateur d'unigpu, sans GPU : il
    ne vérifie pas le modèle PRAM.

## Pourquoi le résultat est-il le même ?

Les threads et le GPU ne sont pas synchrones. Avant chaque pas, la machine copie
donc chaque tableau que l'instruction écrit. Elle réécrit aussi l'instruction,
pour qu'elle lise la copie et écrive dans le tableau :

```text
t[pe] = max(t[pe], t[pe + jump])            # votre instruction
t[pe] = max(old_t[pe], old_t[pe + jump])    # ce qui est exécuté
```

Chaque pas coûte donc une copie complète de ces tableaux, même s'il n'utilise que
quelques PE.

## Choisir une machine par son nom

`machine_factories()` associe un nom à chaque machine. C'est utile pour une option
de la ligne de commande :

```python
from unipram import machine_factories

factories = machine_factories(device="sim", nb_threads=2)
print(list(factories))
with factories["simulateur"]() as machine:
    print(squares(machine, [1, 2, 3, 4]))
```

```text
['simulateur', 'threads', 'gpu']
[ 1  4  9 16]
```
