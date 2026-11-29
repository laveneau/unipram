"""Les textes refusés : le message et le numéro de ligne."""

import pytest

from unipram import Algorithm, PramSyntaxError

LOOP = "def f(X):\n    for i in range(3) IN PARALLEL:\n"


@pytest.mark.parametrize("source, line, message", [
    ("", 1, "aucun algorithme"),
    ('"""Un texte."""', 1, "aucun algorithme"),
    ("x = 1", 1, "s'écrit dans une fonction"),
    ("import os", 1, "s'écrit dans une fonction"),
    ("def f(X, n=3):\n    pass", 1, "paramètres simples"),
    ("def f(*X):\n    pass", 1, "paramètres simples"),
    ("@decorated\ndef f(X):\n    pass", 2, "paramètres simples"),
    ("def f(X):\n    X[0] = (1", 2, "parenthèse ou texte"),
    ("def f(X):\n    X[0] = 'a", 2, "parenthèse ou texte"),
    ("def f(X):\n    X[0] =", 2, "cette ligne n'est pas correcte"),
    ("def f(X):\n        a = 1\n    b = 2", 3, "alignée avec aucun bloc"),
    ("def f(X):\n    a = 1\n        b = 2", 3, "trop décalée"),
    ("def f(X):\n    if X[0] = 1:\n        pass", 2, "s'écrit avec =="),
    ("def f(X):\n    X[0) = 1", 2, "mal fermé"),
    ("def f(X):\n    X[0]) = 1", 2, "en trop"),
    ("def f(X):\n    X[0] ≤ 1", 2, "invalid character"),
    (LOOP + "    X[i] = 0", 3, "décaler ce bloc"),
    ("def f(X):\n    for i in range(3) IN PARALLEL\n        X[i] = 0", 2, "il manque « : »"),
    ("def f(X):\n    for i in range(3) in Y in parallel:\n        pass", 2, "écrivez for i in"),
    ("def f(X):\n    for i in range(3) < parallel:\n        pass", 2, "écrivez for i in"),
    ("def f(X):\n    for i in range(3) == 2:\n        pass", 2, "parcourt un range"),
    ("def f(X):\n    for i in 1 < Y:\n        pass", 2, "parcourt un range"),
    ("def f(X):\n    for i in X IN PARALLEL:\n        pass", 2, "parcourt un range"),
    ("def f(X):\n    for i in range():\n        pass", 2, "écrivez range"),
    ("def f(X):\n    for i in range(stop=3):\n        pass", 2, "écrivez range"),
    ("def f(X):\n    for i, j in range(3):\n        pass", 2, "une seule variable"),
    ("def f(X):\n    for i, j in range(3) in parallel:\n        pass", 2, "autant de variables"),
    ("def f(X):\n    for X[0] in range(3) in parallel:\n        pass", 2, "autant de variables"),
    ("def f(X):\n    for i in range(3):\n        pass\n    else:\n        pass", 2,
     "for n'a pas de else"),
    ("def f(X):\n    while 0:\n        pass\n    else:\n        pass", 2,
     "while n'a pas de else"),
    (LOOP + "        for j in range(3) in parallel:\n            pass", 3,
     "pas de boucle parallèle dans"),
    (LOOP + "        return X[i]", 3, "pas de return dans"),
    (LOOP + "        X[i], X[0] = X[0], X[i]", 3, "on ne peut modifier"),
    ("def f(X):\n    X.y = 1", 2, "on ne peut modifier"),
    ("def f(X):\n    X.append(1)", 2, "n'existe pas dans ce langage"),
    ("def f(X):\n    X[0] = X.y", 2, "n'existe pas dans ce langage"),
    ("def f(X):\n    X[0] = min(1, key=2)", 2, "n'existe pas dans ce langage"),
    ("def f(X):\n    X[0] = 'texte'", 2, "n'existe pas dans ce langage"),
    ("def f(X):\n    X[0] = X @ X", 2, "n'existe pas dans ce langage"),
    ("def f(X):\n    X[0] @= X", 2, "n'existe pas dans ce langage"),
    ("def f(X):\n    X[0] = +X[1]", 2, "n'existe pas dans ce langage"),
    ("def f(X):\n    X[0] = 1 in X", 2, "n'existe pas dans ce langage"),
    ("def f(X):\n    break", 2, "n'existe pas dans ce langage"),
    ("def f(X):\n    a = b = 1", 2, "une seule affectation"),
    ("def f(X):\n    1 + 1", 2, "cette ligne ne fait rien"),
    ("def f(X):\n    X[0:2] = 0", 2, "une seule case à la fois"),
    ("def f(X):\n    X[0, 1] = 0", 2, "une seule case à la fois"),
    ("def f(X):\n    X[0][1] = 0", 2, "un tableau n'a qu'un indice"),
    ("def f(X):\n    a = parallel", 2, "se place à la fin"),
    ("def f(X):\n    a = range(3)", 2, "seulement dans une boucle for"),
    ("def f(X):\n    a = 1 + array(3)", 2, "sur sa propre ligne"),
    ("def f(X):\n    array(3)", 2, "sur sa propre ligne"),
    ("def f(X):\n    X[0] = array(3)", 2, r"écrivez T = array"),
    ("def f(X):\n    a = array()", 2, r"écrivez T = array"),
    ("def f(X):\n    a = array(1, 2, 3)", 2, r"écrivez T = array"),
    ("def f(X):\n    a = array(size=3)", 2, r"écrivez T = array"),
    ("def f(X):\n    for i, j in product(range(2), range(2)):\n        pass", 2,
     "une seule variable"),
    ("def f(X):\n    a = product(1, 2)", 2, "seulement dans une boucle parallèle"),
    ("def f(X):\n    for i, i in product(range(2), range(2)) in parallel:\n        pass", 2,
     "son propre nom"),
    ("def f(X):\n    for i in range(3) IN PARALEL:\n        pass", 2,
     "« PARALEL » : écrivez IN PARALLEL"),
    ("def f(X):\n    for i in range(3) in parralel:\n        pass", 2, "écrivez IN PARALLEL"),
    ("def f(X):\n    return X[0] is X[1]", 2, "seulement avec None"),
    ("def f(X):\n    return None is not 1", 2, "seulement avec None"),
])
def test_a_wrong_text_is_refused_with_its_line(source, line, message):
    with pytest.raises(PramSyntaxError, match=message) as caught:
        Algorithm(source)
    assert caught.value.line.number == line
    assert str(caught.value).startswith(f"ligne {line} : ")


@pytest.mark.parametrize("words", ["IN PARALLEL", "in parallel", "In Parallel", "IN   PARALLEL"])
def test_in_parallel_can_be_written_in_any_case(words):
    source = f"def f(X):\n    for i in range(3) {words}:  # IN PARALLEL\n        X[i] = i\n"
    assert Algorithm(source).run([9, 9, 9]).arrays == {"X": [0, 1, 2]}


def test_in_parallel_is_not_changed_in_a_text():
    algorithm = Algorithm('def f(X):\n    """IN PARALLEL"""\n    return len(X)\n')
    assert "IN PARALLEL" in algorithm.source and algorithm.run([1, 2]).result == 2
