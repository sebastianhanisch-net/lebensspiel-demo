"""Bekannte Eigenschaften aus der Literatur (Gardner 1970, Berlekamp/Conway/Guy; Zusammenfassung gelesen, nicht am Original geprüft), gegen die Regel gerechnet:
Block und Bienenstock sind Stillleben, Blinker, Toad und Beacon haben Periode 2, der Gleiter hat Periode 4 und wandert dabei um (1, 1)."""

import pytest
from referenz import schritt_ebene

import lbs_klein as K


def _lauf(zellen, t):
    x = set(zellen)
    for _ in range(t):
        x = schritt_ebene(x)
    return x


def _verschoben(zellen, di, dj):
    return {(i + di, j + dj) for i, j in zellen}


@pytest.mark.parametrize("name", ["Block", "Bienenstock"])
def test_stillleben_aendern_sich_nicht(name):
    x = set(K.lagen(K.BIBLIOTHEK[name])[0])
    assert schritt_ebene(x) == x


@pytest.mark.parametrize("name", ["Blinker", "Toad (Kröte)", "Beacon (Leuchtfeuer)"])
def test_oszillatoren_haben_periode_zwei(name):
    x = set(K.lagen(K.BIBLIOTHEK[name])[0])
    assert schritt_ebene(x) != x and _lauf(x, 2) == x


def test_gleiter_hat_periode_vier_und_wandert_diagonal():
    start = set(K.zellen_aus_text(K.BIBLIOTHEK["Gleiter (Glider)"]))
    nach4 = _lauf(start, 4)
    assert nach4 in (_verschoben(start, 1, 1),) and len(_lauf(start, 1)) == 5
    assert all(len(_lauf(start, t)) == 5 for t in range(9))          # immer fünf lebende Zellen
    assert _lauf(start, 8) == _verschoben(start, 2, 2)
    assert all(_lauf(start, t) != _verschoben(start, 1, 1) for t in (1, 2, 3))   # nicht früher
