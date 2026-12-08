"""Wann ist ein Gitter zu klein? Ein Muster auf dem n x n-Gitter gegen dasselbe Muster auf der unendlichen Ebene.

Die Ebene wird als Menge lebender Zellen gerechnet (Zählen der Nachbarn mit einem Zähler, ohne Rand). Für den Torus wird die Ebene auf n x n
gefaltet (Koordinaten modulo n): Torus und Ebene verhalten sich gleich, wenn der Torus in jeder Generation genau die gefaltete Ebene zeigt und die
Faltung nie zwei Ebenen-Zellen auf dieselbe Torus-Zelle legt. Für den toten Rand muss die Ebene im Fenster bleiben und mit dem Gitter übereinstimmen.
Die Aussage gilt für diese sechs Muster, alle 8 Lagen (4 Drehungen, jeweils mit Spiegelung), `GENERATIONEN` Generationen und den n x n-Torus: eine
Beobachtung, kein Satz."""

from collections import Counter

import numpy as np

import lbs_regel as R

GENERATIONEN = 8
SEITEN = tuple(range(3, 11))

BIBLIOTHEK = {
    "Block": ["XX", "XX"],
    "Blinker": ["XXX"],
    "Bienenstock": [".XX.", "X..X", ".XX."],
    "Toad (Kröte)": [".XXX", "XXX."],
    "Gleiter (Glider)": [".X.", "..X", "XXX"],
    "Beacon (Leuchtfeuer)": ["XX..", "XX..", "..XX", "..XX"],
}


def zellen_aus_text(zeilen) -> list:
    return [(i, j) for i, r in enumerate(zeilen) for j, c in enumerate(r) if c == "X"]


def lagen(zeilen) -> list:
    """Alle verschiedenen Lagen (Drehungen und Spiegelungen) des Musters, jeweils in die Ecke (0, 0) geschoben, als Mengen von Zellen."""
    zellen = zellen_aus_text(zeilen)
    aus = set()
    c = zellen
    for _ in range(4):
        c = [(j, -i) for i, j in c]
        for variante in (c, [(i, -j) for i, j in c]):
            mi = min(i for i, _ in variante)
            mj = min(j for _, j in variante)
            aus.add(tuple(sorted((i - mi, j - mj) for i, j in variante)))
    return [set(x) for x in sorted(aus)]


def ausdehnung(zellen) -> int:
    """Längere Kante des umgebenden Rechtecks."""
    return max(max(i for i, _ in zellen) + 1, max(j for _, j in zellen) + 1)


def schritt_ebene(zellen: set) -> set:
    """Ein Schritt auf der unendlichen Ebene (Menge lebender Zellen)."""
    z = Counter((i + di, j + dj) for (i, j) in zellen for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0))
    return {x for x, n in z.items() if n == 3 or (n == 2 and x in zellen)}


def ebene_verlauf(zellen: set, t: int) -> list:
    """Die Ebene in den Generationen 0 bis t (Liste von Mengen)."""
    aus = [set(zellen)]
    for _ in range(t):
        aus.append(schritt_ebene(aus[-1]))
    return aus


def gitter_aus_zellen(zellen, n: int, versatz=(0, 0)) -> np.ndarray:
    """n x n-Gitter mit den Zellen (modulo n gefaltet, auf dem Torus) bzw. (mit Versatz, nur Zellen im Fenster)."""
    g = np.zeros((n, n), dtype=np.uint8)
    for i, j in zellen:
        g[(i + versatz[0]) % n, (j + versatz[1]) % n] += 1
    return g


def gitter_verlauf(zellen, n: int, rand: str, t: int = GENERATIONEN) -> list:
    """Das Muster auf dem n x n-Gitter mit dem Rand, Generationen 0 bis t, als Liste von (n, n)-Feldern (0/1).
    Torus: das Muster (modulo n gefaltet; Zellen, die sich dabei überdecken, zählen einmal). Tot: das Muster in der Fenstermitte (soweit es passt)."""
    if rand == R.RAND_TORUS:
        g = (gitter_aus_zellen(zellen, n) > 0).astype(np.uint8)
    else:
        h = max(i for i, _ in zellen) + 1
        w = max(j for _, j in zellen) + 1
        v = ((n - h) // 2, (n - w) // 2)
        g = np.zeros((n, n), dtype=np.uint8)
        for i, j in zellen:
            if 0 <= i + v[0] < n and 0 <= j + v[1] < n:
                g[i + v[0], j + v[1]] = 1
    aus = [g]
    for _ in range(t):
        aus.append(R.schritt_einzeln(aus[-1], rand))
    return aus


def versatz_tot(zellen, n: int):
    h = max(i for i, _ in zellen) + 1
    w = max(j for _, j in zellen) + 1
    return ((n - h) // 2, (n - w) // 2)


def verhaelt_sich_wie_ebene(zellen, n: int, rand: str, t: int = GENERATIONEN) -> bool:
    """Zeigt das n x n-Gitter mit dem Rand in jeder der Generationen 0 bis t genau das, was die Ebene zeigt?
    Torus: die Ebene gefaltet modulo n, ohne dass sich zwei Ebenen-Zellen überdecken. Tot: das Muster (in der Fenstermitte) bleibt im Fenster."""
    zellen = set(zellen)
    if rand == R.RAND_TORUS:
        if len({(i % n, j % n) for i, j in zellen}) != len(zellen):
            return False
        verlauf = ebene_verlauf(zellen, t)
        gitter = gitter_verlauf(zellen, n, rand, t)
        for e, g in zip(verlauf, gitter):
            gef = {(i % n, j % n) for i, j in e}
            if len(gef) != len(e) or gef != {(int(i), int(j)) for i, j in zip(*np.nonzero(g))}:
                return False
        return True
    h = max(i for i, _ in zellen) + 1
    w = max(j for _, j in zellen) + 1
    if h > n or w > n:
        return False
    v = versatz_tot(zellen, n)
    verlauf = ebene_verlauf({(i + v[0], j + v[1]) for i, j in zellen}, t)
    gitter = gitter_verlauf(zellen, n, rand, t)
    for e, g in zip(verlauf, gitter):
        if any(not (0 <= i < n and 0 <= j < n) for i, j in e):
            return False
        if e != {(int(i), int(j)) for i, j in zip(*np.nonzero(g))}:
            return False
    return True


def tabelle(name: str, rand: str, seiten=SEITEN, t: int = GENERATIONEN) -> dict:
    """Je Seite n: verhält sich das Muster in ALLEN seinen Lagen wie in der Ebene? Rückgabe: {n: bool}."""
    ls = lagen(BIBLIOTHEK[name])
    return {n: all(verhaelt_sich_wie_ebene(l, n, rand, t) for l in ls) for n in seiten}


def kleinste_seite(tab: dict):
    """Kleinste Seite n0, ab der es für alle gemessenen Seiten bis zur größten stimmt; None, wenn selbst die größte nicht stimmt."""
    seiten = sorted(tab)
    n0 = None
    for n in reversed(seiten):
        if not tab[n]:
            break
        n0 = n
    return n0


def ebene_bild(zellen, n: int, rand: str, t: int) -> tuple:
    """Die Ebene in Generation t als n x n-Bild für den Vergleich mit dem Gitter: (Gitter 0/1, Zahl der Ebenen-Zellen, die im Bild nicht einzeln sichtbar sind).
    Torus: die Ebene modulo n gefaltet (Zellen, die sich dabei überdecken, zählen einmal; die Zahl der Überdeckungen wird zurückgegeben).
    Toter Rand: das Muster in der Fenstermitte; Ebenen-Zellen außerhalb des Fensters werden gezählt, aber nicht gezeichnet."""
    zellen = set(zellen)
    g = np.zeros((n, n), dtype=np.uint8)
    if rand == R.RAND_TORUS:
        e = ebene_verlauf(zellen, t)[t]
        gefaltet = {(i % n, j % n) for i, j in e}
        for i, j in gefaltet:
            g[i, j] = 1
        return g, len(e) - len(gefaltet)
    v = versatz_tot(zellen, n)
    e = ebene_verlauf({(i + v[0], j + v[1]) for i, j in zellen}, t)[t]
    innen = {(i, j) for i, j in e if 0 <= i < n and 0 <= j < n}
    for i, j in innen:
        g[i, j] = 1
    return g, len(e) - len(innen)
