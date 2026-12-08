"""Unabhängige Referenzen für die Tests (anderer Rechenweg als der Kern): Mengen lebender Zellen mit einem Zähler, ohne numpy.

Nichts hier wird vom Kern importiert; die Regel steht hier ein zweites Mal, direkt nach der Definition (tot + genau 3 Nachbarn, lebend + 2 oder 3)."""

from collections import Counter

import numpy as np


def schritt_ebene(S):
    """Unendliche Ebene."""
    c = Counter((i + di, j + dj) for (i, j) in S for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0))
    return {x for x, n in c.items() if n == 3 or (n == 2 and x in S)}


def schritt_torus(S, H, W):
    c = Counter(((i + di) % H, (j + dj) % W) for (i, j) in S for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0))
    return {x for x, n in c.items() if n == 3 or (n == 2 and x in S)}


def schritt_tot(S, H, W):
    return {(i, j) for (i, j) in schritt_ebene(S) if 0 <= i < H and 0 <= j < W}


def als_menge(g2):
    return {(int(i), int(j)) for i, j in zip(*np.nonzero(g2))}


def als_gitter(S, H, W):
    a = np.zeros((H, W), dtype=np.uint8)
    for i, j in S:
        a[i, j] = 1
    return a


def schritt_menge(S, H, W, rand):
    return schritt_torus(S, H, W) if rand == "torus" else schritt_tot(S, H, W)


def zustand_als_menge(s, H, W):
    return {(r, c) for r in range(H) for c in range(W) if s >> (r * W + c) & 1}


def menge_als_zustand(S, W):
    return sum(1 << (r * W + c) for r, c in S)


def nachfolger_zustand(s, H, W, rand):
    """Nachfolger eines Zustands (Bitvektor) über die Mengenregel."""
    return menge_als_zustand(schritt_menge(zustand_als_menge(s, H, W), H, W, rand), W)


def brent(x0, f):
    """Brents Verfahren auf beliebigen vergleichbaren Zuständen: (mu, lam)."""
    macht = lam = 1
    schildkroete, hase = x0, f(x0)
    while schildkroete != hase:
        if macht == lam:
            schildkroete, macht, lam = hase, macht * 2, 0
        hase = f(hase)
        lam += 1
    mu = 0
    schildkroete = hase = x0
    for _ in range(lam):
        hase = f(hase)
    while schildkroete != hase:
        schildkroete, hase = f(schildkroete), f(hase)
        mu += 1
    return mu, lam
