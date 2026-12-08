"""Orakel-Tests: die Kerneinheiten gegen einen anderen Rechenweg (DEMO-PLAYBOOK §12, ORACLE-PLAYBOOK §2).

* Regel: numpy-Schritt gegen die Mengenregel (tests/referenz.py) und gegen die Regeltafel, Zelle für Zelle.
* Bitparalleler Nachfolger gegen die Mengenregel; Gärten Eden gegen das Mengenbild (zweiter Weg) und gegen die Schubfach-Summe.
* Zyklen, Einschwingzeit und Becken gegen Brent und gegen Verfolgen der Pfade.
* Bahn (mu, lam, Zyklussumme) gegen Brent auf den Rohdaten.
* Vorgänger: CP-SAT (OR-Tools) entscheidet je Zustand, ob er einen Vorgänger hat; das muss mit dem Bild der Aufzählung übereinstimmen.
* Torus gegen Ebene: Ebene als Mengen gegen Ebene als sehr großer Torus (numpy)."""

import numpy as np
import pytest
from referenz import (
    als_gitter,
    als_menge,
    brent,
    nachfolger_zustand,
    schritt_menge,
)

import lbs_bahn as Bn
import lbs_graph as G
import lbs_klein as K
import lbs_regel as R


def _zufallsgitter(rng, H, W, p=0.4):
    return (rng.random((H, W)) < p).astype(np.uint8)


@pytest.mark.parametrize("rand", R.RAENDER)
def test_schritt_gleich_mengenregel_auf_zufallsgittern(rand):
    rng = np.random.default_rng(1)
    for i in range(80):
        H, W = 3 + i % 6, 3 + (i // 3) % 7
        g = _zufallsgitter(rng, H, W)
        assert als_menge(R.schritt_einzeln(g, rand)) == schritt_menge(als_menge(g), H, W, rand), (rand, H, W)


@pytest.mark.parametrize("rand", R.RAENDER)
def test_schritt_gleich_regeltafel_zelle_fuer_zelle(rand):
    """Nachbarn von Hand gezählt (Doppelschleife), dann die Regeltafel angewandt."""
    rng = np.random.default_rng(2)
    for _ in range(30):
        H, W = int(rng.integers(3, 8)), int(rng.integers(3, 8))
        g = _zufallsgitter(rng, H, W, 0.45)
        neu = R.schritt_einzeln(g, rand)
        for i in range(H):
            for j in range(W):
                n = 0
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if (di, dj) == (0, 0):
                            continue
                        a, b = i + di, j + dj
                        if rand == "torus":
                            n += int(g[a % H, b % W])
                        elif 0 <= a < H and 0 <= b < W:
                            n += int(g[a, b])
                assert bool(neu[i, j]) == R.regel_lebend(int(g[i, j]), n)


@pytest.mark.parametrize("rand", R.RAENDER)
@pytest.mark.parametrize("form", [(3, 3), (3, 4), (4, 3), (4, 4), (3, 5), (5, 4), (3, 8), (4, 7), (5, 6)])
def test_bitparalleler_nachfolger_gleich_mengenregel(form, rand):
    H, W = form
    k = H * W
    rng = np.random.default_rng(H * 10 + W)
    zustaende = list(rng.integers(0, 1 << k, size=60, dtype=np.uint64)) + [0, (1 << k) - 1, 1]
    neu = G.nachfolger_bits(np.array(zustaende, dtype=np.uint64), H, W, rand)
    for s, y in zip(zustaende, neu.tolist()):
        assert y == nachfolger_zustand(int(s), H, W, rand), (form, rand, int(s))


@pytest.mark.parametrize("rand", R.RAENDER)
@pytest.mark.parametrize("form", [(3, 3), (3, 4), (4, 3)])
def test_gaerten_gleich_mengenbild_und_schubfach(form, rand):
    H, W = form
    k = H * W
    bild = {nachfolger_zustand(s, H, W, rand) for s in range(1 << k)}                       # zweiter Weg: Mengen
    f = G.alle_nachfolger(H, W, rand)
    assert f.tolist() == [nachfolger_zustand(s, H, W, rand) for s in range(1 << k)]
    e = G.analysiere(f)
    assert e["gaerten"] == (1 << k) - len(bild)
    pre = np.bincount(f, minlength=1 << k)
    assert e["gaerten"] == int(pre[pre > 0].sum() - (pre > 0).sum())                          # Schubfach: Summe (Vorgänger - 1) über das Bild
    assert G.gaerten_eden(H, W, rand) == e["gaerten"]


@pytest.mark.parametrize("rand", R.RAENDER)
def test_zyklen_einschwingzeit_und_becken_gegen_pfadverfolgung(rand):
    H, W = 3, 4
    n = 1 << (H * W)
    f = G.alle_nachfolger(H, W, rand)
    e = G.analysiere(f)
    # zweiter Weg: jeden Pfad bis zum Zyklus verfolgen (Brent liefert mu, lam), Zyklus über den kleinsten Zustand benennen
    zyklus_von = {}
    einschwing = {}
    for s in range(n):
        mu, lam = brent(s, lambda x: int(f[x]))
        x = s
        for _ in range(mu):
            x = int(f[x])
        z = [x]
        for _ in range(lam - 1):
            z.append(int(f[z[-1]]))
        zyklus_von[s] = (min(z), lam)
        einschwing[s] = mu
    from collections import Counter

    groessen = Counter(zyklus_von.values())
    assert e["zyklen_gesamt"] == len(groessen)
    assert e["zyklen"] == dict(sorted(Counter(per for (_, per) in groessen).items()))
    assert e["zustaende_auf_zyklen"] == sum(per for (_, per) in groessen)
    assert e["einschwing_max"] == max(einschwing.values())
    assert e["einschwing_hist"] == dict(sorted(Counter(einschwing.values()).items()))
    erwartet = sorted(((per, c) for (_, per), c in groessen.items()), key=lambda t: (-t[1], t[0]))[:20]
    assert e["becken_groesse"] == erwartet
    assert e["becken_leer"] == groessen[(0, 1)]


@pytest.mark.parametrize("rand", R.RAENDER)
def test_bahn_gleich_brent_auf_zufallsstarts(rand):
    H = W = 12
    g = Bn.start_gitter(H, W, 0.35, 900, range(25))
    b = Bn.lauf(g, rand, 5000)
    assert b.n_zensiert == 0
    for i in range(25):
        S0 = als_menge(g[i])
        ref = brent(frozenset(S0), lambda s: frozenset(schritt_menge(set(s), H, W, rand)))
        assert (int(b.mu[i]), int(b.lam[i])) == ref, (rand, i)
        # Zyklussumme über die Mengenregel nachgerechnet
        x = frozenset(S0)
        for _ in range(ref[0]):
            x = frozenset(schritt_menge(set(x), H, W, rand))
        summe = 0
        for _ in range(ref[1]):
            summe += len(x)
            x = frozenset(schritt_menge(set(x), H, W, rand))
        assert int(b.zyklussumme[i]) == summe


def test_vorgaengersuche_cpsat_gleich_bild_der_aufzaehlung():
    cp = pytest.importorskip("ortools.sat.python.cp_model")
    import lbs_regel as Rg

    rng = np.random.default_rng(5)
    zeilen = 0
    for (H, W) in ((3, 3), (3, 4), (4, 4)):
        k = H * W
        f = G.alle_nachfolger(H, W, "torus")
        bild = np.zeros(1 << k, dtype=bool)
        bild[f] = True
        # 70 Zustände: je zur Hälfte aus dem Bild und aus den Gärten (soweit es beide gibt), plus Zufall
        im_bild = np.flatnonzero(bild)
        ohne = np.flatnonzero(~bild)
        proben = list(rng.choice(im_bild, 35)) + list(rng.choice(ohne, 35) if ohne.size else [])
        tafel = [(z,) + nb for z in (0, 1) for nb in [()]]  # Platzhalter, wird unten je Ziel gefüllt
        del tafel
        for s in proben:
            ziel = [(int(s) >> c) & 1 for c in range(k)]
            m = cp.CpModel()
            x = [m.NewBoolVar(f"x{c}") for c in range(k)]
            for r in range(H):
                for c in range(W):
                    nb = [x[((r + dr) % H) * W + (c + dc) % W] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
                    erlaubt = []
                    for selbst in (0, 1):
                        for bits in range(256):
                            zahl = bin(bits).count("1")
                            if int(Rg.regel_lebend(selbst, zahl)) == ziel[r * W + c]:
                                erlaubt.append((selbst,) + tuple((bits >> i) & 1 for i in range(8)))
                    m.AddAllowedAssignments([x[r * W + c]] + nb, erlaubt)
            sol = cp.CpSolver()
            sol.parameters.num_workers = 1
            status = sol.Solve(m)
            assert status in (cp.OPTIMAL, cp.INFEASIBLE), status
            hat_vorgaenger = status == cp.OPTIMAL
            assert hat_vorgaenger == bool(bild[int(s)]), (H, W, int(s))
            if hat_vorgaenger:   # der gefundene Vorgänger führt wirklich in den Zustand (unabhängige Probe)
                v = sum(sol.Value(x[c]) << c for c in range(k))
                assert nachfolger_zustand(v, H, W, "torus") == int(s)
            zeilen += 1
    assert zeilen >= 200


def test_ebene_als_mengen_gleich_ebene_als_riesentorus():
    """Die Ebene (Mengen, K.ebene_verlauf) gegen einen 41 × 41-Torus (numpy), solange der Lichtkegel den Rand nicht erreicht (8 Generationen, Muster mittig)."""
    for name, rows in K.BIBLIOTHEK.items():
        for lage in K.lagen(rows):
            ebene = K.ebene_verlauf({(i + 17, j + 17) for i, j in lage}, 8)
            g = als_gitter({(i + 17, j + 17) for i, j in lage}, 41, 41)
            for t in range(9):
                assert als_menge(g) == ebene[t], (name, t)
                g = R.schritt_einzeln(g, "torus")


def test_torus_numpy_gleich_gefaltete_ebene_als_mengen_modulo_n():
    for name, rows in K.BIBLIOTHEK.items():
        lage = K.lagen(rows)[0]
        for n in (6, 9):
            if len({(i % n, j % n) for i, j in lage}) != len(lage):
                continue
            gitter = K.gitter_verlauf(lage, n, "torus", 5)
            x = {(i % n, j % n) for i, j in lage}
            for t in range(6):
                assert als_menge(gitter[t]) == x
                x = schritt_menge(x, n, n, "torus")
