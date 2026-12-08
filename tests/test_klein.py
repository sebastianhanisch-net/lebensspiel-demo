"""Wann ist ein Gitter zu klein: kleinste Seiten, Sonderfälle und der Vergleich gegen die Ebene (Mengen) auf einem 41 x 41-Torus (numpy)."""

import numpy as np
import pytest
from referenz import als_gitter, als_menge

import lbs_klein as K
import lbs_regel as R

# Seite n0, ab der das Muster in allen Lagen so läuft wie in der Ebene (8 Generationen), je Rand
KLEINSTE_TORUS = {"Block": 3, "Blinker": 4, "Bienenstock": 5, "Toad (Kröte)": 5, "Gleiter (Glider)": 5, "Beacon (Leuchtfeuer)": 6}
KLEINSTE_TOT = {"Block": 3, "Blinker": 3, "Bienenstock": 4, "Toad (Kröte)": 4, "Gleiter (Glider)": 7, "Beacon (Leuchtfeuer)": 4}


@pytest.mark.parametrize("name", list(KLEINSTE_TORUS))
def test_kleinste_seite_torus(name):
    assert K.kleinste_seite(K.tabelle(name, "torus")) == KLEINSTE_TORUS[name]


@pytest.mark.parametrize("name", list(KLEINSTE_TOT))
def test_kleinste_seite_toter_rand(name):
    assert K.kleinste_seite(K.tabelle(name, "tot")) == KLEINSTE_TOT[name]


def test_auf_dem_torus_braucht_jedes_muster_mindestens_die_ausdehnung_plus_eins():
    for name, rows in K.BIBLIOTHEK.items():
        d = K.ausdehnung(K.lagen(rows)[0])
        assert KLEINSTE_TORUS[name] >= d + 1 or name == "Block", name
    # Ausdehnung plus 1 reicht für Block, Blinker, Bienenstock und Toad; Gleiter und Beacon brauchen plus 2
    plus = {n: KLEINSTE_TORUS[n] - K.ausdehnung(K.lagen(r)[0]) for n, r in K.BIBLIOTHEK.items()}
    assert plus == {"Block": 1, "Blinker": 1, "Bienenstock": 1, "Toad (Kröte)": 1, "Gleiter (Glider)": 2, "Beacon (Leuchtfeuer)": 2}


def test_blinker_auf_3x3_torus_wird_voll_und_stirbt_der_tote_rand_schwingt():
    blinker = {(1, 0), (1, 1), (1, 2)}
    g = K.gitter_aus_zellen(blinker, 3)
    torus = [g]
    for _ in range(3):
        torus.append(R.schritt_einzeln(torus[-1], "torus"))
    assert int(torus[1].sum()) == 9 and int(torus[2].sum()) == 0 and int(torus[3].sum()) == 0
    tot = [g]
    for _ in range(4):
        tot.append(R.schritt_einzeln(tot[-1], "tot"))
    assert np.array_equal(tot[0], tot[2]) and np.array_equal(tot[1], tot[3]) and not np.array_equal(tot[0], tot[1])
    assert K.verhaelt_sich_wie_ebene(blinker, 3, "tot") is True
    assert K.verhaelt_sich_wie_ebene(blinker, 3, "torus") is False


def test_ebene_bild_gleich_ebene_als_riesentorus():
    for name, rows in K.BIBLIOTHEK.items():
        for lage in K.lagen(rows):
            x0 = {(i + 15, j + 15) for i, j in lage}
            g = als_gitter(x0, 41, 41)
            for t in range(0, 9):
                if t:
                    g = R.schritt_einzeln(g, "torus")
                assert als_menge(g) == K.ebene_verlauf(x0, t)[t], (name, t)


@pytest.mark.parametrize("rand", R.RAENDER)
def test_verhaelt_sich_wie_ebene_gleich_unabhaengiger_vergleich(rand):
    """Zweiter Weg: Gitter laufen lassen (numpy), die Ebene als 41 x 41-Torus, dann Faltung (Torus) bzw. Fenster (tot) vergleichen."""
    for name, rows in K.BIBLIOTHEK.items():
        for lage in K.lagen(rows)[:3]:
            for n in (4, 5, 6, 8):
                if rand == "torus":
                    start = {(i, j) for i, j in lage}
                    gitter = K.gitter_aus_zellen(start, n)
                    ebene = als_gitter({(i + 15, j + 15) for i, j in lage}, 41, 41)
                    ok = True
                    for t in range(0, K.GENERATIONEN + 1):
                        if t:
                            gitter = R.schritt_einzeln(gitter, "torus")
                            ebene = R.schritt_einzeln(ebene, "torus")
                        zellen = {(i - 15, j - 15) for i, j in als_menge(ebene)}
                        gefaltet = {(i % n, j % n) for i, j in zellen}
                        if als_menge(gitter) != gefaltet or len(gefaltet) != len(zellen):
                            ok = False
                            break
                    assert K.verhaelt_sich_wie_ebene(start, n, "torus") == ok, (name, n)
                else:
                    v = K.versatz_tot(set(lage), n)
                    start = {(i + v[0], j + v[1]) for i, j in lage}
                    if max(i for i, _ in start) >= n or max(j for _, j in start) >= n:
                        continue
                    gitter = als_gitter(start, n, n)
                    ebene = als_gitter({(i + 15, j + 15) for i, j in start}, 41, 41)
                    ok = True
                    for t in range(0, K.GENERATIONEN + 1):
                        if t:
                            gitter = R.schritt_einzeln(gitter, "tot")
                            ebene = R.schritt_einzeln(ebene, "torus")
                        fenster = {(i - 15, j - 15) for i, j in als_menge(ebene)}
                        if als_menge(gitter) != fenster:
                            ok = False
                            break
                    assert K.verhaelt_sich_wie_ebene(set(lage), n, "tot") == ok, (name, n)


def test_zahl_der_verschiedenen_lagen_je_muster_hoechstens_acht():
    """Die App sagt „alle 8 Lagen“: vier Drehungen, jeweils mit Spiegelung; Muster mit Symmetrie haben weniger verschiedene Lagen."""
    zahl = {name: len(K.lagen(rows)) for name, rows in K.BIBLIOTHEK.items()}
    assert max(zahl.values()) == 8 and all(1 <= z <= 8 for z in zahl.values())
    assert zahl["Gleiter (Glider)"] == 8 and zahl["Block"] == 1 and zahl["Blinker"] == 2 and K.GENERATIONEN == 8
