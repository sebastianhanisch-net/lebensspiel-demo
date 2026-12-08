"""Kern gegen Handrechnung (Handbeispiele A und B des Plans): die Regel, der Schritt, die Bahn, die Zyklenerkennung, der 3 × 3-Torus."""

import math

import numpy as np
import pytest
from conftest import BLINKER, BLOCK, GLEITER, TOAD
from referenz import als_gitter, als_menge, schritt_ebene

import lbs_bahn as Bn
import lbs_graph as G
import lbs_regel as R


def test_regeltafel_hat_genau_drei_lebende_faelle_von_18():
    lebend = [(z, n) for z in (0, 1) for n in range(9) if R.regel_lebend(z, n)]
    assert lebend == [(0, 3), (1, 2), (1, 3)] and 2 * 9 == 18


def test_blinker_schwingt_mit_periode_2_auf_dem_torus_5x5():
    g = als_gitter(BLINKER, 5, 5)
    g1 = R.schritt_einzeln(g, "torus")
    assert als_menge(g1) == {(0, 1), (1, 1), (2, 1)}                      # von Hand: senkrecht
    assert np.array_equal(R.schritt_einzeln(g1, "torus"), g)


def test_block_ist_ein_stillleben():
    g = als_gitter(BLOCK, 6, 6)
    for rand in R.RAENDER:
        assert np.array_equal(R.schritt_einzeln(g, rand), g)


def test_toad_hat_periode_2_und_6_zellen_in_beiden_phasen():
    g = als_gitter(TOAD, 8, 8)
    g1 = R.schritte(g, 1, "torus")
    assert int(g1.sum()) == 6 and not np.array_equal(g1, g) and np.array_equal(R.schritte(g, 2, "torus"), g)


def test_gleiter_verschiebt_sich_in_4_generationen_um_eins_diagonal_und_hat_immer_5_zellen():
    g = als_gitter(GLEITER, 12, 12)
    for t in range(1, 25):
        g = R.schritt_einzeln(g, "torus")
        assert int(g.sum()) == 5
        if t % 4 == 0:
            assert als_menge(g) == {(i + t // 4, j + t // 4) for i, j in GLEITER}


@pytest.mark.parametrize("n", [5, 8])
def test_gleiter_kehrt_auf_dem_n_x_n_torus_nach_genau_4n_generationen_zurueck(n):
    start = als_gitter(GLEITER, n, n)
    g, erste = start.copy(), None
    for t in range(1, 4 * n + 1):
        g = R.schritt_einzeln(g, "torus")
        if erste is None and np.array_equal(g, start):
            erste = t
    assert erste == 4 * n
    # und die Bahn-Einheit findet dieselbe Periode
    b = Bn.lauf(start[None], "torus", 1000)
    assert (int(b.mu[0]), int(b.lam[0])) == (0, 4 * n)


def test_3x3_torus_von_hand_nachfolger_haengt_nur_von_der_zahl_lebender_zellen_ab():
    """Jede Zelle ist Nachbar jeder anderen: k = 3 -> alle 9 lebendig, k = 4 -> unverändert, sonst leer."""
    for s in range(512):
        k = bin(s).count("1")
        g = np.array([(s >> i) & 1 for i in range(9)], dtype=np.uint8).reshape(3, 3)
        erwartet = np.ones((3, 3), dtype=np.uint8) if k == 3 else (g if k == 4 else np.zeros((3, 3), dtype=np.uint8))
        assert np.array_equal(R.schritt_einzeln(g, "torus"), erwartet), s


def test_3x3_zahlen_von_hand():
    e = G.analysiere_torus(3, 3)
    assert e["gaerten"] == 512 - (1 + math.comb(9, 4) + 1)      # Bild: leer, 126 Vierermengen, voll = 128
    assert (e["gaerten"], e["fixpunkte"], e["becken_leer"], e["einschwing_max"]) == (384, 1 + 126, 512 - 126, 2)
    assert e["zyklen"] == {1: 127}


def test_3x3_wahrscheinlichkeit_nicht_leer_ist_126_p4_1_minus_p_5():
    assert G.wahrscheinlichkeit_nicht_leer_3x3(0.5) == pytest.approx(63 / 256)
    best = max((G.wahrscheinlichkeit_nicht_leer_3x3(i / 1000), i / 1000) for i in range(1001))
    assert best[1] == pytest.approx(4 / 9, abs=1e-3) and best[0] == pytest.approx(0.26018, abs=5e-5)


def test_schritt_gibt_uint8_und_aendert_die_eingabe_nicht():
    g = (np.arange(36).reshape(1, 6, 6) % 3 == 0).astype(np.uint8)
    kopie = g.copy()
    out = R.schritt(g, "torus")
    assert out.dtype == np.uint8 and np.array_equal(g, kopie)


def test_torus_braucht_mindestens_3_zeilen_und_spalten():
    for form in ((2, 5), (5, 2), (1, 1)):
        with pytest.raises(ValueError):
            R.schritt(np.zeros((1,) + form, dtype=np.uint8), "torus")
    R.schritt(np.zeros((1, 2, 2), dtype=np.uint8), "tot")      # der tote Rand verlangt das nicht
    with pytest.raises(ValueError):
        R.schritt(np.zeros((1, 4, 4), dtype=np.uint8), "kugel")


def test_bahn_leeres_gitter_und_volles_gitter():
    leer = np.zeros((1, 5, 5), dtype=np.uint8)
    b = Bn.lauf(leer, "torus")
    assert (int(b.mu[0]), int(b.lam[0]), int(b.zyklussumme[0])) == (0, 1, 0)
    voll = np.ones((1, 5, 5), dtype=np.uint8)   # 9 Nachbarn: alle sterben
    b = Bn.lauf(voll, "torus")
    assert (int(b.mu[0]), int(b.lam[0]), int(b.zyklussumme[0])) == (1, 1, 0)


def test_bahn_stillleben_und_oszillator_haben_mu_0():
    b = Bn.lauf(np.stack([als_gitter(BLOCK, 6, 6), als_gitter(BLINKER, 6, 6)]), "torus")
    assert list(b.mu) == [0, 0] and list(b.lam) == [1, 2]
    assert list(b.zyklussumme) == [4, 6]                       # Block: 4 Zellen; Blinker: 3 + 3 über einen Zyklus
    assert list(b.enddichte()) == pytest.approx([4 / 36, 6 / (2 * 36)])


def test_bahn_gmax_und_zaehler_zensieren_nie_als_stillstand():
    g = Bn.start_gitter(24, 24, 0.3, 5, range(10))
    ref = Bn.lauf(g, "torus")
    assert ref.n_zensiert == 0 and int(ref.mu.max()) > 20
    kurz = Bn.lauf(g, "torus", gmax=20)
    assert kurz.n_zensiert > 0 and kurz.grund_abbruch == "gmax"
    assert (kurz.mu[~kurz.fertig] == -1).all() and (kurz.lam[~kurz.fertig] == -1).all()
    # fertige Läufe stimmen mit dem ungekürzten Lauf überein
    f = kurz.fertig
    assert np.array_equal(kurz.mu[f], ref.mu[f]) and np.array_equal(kurz.lam[f], ref.lam[f])
    z = Bn.lauf(g, "torus", zaehler_max=24 * 24 * 30)
    assert z.n_zensiert > 0 and z.grund_abbruch == "zaehler" and z.aktualisierungen <= 24 * 24 * 30


def test_zaehler_ist_deterministisch():
    g = Bn.start_gitter(16, 16, 0.3, 3, range(40))
    a = Bn.lauf(g, "torus", zaehler_max=2_000_000)
    b = Bn.lauf(g.copy(), "torus", zaehler_max=2_000_000)
    assert a.aktualisierungen == b.aktualisierungen and np.array_equal(a.fertig, b.fertig) and np.array_equal(a.mu, b.mu)


def test_zaehler_zaehlt_starts_mal_generationen_mal_zellen():
    g = Bn.start_gitter(8, 8, 0.3, 1, range(3))
    b = Bn.lauf(g, "torus")
    erwartet = sum(int(m + per) for m, per in zip(b.mu, b.lam)) * 64      # jeder Start rechnet mu + lam Schritte bis zum Fund
    assert b.aktualisierungen == erwartet


def test_start_gitter_ist_vom_skalaren_splitmix_nicht_zu_unterscheiden():
    from lbs_rng import SplitMix64

    g = Bn.start_gitter(7, 9, 0.35, 11, [0, 5])
    for i, nr in enumerate((0, 5)):
        r = SplitMix64(Bn.start_seed(11, 0.35, nr))
        erwartet = np.array([[1 if r.random() < 0.35 else 0 for _ in range(9)] for _ in range(7)], dtype=np.uint8)
        assert np.array_equal(g[i], erwartet)


def test_start_nummer_haengt_nicht_von_den_anderen_ab():
    a = Bn.start_gitter(10, 10, 0.4, 2, range(5))
    b = Bn.start_gitter(10, 10, 0.4, 2, [3])
    assert np.array_equal(a[3], b[0])


def test_blockgroesse_aendert_das_ergebnis_nicht():
    voll = Bn.lauf_zufallsstart(16, 0.3, 30, 4)
    teile = Bn.lauf_zufallsstart(16, 0.3, 30, 4, block=7)
    for f in ("mu", "lam", "zyklussumme", "pop0", "fertig"):
        assert np.array_equal(getattr(voll, f), getattr(teile, f)), f
    assert voll.aktualisierungen == teile.aktualisierungen


def test_hash_und_exakter_schluessel_geben_dasselbe():
    a = Bn.lauf_zufallsstart(20, 0.3, 25, 6, schluessel="exakt")
    b = Bn.lauf_zufallsstart(20, 0.3, 25, 6, schluessel="hash")
    assert np.array_equal(a.mu, b.mu) and np.array_equal(a.lam, b.lam) and np.array_equal(a.zyklussumme, b.zyklussumme)


def test_ebene_schritt_referenz_ist_ein_gleiter_in_der_ebene():
    s = set(GLEITER)
    for _ in range(4):
        s = schritt_ebene(s)
    assert s == {(i + 1, j + 1) for i, j in GLEITER}
