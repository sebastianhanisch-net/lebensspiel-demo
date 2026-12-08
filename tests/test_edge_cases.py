"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): p = 0 und 1, kleinste Gitter, ein Start, zu kleine Grenzen,
Gleichstand der Rechenwege (Blockgröße, Reihenfolge), ungültige Eingaben."""

import numpy as np
import pytest
from referenz import als_menge, brent, schritt_menge

import lbs_bahn as Bn
import lbs_evaluation as ev
import lbs_regel as R
import lbs_statistik as S


@pytest.mark.parametrize("rand", R.RAENDER)
def test_p_null_gibt_lauter_leere_laeufe_ohne_einschwingzeit(rand):
    b = Bn.lauf_zufallsstart(16, 0.0, 6, 3, rand)
    assert b.fertig.all() and (b.mu == 0).all() and (b.lam == 1).all() and (b.zyklussumme == 0).all() and (b.pop0 == 0).all()
    assert b.enddichte().tolist() == [0.0] * 6


def test_p_eins_auf_dem_torus_stirbt_in_einer_generation():
    b = Bn.lauf_zufallsstart(16, 1.0, 4, 3, "torus")
    assert (b.pop0 == 256).all() and (b.mu == 1).all() and (b.lam == 1).all() and (b.zyklussumme == 0).all()   # jede Zelle hat 8 Nachbarn


def test_p_eins_mit_totem_rand_gleich_referenz():
    b = Bn.lauf_zufallsstart(8, 1.0, 1, 3, "tot")
    x = frozenset((i, j) for i in range(8) for j in range(8))
    mu, lam = brent(x, lambda s: frozenset(schritt_menge(set(s), 8, 8, "tot")))
    assert (int(b.mu[0]), int(b.lam[0])) == (mu, lam)


@pytest.mark.parametrize("rand", R.RAENDER)
def test_kleinstes_gitter_3x3_laeuft_und_stimmt_mit_der_referenz(rand):
    b = Bn.lauf_zufallsstart(3, 0.4, 40, 11, rand)
    assert b.fertig.all()
    g = Bn.start_gitter(3, 3, 0.4, 11, range(40))
    for i in range(40):
        ref = brent(frozenset(als_menge(g[i])), lambda s: frozenset(schritt_menge(set(s), 3, 3, rand)))
        assert (int(b.mu[i]), int(b.lam[i])) == ref


def test_torus_braucht_mindestens_3_mal_3():
    with pytest.raises(ValueError):
        R.pruefe_rand("torus", 2, 5)
    with pytest.raises(ValueError):
        R.schritt(np.zeros((1, 2, 2), dtype=np.uint8), "torus")
    R.pruefe_rand("tot", 2, 2)   # der tote Rand kennt keine Untergrenze
    with pytest.raises(ValueError):
        R.pruefe_rand("hexagon", 5, 5)


def test_ein_einziger_start_hat_keinen_standardfehler_und_das_verdikt_sagt_es():
    b = Bn.lauf_zufallsstart(16, 0.3, 1, 35, "torus")
    info = ev.lauf_info(b, 0.3)
    assert info.starts == 1 and info.fertig == 1 and info.dichte_se is None
    art, text = ev.verdict_lauf(info)
    assert art == "info" and "ein einziger fertiger Lauf" in text and "kein Standardfehler" in text


def test_zu_kleines_gmax_zensiert_und_meldet_den_grund_statt_stillstand():
    b = Bn.lauf_zufallsstart(16, 0.3, 5, 35, "torus", gmax=2)
    assert b.grund_abbruch == "gmax" and b.n_zensiert >= 1
    assert (b.mu[~b.fertig] == -1).all() and (b.lam[~b.fertig] == -1).all()
    info = ev.lauf_info(b, 0.3)
    art, text = ev.verdict_lauf(info)
    assert art == "warning" and "zensiert" in text


def test_alle_zensiert_verdikt_macht_keine_aussage_zur_enddichte():
    b = Bn.lauf_zufallsstart(16, 0.3, 4, 35, "torus", gmax=0)
    info = ev.lauf_info(b, 0.3)
    assert info.fertig == 0 and info.dichte is None
    art, text = ev.verdict_lauf(info)
    assert art == "warning" and "keine Aussage" in text


def test_zaehler_greift_deterministisch_und_ueberschreitet_die_grenze_nie():
    a = Bn.lauf_zufallsstart(16, 0.3, 20, 35, "torus", zaehler_max=5000)
    b = Bn.lauf_zufallsstart(16, 0.3, 20, 35, "torus", zaehler_max=5000)
    assert a.grund_abbruch == "zaehler" and a.aktualisierungen <= 5000
    assert np.array_equal(a.mu, b.mu) and np.array_equal(a.fertig, b.fertig) and a.aktualisierungen == b.aktualisierungen


def test_blockgroesse_aendert_das_ergebnis_nicht():
    ganz = Bn.lauf_zufallsstart(16, 0.35, 23, 7, "torus")
    for block in (1, 5, 22):
        teil = Bn.lauf_zufallsstart(16, 0.35, 23, 7, "torus", block=block)
        for f in ("mu", "lam", "zyklussumme", "pop0", "fertig"):
            assert np.array_equal(getattr(ganz, f), getattr(teil, f)), (block, f)


def test_start_haengt_nicht_von_der_zahl_der_anderen_starts_ab():
    a = Bn.start_gitter(16, 16, 0.3, 35, range(0, 30))
    b = Bn.start_gitter(16, 16, 0.3, 35, range(10, 12))
    assert np.array_equal(a[10:12], b)
    assert not np.array_equal(a[0], a[1])
    assert not np.array_equal(Bn.start_gitter(16, 16, 0.3, 36, [0]), a[:1])      # anderer Zufalls-Seed, anderer Start


def test_hash_und_exakter_schluessel_geben_dasselbe():
    g = Bn.start_gitter(24, 24, 0.3, 5, range(6))
    a, b = Bn.lauf(g, "torus", 5000), Bn.lauf(g, "torus", 5000, schluessel="hash")
    for f in ("mu", "lam", "zyklussumme"):
        assert np.array_equal(getattr(a, f), getattr(b, f))
    with pytest.raises(ValueError):
        Bn.lauf(g, "torus", 100, schluessel="unbekannt")
    with pytest.raises(ValueError):
        Bn.lauf(g[0], "torus")


def test_starts_werden_je_n_begrenzt_und_die_grenze_ist_inklusive():
    assert ev.max_starts(16) == ev.max_starts(32) == 200
    assert ev.max_starts(40) == ev.max_starts(48) == 100
    assert ev.max_starts(56) == ev.max_starts(64) == 40
    assert ev.effektive_starts(ev.Settings(n=64, starts=200)) == 40
    assert ev.effektive_starts(ev.Settings(n=64, starts=10)) == 10


def test_wilson_und_mittel_an_den_raendern():
    lo, hi = S.wilson(10, 10)
    assert hi == 1.0 and 0.7 < lo < 0.75
    assert S.mittel_se([0.0, 0.0, 0.0]) == (0.0, 0.0)


def test_zahlenformat_deutsch():
    assert ev.de(0.03579, 4) == "0,0358"
    assert ev.prozent(0.1126) == "11,3 %" and ev.prozent(0.1125) == "11,3 %" and ev.de(2.5, 0) == "3" and ev.de(0.0, 2) == "0,00"
    assert ev.zahl(1234567) == "1 234 567"      # schmales geschütztes Leerzeichen als Tausendertrenner
    assert ev.zahl(999) == "999"
