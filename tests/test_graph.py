"""Zustandsgraph kleiner Gitter: Werte, die vorab mit der Mengenreferenz bestimmt wurden (siehe README, Abschnitt "Zahlen und Tests")."""

import numpy as np
import pytest

import lbs_graph as G
import lbs_regel as R
import lbs_tabellen as T

# (Höhe, Breite, Rand): (Gärten, Fixpunkte, Zyklen je Länge, Zyklen gesamt, Zustände auf Zyklen, größte Einschwingzeit, leeres Becken)
ERWARTET = {
    (3, 3, "torus"): (384, 127, {1: 127}, 127, 127, 2, 386),
    (3, 4, "torus"): (3756, 39, {1: 39, 2: 2}, 41, 43, 4, 3754),
    (4, 4, "torus"): (47657, 53, {1: 53, 2: 180, 4: 16, 8: 96}, 345, 1245, 9, 49116),
    (3, 3, "tot"): (315, 12, {1: 12, 2: 1}, 13, 14, 6, 362),
    (4, 4, "tot"): (53877, 158, {1: 158, 2: 12, 3: 4}, 174, 194, 14, 33708),
    (3, 5, "torus"): (31146, 121, {1: 121}, 121, 121, 7, 32243),
}


@pytest.mark.parametrize("schluessel", list(ERWARTET))
def test_bekannte_werte(schluessel):
    h, w, rand = schluessel
    gaerten, fix, zyk, gesamt, auf_zyklen, einschwing, leer = ERWARTET[schluessel]
    e = G.analysiere_torus(h, w, rand)
    assert e["zustaende"] == 1 << (h * w)
    assert e["gaerten"] == gaerten
    assert e["fixpunkte"] == fix
    assert e["zyklen"] == zyk
    assert e["zyklen_gesamt"] == gesamt
    assert e["zustaende_auf_zyklen"] == auf_zyklen
    assert e["einschwing_max"] == einschwing
    assert e["becken_leer"] == leer


def test_4x5_torus_bekannte_werte():
    e = G.analysiere_torus(4, 5, "torus")
    assert (e["gaerten"], e["fixpunkte"], e["zyklen_gesamt"], e["zustaende_auf_zyklen"], e["einschwing_max"]) == (769411, 313, 461, 1097, 21)
    assert e["zyklen"] == {1: 313, 2: 32, 4: 20, 5: 8, 6: 60, 8: 20, 10: 8}


@pytest.mark.parametrize("schluessel", list(ERWARTET))
def test_einschwing_histogramm_und_schubfach(schluessel):
    h, w, rand = schluessel
    e = G.analysiere_torus(h, w, rand)
    n = 1 << (h * w)
    assert sum(e["einschwing_hist"].values()) == n
    assert e["einschwing_hist"][0] == e["zustaende_auf_zyklen"]
    f = G.alle_nachfolger(h, w, rand)
    vor = G.vorgaenger_anzahl(f)
    assert int(vor.sum()) == n
    assert int((vor[vor > 0] - 1).sum()) == e["gaerten"]        # Schubfach: Gärten = Summe über das Bild von (Vorgänger - 1)
    assert int((vor == 0).sum()) == G.gaerten_eden(h, w, rand) == e["gaerten"]    # Gärten = Zustände ohne Vorgänger


@pytest.mark.parametrize("rand", R.RAENDER)
def test_h_mal_w_gleich_w_mal_h(rand):
    for h, w in ((3, 4), (3, 5)):
        a, b = G.analysiere_torus(h, w, rand), G.analysiere_torus(w, h, rand)
        for k in ("gaerten", "fixpunkte", "zyklen", "zyklen_gesamt", "zustaende_auf_zyklen", "einschwing_max", "einschwing_hist", "becken_leer"):
            assert a[k] == b[k], (h, w, rand, k)


def test_leer_bleibt_leer_und_voll_stirbt_auf_dem_torus():
    for h, w in ((3, 3), (4, 4), (3, 5)):
        k = h * w
        x = G.nachfolger_bits(np.array([0, (1 << k) - 1], dtype=np.uint64), h, w, "torus")
        assert x.tolist() == [0, 0]       # voll: jede Zelle hat 8 lebende Nachbarn und stirbt


def test_3x3_formel_gleich_aufzaehlung_aller_512_zustaende():
    """Nicht leer endet genau, wer am Ende nicht leer ist; die Formel 126 p^4 (1-p)^5 gegen die Summe über die 512 Zustände."""
    f = G.alle_nachfolger(3, 3, "torus")
    end = np.arange(512)
    for _ in range(4):                  # die größte Einschwingzeit ist 2
        end = f[end]
    pop = np.array([bin(s).count("1") for s in range(512)])
    nicht_leer = end != 0
    assert int(nicht_leer.sum()) == 126 and set(pop[nicht_leer]) == {4}
    for p in (0.05, 0.3, 0.5, 0.8):
        exakt = sum(p ** int(pop[s]) * (1 - p) ** (9 - int(pop[s])) for s in range(512) if nicht_leer[s])
        assert G.wahrscheinlichkeit_nicht_leer_3x3(p) == pytest.approx(exakt, rel=1e-12)


def test_gespeicherte_tori_stimmen_mit_der_aufzaehlung():
    for h, w, rand in ((3, 3, "torus"), (3, 4, "torus"), (4, 4, "torus"), (3, 3, "tot"), (4, 4, "tot")):
        eintrag = T.torus_eintrag(h, w, rand)
        assert eintrag is not None, (h, w, rand)
        e = G.analysiere_torus(h, w, rand)
        assert eintrag["gaerten"] == e["gaerten"]
        assert eintrag.get("zyklen_gesamt", e["zyklen_gesamt"]) == e["zyklen_gesamt"]
