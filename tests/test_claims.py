"""Jede Zahl der README (Abschnitt "Befunde") und der App wird hier nachgerechnet, über dieselben Auswertungsfunktionen wie in der App (lbs_evaluation, lbs_tabellen).

Die Läufe sind eingefroren (data/*.json, Erzeuger tools/lbs_make_tables.py mit `--check`): sie ändern sich nicht, also gelten die Zahlen exakt; Mittel und
Prozentwerte werden auf die angegebene Stelle gerundet verglichen (`abs` = halbe Einheit der letzten Stelle), damit ein Plattformunterschied im letzten Bit nichts kippt.
Aufzählungen (Gärten, Zyklen, Becken) sind exakt. Die Nummern B1 bis B8 sind die der README."""

from math import comb

import numpy as np
import pytest

import lbs_bahn as Bn
import lbs_evaluation as ev
import lbs_graph as G
import lbs_klein as K
import lbs_regel as R
import lbs_statistik as S
import lbs_tabellen as T


def _z(n, p, rand="torus"):
    z = T.zelle(n, p, rand)
    assert z is not None, (n, p, rand)
    return z


def _dichte(n, p, rand="torus"):
    return _z(n, p, rand).dichte()


# --- B1: Plateau der Enddichte -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,lo,hi,abstand", [(64, 0.0288, 0.0296, 1.94), (128, 0.0286, 0.0288, 1.13), (256, 0.0287, 0.0288, 0.41)])
def test_b1_plateau_je_n(n, lo, hi, abstand):
    d = ev.plateau_daten(n)
    ms = [d["werte"][p][0] for p in d["weit"]]
    assert d["weit"] == ([0.2, 0.3, 0.5] if n == 256 else [0.15, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert {k: v[2] for k, v in d["werte"].items()} == {p: (200 if n == 256 else 400) for p in d["weit"]}
    ses = [d["werte"][p][1] for p in d["weit"]]
    assert (round(min(ses), 5), round(max(ses), 5)) == {64: (0.00028, 0.00029), 128: (0.00014, 0.00015), 256: (0.0001, 0.00011)}[n]
    assert min(ms) == pytest.approx(lo, abs=5e-5) and max(ms) == pytest.approx(hi, abs=5e-5)
    assert d["abstand_se"] == pytest.approx(abstand, abs=0.005)
    assert d["abstand_se"] <= C_SCHWELLE


C_SCHWELLE = 3.0


def test_b1_k1_spannweite_unter_0_0015_bei_n_64_128_und_256():
    for n in (64, 128, 256):
        assert ev.plateau_daten(n)["spannweite"] < 0.0015


def test_b1_k1_spannweiten_genau():
    assert ev.plateau_daten(64)["spannweite"] == pytest.approx(0.0008, abs=5e-5)
    assert ev.plateau_daten(128)["spannweite"] == pytest.approx(0.0001, abs=5e-5)
    assert ev.plateau_daten(256)["spannweite"] == pytest.approx(0.0001, abs=5e-5)


def test_b1_kein_belegbares_maximum_die_gegenprobe_jedes_p_gegen_jedes_p():
    """Nicht nur größtes gegen kleinstes: jedes Paar (p, q) liegt höchstens 3 SE auseinander (je N)."""
    for n in (64, 128, 256):
        d = ev.plateau_daten(n)
        for a in d["weit"]:
            for b in d["weit"]:
                ma, sa, _ = d["werte"][a]
                mb, sb, _ = d["werte"][b]
                assert abs(S.abstand_se(ma, sa, mb, sb)) <= C_SCHWELLE


def test_b1_schranke_in_prozent_des_mittels():
    assert ev.plateau_daten(64)["rel_beobachtet"] == pytest.approx(0.0268, abs=5e-4)
    assert ev.plateau_daten(64)["rel_schranke"] == pytest.approx(0.0536, abs=5e-4)
    assert ev.plateau_daten(128)["rel_schranke"] == pytest.approx(0.0223, abs=5e-4) and ev.plateau_daten(256)["rel_schranke"] == pytest.approx(0.0121, abs=5e-4)
    art, text = ev.verdict_plateau({n: ev.plateau_daten(n) for n in (64, 128, 256)})
    assert art == "success" and "höchstens 5,4 %" in text and "1,94 SE" in text and "0,41 SE" in text


def test_b1_enddichte_sinkt_mit_n_bei_p_0_3():
    werte = {n: _dichte(n, 0.3)[0] for n in (16, 32, 64, 128, 256)}
    assert werte[16] == pytest.approx(0.0358, abs=5e-5) and werte[32] == pytest.approx(0.0304, abs=5e-5)
    assert werte[64] == pytest.approx(0.0296, abs=5e-5) and werte[128] == pytest.approx(0.0288, abs=5e-5)
    assert werte[256] == pytest.approx(0.0287, abs=5e-5)
    assert werte[16] > werte[32] > werte[64] > werte[128] > werte[256]
    # zwischen N = 128 und 256 ist das Sinken nicht belegt (Abstand unter 1 SE der Differenz); von 64 nach 128 liegt es über 2 SE
    (m128, s128), (m256, s256), (m64, s64) = _dichte(128, 0.3), _dichte(256, 0.3), _dichte(64, 0.3)
    assert abs(S.abstand_se(m128, s128, m256, s256)) < 1.0 and abs(S.abstand_se(m64, s64, m128, s128)) > 2.0


@pytest.mark.parametrize("p,erwartet,se", [(0.05, 0.0053, 0.0003), (0.1, 0.0266, 0.0003), (0.7, 0.0255, 0.0002), (0.8, 0.0036, 0.0001)])
def test_b1_gegenfaelle_kleines_und_grosses_p_bei_n_64(p, erwartet, se):
    m, s = _dichte(64, p)
    assert m == pytest.approx(erwartet, abs=5e-5) and s == pytest.approx(se, abs=5e-5)
    assert m < ev.plateau_daten(64)["eng_min"] - 0.001                            # deutlich unterhalb des Plateaus


# --- B2: Aussterben --------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,p,leer,starts", [(16, 0.8, 1772, 2000), (32, 0.8, 1260, 2000), (64, 0.8, 356, 2000), (128, 0.8, 1, 2000),
                                             (16, 0.85, 1963, 2000), (32, 0.85, 1858, 2000), (64, 0.85, 1465, 2000), (128, 0.85, 119, 400),
                                             (16, 0.75, 1342, 2000), (32, 0.75, 418, 2000), (64, 0.75, 3, 2000), (128, 0.75, 0, 400),
                                             (16, 0.3, 225, 2000), (32, 0.3, 2, 2000), (64, 0.3, 0, 400), (128, 0.3, 0, 400)])
def test_b2_leer_endende_laeufe(n, p, leer, starts):
    z = _z(n, p)
    assert (z.leer, z.starts) == (leer, starts)
    # Gegenprobe über die Rohwerte: leer heißt Zyklussumme 0 (und dann Periode 1)
    assert int(((z.zyklussumme == 0) & (z.lam == 1)).sum()) == leer == int((z.zyklussumme == 0).sum())


def test_b2_anteile_bei_p_0_8_fallen_mit_n_und_das_wilson_band_trennt_die_ersten_drei():
    zeilen = ev.aussterben_tabelle(0.8)
    assert [(n, k, m) for n, _, k, m, _, _ in zeilen] == [(16, 1772, 2000), (32, 1260, 2000), (64, 356, 2000), (128, 1, 2000)]
    anteile = [k / m for _, _, k, m, _, _ in zeilen]
    assert anteile == sorted(anteile, reverse=True)
    assert [round(100 * a, 2) for a in anteile] == [88.6, 63.0, 17.8, 0.05]
    for (_, _, _, _, lo, hi), (_, _, _, _, lo2, hi2) in zip(zeilen[:3], zeilen[1:4]):
        assert hi2 < lo                       # die Bänder (95 %) der Nachbarn überlappen nicht


def test_b2_n_16_p_0_3_ist_der_gegenfall_zu_stirbt_nichts_aus():
    z = _z(16, 0.3)
    assert z.leer / z.starts == pytest.approx(0.1125, abs=1e-12)
    lo, hi = S.wilson(z.leer, z.starts)
    assert (round(100 * lo, 1), round(100 * hi, 1)) == (9.9, 12.7)
    assert _z(32, 0.3).leer == 2 and _z(64, 0.3).leer == 0 and _z(128, 0.3).leer == 0


# --- B3: Zeit bis zum Endzyklus ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,mittel,se,median,q90,maximum", [(16, 134, 2, 104, 264, 952), (32, 459, 7, 364.5, 892, 2625), (64, 1228, 42, 997.5, 2280, 5705),
                                                           (128, 2573, 78, 2090, 4522, 11347), (256, 4497, 129, 4187.5, 7005, 12238)])
def test_b3_zeit_je_n(n, mittel, se, median, q90, maximum):
    t = _z(n, 0.3).zeit()
    assert t["mittel"] == pytest.approx(mittel, abs=0.5) and t["se"] == pytest.approx(se, abs=0.5)
    assert t["median"] == pytest.approx(median, abs=0.5) and t["q90"] == pytest.approx(q90, abs=0.5) and t["maximum"] == maximum


def test_b3_mittel_ueber_alle_laeufe_ohne_zensur_und_tail_ueber_dem_median():
    for n in (16, 32, 64, 128, 256):
        z = _z(n, 0.3)
        assert z.zensiert == 0 and z.mu.size == z.starts
        assert z.zeit()["mittel"] > z.zeit()["median"]


# --- B4: Periode des Endzyklus -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,p,erwartet", [(16, 0.3, (1180, 767, 53)), (32, 0.3, (419, 1537, 44)), (64, 0.3, (2, 397, 1)), (128, 0.3, (0, 400, 0)),
                                         (256, 0.3, (0, 197, 3))])
def test_b4_periode_1_2_mehr(n, p, erwartet):
    assert _z(n, p).lam_haeufigkeit() == erwartet


def test_b4_periode_2_als_band_und_nie_nur_stillleben_bei_grossen_n():
    for n in (64, 128, 256):
        z = _z(n, 0.3)
        k2 = int((z.lam == 2).sum())
        lo, hi = S.wilson(k2, z.starts)
        assert lo > 0.95 and k2 / z.starts > 0.98               # über 98 % der Endzyklen haben Periode 2
        assert int((z.lam == 1).sum()) <= 2                     # Stillleben allein (Periode 1) fast nie (bei N = 128 und 256: nie)


# --- B5: Rand ---------------------------------------------------------------------------------------------------------------------------------
def test_b5_toter_rand_gegen_torus_bei_n_64():
    rv = ev.rand_vergleich()
    assert rv["starts"] == "400" and rv["dichte_torus"] == "0,0296" and rv["dichte_tot"] == "0,0318" and rv["abstand"] == "5,6"
    assert (rv["lam_mehr_torus"], rv["lam_mehr_tot"]) == (1, 34)
    assert rv["mu_torus"] == pytest.approx(1228, abs=0.5) and rv["mu_tot"] == pytest.approx(643, abs=0.5)


def test_b5_k5_der_rand_wirkt_mehr_als_5_se_bei_p_0_3_und_0_5():
    for p in (0.3, 0.5):
        mt, st_ = _dichte(64, p)
        mo, so = _dichte(64, p, "tot")
        assert S.abstand_se(mo, so, mt, st_) > 5
    assert _dichte(64, 0.5, "tot")[0] == pytest.approx(0.0325, abs=5e-5) and _dichte(64, 0.5)[0] == pytest.approx(0.0288, abs=5e-5)


# --- B6: Gärten Eden kleiner Gitter ------------------------------------------------------------------------------------------------------
GAERTEN_TORUS = {(3, 3): 384, (3, 4): 3756, (4, 4): 47657, (3, 5): 31146, (4, 5): 769411, (3, 6): 254136, (5, 5): 25033436, (4, 6): 13727102,
                 (3, 7): 2059140, (3, 8): 16599144, (4, 7): 223471417, (5, 6): 892791540}
GAERTEN_TOT = {(3, 3): 315, (3, 4): 2927, (4, 4): 53877, (3, 5): 25101, (4, 5): 906597, (3, 6): 208654, (5, 5): 30197870, (4, 6): 14881415,
               (3, 7): 1733366, (3, 8): 14303177}


def test_b6_gaerten_torus_alle_zwoelf_gitter_aus_den_eingefrorenen_daten():
    for (h, w), g in GAERTEN_TORUS.items():
        assert T.torus_eintrag(h, w, "torus")["gaerten"] == g, (h, w)
    tab = ev.gaerten_tabelle("torus")
    assert [(h, w) for h, w, *_ in tab] == [tuple(map(int, t.split("x"))) for t in ev.C.TORI]


def test_b6_gaerten_toter_rand_alle_zehn_gitter():
    for (h, w), g in GAERTEN_TOT.items():
        assert T.torus_eintrag(h, w, "tot")["gaerten"] == g, (h, w)
    assert T.torus_eintrag(4, 7, "tot") is None and T.torus_eintrag(5, 6, "tot") is None


def test_b6_anteile_spannen_und_richtung_des_randes():
    an_t = {hw: g / 2 ** (hw[0] * hw[1]) for hw, g in GAERTEN_TORUS.items()}
    an_o = {hw: g / 2 ** (hw[0] * hw[1]) for hw, g in GAERTEN_TOT.items()}
    assert (round(100 * min(an_t.values()), 1), round(100 * max(an_t.values()), 1)) == (72.7, 98.9)
    assert (round(100 * min(an_o.values()), 1), round(100 * max(an_o.values()), 1)) == (61.5, 90.0)
    assert min(an_t, key=an_t.get) == (4, 4) and max(an_t, key=an_t.get) == (3, 8)
    assert min(an_o, key=an_o.get) == (3, 3) and max(an_o, key=an_o.get) == (5, 5)
    tiefer = sorted(hw for hw in an_o if an_o[hw] < an_t[hw])
    hoeher = sorted(hw for hw in an_o if an_o[hw] > an_t[hw])
    assert tiefer == [(3, 3), (3, 4), (3, 5), (3, 6), (3, 7), (3, 8)]       # alle 3 x n: mit totem Rand niedriger
    assert hoeher == [(4, 4), (4, 5), (4, 6), (5, 5)]                       # ab 4 x 4: höher


def test_b6_nicht_monoton_in_der_zellenzahl_gegenfall_4x4_gegen_3x5():
    a, b = 47657 / 2 ** 16, 31146 / 2 ** 15
    assert (round(100 * a, 2), round(100 * b, 2)) == (72.72, 95.05) and 16 > 15 and a < b
    _, text = ev.verdict_torus(T.torus_eintrag(4, 4), "torus", T.torus_eintrag(4, 4), T.torus_eintrag(3, 5))
    assert "72,72 %" in text and "95,05 %" in text and "größeren Anteil" in text


def test_b6_fixpunkte_zyklen_einschwingzeit_4x4_und_andere():
    e = T.torus_eintrag(4, 4)
    assert (e["fixpunkte"], e["zyklen_gesamt"], e["zustaende_auf_zyklen"], e["einschwing_max"], e["becken_leer"]) == (53, 345, 1245, 9, 49116)
    assert e["zyklen"] == {"1": 53, "2": 180, "4": 16, "8": 96}
    assert T.torus_eintrag(5, 5)["fixpunkte"] == 3456
    assert T.torus_eintrag(4, 5)["einschwing_max"] == 21 and T.torus_eintrag(4, 6)["einschwing_max"] == 26


# --- B7: 3 x 3 geschlossen ---------------------------------------------------------------------------------------------------------------
def test_b7_formel_maximum_und_wert_bei_p_halb():
    pm = 4 / 9
    assert G.wahrscheinlichkeit_nicht_leer_3x3(pm) == pytest.approx(0.2602, abs=5e-5)
    assert G.wahrscheinlichkeit_nicht_leer_3x3(0.5) == pytest.approx(63 / 256, abs=1e-15)
    ps = np.linspace(0.01, 0.99, 981)
    assert abs(float(ps[np.argmax([G.wahrscheinlichkeit_nicht_leer_3x3(p) for p in ps])]) - pm) < 0.0011     # Maximum bei 4/9 (Raster 0,001)
    assert comb(9, 4) == 126


def test_b7_3x3_gaerten_fixpunkte_becken_einschwingzeit():
    e = G.analysiere_torus(3, 3)
    assert (e["gaerten"], e["fixpunkte"], e["becken_leer"], e["einschwing_max"]) == (384, 127, 386, 2)
    assert 512 - 384 == 128                                    # Bild = 128 Zustände


def test_b7_monte_carlo_gegen_die_exakten_werte_als_band():
    n_starts = 20000
    for p, rand_hw in ((0.5, 3), (0.3, 3)):
        b = Bn.lauf_zufallsstart(rand_hw, p, n_starts, 4711, "torus")
        nicht_leer = float(np.mean(b.zyklussumme > 0))
        exakt = G.wahrscheinlichkeit_nicht_leer_3x3(p)
        se = (exakt * (1 - exakt) / n_starts) ** 0.5
        assert abs(nicht_leer - exakt) < 4 * se, (p, nicht_leer, exakt)
    b = Bn.lauf_zufallsstart(4, 0.5, n_starts, 4711, "torus")
    exakt = 49116 / 65536
    leer = float(np.mean(b.zyklussumme == 0))
    assert abs(leer - exakt) < 4 * (exakt * (1 - exakt) / n_starts) ** 0.5       # 4 x 4, p = 1/2: P(leer) = Becken der leeren Welt / 2^16


# --- B8: Wann ist ein Torus zu klein? ---------------------------------------------------------------------------------------------------
def test_b8_kleinste_seite_und_abstand_zur_ausdehnung():
    erwartet_torus = {"Block": (3, 1), "Blinker": (4, 1), "Bienenstock": (5, 1), "Toad (Kröte)": (5, 1), "Gleiter (Glider)": (5, 2), "Beacon (Leuchtfeuer)": (6, 2)}
    for name, (n0, plus) in erwartet_torus.items():
        assert K.kleinste_seite(K.tabelle(name, "torus")) == n0
        assert n0 - K.ausdehnung(K.lagen(K.BIBLIOTHEK[name])[0]) == plus


def test_b8_toter_rand_gegenfall_und_blinker_auf_3x3():
    assert K.kleinste_seite(K.tabelle("Gleiter (Glider)", "tot")) == 7
    assert K.tabelle("Blinker", "torus")[3] is False and K.tabelle("Blinker", "tot")[3] is True
    _, text = ev.verdict_klein("Blinker", "torus", 3, K.tabelle("Blinker", "torus"), K.tabelle("Blinker", "torus"), K.tabelle("Blinker", "tot"))
    assert "Torus nicht wie die Ebene, toter Rand wie die Ebene" in text


# --- Zähler und Zensur ------------------------------------------------------------------------------------------------------------------
def test_live_zaehler_greift_im_regelfall_nicht_und_ist_deterministisch():
    for n in (16, 32, 48, 64):
        s = ev.Settings(n=n, p=0.3, starts=200)
        b = ev.live_bahnen(s)
        assert b.anzahl == ev.effektive_starts(s) and b.aktualisierungen <= 300_000_000
        assert b.n_zensiert == 0 and b.grund_abbruch == "", n
        assert ev.lauf_info(ev.live_bahnen(s), 0.3) == ev.lauf_info(b, 0.3)


def test_live_gleiche_starts_gleiche_zahlen():
    a = ev.lauf_info(ev.live_bahnen(ev.Settings()), 0.3)
    b = ev.lauf_info(ev.live_bahnen(ev.Settings()), 0.3)
    assert a == b and a.starts == 40 and a.rand == "torus"


def test_rand_namen_der_verdikte_kommen_aus_der_regel():
    assert R.RAND_NAME["torus"] == "Torus" and R.RAND_NAME["tot"] == "toter Rand"


def test_live_zaehler_ueber_zehn_zufalls_seeds_bei_n_64_hoechstens_unter_der_grenze():
    """N = 64, p = 0,5 (höchster gemessener Zähler), 40 Starts (das Maximum bei N = 64), Zufalls-Seeds 0 bis 9: keiner zensiert, größter Zähler unter 300 Mio."""
    zaehler = []
    for seed in range(10):
        b = ev.live_bahnen(ev.Settings(n=64, p=0.5, starts=200, seed=seed))
        assert b.anzahl == 40 and b.n_zensiert == 0 and b.grund_abbruch == "", seed
        zaehler.append(b.aktualisierungen)
    assert max(zaehler) < 300_000_000
    print("größter Zähler über zehn Seeds:", max(zaehler))


def test_b3_tail_hebt_das_mittel_ueber_den_median_bei_n_64():
    t = _z(64, 0.3).zeit()
    assert round(100 * (t["mittel"] / t["median"] - 1)) == 23


def test_b6_toter_rand_prozentwerte_der_readme():
    for hw, prozent in (((3, 3), 61.5), ((4, 4), 82.2), ((3, 5), 76.6), ((5, 5), 90.0)):
        assert round(100 * GAERTEN_TOT[hw] / 2 ** (hw[0] * hw[1]), 1) == prozent
    assert round(100 * 49116 / 65536, 1) == 74.9


# --- B3: Steigungen ---------------------------------------------------------------------------------------------------------------------
def test_b3_lokale_steigungen_mit_bootstrap_band_und_k3():
    zd = ev.zeit_daten()
    erwartet = [(32, 64, 1.42, 1.32, 1.52, 2.68), (64, 128, 1.07, 0.94, 1.19, 2.10), (128, 256, 0.81, 0.69, 0.92, 1.75)]
    assert len(zd["boot"]["paare"]) == 3
    for (a, b, st, lo, hi, v), (ea, eb, est, elo, ehi, ev_) in zip(zd["boot"]["paare"], erwartet):
        assert (a, b) == (ea, eb)
        assert st == pytest.approx(est, abs=0.006) and lo == pytest.approx(elo, abs=0.006) and hi == pytest.approx(ehi, abs=0.006) and v == pytest.approx(ev_, abs=0.006)
        assert lo < st < hi
    st = [p[2] for p in zd["boot"]["paare"]]
    assert st[0] > st[1] > st[2]                                  # fällt von Verdopplung zu Verdopplung
    assert zd["boot"]["anteil_fallend"] > 0.9                    # K3: in mehr als 90 % der Wiederholungen
    assert zd["boot"]["anteil_fallend"] == 1.0 and C_REP == 4000
    assert zd["boot"]["paare"][0][3] > 1.0 and zd["boot"]["paare"][2][4] < 1.0     # erstes Band über 1, letztes unter 1: nicht "linear"
    assert zd["boot"]["paare"][1][3] < 1.0 < zd["boot"]["paare"][1][4]            # das mittlere Band enthält 1
    assert "in allen 4\u202f000 Bootstrap-Wiederholungen" in ev.verdict_zeit(zd)[1]


C_REP = ev.C.BOOTSTRAP_WIEDERHOLUNGEN


def test_b3_tail_je_n():
    tails = {n: round(100 * (_z(n, 0.3).zeit()["mittel"] / _z(n, 0.3).zeit()["median"] - 1)) for n in (32, 64, 128, 256)}
    assert tails == {32: 26, 64: 23, 128: 23, 256: 7}


def test_k4_k5_vorab_festgelegte_kriterien_erfuellt():
    anteile = [_z(n, 0.8).leer / _z(n, 0.8).starts for n in (16, 32, 64, 128)]
    assert all(anteile[i + 1] < anteile[i] for i in range(3))                          # K4: fällt monoton in N
    mt, st_ = _dichte(64, 0.3)
    mo, so = _dichte(64, 0.3, "tot")
    assert S.abstand_se(mo, so, mt, st_) > 5                                           # K5: der Rand wirkt


def test_b9_zaehler_bei_n_64_mit_50_starts_lag_nah_an_der_grenze():
    """Begründung der Obergrenze 40 Starts bei N = 64: mit 50 Starts (p = 0,3, Zufalls-Seeds 35 bis 37) zählt der Lauf bis zu 292 Mio Zellaktualisierungen."""
    zaehler = [Bn.lauf_zufallsstart(64, 0.3, 50, seed, "torus", 40000, None).aktualisierungen for seed in (35, 36, 37)]
    assert round(max(zaehler) / 1e6) == 292 and max(zaehler) < 300_000_000
    assert ev.max_starts(64) == 40
