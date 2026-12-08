"""Eingefrorene Tabellen (data/*.json): Aufbau, Nachrechnen schneller Zellen, Zufallsgenerator gegen die Vorlage und bekannte Werte."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import lbs_bahn as Bn
import lbs_graph as G
import lbs_tabellen as T
from lbs_rng import SplitMix64

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("lbs_make_tables", ROOT / "tools" / "lbs_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_alle_dateien_des_plans_gibt_es_und_haben_die_geplanten_zellen(gen):
    for (n, rand), plan in gen.PLAN_SUPPE.items():
        d = json.loads((T.DATA / T.DATEIEN_SUPPE[(n, rand)]).read_text(encoding="utf-8"))
        assert d["n"] == n and d["rand"] == rand
        assert [(z["p"], z["starts"]) for z in d["zellen"]] == plan, (n, rand)


def test_keine_zelle_ist_zensiert_und_jede_hat_gleich_lange_rohwerte(gen):
    for (n, rand) in gen.PLAN_SUPPE:
        for p, z in T.zellen_von(n, rand).items():
            assert z.zensiert == 0 and z.grund == gen.GRUND
            assert z.mu.size == z.lam.size == z.zyklussumme.size == z.starts, (n, rand, p)
            assert (z.mu >= 0).all() and (z.lam >= 1).all() and (z.zyklussumme >= 0).all()
            assert (z.zyklussumme <= z.lam * n * n).all()          # nie mehr Lebende als Zellen


def test_brent_gegenproben_der_hash_zellen_sind_gleich(gen):
    for (n, rand) in gen.PLAN_SUPPE:
        if gen.schluessel_fuer(n) != "hash":
            continue
        d = json.loads((T.DATA / T.DATEIEN_SUPPE[(n, rand)]).read_text(encoding="utf-8"))
        assert d["brent"] and all(b["geprueft"] == b["gleich"] == 3 for b in d["brent"]), (n, rand)


@pytest.mark.parametrize("n,p", [(16, 0.3), (16, 0.9), (32, 0.8)])
def test_schnelle_zellen_rechnen_sich_neu_aus_dem_eingefrorenen_grundwert(gen, n, p):
    z = T.zelle(n, p)
    neu = gen.rechne_zelle(n, p, "torus", z.starts, z.grund)
    assert neu["mu"] == z.mu.tolist() and neu["lam"] == z.lam.tolist() and neu["zyklussumme"] == z.zyklussumme.tolist()


def test_nachrechnen_mit_dem_hash_schluessel_gibt_dasselbe_wie_eingefroren_exakt():
    z = T.zelle(16, 0.5)
    g = Bn.start_gitter(16, 16, 0.5, z.grund, range(z.starts))
    b = Bn.lauf(g, "torus", 100000, None, "hash")
    assert np.array_equal(b.mu, z.mu) and np.array_equal(b.lam, z.lam) and np.array_equal(b.zyklussumme, z.zyklussumme)


def test_torus_tabelle_hat_die_geplanten_gitter_und_stimmt_fuer_die_schnellen_mit_der_aufzaehlung(gen):
    tab = T.torus_tabelle()
    erwartet = [(h, w, r) for r in ("torus", "tot") for h, w in gen.TORI_VOLL] + [(h, w, "torus") for h, w in gen.TORI_GAERTEN]
    assert list(tab) == erwartet
    for h, w, rand in [(3, 3, "torus"), (3, 4, "torus"), (4, 4, "torus"), (3, 3, "tot"), (4, 4, "tot"), (3, 5, "torus")]:
        neu = G.analysiere_torus(h, w, rand)
        e = tab[(h, w, rand)]
        for k in ("zustaende", "gaerten", "fixpunkte", "zyklen_gesamt", "zustaende_auf_zyklen", "einschwing_max", "becken_leer"):
            assert e[k] == neu[k], (h, w, rand, k)
        assert {int(a): b for a, b in e["zyklen"].items()} == neu["zyklen"]


def test_torus_tabelle_innere_widerspruchsfreiheit():
    for (h, w, rand), e in T.torus_tabelle().items():
        k = h * w
        assert e["zustaende"] == 1 << k and e["anteil_gaerten"] == e["gaerten"] / e["zustaende"]
        if e["nur_gaerten"]:
            continue
        assert sum(int(a) * b for a, b in e["zyklen"].items()) == e["zustaende_auf_zyklen"]
        assert sum(e["zyklen"].values()) == e["zyklen_gesamt"]
        assert sum(e["einschwing_hist"].values()) == e["zustaende"]
        assert e["einschwing_hist"]["0"] == e["zustaende_auf_zyklen"]
        assert e["gaerten"] <= e["zustaende"] - e["zustaende_auf_zyklen"] or e["gaerten"] < e["zustaende"]


def test_torus_eintrag_findet_hoehe_und_breite_in_beiden_reihenfolgen():
    assert T.torus_eintrag(5, 3, "torus") is T.torus_eintrag(3, 5, "torus")
    assert T.torus_eintrag(9, 9, "torus") is None


def test_p_naechster_und_p_werte():
    assert T.p_naechster(16, 0.32) == 0.3 and T.p_naechster(16, 0.93) == 0.9
    assert T.p_naechster(7, 0.3) is None and T.zellen_von(7) == {}
    assert T.p_werte(16) == sorted(T.p_werte(16))


# --- Zufallsgenerator ----------------------------------------------------------------------------------------------------------------------
def test_splitmix64_bekannter_wert_und_vektorisierte_fassung_gleich_skalarer():
    assert SplitMix64(0).next_u64() == 0xE220A8397B1DCDAF        # erster Ausgabewert von SplitMix64 mit Zustand 0 (Vigna)
    for seed in (0, 1, 35, 2**63 + 5):
        r = SplitMix64(seed)
        skalar = [r.random() for _ in range(50)]
        assert Bn.uniform_feld(seed, 50).tolist() == skalar


def test_rng_ist_unveraendert_die_vorlage():
    if not VORLAGE.exists():
        pytest.skip("Vorlage (Website-Repo) liegt nicht neben der Demo")
    assert (ROOT / "lbs_rng.py").read_text(encoding="utf-8").strip() == VORLAGE.read_text(encoding="utf-8").strip()
