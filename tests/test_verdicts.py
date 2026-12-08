"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zeilen, nicht Zufalls-Seeds. Damit prüft der Test die Grenzen (<= 3 SE, > 0) und jede genannte Zahl direkt."""

import lbs_evaluation as ev


def _info(**kw):
    basis = dict(n=32, p=0.3, rand="torus", starts=40, fertig=40, zensiert=0, dichte=0.0358, dichte_se=0.0004, leer=0, lam1=30, lam2=8, lam_mehr=2,
                 mu_mittel=1000.0, mu_median=900.0, mu_q90=1800.0, mu_max=3000, aktualisierungen=1000, grund_abbruch="")
    basis.update(kw)
    return ev.LaufInfo(**basis)


def test_lauf_nennt_dichte_standardfehler_leere_und_perioden():
    art, text = ev.verdict_lauf(_info())
    assert art == "info"
    assert "32 × 32-Gitter, Torus" in text and "p = 0,30" in text and "40 Starts" in text
    assert "0,0358 ± 0,0004 (Standardfehler)" in text
    assert "0 von 40 Läufen enden leer" in text
    assert "Periode 1 in 30, Periode 2 in 8, länger in 2 Läufen" in text


def test_lauf_mit_zensur_ist_eine_warnung_mit_zahl_und_grund():
    art, text = ev.verdict_lauf(_info(fertig=37, zensiert=3, grund_abbruch="zaehler"))
    assert art == "warning"
    assert "3 von 40 Läufen sind zensiert (Grenze: zaehler)" in text and "nur für die fertigen" in text


def test_lauf_nennt_die_begrenzung_der_starts_nur_wenn_sie_greift():
    assert "statt der gewählten 200" in ev.verdict_lauf(_info(), 200)[1]
    assert "statt der gewählten" not in ev.verdict_lauf(_info(), 40)[1]
    assert "statt der gewählten" not in ev.verdict_lauf(_info(), None)[1]


def test_lauf_ohne_fertigen_lauf_macht_keine_aussage():
    art, text = ev.verdict_lauf(_info(fertig=0, zensiert=40, dichte=None, dichte_se=None, lam1=0, lam2=0, lam_mehr=0))
    assert art == "warning" and "alle 40 zensiert" in text and "keine Aussage" in text


def _plateau(abstand, schranke=0.0123):
    werte = {0.2: (0.0290, 0.0002, 400), 0.3: (0.0288, 0.0002, 400)}
    return dict(weit=[0.2, 0.3], werte=werte, pmax=0.2, pmin=0.3, abstand_se=abstand, rel_schranke=schranke)


def test_plateau_schwelle_drei_standardfehler_ist_inklusive():
    art, text = ev.verdict_plateau({64: _plateau(3.0)})
    assert art == "success" and "Kein belegbares Maximum" in text and "3,00 SE" in text
    art, text = ev.verdict_plateau({64: _plateau(3.01)})
    assert art == "warning" and "ein Maximum bei einem p ist belegt" in text and "3,01 SE" in text


def test_plateau_nennt_je_n_spanne_und_beide_p():
    art, text = ev.verdict_plateau({64: _plateau(0.8), 128: _plateau(1.2)})
    assert text.count("N = ") >= 2 and "N = 64 (0,20 ≤ p ≤ 0,30, 2 Werte, je 400 Starts)" in text
    assert "0,0288 und 0,0290" in text and "0,80 SE über dem kleinsten (p = 0,30)" in text
    assert "größte Abstand liegt bei 1,20 SE" in text      # der größte über alle N


def test_plateau_schranke_nennt_den_groessten_wert_ueber_alle_n_und_sagt_was_sie_nicht_ausschliesst():
    art, text = ev.verdict_plateau({64: _plateau(1.9, 0.0412), 128: _plateau(1.2, 0.0178)})
    assert art == "success" and "höchstens 4,1 % des Mittels" in text and "kleinere nicht" in text
    art, text = ev.verdict_plateau({64: _plateau(3.5, 0.0412)})
    assert art == "warning" and "des Mittels" not in text      # bei belegtem Maximum keine Schranke


def _zeit(mittel, steigungen, anteil=0.9):
    je_n = {n: dict(mittel=m, median=0.9 * m) for n, m in mittel.items()}
    ns = sorted(mittel)
    paare = [(a, b, s, s - 0.1, s + 0.1, mittel[b] / mittel[a]) for (a, b), s in zip(zip(ns[:-1], ns[1:]), steigungen)]
    return dict(p=0.3, je_n=je_n, boot=dict(paare=paare, anteil_fallend=anteil))


def test_zeit_fallende_steigung_wird_genannt_und_nicht_als_entschieden_verkauft():
    art, text = ev.verdict_zeit(_zeit({32: 1000.0, 64: 2000.0, 128: 3000.0}, [1.0, 0.584]))
    assert art == "info"
    assert "1 000 (N = 32)" in text.replace(" ", " ") and "3 000 (N = 128)" in text.replace(" ", " ")
    assert "Die Steigung der Stichprobenmittel fällt von 1,00 auf 0,58" in text and "eher zu schmal" in text and "in 90,0 % der Bootstrap-Wiederholungen" in text
    assert "nicht entschieden" in text and "N > 256 ist nicht gemessen" in text
    assert "11 % bei N = 32" in text            # 1/0,9 - 1 = 11 % (Tail: Mittel über dem Median)


def test_zeit_nicht_fallende_steigung_sagt_das():
    _, text = ev.verdict_zeit(_zeit({32: 1000.0, 64: 2000.0, 128: 5000.0}, [1.0, 1.32]))
    assert "Die Steigung fällt nicht von Verdopplung zu Verdopplung" in text and "nicht entschieden" not in text


def test_aussterben_ohne_reihe_sagt_es():
    assert ev.verdict_aussterben(0.3, []) == ("info", "Für diesen Rand gibt es keine eingefrorene Reihe.")


def _zeilen(anteile, p=0.3, starts=2000):
    return [(n, p, k, starts, 0.0, 1.0) for n, k in zip((16, 32, 64, 128), anteile)]


def test_aussterben_fallend_nicht_steigend_und_nicht_durchgehend_und_null():
    assert "fällt mit wachsendem N" in ev.verdict_aussterben(0.3, _zeilen([300, 100, 20, 1]))[1]
    assert "steigt nicht mit N" in ev.verdict_aussterben(0.3, _zeilen([300, 100, 100, 0]))[1]
    assert "nicht durchgehend" in ev.verdict_aussterben(0.3, _zeilen([300, 100, 120, 0]))[1]
    assert "in keiner dieser Reihen ein Lauf leer" in ev.verdict_aussterben(0.3, _zeilen([0, 0, 0, 0]))[1]


def test_aussterben_nennt_anteile_und_naechstes_p():
    _, text = ev.verdict_aussterben(0.32, _zeilen([300, 100, 20, 1]))
    assert "300 von 2000 (15,0 %) bei N = 16" in text and "dem gewählten p = 0,32 am nächsten" in text
    _, text = ev.verdict_aussterben(0.3, _zeilen([300, 100, 20, 1]))
    assert "dem gewählten" not in text and "p = 0,30)" in text


def test_leer_geschlossen_3x3_gegen_hand_werte():
    assert abs(ev.leer_geschlossen_3x3(0.5) - (1 - 126 / 512)) < 1e-12
    assert abs(ev.leer_geschlossen_3x3(0.0) - 1.0) < 1e-15 and abs(ev.leer_geschlossen_3x3(1.0) - 1.0) < 1e-15


def _eintrag(anteil, gaerten=100, zustaende=1000, h=4, w=4):
    return dict(hoehe=h, breite=w, gaerten=gaerten, zustaende=zustaende, anteil_gaerten=anteil)


def test_torus_verdikt_nennt_gaerten_und_den_gegenfall_in_der_richtigen_richtung():
    e = _eintrag(0.7272)
    art, text = ev.verdict_torus(e, "torus", _eintrag(0.7272), _eintrag(0.9505, h=3, w=5))
    assert art == "info" and "100 von 1 000 Zuständen" in text and "72,72 %" in text
    assert "3 × 5 (15 Zellen) 95,05 %" in text and "größeren Anteil" in text
    _, text = ev.verdict_torus(e, "torus", _eintrag(0.8), _eintrag(0.7, h=3, w=5))
    assert "kleineren Anteil" in text and "Kein Gegenfall zur Zellenzahl (Torus)" in text
    _, text = ev.verdict_torus(e, "torus", None, None)
    assert "Gegenfall" not in text
    assert "keine eingefrorene Auswertung" in ev.verdict_torus(None, "tot", None, None)[1]


def test_klein_verdikt_nennt_kleinste_seite_ausdehnung_und_gegenfall():
    tab = {n: n >= 5 for n in range(3, 11)}
    blinker_torus = {3: False}
    blinker_tot = {3: True}
    _, text = ev.verdict_klein("Gleiter (Glider)", "torus", 4, tab, blinker_torus, blinker_tot)
    assert "ab Seite 5 wie in der Ebene (Ausdehnung 3, Seite minus Ausdehnung 2" in text
    assert "Auf Seite 4: nicht wie die Ebene." in text
    assert "Gegenfall Blinker auf Seite 3: Torus nicht wie die Ebene, toter Rand wie die Ebene" in text
    _, text = ev.verdict_klein("Block", "tot", 6, {n: False for n in range(3, 11)}, blinker_torus, blinker_tot)
    assert "auf keiner der Seiten 3 bis 10" in text


def test_bootstrap_anteil_wird_nie_auf_hundert_prozent_aufgerundet():
    assert ev.wiederholungen_text(1.0) == "allen 4\u202f000 Bootstrap-Wiederholungen"
    assert ev.wiederholungen_text(0.9996) == "99,9 % der Bootstrap-Wiederholungen"
    assert ev.wiederholungen_text(0.5) == "50,0 % der Bootstrap-Wiederholungen"
    _, text = ev.verdict_zeit(_zeit({32: 1000.0, 64: 2000.0, 128: 3000.0}, [1.0, 0.584], anteil=1.0))
    assert "in allen 4\u202f000 Bootstrap-Wiederholungen liegt die letzte unter der ersten" in text
