"""Kennzahlen und Verdikte. Jedes Verdikt ist eine reine Funktion `verdict_*(...) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`.

Zahlen im Text kommen aus den Rechnungen (live oder eingefrorene Reihen), nie aus dem Gedächtnis; Voraussetzungen (Rand, Größe, Läufe) stehen im selben Satz."""

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

import lbs_bahn as Bn
import lbs_constants as C
import lbs_graph as G
import lbs_klein as K
import lbs_regel as R
import lbs_statistik as S
import lbs_tabellen as T


# --- Zahlenformat (deutsch) ------------------------------------------------------------------------------------------------------------------
def de(x: float, stellen: int = 1) -> str:
    """Zahl mit Dezimalkomma, kaufmännisch gerundet (11,25 wird 11,3, nicht 11,2 wie bei der Binärdarstellung von 11.25)."""
    d = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-stellen), rounding=ROUND_HALF_UP)
    return f"{d:f}".replace(".", ",")


def prozent(anteil: float, stellen: int = 1) -> str:
    return de(100 * anteil, stellen) + " %"


def zahl(n: int) -> str:
    """Ganzzahl mit Leerzeichen als Tausendertrenner (geschütztes Leerzeichen)."""
    return f"{n:,}".replace(",", " ")


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    p: float = C.DEFAULT_P
    rand: str = C.DEFAULT_RAND
    starts: int = C.DEFAULT_STARTS
    seed: int = C.DEFAULT_SEED
    torus: str = C.DEFAULT_TORUS
    muster: str = C.DEFAULT_MUSTER
    seite: int = C.DEFAULT_SEITE


def torus_form(name: str) -> tuple:
    h, w = name.split("x")
    return int(h), int(w)


def max_starts(n: int) -> int:
    """Wie viele Starts bei Gittergröße n höchstens gerechnet werden (damit der Zähler im Regelfall nicht greift)."""
    for grenze, s in C.STARTS_GRENZE:
        if n <= grenze:
            return s
    return C.STARTS_GRENZE[-1][1]


def effektive_starts(s: Settings) -> int:
    return min(s.starts, max_starts(s.n))


# --- Zufallsstarts live ------------------------------------------------------------------------------------------------------------------------
def live_bahnen(s: Settings) -> Bn.Bahnen:
    """Die Zufallsstarts der Einstellung (n x n, p, Rand), mit Zähler und Grenze. Zufalls-Seed der Starts: (Grundwert = Zufalls-Seed der App, p, Nummer)."""
    return Bn.lauf_zufallsstart(s.n, s.p, effektive_starts(s), s.seed, s.rand, C.GMAX, C.ZAEHLER_MAX)


@dataclass(frozen=True)
class LaufInfo:
    n: int
    p: float
    rand: str
    starts: int
    fertig: int
    zensiert: int
    dichte: float | None
    dichte_se: float | None
    leer: int
    lam1: int
    lam2: int
    lam_mehr: int
    mu_mittel: float | None
    mu_median: float | None
    mu_q90: float | None
    mu_max: int | None
    aktualisierungen: int
    grund_abbruch: str


def lauf_info(b: Bn.Bahnen, p: float) -> LaufInfo:
    ok = b.fertig
    f = int(ok.sum())
    d, se = S.mittel_se(b.enddichte()) if f else (None, None)
    lam = b.lam[ok]
    mu = b.mu[ok]
    return LaufInfo(
        n=b.hoehe, p=p, rand=b.rand, starts=b.anzahl, fertig=f, zensiert=b.anzahl - f, dichte=d, dichte_se=se, leer=int((b.zyklussumme[ok] == 0).sum()),
        lam1=int((lam == 1).sum()), lam2=int((lam == 2).sum()), lam_mehr=int((lam > 2).sum()),
        mu_mittel=float(mu.mean()) if f else None, mu_median=float(np.median(mu)) if f else None,
        mu_q90=float(np.quantile(mu, 0.9)) if f else None, mu_max=int(mu.max()) if f else None,
        aktualisierungen=b.aktualisierungen, grund_abbruch=b.grund_abbruch,
    )


def verdict_lauf(info: LaufInfo, begrenzt_von: int | None = None) -> tuple:
    """Kernzahlen des Live-Laufs. Zensierte Läufe werden genannt; das Mittel gilt dann nur für die fertigen."""
    kopf = f"{info.n} × {info.n}-Gitter, {R.RAND_NAME[info.rand]}, Anfangsdichte p = {de(info.p, 2)}, {info.starts} Starts"
    if begrenzt_von is not None and begrenzt_von > info.starts:
        kopf += f" (statt der gewählten {begrenzt_von}: so viele passen unter den Zähler)"
    if info.fertig == 0:
        return "warning", f"{kopf}: kein Lauf hat bis zur Grenze einen Endzyklus gefunden (alle {info.starts} zensiert); keine Aussage über die Enddichte."
    if info.dichte_se is None:
        dichte = f"{de(info.dichte, 4)} (ein einziger fertiger Lauf, kein Standardfehler)"
    else:
        dichte = f"{de(info.dichte, 4)} ± {de(info.dichte_se, 4)} (Standardfehler)"
    text = (f"{kopf}: Enddichte {dichte}, Mittel über {info.fertig} fertige Läufe, leer endende mit 0 gezählt; {info.leer} von {info.fertig} Läufen enden leer. "
            f"Endzyklus mit Periode 1 in {info.lam1}, Periode 2 in {info.lam2}, länger in {info.lam_mehr} Läufen.")
    if info.zensiert:
        return "warning", text + f" {info.zensiert} von {info.starts} Läufen sind zensiert (Grenze: {info.grund_abbruch}); die Zahlen gelten nur für die fertigen Läufe."
    return "info", text


# --- Plateau der Enddichte (eingefroren) -----------------------------------------------------------------------------------------------------
def plateau_daten(n: int, rand: str = R.RAND_TORUS) -> dict | None:
    """Mittel der Enddichte je p für das Gitter n (eingefroren): Liste (p, Mittel, SE, Starts); dazu Plateau-Spanne und Maximumsprobe."""
    zs = T.zellen_von(n, rand)
    if not zs:
        return None
    eng = [p for p in C.PLATEAU_P if p in zs]
    if n == 256:
        eng = [p for p in (0.2, 0.3, 0.5) if p in zs]
    weit = [p for p in C.PLATEAU_P_WEIT if p in zs] if n != 256 else eng
    werte = {}
    for p in sorted(set(eng) | set(weit)):
        m, se = zs[p].dichte()
        werte[p] = (m, se, zs[p].starts)
    pmax = max(weit, key=lambda p: werte[p][0])
    pmin = min(weit, key=lambda p: werte[p][0])
    abstand = S.abstand_se(werte[pmax][0], werte[pmax][1], werte[pmin][0], werte[pmin][1])
    eng_m = [werte[p][0] for p in eng]
    diff = werte[pmax][0] - werte[pmin][0]
    se_diff = math.hypot(werte[pmax][1], werte[pmin][1])
    mittel_weit = float(np.mean([werte[p][0] for p in weit]))
    return dict(n=n, werte=werte, eng=eng, weit=weit, pmax=pmax, pmin=pmin, abstand_se=abstand, eng_min=min(eng_m), eng_max=max(eng_m),
                spannweite=max(eng_m) - min(eng_m), rel_beobachtet=diff / mittel_weit, rel_schranke=(diff + 2 * se_diff) / mittel_weit)


def verdict_plateau(daten: dict) -> tuple:
    """daten: {N: plateau_daten(N)}. Maximumsprobe nach Kriterium K2 (größtes gegen kleinstes Mittel, Schwelle 3 SE)."""
    teile = []
    for n in sorted(daten):
        d = daten[n]
        ps = d["weit"]
        teile.append(f"N = {n} ({de(ps[0], 2)} ≤ p ≤ {de(ps[-1], 2)}, {len(ps)} Werte, je {d['werte'][ps[0]][2]} Starts): Mittel zwischen "
                     f"{de(min(d['werte'][p][0] for p in ps), 4)} und {de(max(d['werte'][p][0] for p in ps), 4)}, das größte (p = {de(d['pmax'], 2)}) liegt "
                     f"{de(d['abstand_se'], 2)} SE über dem kleinsten (p = {de(d['pmin'], 2)})")
    groesster = max(d["abstand_se"] for d in daten.values())
    if groesster <= C.SCHWELLE_MAXIMUM_SE:
        schranke = max(d["rel_schranke"] for d in daten.values())
        schluss = (f"Kein belegbares Maximum: der größte Abstand liegt bei {de(groesster, 2)} SE, die Schwelle ist {de(C.SCHWELLE_MAXIMUM_SE, 0)} SE. "
                   f"Zwischen dem größten und dem kleinsten Mittel liegen höchstens {prozent(schranke, 1)} des Mittels (beobachteter Abstand plus zwei Standardfehler der "
                   "Differenz, größter Wert über die gezeigten N, ohne Korrektur für den Vergleich mehrerer p-Werte); deutlich größere Unterschiede zwischen diesen "
                   "p-Werten sind damit unwahrscheinlich, kleinere nicht ausgeschlossen.")
        art = "success"
    else:
        schluss = f"Das größte Mittel liegt mehr als {de(C.SCHWELLE_MAXIMUM_SE, 0)} SE über dem kleinsten: ein Maximum bei einem p ist belegt (Abstand {de(groesster, 2)} SE)."
        art = "warning"
    return art, "Plateau der Enddichte (Torus, Mittel über alle Läufe): " + "; ".join(teile) + ". " + schluss


def wiederholungen_text(anteil: float, n: int = C.BOOTSTRAP_WIEDERHOLUNGEN) -> str:
    """Anteil der Bootstrap-Wiederholungen als Text; nie auf 100 % aufgerundet, wenn eine Wiederholung abweicht."""
    if anteil >= 1.0:
        return f"allen {zahl(n)} Bootstrap-Wiederholungen"
    return f"{de(math.floor(anteil * 1000) / 10, 1)} % der Bootstrap-Wiederholungen"


# --- Zeit bis zum Endzyklus (eingefroren) -----------------------------------------------------------------------------------------------------
def zeit_daten(p: float = C.ZEIT_P, ns=C.ZEIT_NS) -> dict | None:
    zs = {n: T.zelle(n, p) for n in ns}
    if any(z is None for z in zs.values()):
        return None
    mu = {n: z.mu.astype(float) for n, z in zs.items()}
    je_n = {n: z.zeit() for n, z in zs.items()}
    boot = S.steigungen_bootstrap(mu, C.BOOTSTRAP_WIEDERHOLUNGEN, C.BOOTSTRAP_SEED)
    return dict(p=p, je_n=je_n, starts={n: z.starts for n, z in zs.items()}, boot=boot)


def verdict_zeit(d: dict) -> tuple:
    ns = sorted(d["je_n"])
    mittel = ", ".join(f"{zahl(round(d['je_n'][n]['mittel']))} (N = {n})" for n in ns)
    st = d["boot"]["paare"]
    steigungen = "; ".join(f"{a} → {b}: {de(s, 2)} (Band {de(lo, 2)} bis {de(hi, 2)}, Verhältnis der Mittel {de(v, 2)})" for a, b, s, lo, hi, v in st)
    fallend = all(st[i + 1][2] < st[i][2] for i in range(len(st) - 1))
    anteil = d["boot"]["anteil_fallend"]
    tails = ", ".join(f"{prozent(d['je_n'][n]['mittel'] / d['je_n'][n]['median'] - 1, 0)} bei N = {n}" for n in ns)
    text = (f"Zeit bis zum Endzyklus (Generationen, Torus, p = {de(d['p'], 2)}, Mittel über alle Läufe, keiner zensiert): {mittel}. "
            f"Lokale Log-Log-Steigung je Verdopplung (linear wäre 1,00): {steigungen}. ")
    if fallend:
        starts_gross = d.get("starts", {}).get(ns[-1])
        wenige = f" (bei N = {ns[-1]} sind es {zahl(starts_gross)})" if starts_gross else ""
        text += (f"Die Steigung der Stichprobenmittel fällt von {de(st[0][2], 2)} auf {de(st[-1][2], 2)}; in {wiederholungen_text(anteil)} liegt die letzte unter der ersten. "
                 f"Der Bootstrap kennt nur die gezogenen Läufe{wenige} und kann einen langen Tail nicht ergänzen; die Bänder sind deshalb eher zu schmal. "
                 "Linear gegen logarithmisch ist mit vier Gittergrößen nicht entschieden; N > 256 ist nicht gemessen. ")
    else:
        text += "Die Steigung fällt nicht von Verdopplung zu Verdopplung. "
    text += f"Der Tail hebt das Mittel über den Median um {tails}."
    return "info", text


# --- Aussterben (eingefroren, live) ------------------------------------------------------------------------------------------------------------
def aussterben_tabelle(p: float, ns=C.AUSSTERBEN_NS, rand: str = R.RAND_TORUS) -> list:
    """Je N: (N, leer endende Läufe, Starts, Wilson-Band) für den eingefrorenen p-Wert, der p am nächsten liegt (nur Zellen, die es gibt)."""
    aus = []
    for n in ns:
        q = T.p_naechster(n, p, rand)
        z = T.zelle(n, q, rand) if q is not None else None
        if z is not None:
            lo, hi = S.wilson(z.leer, z.starts)
            aus.append((n, q, z.leer, z.starts, lo, hi))
    return aus


def verdict_aussterben(p: float, tabelle: list) -> tuple:
    if not tabelle:
        return "info", "Für diesen Rand gibt es keine eingefrorene Reihe."
    ps = sorted({q for _, q, *_ in tabelle})
    teile = ", ".join(f"{k} von {m} ({prozent(k / m)}) bei N = {n}" for n, q, k, m, _, _ in tabelle)
    anteile = [k / m for _, _, k, m, _, _ in tabelle]
    if len(set(ps)) == 1:
        kopf = f"Anteil der Läufe, die leer enden (Torus, eingefroren, p = {de(ps[0], 2)}"
        kopf += ")" if abs(ps[0] - p) < 1e-9 else f", dem gewählten p = {de(p, 2)} am nächsten)"
    else:
        kopf = "Anteil der Läufe, die leer enden (Torus, eingefroren, nächstes p je N)"
    fallend = all(anteile[i + 1] < anteile[i] for i in range(len(anteile) - 1))
    nicht_steigend = all(anteile[i + 1] <= anteile[i] for i in range(len(anteile) - 1))
    if all(a == 0 for a in anteile):
        zusatz = "Bei diesem p endet in keiner dieser Reihen ein Lauf leer."
    elif fallend:
        zusatz = "Der Anteil fällt mit wachsendem N."
    elif nicht_steigend:
        zusatz = "Der Anteil steigt nicht mit N (bei gleichen Anteilen kein Rückgang)."
    else:
        zusatz = "Der Anteil fällt nicht durchgehend mit N."
    return "info", f"{kopf}: {teile}. {zusatz}"


def leer_geschlossen_3x3(p: float) -> float:
    """Anteil leer endender Läufe auf dem 3 × 3-Torus (exakt): 1 − 126 p⁴ (1 − p)⁵."""
    return 1 - G.wahrscheinlichkeit_nicht_leer_3x3(p)


# --- Kleine Tori ----------------------------------------------------------------------------------------------------------------------------------
def normalisiere_eintrag(e: dict) -> dict:
    e = dict(e)
    if not e.get("nur_gaerten"):
        e["zyklen"] = {int(k): int(v) for k, v in e["zyklen"].items()}
        e["einschwing_hist"] = {int(k): int(v) for k, v in e["einschwing_hist"].items()}
        e["becken_groesse"] = [tuple(t) for t in e["becken_groesse"]]
    e["nur_gaerten"] = bool(e.get("nur_gaerten"))
    return e


def torus_analyse(s: Settings) -> dict | None:
    """Zustandsgraph des gewählten Gitters: live bis LIVE_MAX_ZELLEN Zellen, sonst aus der eingefrorenen Tabelle; None, wenn es dort keinen Eintrag gibt."""
    h, w = torus_form(s.torus)
    if h * w <= C.LIVE_MAX_ZELLEN:
        e = G.analysiere_torus(h, w, s.rand)
        e["nur_gaerten"] = False
        e["quelle"] = "live"
        return normalisiere_eintrag(e)
    e = T.torus_eintrag(h, w, s.rand)
    if e is None:
        return None
    e = normalisiere_eintrag(e)
    e["quelle"] = "eingefroren"
    return e


def verdict_torus(e: dict | None, rand: str, vergleich_a: dict | None, vergleich_b: dict | None) -> tuple:
    """e: Auswertung des gewählten Gitters; vergleich_a/b: die Einträge 4 × 4 und 3 × 5 desselben Rands (Gegenfall: weniger Zellen, größerer Anteil)."""
    if e is None:
        return "info", f"Für dieses Gitter gibt es mit {R.RAND_NAME[rand]} keine eingefrorene Auswertung."
    text = (f"{e['hoehe']} × {e['breite']}-Gitter, {R.RAND_NAME[rand]}: {zahl(e['gaerten'])} von {zahl(e['zustaende'])} Zuständen haben keinen Vorgänger "
            f"(Garten Eden), das sind {prozent(e['anteil_gaerten'], 2)}.")
    if vergleich_a and vergleich_b:
        a, b = vergleich_a, vergleich_b   # 4 × 4 (16 Zellen), 3 × 5 (15 Zellen)
        vergleich = f"4 × 4 (16 Zellen) {prozent(a['anteil_gaerten'], 2)}, 3 × 5 (15 Zellen) {prozent(b['anteil_gaerten'], 2)}"
        if b["anteil_gaerten"] > a["anteil_gaerten"]:
            text += (f" Gegenfall zur Zellenzahl ({R.RAND_NAME[rand]}): {vergleich}: das Gitter mit weniger Zellen hat den größeren Anteil, "
                     "der Anteil ist also nicht monoton in der Zellenzahl.")
        else:
            text += (f" Kein Gegenfall zur Zellenzahl ({R.RAND_NAME[rand]}): {vergleich}: das Gitter mit weniger Zellen hat den kleineren Anteil.")
        g38, g46 = T.torus_eintrag(3, 8, rand), T.torus_eintrag(4, 6, rand)
        if g38 and g46:
            text += (f" Bei gleich vielen Zellen (3 × 8 und 4 × 6, 24 Zellen) unterscheiden sich die Anteile ebenfalls: {prozent(g38['anteil_gaerten'], 2)} gegen "
                     f"{prozent(g46['anteil_gaerten'], 2)}; der Anteil hängt von der Form ab.")
    return "info", text


def gaerten_tabelle(rand: str) -> list:
    """Zeilen (H, W, Zellen, Zustände, Gärten, Anteil) aller eingefrorenen Gitter mit dem Rand, nach Zellenzahl."""
    zeilen = []
    for name in C.TORI:
        h, w = torus_form(name)
        e = T.torus_eintrag(h, w, rand)
        if e is not None:
            zeilen.append((h, w, h * w, e["zustaende"], e["gaerten"], e["anteil_gaerten"]))
    return zeilen


# --- Torus gegen Ebene -----------------------------------------------------------------------------------------------------------------------------
def klein_tabelle(name: str, rand: str) -> dict:
    return K.tabelle(name, rand)


def verdict_klein(name: str, rand: str, seite: int, tab: dict, tab_blinker_torus: dict, tab_blinker_tot: dict) -> tuple:
    """Ab welcher Seite verhält sich das Muster wie in der Ebene (diese sechs Muster, alle 8 Lagen, 8 Generationen, n × n-Gitter)."""
    zellen = K.lagen(K.BIBLIOTHEK[name])[0]
    n0 = K.kleinste_seite(tab)
    ausd = K.ausdehnung(zellen)
    bed = f"{K.GENERATIONEN} Generationen, n × n-Gitter mit {R.RAND_NAME[rand]}, alle 8 Lagen"
    if n0 is None:
        satz = f"{name}: auf keiner der Seiten {K.SEITEN[0]} bis {K.SEITEN[-1]} verhält sich das Gitter ({bed}) wie die Ebene."
    else:
        satz = f"{name} verhält sich ab Seite {n0} wie in der Ebene (Ausdehnung {ausd}, Seite minus Ausdehnung {n0 - ausd}; {bed}; diese sechs Muster)."
    satz += f" Auf Seite {seite}: " + ("wie die Ebene." if tab[seite] else "nicht wie die Ebene.")
    gegen = (f" Gegenfall Blinker auf Seite 3: Torus {'wie die Ebene' if tab_blinker_torus[3] else 'nicht wie die Ebene'}, "
             f"toter Rand {'wie die Ebene' if tab_blinker_tot[3] else 'nicht wie die Ebene'}.")
    return "info", satz + gegen


# --- Rand ------------------------------------------------------------------------------------------------------------------------------------
def rand_vergleich() -> dict | None:
    """Toter Rand gegen Torus bei N = 64, p = 0,3 (eingefroren): Enddichte, Abstand in Standardfehlern, Läufe mit Periode > 2."""
    zt, zo = T.zelle(64, 0.3, R.RAND_TORUS), T.zelle(64, 0.3, R.RAND_TOT)
    if zt is None or zo is None:
        return None
    mt, st_ = zt.dichte()
    mo, so = zo.dichte()
    return dict(starts=str(zt.starts) if zt.starts == zo.starts else f"{zt.starts} und {zo.starts}", dichte_torus=de(mt, 4), dichte_tot=de(mo, 4),
                abstand=de(abs(S.abstand_se(mo, so, mt, st_)), 1), lam_mehr_torus=zt.lam_haeufigkeit()[2], lam_mehr_tot=zo.lam_haeufigkeit()[2],
                mu_torus=zt.zeit()["mittel"], mu_tot=zo.zeit()["mittel"])
