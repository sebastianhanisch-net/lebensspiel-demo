"""Game of Life – ein Gitter, eine Regel - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück der Linie „Zellularautomaten“. Aufbau nach DEMO-PLAYBOOK §2: Schnellstart und Einstellungen in der Seitenleiste, ein Lauf als Primäransicht,
Kernfrage mit Verdikt, fünf Experimente, „Wo die Annahmen enden“, zuletzt die Mathematische Formulierung.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import lbs_bahn as Bn
import lbs_constants as C
import lbs_evaluation as ev
import lbs_graph as G
import lbs_klein as K
import lbs_regel as R
import lbs_tabellen as T
from lbs_layout import dunkles_design, kopf_css
from lbs_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from lbs_visualization import (
    build_aussterben,
    build_dichte_p,
    build_gaerten,
    build_gitter,
    build_gitter_paar,
    build_zeit_hist,
    build_zeit_n,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Game of Life – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _bahnen(s):
    return ev.live_bahnen(s)


@st.cache_data(show_spinner=False)
def _plateau():
    return {n: ev.plateau_daten(n) for n in (64, 128, 256)}


@st.cache_data(show_spinner=False)
def _zeit():
    return ev.zeit_daten()


@st.cache_data(show_spinner=False)
def _torus(s):
    return ev.torus_analyse(s)


@st.cache_data(show_spinner=False)
def _klein(name, rand):
    return ev.klein_tabelle(name, rand)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in lbs_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧫 Game of Life – ein Gitter, eine Regel")
st.markdown(
    """
**Game of Life** (Conways „Spiel des Lebens“) ist ein **Zellularautomat**: Auf einem Gitter ist jede Zelle lebendig oder tot, und **eine einzige Regel** legt aus den acht
Nachbarn fest, wer in der nächsten Generation lebt. Die Demo fragt, was auf **endlichen Gittern** aus **Zufallsstarts** wird, wie lange es dauert und wie stark die Antwort
an **Größe und Rand** des Gitters hängt. Alle Zahlen sind Messungen an diesem Modell mit Zufallsdaten, keine Beratung und keine Aussage über reale Lebewesen.

Weiter unten: fünf Experimente (**🔬**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/lebensspiel-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Beim **Spiel des Lebens** ist jedes Kästchen eines Gitters lebendig oder tot. Eine einzige Regel schaltet alle Kästchen gleichzeitig weiter: Ein lebendes bleibt, wenn zwei oder drei seiner Nachbarn leben, ein totes wird bei genau drei lebendig. Daraus können Figuren entstehen, die wiederkehren oder wandern. Die Demo füllt Gitter zufällig und zeigt, was übrig bleibt, wie lange es dauert und wie sehr die Antwort an Größe und Rand des Gitters hängt. Kleine Gitter zählt sie vollständig aus, große misst sie. Es ist ein Denkmodell mit Zufallsdaten, keine Aussage über echte Lebewesen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/lebensspiel-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Game of Life", expanded=True):
    st.markdown(
        """
1. **Die Regel (B3/S23):** Eine **lebende** Zelle mit 2 oder 3 lebenden Nachbarn bleibt lebendig, jede andere lebende Zelle stirbt. Eine **tote** Zelle mit genau 3 lebenden
   Nachbarn wird lebendig („geboren“), jede andere bleibt tot. Nachbarn sind die 8 umliegenden Zellen (Moore-Nachbarschaft). Alle Zellen ändern sich **gleichzeitig** (synchron).
2. **Der Rand:** Auf dem **Torus** sind gegenüberliegende Ränder verbunden (Kantenlänge mindestens 3); beim **toten Rand** gilt alles außerhalb des Gitters als tot. Jede Zahl der
   Demo nennt ihren Rand.
3. **Zufallsstart und Endzyklus:** Zu Anfang ist jede Zelle mit Wahrscheinlichkeit *p* lebendig. Es gibt nur endlich viele Zustände, also wiederholt sich irgendwann einer. **μ** ist die
   Zeit bis zum Endzyklus (in Generationen), **λ** seine Periode (Länge), die **Enddichte** das Mittel der lebenden Zellen über einen Endzyklus, geteilt durch die Zahl der Zellen.
   Läufe, die bis zur Grenze keinen Zyklus gefunden haben, heißen **zensiert** und gelten nie als „Stillstand“.
4. **Wörter:** **Stillleben** (Still Life) ändert sich nie (λ = 1), ein **Oszillator** kehrt nach λ > 1 Generationen wieder (Blinker, Toad), ein **Gleiter** (Glider) wandert über das
   Gitter. Ein **Garten Eden** (Garden of Eden) ist ein Zustand ohne Vorgänger: kein Zustand führt in einem Schritt dorthin.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Zufallsstart (Primäransicht und Experimente 1, 2, 5)**")
    n = st.slider("Gitterseite N (N × N Zellen)", *bounds("n_slider"), step=C.N_STEP, key="n_slider",
                  help="Größe des quadratischen Gitters. Größer als 64 steht nur eingefroren da (Experimente 1, 2 und 5).")
    p = st.slider("Anfangsdichte p", *bounds("p_slider"), step=C.P_STEP, format="%.2f", key="p_slider",
                  help="Wahrscheinlichkeit, mit der jede Zelle zu Anfang lebendig ist.")
    rand = st.radio("Rand", R.RAENDER, format_func=lambda r: R.RAND_NAME[r], key="rand_radio",
                    help="Gilt für alle Experimente. Die eingefrorenen Reihen der Experimente 1, 2 und 5 gelten für den Torus.")
    starts = st.slider("Zahl der Starts", *bounds("starts_slider"), step=C.STARTS_STEP, key="starts_slider",
                       help=f"Bei großem N werden weniger gerechnet, damit der Zähler von {C.ZAEHLER_MAX // 10**6} Mio Zellaktualisierungen reicht "
                            f"(N ≤ 32: bis 200, N ≤ 48: bis 100, darüber bis 40).")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neuen Zufalls-Seed würfeln", width="stretch", on_click=randomize_seed)
    st.markdown("**Kleines Gitter, alle Zustände (Experiment 3)**")
    torus = st.selectbox("Gitter H × W", C.TORI, format_func=lambda s: s.replace("x", " × "), key="torus_select",
                         help="Alle 2^(H·W) Zustände werden betrachtet. Bis 20 Zellen live, darüber eingefroren.")
    st.markdown("**Muster auf kleinem Gitter (Experiment 4)**")
    muster = st.selectbox("Muster", C.MUSTER, key="muster_select")
    seite = st.slider("Seite n des n × n-Gitters", *bounds("seite_slider"), key="seite_slider")

sync_query_params({"n_slider": int(n), "p_slider": float(p), "rand_radio": rand, "starts_slider": int(starts), "seed_input": int(seed),
                   "torus_select": torus, "muster_select": muster, "seite_slider": int(seite)})

settings = ev.Settings(int(n), round(float(p), 2), rand, int(starts), int(seed), torus, muster, int(seite))
eff_starts = ev.effektive_starts(settings)
with st.spinner(f"Rechne {eff_starts} Starts auf dem {settings.n} × {settings.n}-Gitter (Zähler höchstens {C.ZAEHLER_MAX // 10**6} Mio Zellaktualisierungen, etwa 1 bis 10 s) …"):
    bahnen = _bahnen(settings)
info = ev.lauf_info(bahnen, settings.p)

# --- Primäransicht: ein Lauf -----------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ein Lauf auf dem Gitter")
start0 = Bn.start_gitter(settings.n, settings.n, settings.p, settings.seed, [0])[0]
fertig0 = bool(bahnen.fertig[0])
mu0, lam0 = int(bahnen.mu[0]), int(bahnen.lam[0])
if fertig0:
    ende0 = Bn.zustand_nach(start0, mu0, settings.rand)
    dichte0 = bahnen.zyklussumme[0] / (lam0 * bahnen.zellen)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Lebende Zellen zu Anfang", f"{int(start0.sum())}", delta=f"von {settings.n * settings.n} Zellen", delta_color="off")
m2.metric("Zeit bis zum Endzyklus μ", f"{mu0} Generationen" if fertig0 else "zensiert")
m3.metric("Periode λ des Endzyklus", f"{lam0}" if fertig0 else "zensiert")
m4.metric("Enddichte dieses Laufs", ev.de(float(dichte0), 4) if fertig0 else "zensiert", delta="Start Nr. 1 von " + str(info.starts), delta_color="off")
c1, c2 = st.columns(2)
c1.plotly_chart(build_gitter(start0, f"Generation 0: {int(start0.sum())} lebende Zellen"), width="stretch", key="grid_start")
if fertig0:
    c2.plotly_chart(build_gitter(ende0, f"Generation {mu0} (Beginn des Endzyklus): {int(ende0.sum())} lebende Zellen"), width="stretch", key="grid_ende")
else:
    c2.info("Dieser Lauf hat bis zur Grenze keinen Endzyklus erreicht (zensiert).")
st.caption("Dunkel: lebendig, hell: tot; mit der Maus über eine Zelle zeigt ihren Zustand. Gezeigt wird der erste der Starts, dieselben Starts liefern die Zahlen unten.")

with st.expander("Den Lauf Generation für Generation ansehen"):
    tmax = (mu0 + lam0 - 1) if fertig0 else 300
    if st.session_state.get("lauf_t", 0) > tmax:
        st.session_state["lauf_t"] = tmax
    if tmax > 0:
        t = st.slider("Generation t", 0, tmax, key="lauf_t")
    else:
        t = 0
    gt = Bn.zustand_nach(start0, int(t), settings.rand)
    st.plotly_chart(build_gitter(gt, f"Generation {int(t)}: {int(gt.sum())} lebende Zellen"), width="stretch", key="grid_t")
    st.caption(f"Bis Generation {tmax}" + (" (ein vollständiger Endzyklus)." if fertig0 else " (höchstens 300 Generationen gezeigt)."))

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Was bleibt übrig, wenn man die Welt sich selbst überlässt?")
kind, text = ev.verdict_lauf(info, settings.starts if settings.starts != eff_starts else None)
getattr(st, kind)(text)
st.caption(f"Gezählt: {bahnen.aktualisierungen / 1e6:.0f} Mio Zellaktualisierungen (Starts × Generationen × N²; Grenze {C.ZAEHLER_MAX // 10**6} Mio). Die Zeit auf Ihrem Rechner "
           f"oder der Streamlit Cloud ist nicht gemessen.")

st.markdown("---")

# --- Experiment 1 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Was bleibt übrig? Die Enddichte gegen p")
st.markdown("Eingefroren: Mittel der Enddichte (leer endende Läufe zählen mit 0) für p von 0,05 bis 0,9 auf dem Torus (N = 128 ab p = 0,15, N = 256 nur p = 0,2; 0,3; 0,5), mit Fehlerbalken ± 2 Standardfehler; der Stern ist Ihr Lauf von oben.")
reihen = {}
for nn in (32, 64, 128, 256):
    zs = T.zellen_von(nn)
    reihen[nn] = [(q, *z.dichte(), z.starts) for q, z in sorted(zs.items())]
live_punkt = (settings.p, info.dichte, info.dichte_se, settings.n) if info.fertig else None
st.plotly_chart(build_dichte_p(reihen, live_punkt), width="stretch", key="chart_dichte")
if settings.rand != R.RAND_TORUS:
    st.caption("Der Stern gilt für den toten Rand, die Linien für den Torus.")
pl = _plateau()
kind, text = ev.verdict_plateau(pl)
getattr(st, kind)(text)
with st.expander("Tabelle: eingefrorene Mittel der Enddichte"):
    zeilen = []
    for nn in (16, 32, 64, 128, 256):
        for q, z in sorted(T.zellen_von(nn).items()):
            m_, se_ = z.dichte()
            l1, l2, lm = z.lam_haeufigkeit()
            zeilen.append({"N": nn, "p": q, "Starts": z.starts, "Enddichte (Mittel)": round(m_, 5), "Standardfehler": round(se_, 5), "leer endend": z.leer,
                           "Periode 1": l1, "Periode 2": l2, "Periode > 2": lm})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("Torus, alle Läufe fertig (keiner zensiert). Zufalls-Seeds: ein Grundwert je Datei, je Start abgeleitet aus Grundwert, p und Nummer.")

st.markdown("---")

# --- Experiment 2 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Wie lange dauert es?")
st.markdown("Links die Verteilung von μ in Ihrem Lauf, rechts die eingefrorene Reihe über N (p = 0,3, Torus). Beide Achsen rechts sind logarithmisch: eine Gerade der Steigung 1 hieße „linear in N“.")
ca, cb = st.columns(2)
with ca:
    if info.fertig >= 2:
        mu_fertig = bahnen.mu[bahnen.fertig]
        st.plotly_chart(build_zeit_hist(mu_fertig), width="stretch", key="chart_hist")
        st.caption(f"Ihr Lauf ({settings.n} × {settings.n}, p = {ev.de(settings.p, 2)}, {R.RAND_NAME[settings.rand]}, {info.fertig} fertige Läufe): Mittel {ev.zahl(round(info.mu_mittel))}, "
                   f"Median {ev.zahl(round(info.mu_median))}, 90-%-Quantil {ev.zahl(round(info.mu_q90))}, Maximum {ev.zahl(info.mu_max)} Generationen.")
    else:
        st.info("Für ein Histogramm braucht der Lauf mindestens zwei fertige Starts.")
zd = _zeit()
with cb:
    st.plotly_chart(build_zeit_n(zd), width="stretch", key="chart_zeit_n")
kind, text = ev.verdict_zeit(zd)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Kleiner Torus, die ganze Wahrheit")
th, tw = ev.torus_form(settings.torus)
st.markdown(f"Auf dem {th} × {tw}-Gitter gibt es nur 2^{th * tw} = {ev.zahl(2 ** (th * tw))} Zustände. Hier werden **alle** betrachtet und der Zustandsgraph ausgezählt "
            f"(Rand: {R.RAND_NAME[settings.rand]}; Gitter und Rand in der Seitenleiste).")
e = _torus(settings)
if e is None:
    st.info(f"Für das {th} × {tw}-Gitter mit {R.RAND_NAME[settings.rand]} gibt es keine eingefrorene Auswertung (nur Torus für 4 × 7 und 5 × 6).")
else:
    quelle = "live gerechnet" if e["quelle"] == "live" else "eingefroren (Erzeuger tools/lbs_make_tables.py)"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Zustände", ev.zahl(e["zustaende"]))
    k2.metric("Gärten Eden", ev.zahl(e["gaerten"]), delta=ev.prozent(e["anteil_gaerten"], 2), delta_color="off")
    if not e["nur_gaerten"]:
        k3.metric("Fixpunkte (mit der leeren Welt)", ev.zahl(e["fixpunkte"]))
        k4.metric("Größte Einschwingzeit", f"{e['einschwing_max']} Generationen")
        k5, k6, k7 = st.columns(3)
        k5.metric("Zyklen (Fixpunkte mitgezählt)", ev.zahl(e["zyklen_gesamt"]))
        k6.metric("Zustände auf Zyklen", ev.zahl(e["zustaende_auf_zyklen"]))
        k7.metric("Becken der leeren Welt", ev.zahl(e["becken_leer"]), delta=ev.prozent(e["becken_leer"] / e["zustaende"], 1) + " aller Zustände", delta_color="off")
    st.caption(f"Quelle: {quelle}. Zustände werden beschriftet gezählt, nicht bis auf Symmetrie.")
    if not e["nur_gaerten"]:
        tz, tb = st.columns(2)
        with tz:
            st.markdown("**Zyklen nach Periode**")
            st.dataframe([{"Periode": pp, "Zyklen": zc, "Zustände": pp * zc} for pp, zc in e["zyklen"].items()], hide_index=True, width="stretch")
        with tb:
            st.markdown("**Größte Becken** (Zustände, die in diesem Zyklus enden)")
            st.dataframe([{"Periode des Zyklus": pp, "Zustände im Becken": gg} for pp, gg in e["becken_groesse"][:6]], hide_index=True, width="stretch")
    h4, w4 = (4, 4), (3, 5)
    kind, text = ev.verdict_torus(e, settings.rand, T.torus_eintrag(*h4, settings.rand), T.torus_eintrag(*w4, settings.rand))
    getattr(st, kind)(text)
    if settings.torus in ("3x3",) and settings.rand == R.RAND_TORUS:
        pm = 4 / 9
        st.markdown(f"**3 × 3 geschlossen gerechnet:** Auf dem 3 × 3-Torus ist jede Zelle Nachbar jeder anderen. Der Nachfolger hängt nur von der Zahl k der lebenden Zellen ab: "
                    f"k = 3 → alle 9 lebendig, k = 4 → unverändert, sonst leer. Bei einem Zufallsstart endet der Lauf also nur mit k = 4 nicht leer, mit Wahrscheinlichkeit "
                    f"126·p⁴·(1 − p)⁵; das Maximum {ev.de(G.wahrscheinlichkeit_nicht_leer_3x3(pm), 4)} liegt bei p = 4/9, bei p = 0,5 sind es {ev.de(G.wahrscheinlichkeit_nicht_leer_3x3(0.5), 4)}.")
tor = ev.gaerten_tabelle(R.RAND_TORUS)
tot = ev.gaerten_tabelle(R.RAND_TOT)
st.plotly_chart(build_gaerten(tor, tot), width="stretch", key="chart_gaerten")
with st.expander("Tabelle: Gärten Eden aller eingefrorenen Gitter"):
    zeilen = []
    for (h_, w_, zl, zu, ga, an) in tor:
        e_tot = T.torus_eintrag(h_, w_, R.RAND_TOT)
        zeilen.append({"Gitter": f"{h_} × {w_}", "Zellen": zl, "Zustände": zu, "Gärten (Torus)": ga, "Anteil % (Torus)": round(100 * an, 2),
                       "Gärten (toter Rand)": e_tot["gaerten"] if e_tot else None, "Anteil % (toter Rand)": round(100 * e_tot["anteil_gaerten"], 2) if e_tot else None})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("Der Anteil ist über alle Gitter nicht monoton in der Zellenzahl (innerhalb der Reihe 3 × n wächst er); beim Rand ändert er sich in beide Richtungen. 4 × 7 und 5 × 6: nur Torus gerechnet.")

st.markdown("---")

# --- Experiment 4 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Wann ist ein Torus zu klein?")
st.markdown(f"Dasselbe Muster ({settings.muster}) auf dem {settings.seite} × {settings.seite}-Gitter und auf der unendlichen Ebene. Das Gitter verhält sich wie die Ebene, wenn es in jeder Generation "
            f"genau das zeigt, was die (beim Torus auf n × n gefaltete) Ebene zeigt. Geprüft: alle 8 Lagen, {K.GENERATIONEN} Generationen.")
lage = K.lagen(K.BIBLIOTHEK[settings.muster])[0]
gen = st.slider("Generation", 0, K.GENERATIONEN, 0, key="klein_gen")
gitter = K.gitter_verlauf(lage, settings.seite, settings.rand, K.GENERATIONEN)[gen]
ebene, versteckt = K.ebene_bild(lage, settings.seite, settings.rand, gen)
links = f"{R.RAND_NAME[settings.rand]} {settings.seite} × {settings.seite}, Generation {gen}"
rechts = ("Ebene, auf n × n gefaltet" if settings.rand == R.RAND_TORUS else "Ebene, im n × n-Fenster") + f", Generation {gen}"
st.plotly_chart(build_gitter_paar(gitter, ebene, links, rechts), width="stretch", key="chart_klein")
if versteckt:
    st.caption(f"In der Ebene sind {versteckt} Zellen nicht einzeln sichtbar (" + ("beim Falten überdeckt" if settings.rand == R.RAND_TORUS else "außerhalb des Fensters") + ").")
st.caption("Muster in der ersten seiner 8 Lagen" + ("; beim toten Rand in der Fenstermitte." if settings.rand == R.RAND_TOT else "."))
tab_t, tab_o = _klein(settings.muster, R.RAND_TORUS), _klein(settings.muster, R.RAND_TOT)
st.dataframe([{"Rand": "Torus", **{f"n = {nn}": ("ja" if tab_t[nn] else "nein") for nn in K.SEITEN}},
              {"Rand": "toter Rand", **{f"n = {nn}": ("ja" if tab_o[nn] else "nein") for nn in K.SEITEN}}], hide_index=True, width="stretch")
st.caption(f"„ja“: das Gitter verhält sich in allen 8 Lagen {K.GENERATIONEN} Generationen lang wie die Ebene.")
kind, text = ev.verdict_klein(settings.muster, settings.rand, settings.seite, _klein(settings.muster, settings.rand),
                              _klein("Blinker", R.RAND_TORUS), _klein("Blinker", R.RAND_TOT))
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 5 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Aussterben hängt vom Gitter ab")
st.markdown("Anteil der Läufe, die in der leeren Welt enden, gegen die Anfangsdichte p, für vier Gittergrößen (eingefroren, Torus, je 400 bis 2 000 Starts, Wilson-Band 95 %) "
            "und für den 3 × 3-Torus (exakt). Der Stern ist Ihr Lauf.")
re_ = {}
for nn in C.AUSSTERBEN_NS:
    re_[nn] = [(q, z.leer, z.starts) for q, z in sorted(T.zellen_von(nn).items())]
live_a = (settings.p, info.leer / info.fertig, settings.n) if info.fertig else None
st.plotly_chart(build_aussterben(re_, ev.leer_geschlossen_3x3, live_a), width="stretch", key="chart_aussterben")
if settings.rand != R.RAND_TORUS and live_a:
    st.caption("Der Stern gilt für den toten Rand, die Linien für den Torus.")
tab = ev.aussterben_tabelle(settings.p)
kind, text = ev.verdict_aussterben(settings.p, tab)
getattr(st, kind)(text)
if tab:
    st.dataframe([{"N": nn, "p (eingefroren)": q, "leer endende Läufe": kk, "Starts": mm, "Anteil %": round(100 * kk / mm, 1),
                   "95-%-Band %": f"{100 * lo:.1f} bis {100 * hi:.1f}".replace(".", ",")} for nn, q, kk, mm, lo, hi in tab], hide_index=True, width="stretch")
st.caption(f"3 × 3-Torus (exakt, 1 − 126·p⁴·(1 − p)⁵): bei p = {ev.de(settings.p, 2)} enden {ev.prozent(ev.leer_geschlossen_3x3(settings.p), 1)} der Läufe leer.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
rv = ev.rand_vergleich()
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Gemessen oder belegt |
|---|---|---|
| **Torus statt toter Rand** | Bei N = 64 ändert der Rand die Ergebnisse (p = 0,3 und 0,5); für andere N und p nicht gemessen. | N = 64, p = 0,3, {rv['starts']} Starts: Enddichte {rv['dichte_torus']} (Torus) gegen {rv['dichte_tot']} (toter Rand), der Abstand ist {rv['abstand']} Standardfehler; Periode > 2 in {rv['lam_mehr_torus']} gegen {rv['lam_mehr_tot']} Läufen. Die Ursache ist nicht untersucht. |
| **Ein großes Gitter** | Kleine Gitter sind keine Modelle großer: das Aussterben hängt von N ab (Experiment 5), und ein Muster verhält sich auf einem zu kleinen Gitter nicht wie in der Ebene (Experiment 4, Seiten 3 bis 10). | Experimente 4 und 5. |
| **Ein Zufallsstart mit unabhängigen Zellen (Bernoulli p)** | Andere Anfangsverteilungen (Klumpen, Streifen) sind nicht gemessen. | Nicht gemessen. |
| **Nur quadratische Gitter bis N = 256** | Für N > 256 ist offen, ob die Zeit bis zum Endzyklus weiter langsamer als linear wächst. Die Enddichte ist nur für N ≤ 256 gemessen. | Experimente 1 und 2. |
| **Die unendliche Ebene** | Life ist berechnungsuniversell (Kari, Kapitel 1). Conway hat gezeigt, dass unentscheidbar ist, ob ein endliches Muster auf der unendlichen Ebene je ganz ausstirbt (Kari, Kapitel 1). Auf jedem endlichen Gitter ist die Frage entscheidbar, zum Preis von 2^k Zuständen (5 × 6: {ev.zahl(2 ** 30)}). | Literatur, nicht von uns gemessen. |
| **Ein Zählgerüst für alle Gitter** | Die Gärten-Anteile gelten für beschriftete Zustände auf diesen Gittern; sie sind über alle Gitter nicht monoton in der Zellenzahl (innerhalb der Reihe 3 × n wachsen sie), und der tote Rand ändert sie in beide Richtungen: bei allen gerechneten 3 × n-Gittern liegen sie mit totem Rand niedriger, bei 4 × 4, 4 × 5, 5 × 5 und 4 × 6 höher als mit Torus. | Experiment 3. |
"""
)
st.caption("Nicht untersucht: Methusalems (Muster mit sehr langer Lebensdauer), HashLife und Life durch ein neuronales Netz lernen.")

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/lebensspiel-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Gitter aus $H \times W$ Zellen, ein Rand (Torus oder tot) und eine Anfangsdichte $p$. Gesucht ist, wohin die Regel das Gitter führt: nach wie vielen Generationen $\mu$ es in einen Zyklus der Länge $\lambda$ läuft und wie dicht dieser Zyklus im Mittel besetzt ist.

| Symbol | Bedeutung |
|---|---|
| $x_t(i,j)$ | Zustand der Zelle $(i,j)$ in Generation $t$ (1 = lebendig) |
| $n_t(i,j)$ | Zahl der lebenden Nachbarn der Zelle unter den acht umliegenden Zellen |
| $k = HW$ | Zahl der Zellen; es gibt $2^k$ Zustände |
| $F$ | Abbildung, die jedem Zustand seinen Nachfolger zuordnet |
| $\mu$, $\lambda$ | erste Generation im Endzyklus und Länge des Zyklus |
| $d$ | Enddichte: Anteil lebender Zellen, gemittelt über den Endzyklus |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/lebensspiel-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Gitter aus $H \times W$ Zellen und eine Anfangsdichte $p$; gesucht ist, wohin die Regel das Gitter führt. Die Symbole:

| Symbol | Bedeutung |
|---|---|
| $x_t(i,j) \in \{0,1\}$ | Zustand der Zelle $(i,j)$ in Generation $t$ (1 = lebendig) |
| $n_t(i,j)$ | Zahl der lebenden Nachbarn von $(i,j)$ unter den 8 umliegenden Zellen |
| $k = HW$ | Zahl der Zellen; es gibt $2^k$ Zustände |
| $F$ | Abbildung, die jeden Zustand auf seinen Nachfolger abbildet |
| $\mu$, $\lambda$ | Generation, ab der der Endzyklus beginnt, und seine Länge (Periode) |
| $d$ | Enddichte |

**Regel.** Auf dem Torus rechnen die Indizes modulo $H$ und $W$ (mit $H, W \ge 3$), beim toten Rand zählen Zellen außerhalb als 0:

$$n_t(i,j) = \sum_{(a,b) \in \{-1,0,1\}^2 \setminus \{(0,0)\}} x_t(i+a,\, j+b)$$

$$x_{t+1}(i,j) = 1 \iff n_t(i,j) = 3 \ \text{ oder } \ \bigl(x_t(i,j) = 1 \ \text{ und } \ n_t(i,j) = 2\bigr)$$

**Zustandsgraph.** Jeder Zustand hat genau einen Nachfolger, also läuft jede Folge in einen Zyklus. Ein Garten Eden ist ein Zustand ohne Vorgänger. Es gilt (Schubfach)

$$\#\text{Gärten} = 2^k - \bigl|F(\{0,1\}^k)\bigr| = \sum_{y \in F(\{0,1\}^k)} \bigl(|F^{-1}(y)| - 1\bigr)$$

**Endzyklus und Enddichte.** Für einen Start $x_0$ sei $\mu$ das kleinste $t$, für das ein $s \ge 1$ mit $x_{t+s} = x_t$ existiert, und $\lambda$ das kleinste solche $s$. Die Enddichte ist

$$d = \frac{1}{\lambda\, HW} \sum_{t=\mu}^{\mu + \lambda - 1} \sum_{i,j} x_t(i,j)$$

**3 × 3-Torus.** Dort ist jede Zelle Nachbar jeder anderen, der Nachfolger hängt nur von der Zahl $m$ der lebenden Zellen ab ($m = 3$: alle 9 lebendig, $m = 4$: unverändert, sonst leer). Ein Bernoulli($p$)-Start endet nur mit $m = 4$ nicht leer, also

$$P(\text{nicht leer}) = \binom{9}{4}\, p^4 (1-p)^5 = 126\, p^4 (1-p)^5$$

**Lichtkegel.** Wird eine Zelle gekippt, unterscheiden sich die Zustände nach $t$ Generationen nur in Zellen mit Tschebyschow-Abstand höchstens $t$ von ihr, solange der Torus groß genug ist.

**Statistik.** Der Standardfehler eines Mittels aus $n$ Läufen ist $s/\sqrt{n}$ ($s$ die Standardabweichung). Zwei Mittel $m_1, m_2$ liegen

$$\frac{m_1 - m_2}{\sqrt{\mathrm{SE}_1^2 + \mathrm{SE}_2^2}}$$

Standardfehler auseinander. Die lokale Log-Log-Steigung der Zeit bis zum Endzyklus zwischen den Gitterseiten $a < b$ ist

$$s(a,b) = \frac{\ln\bigl(m_b / m_a\bigr)}{\ln\bigl(b / a\bigr)}$$

mit den Mitteln $m_a$, $m_b$ der Zeit bis zum Endzyklus; $s = 1$ hieße linear in $N$.

**Literatur.** Regel, Berechnungsuniversalität und die Unentscheidbarkeit des Aussterbens (nach Kari von Conway gezeigt): J. Kari,
[„Cellular Automata“](https://users.utu.fi/jkari/wp-content/uploads/sites/1251/2026/02/fullnotes.pdf), Vorlesungsskript, University of Turku, Spring 2026, Kapitel 1.
Stationäre Dichte etwa 0,03 im Quadratgitter und die Einordnung von Life „am Rand des Aussterbens“: S. M. Reia, O. Kinouchi,
[arXiv 1407.1006](https://arxiv.org/abs/1407.1006) (Phys. Rev. E 89, 052123, 2014).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
