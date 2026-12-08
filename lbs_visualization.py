"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Gitter werden als Heatmap mit zwei Zuständen gezeichnet (dunkel = lebendig, hell = tot); die Zahl der lebenden Zellen steht in der Überschrift,
der Zustand jeder Zelle im Hover-Text, damit das Bild nicht allein am Farbcode hängt."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import lbs_constants as C
import lbs_statistik as S


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _heat(g, name=""):
    h, w = g.shape
    hover = np.where(g == 1, "lebendig", "tot")
    gap = 1 if max(h, w) <= 24 else 0
    return go.Heatmap(z=g, zmin=0, zmax=1, colorscale=[[0, C.COLOR_DEAD], [1, C.COLOR_ALIVE]], showscale=False, xgap=gap, ygap=gap, text=hover,
                      hovertemplate="Zeile %{y}, Spalte %{x}: %{text}<extra></extra>", name=name)


def build_gitter(g, titel: str, hoehe: int = 340):
    """Ein Gitter (H, W) mit 0/1."""
    fig = go.Figure(_heat(g))
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x", constrain="domain")
    fig.update_layout(title=dict(text=titel, font=dict(size=14)), height=hoehe, margin=dict(l=5, r=5, t=40, b=5), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_gitter_paar(g1, g2, titel1: str, titel2: str, hoehe: int = 320):
    """Zwei Gitter nebeneinander (Torus gegen gefaltete Ebene)."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=(titel1, titel2), horizontal_spacing=0.08)
    for i, g in enumerate((g1, g2), start=1):
        fig.add_trace(_heat(g), row=1, col=i)
        fig.update_xaxes(visible=False, constrain="domain", row=1, col=i)
        fig.update_yaxes(visible=False, autorange="reversed", scaleanchor=f"x{i}" if i > 1 else "x", constrain="domain", row=1, col=i)
    fig.update_layout(height=hoehe, margin=dict(l=5, r=5, t=40, b=5), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_dichte_p(reihen: dict, live=None):
    """Enddichte (Mittel ± Standardfehler) gegen die Anfangsdichte p, eine Linie je Gittergröße N (eingefroren); `live` = (p, Mittel, SE, N) oder None."""
    fig = go.Figure()
    for n, punkte in sorted(reihen.items()):
        ps = [p for p, _, _, _ in punkte]
        fig.add_trace(go.Scatter(x=ps, y=[m for _, m, _, _ in punkte], mode="lines+markers", name=f"N = {n} (Torus, eingefroren)",
                                 line=dict(color=C.COLORS_N.get(n, "#888"), width=2), marker=dict(size=6),
                                 error_y=dict(type="data", array=[2 * (se or 0) for _, _, se, _ in punkte], visible=True, thickness=1),
                                 hovertemplate="p = %{x:.2f}: %{y:.4f}<extra>N = " + str(n) + "</extra>"))
    if live is not None and live[1] is not None:
        p, m, se, n = live
        fig.add_trace(go.Scatter(x=[p], y=[m], mode="markers", name=f"Ihr Lauf (N = {n}, live)", marker=dict(symbol="star", size=14, color=C.COLOR_LIVE),
                                 error_y=dict(type="data", array=[2 * (se or 0)], visible=True, thickness=1.5, color=C.COLOR_LIVE),
                                 hovertemplate="p = %{x:.2f}: %{y:.4f}<extra>live</extra>"))
    fig.update_xaxes(title_text="Anfangsdichte p", range=[0, 0.95])
    fig.update_yaxes(title_text="Enddichte (Mittel ± 2 Standardfehler)", range=[0, 0.045])
    return _base(fig, 380)


def build_zeit_hist(mu, titel_x="Zeit bis zum Endzyklus μ (Generationen)"):
    fig = go.Figure(go.Histogram(x=list(mu), nbinsx=30, marker_color=C.COLOR_LINE, hovertemplate="μ ≈ %{x}: %{y} Läufe<extra></extra>"))
    fig.update_xaxes(title_text=titel_x)
    fig.update_yaxes(title_text="Läufe")
    return _base(fig, 300)


def build_zeit_n(d: dict):
    """Mittel der Zeit bis zum Endzyklus gegen N (doppeltlogarithmisch), mit einer Linie der Steigung 1 durch den ersten Punkt."""
    ns = sorted(d["je_n"])
    mitt = [d["je_n"][n]["mittel"] for n in ns]
    se = [d["je_n"][n]["se"] for n in ns]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=mitt, mode="lines+markers", name="Mittel ± 2 SE (eingefroren)", line=dict(color=C.COLOR_LINE, width=3),
                             error_y=dict(type="data", array=[2 * s for s in se], visible=True),
                             hovertemplate="N = %{x}: %{y:.0f} Generationen<extra></extra>"))
    fig.add_trace(go.Scatter(x=ns, y=[mitt[0] * n / ns[0] for n in ns], mode="lines", name="linear in N (Steigung 1)", line=dict(color="#888", dash="dash")))
    fig.update_xaxes(title_text="Gitterseite N", type="log", tickvals=ns)
    fig.update_yaxes(title_text="Generationen bis zum Endzyklus", type="log")
    return _base(fig, 340)


def build_aussterben(reihen: dict, geschlossen_3x3, live=None):
    """Anteil leer endender Läufe gegen p (eingefroren, Wilson-Band als Fehlerbalken), dazu die exakte Kurve des 3 × 3-Torus; `live` = (p, Anteil, N)."""
    fig = go.Figure()
    for n, punkte in sorted(reihen.items()):
        ps = [p for p, *_ in punkte]
        anteil = [k / m for _, k, m, *_ in punkte]
        lo = [a - S.wilson(k, m)[0] for (_, k, m, *_), a in zip(punkte, anteil)]
        hi = [S.wilson(k, m)[1] - a for (_, k, m, *_), a in zip(punkte, anteil)]
        fig.add_trace(go.Scatter(x=ps, y=anteil, mode="lines+markers", name=f"N = {n}", line=dict(color=C.COLORS_N.get(n, "#888"), width=2), marker=dict(size=6),
                                 error_y=dict(type="data", symmetric=False, array=hi, arrayminus=lo, visible=True, thickness=1),
                                 hovertemplate="p = %{x:.2f}: %{y:.3f}<extra>N = " + str(n) + "</extra>"))
    xs = [i / 100 for i in range(5, 96)]
    fig.add_trace(go.Scatter(x=xs, y=[geschlossen_3x3(x) for x in xs], mode="lines", name="3 × 3-Torus (exakt)", line=dict(color="#888", dash="dot")))
    if live is not None:
        p, a, n = live
        fig.add_trace(go.Scatter(x=[p], y=[a], mode="markers", name=f"Ihr Lauf (N = {n}, live)", marker=dict(symbol="star", size=14, color=C.COLOR_LIVE)))
    fig.update_xaxes(title_text="Anfangsdichte p", range=[0, 0.95])
    fig.update_yaxes(title_text="Anteil der Läufe, die leer enden", range=[-0.02, 1.02])
    return _base(fig, 380)


def build_gaerten(zeilen_torus: list, zeilen_tot: list, gewaehlt=None):
    """Anteil der Gärten Eden je Gitter, nach Zellenzahl geordnet; Torus und toter Rand nebeneinander."""
    fig = go.Figure()
    for zeilen, name, farbe in ((zeilen_torus, "Torus", C.COLOR_ALIVE), (zeilen_tot, "toter Rand", "#e08a1e")):
        if not zeilen:
            continue
        fig.add_trace(go.Bar(x=[f"{h} × {w}" for h, w, *_ in zeilen], y=[100 * a for *_, a in zeilen], name=name, marker_color=farbe,
                             hovertemplate="%{x}: %{y:.2f} %<extra>" + name + "</extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Gitter (nach Zellenzahl geordnet)", type="category")
    fig.update_yaxes(title_text="Zustände ohne Vorgänger (%)", range=[0, 100])
    return _base(fig, 340)
