"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# --- Erweiterung für diese Demo: jede Auswahl und jedes Preset ------------------------------------------------------------------------------------
import pytest  # noqa: E402

import lbs_constants as C  # noqa: E402


def _text(at) -> str:
    return " ".join([m.value for m in at.markdown] + [i.value for i in at.info] + [s.value for s in at.success] + [w.value for w in at.warning] + [c.value for c in at.caption])


def _mit(**einstellungen):
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    for key, value in einstellungen.items():
        getattr(at.sidebar, "radio" if key == "rand_radio" else "selectbox" if key.endswith("select") else "slider")(key=key).set_value(value)
    at.run()
    assert not at.exception, (einstellungen, [str(e) for e in at.exception])
    return at


@pytest.mark.parametrize("rand", ["torus", "tot"])
def test_jedes_gitter_mit_beiden_raendern_laeuft_und_der_text_nennt_den_rand(rand):
    for name in C.TORI:
        at = _mit(rand_radio=rand, torus_select=name)
        h, w = name.split("x")
        assert f"{h} × {w}" in _text(at), (name, rand)


@pytest.mark.parametrize("rand", ["torus", "tot"])
def test_jedes_muster_auf_seite_3_und_10_laeuft_und_das_verdikt_gilt_fuer_die_gewaehlte_seite(rand):
    for muster in C.MUSTER:
        for seite in (3, 10):
            at = _mit(rand_radio=rand, muster_select=muster, seite_slider=seite)
            assert f"Auf Seite {seite}:" in _text(at), (muster, seite, rand)


def test_jedes_preset_laeuft_und_zeigt_seine_einstellungen():
    for name, preset in C.PRESETS.items():
        at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
        at.run()
        at.sidebar.button(key=f"preset_{name}").click().run()
        assert not at.exception, (name, [str(e) for e in at.exception])
        assert at.sidebar.slider(key="n_slider").value == preset["n"] and at.sidebar.slider(key="p_slider").value == preset["p"]
        assert at.sidebar.radio(key="rand_radio").value == preset["rand"] and at.sidebar.selectbox(key="torus_select").value == preset["torus"]


def test_lesehilfe_steht_nur_einmal():
    """Die Lesehilfe (Einleitungssatz und Symboltabelle) kommt aus dem erzeugten Block; im Formelteil steht sie nicht noch einmal."""
    at = _fresh_app()
    formeln = next(e for e in at.expander if e.label == "📐 Mathematische Formulierung")
    assert sum(m.value.count("**Lesehilfe.**") for m in at.markdown) == 1
    assert sum(m.value.count("| Symbol | Bedeutung |") for m in formeln.markdown) == 1
