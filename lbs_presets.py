"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import lbs_constants as C
import lbs_regel as R


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


SETTING_SPECS = {
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "p_slider": SettingSpec("p", float, C.DEFAULT_P, C.P_MIN, C.P_MAX),
    "rand_radio": SettingSpec("rand", str, C.DEFAULT_RAND, options=R.RAENDER),
    "starts_slider": SettingSpec("starts", int, C.DEFAULT_STARTS, C.STARTS_MIN, C.STARTS_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "torus_select": SettingSpec("torus", str, C.DEFAULT_TORUS, options=C.TORI),
    "muster_select": SettingSpec("muster", str, C.DEFAULT_MUSTER, options=C.MUSTER),
    "seite_slider": SettingSpec("seite", int, C.DEFAULT_SEITE, C.SEITE_MIN, C.SEITE_MAX),
}
PRESET_KEYS = {"n": "n_slider", "p": "p_slider", "rand": "rand_radio", "starts": "starts_slider", "seed": "seed_input",
               "torus": "torus_select", "muster": "muster_select", "seite": "seite_slider"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def einrasten(spec: SettingSpec, value):
    """Wert auf die Regler-Möglichkeiten begrenzen: Zahlen auf [lo, hi] (p auf das 0,05-Raster, N auf das 8er-Raster), Auswahlwerte nur aus den Optionen.
    Gibt None zurück, wenn der Wert unbrauchbar ist."""
    if spec.options is not None:
        return value if value in spec.options else None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    if spec.url_param == "p":
        value = round(round(value / C.P_STEP) * C.P_STEP, 2)
    if spec.url_param == "n":
        value = int(C.N_MIN + round((value - C.N_MIN) / C.N_STEP) * C.N_STEP)
    if spec.url_param == "starts":
        value = int(C.STARTS_MIN + round((value - C.STARTS_MIN) / C.STARTS_STEP) * C.STARTS_STEP)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglermöglichkeiten begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            value = einrasten(spec, value)
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler, auch den, zu dem das Preset nichts sagt (dessen Standardwert)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
