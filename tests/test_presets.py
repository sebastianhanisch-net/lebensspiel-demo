"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; Permalink (Einrasten, Auswahlwerte)."""

import pytest

import lbs_constants as C
import lbs_evaluation as ev
import lbs_presets as P
import lbs_regel as R


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_values_are_valid_for_their_widgets(name):
    preset = C.PRESETS[name]
    for key, state_key in P.PRESET_KEYS.items():
        spec = P.SETTING_SPECS[state_key]
        assert P.einrasten(spec, preset[key]) == preset[key], (name, key)     # schon auf dem Raster bzw. eine zulässige Option
    assert preset["starts"] <= ev.max_starts(preset["n"]), name               # kein Preset verlangt mehr Starts, als unter den Zähler passen


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS[next(iter(C.PRESETS))]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_preset_help_nennt_keine_zahl_ohne_beleg():
    """Hilfetexte der Presets sind claim-frei: keine Messwerte, nur Einstellungen (alle Zahlen darin sind Reglerwerte)."""
    for name, text in C.PRESET_HELP.items():
        assert "%" not in text and "Enddichte 0" not in text, name


def test_einrasten_begrenzt_zahlen_und_rastet_ein():
    s = P.SETTING_SPECS
    assert P.einrasten(s["n_slider"], 5) == 16 and P.einrasten(s["n_slider"], 1000) == 64
    assert P.einrasten(s["n_slider"], 35) == 32 and P.einrasten(s["n_slider"], 37) == 40
    assert P.einrasten(s["p_slider"], 0.0) == 0.05 and P.einrasten(s["p_slider"], 1.0) == 0.95
    assert P.einrasten(s["p_slider"], 0.32) == 0.3 and P.einrasten(s["p_slider"], 0.33) == 0.35
    assert P.einrasten(s["starts_slider"], 3) == 10 and P.einrasten(s["starts_slider"], 44) == 40 and P.einrasten(s["starts_slider"], 999) == 200
    assert P.einrasten(s["seed_input"], -4) == 0 and P.einrasten(s["seed_input"], 10**9) == C.SEED_MAX
    assert P.einrasten(s["seite_slider"], 2) == 3 and P.einrasten(s["seite_slider"], 11) == 10


def test_einrasten_nimmt_auswahlwerte_nur_aus_den_optionen():
    s = P.SETTING_SPECS
    assert P.einrasten(s["rand_radio"], "tot") == "tot" and P.einrasten(s["rand_radio"], "hexagon") is None
    assert P.einrasten(s["torus_select"], "4x4") == "4x4" and P.einrasten(s["torus_select"], "2x2") is None
    assert P.einrasten(s["muster_select"], "Block") == "Block" and P.einrasten(s["muster_select"], "Raumschiff") is None


def test_alle_option_listen_stimmen_mit_den_konstanten_ueberein():
    assert P.SETTING_SPECS["rand_radio"].options == R.RAENDER
    assert P.SETTING_SPECS["torus_select"].options == C.TORI
    assert P.SETTING_SPECS["muster_select"].options == C.MUSTER


def test_alle_tori_sind_gueltig_und_eindeutig():
    formen = [ev.torus_form(t) for t in C.TORI]
    assert len(set(formen)) == len(formen)
    assert all(h >= 3 and w >= 3 and h <= w for h, w in formen)      # Torus ab 3 x 3, die kleinere Seite zuerst
    assert all(h * w <= 30 for h, w in formen)                        # 2^30 Zustände sind die Obergrenze der eingefrorenen Tabelle
