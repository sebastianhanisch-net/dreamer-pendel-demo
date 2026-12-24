"""AppTest: Start, jedes Preset, Permalink, Regler an ihren Grenzen, PDF erst auf Klick."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import drp_constants as C
import drp_presets as P

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in ("select_slider", "selectbox"):
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def test_app_laedt_mit_standardwerten():
    at = _fresh_app()
    assert at.title[0].value == "💭 Üben im Traum"
    assert [s.value for s in at.subheader] == ["🔬 Was träumt das Modell?", "🔬 Wie viele echte Schritte kostet es?", "🚧 Wo die Annahmen enden"]
    assert len(at.metric) == 6


def test_fachbegriffe_werden_oben_erklaert():
    at = _fresh_app()
    block = next(e for e in at.expander if e.label == "So funktioniert Üben im Traum")
    inhalt = " ".join(m.value for m in block.markdown)
    for wort in ("Episode", "Erfolg", "Weltmodell", "Traum", "echten Schritten", "PPO und SAC"):
        assert wort in inhalt


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]


def test_alle_regler_zugleich_auf_maximum_und_minimum():
    for rand in ("lo", "hi"):
        at = _fresh_app()
        for key, spec in P.SETTING_SPECS.items():
            _regler(at, key).set_value(spec.lo if rand == "lo" else spec.hi)
        at.run()
        assert not at.exception, (rand, [str(e) for e in at.exception])


@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
def test_jeder_regler_einzeln_am_rand(key):
    spec = P.SETTING_SPECS[key]
    for wert in (spec.lo, spec.hi):
        at = _fresh_app()
        _regler(at, key).set_value(wert).run()
        assert not at.exception, (key, wert, [str(e) for e in at.exception])


def test_jede_startlage_und_jeder_seed():
    at = _fresh_app()
    for wert in C.STARTLAGEN:
        _regler(at, "start_wahl").set_value(wert).run()
        assert not at.exception
    for wert in C.SEEDS_GEWICHTE:
        _regler(at, "seed_wahl").set_value(wert).run()
        assert not at.exception


def test_permalink_stellt_die_einstellung_her():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for k, v in {"stand": "1500", "seed": "2", "start": "waagrecht", "voraus": "30"}.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    for key, wert in {"stand_wahl": 1500, "seed_wahl": 2, "start_wahl": "waagrecht", "voraus_wahl": 30}.items():
        assert _regler(at, key).value == wert, key


def test_permalink_mit_unsinn_stuerzt_nicht():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["stand"] = "abc"
    at.query_params["voraus"] = "1000"
    at.query_params["start"] = "nirgends"
    at.query_params["seed"] = "-5"
    at.run()
    assert not at.exception
    assert _regler(at, "stand_wahl").value == C.DEFAULT_STAND
    assert _regler(at, "voraus_wahl").value == C.VORAUS[-1]
    assert _regler(at, "start_wahl").value == C.DEFAULT_START
    assert _regler(at, "seed_wahl").value == 1


def test_pdf_erst_auf_klick():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run()
    assert not at.exception
    assert len(at.get("download_button")) == 1
    _regler(at, "voraus_wahl").set_value(30).run()
    assert not at.get("download_button")


def test_pdf_bericht_ist_ein_pdf():
    from drp_pdf_export import bericht, latin1
    daten = bericht("Üben im Traum", [("Winkel", "θ ≤ 0,3 und π")], ["**Fett:** −1 → „Zitat“"])
    assert daten.startswith(b"%PDF") and len(daten) > 800
    assert latin1("θ ≤ π → −1") == "theta <= pi -> -1"
