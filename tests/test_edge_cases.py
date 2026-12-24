"""Randfälle: ein Pendel, Traum mit null Schritten, Grenzen, Gleichstände, fehlende Werte."""

import math

import numpy as np

import drp_evaluation as ev
import drp_netze as D
import drp_tabelle as T
import drp_welt as W


def test_traum_mit_null_schritten():
    d = T.dreamer(1, 3000)
    t = D.traeume(d, np.zeros((1, 64), np.float32), np.zeros((1, 64), np.float32), 0)
    assert t["beobachtung"].shape == (1, 1, 3) and t["aktion"].shape == (0, 1)


def test_ein_pendel_ueber_die_ganze_episode():
    lauf = ev.episode(T.dreamer(1, 500), "haengend", 1)
    assert lauf["theta"].shape == (201,) and lauf["aktion"].shape == (200,) and lauf["erfolg"] in (True, False)


def test_kurzer_lauf_hat_keinen_erfolg_wert():
    assert ev.episode(T.dreamer(1, 3000), "haengend", 1, schritte=20)["erfolg"] is None


def test_anzeige_zieht_mit_dem_seed_des_laufs():
    """Die Episode der App ist dieselbe wie eine Fahrt mit dem Zufalls-Seed des Laufs (Messung: tools/dreamer_train.py)."""
    d = T.dreamer(2, 2000)
    lauf = ev.episode(d, "haengend", 2)
    th, om = np.array([math.pi]), np.array([0.0])
    np.testing.assert_array_equal(lauf["theta"], W.fahre(D.Fahrer(d, 2), th, om, 200)["theta"][:, 0])


def test_median_kurve_behaelt_die_gemessenen_schritte():
    """PPO misst alle 512 Schritte: die Kurve rundet nicht auf das 250er-Raster ab."""
    for art, erste in (("ppo", [512, 1024, 1536]), ("dreamer", [252, 500, 752]), ("sac", [250, 500, 750])):
        x, m = T.median_kurve(art)
        assert x[:3] == erste and len(x) == len(m), art
    assert 4608 in T.median_kurve("ppo")[0] and 4500 not in T.median_kurve("ppo")[0]


def test_vorlauf_null():
    d = T.dreamer(1, 3000)
    t = D.traum_und_wahrheit(d, np.array([math.pi]), np.array([0.0]), 3, vorlauf=0)
    assert t["fehler"].shape == (4, 1) and t["winkel_wahr"][0, 0] == math.pi


def test_winkelfehler_ueber_die_naht():
    """Ein Fehler von knapp zwei Pi ist ein kleiner Fehler."""
    assert abs(W.winkel(np.array([math.pi - 0.05 - (-math.pi + 0.05)]))[0]) < 0.11


def test_schwelle_knapp_darueber_und_darunter():
    theta = np.zeros((201, 2))
    theta[151:, 0] = 0.3 + 1e-9
    theta[151:, 1] = 0.3 - 1e-9
    assert W.erfolg_je_start(theta).tolist() == [False, True]


def test_median_mit_lauter_nicht_erreichten_laeufen():
    assert T.median_schritte([None, None, None]) is None
    assert T.spanne([None, None]) == (None, None, 2)
