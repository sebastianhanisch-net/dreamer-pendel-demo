"""Orakel: die numpy-Rechnung gegen andere Rechenwege.

  numpy-Netze   gegen gespeicherte Ausgaben von PyTorch (tests/torch_referenz.npz, erzeugt von tools/drp_erzeugen.py)
  GRU           gegen eine Schleife Zahl für Zahl mit math
  Ziehen        gegen np.searchsorted
  Traum         gegen Schritt-für-Schritt-Rechnung
  Traumfehler   gegen eine Schleife über die Starts"""

import math
from pathlib import Path

import numpy as np
import pytest

import drp_messung as M
import drp_netze as D
import drp_rng as R
import drp_welt as W

REFERENZ = Path(__file__).resolve().parent / "torch_referenz.npz"


@pytest.fixture(scope="module")
def torch_daten():
    with np.load(REFERENZ) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def dreamer(torch_daten):
    return D.Dreamer({k[2:]: v for k, v in torch_daten.items() if k.startswith("w_")})


def test_numpy_netze_gegen_pytorch(torch_daten, dreamer):
    r = {k[4:]: v for k, v in torch_daten.items() if k.startswith("ref_")}
    obs, h, z, a = r["obs"], r["h"], r["z"], r["a"]
    np.testing.assert_allclose(dreamer.kodiere(obs), r["kod"], atol=2e-5)
    np.testing.assert_allclose(dreamer.kern(h, z, a), r["kern"], atol=2e-5)
    np.testing.assert_allclose(dreamer.nachher(h, obs), r["nachher"], atol=2e-5)
    np.testing.assert_allclose(dreamer.vorher(h), r["vorher"], atol=2e-5)
    np.testing.assert_allclose(dreamer.beobachtung_aus_zustand(h, z), r["dek"], atol=2e-5)
    np.testing.assert_allclose(dreamer.politik(h, z), r["pi"], atol=5e-5)
    bel = dreamer.belohnung_aus_zustand(h, z)
    np.testing.assert_allclose(bel, r["bel"], rtol=2e-3, atol=2e-3)        # symexp vergrößert Rundungen


def test_gru_gegen_schleife_zahl_fuer_zahl(dreamer):
    g = np.random.default_rng(1)
    h, z, a = g.standard_normal((1, 64)).astype(np.float32), np.eye(64, dtype=np.float32)[[5]], np.eye(3, dtype=np.float32)[[2]]
    w = dreamer.w
    eingang = np.concatenate([z, a], 1)[0]
    x = []
    for i in range(64):
        s = float(np.dot(w["welt.ein.0.weight"][i], eingang)) + float(w["welt.ein.0.bias"][i])
        x.append(s / (1.0 + math.exp(-s)))
    neu = dreamer.kern(h, z, a)[0]
    hd = 64
    for j in range(0, hd, 9):
        def zeile(name, i, vektor):
            return float(np.dot(w[f"welt.gru.weight_{name}"][i], vektor)) + float(w[f"welt.gru.bias_{name}"][i])

        r = 1 / (1 + math.exp(-(zeile("ih", j, x) + zeile("hh", j, h[0]))))
        u = 1 / (1 + math.exp(-(zeile("ih", hd + j, x) + zeile("hh", hd + j, h[0]))))
        n = math.tanh(zeile("ih", 2 * hd + j, x) + r * zeile("hh", 2 * hd + j, h[0]))
        assert neu[j] == pytest.approx((1 - u) * n + u * h[0, j], abs=1e-5)


def test_ziehen_gegen_searchsorted(dreamer):
    g = np.random.default_rng(2)
    p = D.softmax(g.standard_normal((5, 8, 8)).astype(np.float32))
    u = g.random(40)
    got = dreamer.ziehe(p, u).reshape(5, 8, 8)
    for i in range(5):
        for v in range(8):
            c = np.cumsum(p[i, v])
            erwartet = min(int(np.searchsorted(c, u[i * 8 + v] * c[-1], side="right")), 7)
            assert int(got[i, v].argmax()) == erwartet and got[i, v].sum() == 1


def test_zufallszahlen_haengen_an_seed_lauf_und_zaehler():
    u = D.zufallszahlen(3, 2, 5)
    assert u.shape == (16,) and u[9] == R.uniform(3, R.STROM_POLITIK, 1, 5 * 8 + 1)
    assert np.array_equal(u, D.zufallszahlen(3, 2, 5))
    assert not np.array_equal(u, D.zufallszahlen(4, 2, 5))


def test_traum_gegen_schritt_fuer_schritt(dreamer):
    h = np.zeros((2, 64), np.float32)
    z = np.tile(np.eye(8, dtype=np.float32)[0], (2, 8))
    t = D.traeume(dreamer, h, z, 4, seed=1)
    hh, zz = h, z
    for k in range(4):
        a = dreamer.politik(hh, zz).argmax(1)
        assert np.array_equal(a, t["aktion"][k])
        hh = dreamer.kern(hh, zz, np.eye(3, dtype=np.float32)[a])
        zz = dreamer.ziehe(dreamer.vorher(hh), D.zufallszahlen(1, 2, k, R.STROM_SUCHE))
        np.testing.assert_array_equal(t["beobachtung"][k + 1], dreamer.beobachtung_aus_zustand(hh, zz))
    assert t["winkel"].shape == (5, 2) and t["belohnung"].shape == (4, 2)


def test_traum_und_wahrheit_laeuft_in_derselben_welt(dreamer):
    theta, omega = np.array([math.pi]), np.array([0.0])
    t = D.traum_und_wahrheit(dreamer, theta, omega, 6, vorlauf=3, seed=2)
    fahrer = D.Fahrer(dreamer, 2)
    fahrer.start(1)
    th, om = theta.copy(), omega.copy()
    for _ in range(3):
        a = fahrer.akt(W.beobachtung(th, om))
        th, om = W.naechster(th, om, W.MOMENTE[a])
    assert t["winkel_wahr"][0, 0] == pytest.approx(th[0])
    for k in range(6):
        th, om = W.naechster(th, om, W.MOMENTE[t["aktion"][k]])
        assert t["winkel_wahr"][k + 1, 0] == pytest.approx(th[0], abs=1e-12)
    fehler = np.abs(W.winkel(t["winkel_traum"] - t["winkel_wahr"]))
    np.testing.assert_allclose(t["fehler"], fehler)


def test_gekuerztes_gedaechtnis_gegen_schleife(dreamer):
    """Traumbeginn 7, Gedächtnis nur aus den letzten 3 Schritten: gleiche Bahn, eigener Zustand von Hand nachgerechnet."""
    theta, omega = np.array([math.pi, 0.4]), np.array([0.0, -1.0])
    voll = D.Fahrer(dreamer, 4)
    voll.start(2)
    th, om = theta.copy(), omega.copy()
    beobachtungen, zuege = [], []
    for _ in range(7):
        beobachtungen.append(W.beobachtung(th, om))
        zuege.append(voll.akt(beobachtungen[-1]))
        th, om = W.naechster(th, om, W.MOMENTE[zuege[-1]])
    beobachtungen.append(W.beobachtung(th, om))
    h, z, a = np.zeros((2, 64), np.float32), np.zeros((2, 64), np.float32), np.zeros((2, 3), np.float32)
    for schritt in range(4, 8):
        h = dreamer.kern(h, z, a)
        z = dreamer.ziehe(dreamer.nachher(h, beobachtungen[schritt]), D.zufallszahlen(4, 2, schritt))
        if schritt < 7:
            a = np.eye(3, dtype=np.float32)[zuege[schritt]]
    erwartet = D.traeume(dreamer, h, z, 5, seed=4)
    t = D.traum_und_wahrheit(dreamer, theta, omega, 5, vorlauf=3, seed=4, beginn=7)
    np.testing.assert_array_equal(t["aktion"], erwartet["aktion"])
    np.testing.assert_allclose(t["winkel_traum"], erwartet["winkel"])
    np.testing.assert_allclose(t["winkel_wahr"][0], th)


def test_volles_gedaechtnis_bei_spaetem_beginn(dreamer):
    theta, omega = np.array([math.pi]), np.array([0.0])
    a = D.traum_und_wahrheit(dreamer, theta, omega, 4, vorlauf=9, seed=1)
    b = D.traum_und_wahrheit(dreamer, theta, omega, 4, vorlauf=9, seed=1, beginn=9)
    np.testing.assert_array_equal(a["winkel_traum"], b["winkel_traum"])
    with pytest.raises(ValueError):
        D.traum_und_wahrheit(dreamer, theta, omega, 4, vorlauf=10, seed=1, beginn=9)


def test_traumfehler_gegen_schleife(dreamer):
    med, erster = M.traumfehler(dreamer, 5, 2, 7, test_seed=3)
    theta, omega = W.startzustaende(3, W.N_TEST)
    t = D.traum_und_wahrheit(dreamer, theta, omega, 5, 2, 7)
    stellen = []
    for i in range(W.N_TEST):
        erste = 6
        for k in range(6):
            if t["fehler"][k, i] > 0.3:
                erste = k
                break
        stellen.append(erste)
    assert erster == float(np.median(stellen))
    np.testing.assert_allclose(med, np.median(t["fehler"], axis=1))
