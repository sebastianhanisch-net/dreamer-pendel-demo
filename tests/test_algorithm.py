"""Welt, Netze und Fahrer mit Handrechnung; Werkzeuge der Messung."""

import math

import numpy as np
import pytest

import drp_messung as M
import drp_netze as D
import drp_tabelle as T
import drp_welt as W


def _klein():
    return T.dreamer(1, 3000)


def test_belohnung_und_bewegung():
    assert W.belohnung(np.array([0.5]), np.array([1.0]), 2.0)[0] == pytest.approx(-(0.25 + 0.1 + 0.004))
    theta, omega = W.naechster(np.array([0.5]), np.array([1.0]), 2.0)
    om = 1.0 + (15.0 * math.sin(0.5) + 6.0) * 0.05
    assert omega[0] == pytest.approx(om) and theta[0] == pytest.approx(0.5 + om * 0.05)


def test_fahrer_ist_bei_gleichem_seed_gleich():
    d = _klein()
    th, om = W.startzustaende(1000, 3)
    a = W.fahre(D.Fahrer(d, 4), th, om, 30)
    b = W.fahre(D.Fahrer(d, 4), th, om, 30)
    assert np.array_equal(a["aktion"], b["aktion"]) and np.array_equal(a["theta"], b["theta"])


def test_start_setzt_das_gedaechtnis_zurueck():
    f = D.Fahrer(_klein(), 0)
    f.start(2)
    erste = f.akt(W.beobachtung(np.array([1.0, 2.0]), np.array([0.0, 0.0])))
    f.akt(W.beobachtung(np.array([1.0, 2.0]), np.array([1.0, 1.0])))
    f.start(2)
    assert np.all(f.h == 0) and np.all(f.z == 0) and f.k == 0
    assert np.array_equal(erste, f.akt(W.beobachtung(np.array([1.0, 2.0]), np.array([0.0, 0.0]))))


def test_zustand_ist_je_variable_genau_eine_klasse():
    f = D.Fahrer(_klein(), 0)
    f.start(3)
    f.akt(W.beobachtung(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0])))
    z = f.z.reshape(3, 8, 8)
    assert np.array_equal(z.sum(axis=2), np.ones((3, 8))) and set(np.unique(z)) <= {0.0, 1.0}


def test_verteilung_hat_mindestanteil():
    d = _klein()
    logits = np.full((2, 64), -100.0, np.float32)
    logits[:, ::8] = 100.0
    p = d.verteilung(logits)
    assert p.shape == (2, 8, 8) and np.allclose(p.sum(2), 1.0, atol=1e-6)
    assert p.min() >= 0.01 / 8 * 0.999 and p.max() <= 0.99 + 0.01 / 8 + 1e-6


def test_anzahl_gewichte():
    d = _klein()
    nur_fahren = D.anzahl_gewichte(d.w)
    alle = D.anzahl_gewichte(d.w, False)
    assert nur_fahren < alle
    assert alle == sum(v.size for v in d.w.values())
    # Teile, die nur beim Träumen und Lernen gebraucht werden: Vorher-Netz, Dekodierer, Belohnung
    rest = sum(v.size for k, v in d.w.items() if k.startswith(("welt.prior", "welt.dek", "welt.bel")))
    assert alle - nur_fahren == rest


def test_erreicht_median_und_spanne():
    v = [{"schritte": 250, "erfolg": 0.1}, {"schritte": 500, "erfolg": 0.8}]
    assert M.erreicht_bei(v) == 500 and M.erreicht_bei(v[:1]) is None
    assert T.median_schritte([250, None, 750]) == 750
    assert T.median_schritte([250, None]) is None
    assert T.spanne([250, None, 500]) == (250, 500, 1)


def test_messung_und_abstimmung_haben_verschiedene_teststarts():
    assert W.TEST_SEED != W.ABSTIMM_TEST_SEED
