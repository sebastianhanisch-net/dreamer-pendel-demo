"""Gemeinsame Messregeln (nur numpy): Schwelle, Raster, Traum gegen Wahrheit."""

from __future__ import annotations

import numpy as np

import drp_netze as D
import drp_welt as W

RUNDE = 250                   # Raster der Auswertungen (echte Schritte)
SCHWELLE = 0.8                # „erreicht“: mindestens so viel Erfolg auf den 100 Teststarts


def erreicht_bei(verlauf: list):
    """Echte Schritte bis zur ersten Auswertung mit mindestens 80 % Erfolg; None, wenn nie."""
    for e in verlauf:
        if e["erfolg"] >= SCHWELLE:
            return e["schritte"]
    return None


def traumfehler(dreamer: D.Dreamer, schritte: int, vorlauf: int, seed: int, beginn: int | None = None, test_seed: int = W.TEST_SEED,
                schwelle: float = W.ERFOLG_WINKEL):
    """Traum gegen Wahrheit auf den 100 Teststarts. `seed` zieht den verborgenen Zustand (der Zufalls-Seed des Lernlaufs, wie beim Auswerten),
    `test_seed` die Startlagen; `vorlauf` und `beginn` wie bei D.traum_und_wahrheit. Gibt (Median des Winkelfehlers je Schritt, Median des ersten
    Schritts mit Fehler über der Schwelle) zurück; wer die Schwelle bis zum Ende nicht überschreitet, zählt mit schritte+1."""
    theta, omega = W.startzustaende(test_seed, W.N_TEST)
    t = D.traum_und_wahrheit(dreamer, theta, omega, schritte, vorlauf, seed, beginn)
    fehler = t["fehler"]
    ueber = fehler > schwelle
    erster = np.where(ueber.any(axis=0), ueber.argmax(axis=0), schritte + 1)
    return np.median(fehler, axis=1), float(np.median(erster))
