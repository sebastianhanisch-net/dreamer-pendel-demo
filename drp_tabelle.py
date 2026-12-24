"""Zugriff auf die vorgerechneten Messreihen (drp_daten.json) und die gespeicherten Gewichte (drp_modelle.npz)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import drp_messung as M
import drp_netze as D

ORDNER = Path(__file__).resolve().parent
ARTEN = ("dreamer", "sac", "ppo")
NAMEN = {"dreamer": "Dreamer (Politik aus dem Traum)", "sac": "SAC (ohne Modell)", "ppo": "PPO (ohne Modell)"}


@lru_cache(maxsize=1)
def lade() -> dict:
    return json.loads((ORDNER / "drp_daten.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def modelle() -> dict:
    with np.load(ORDNER / "drp_modelle.npz") as z:
        return {k: z[k] for k in z.files}


def dreamer(seed: int, stand: int) -> D.Dreamer:
    vor = f"s{seed}_n{stand}_"
    return D.Dreamer({k[len(vor):]: v for k, v in modelle().items() if k.startswith(vor)})


def verlauf(art: str, seed: int) -> list:
    return lade()[art]["seeds"][str(seed)]


def stand_eintrag(seed: int, stand: int) -> dict:
    """Auswertung des Dreamer-Lernlaufs zum gespeicherten Stand."""
    return next(e for e in verlauf("dreamer", seed) if e["stand"] == stand)


def laeufe_gut(stand: int) -> int:
    """Wie viele der Dreamer-Läufe lösen nach diesem Stand die Aufgabe (mindestens 80 % Erfolg)?"""
    return sum(next(e["erfolg"] for e in v if e["stand"] == stand) >= M.SCHWELLE for v in lade()["dreamer"]["seeds"].values())


def erreicht_alle(art: str) -> list:
    d = lade()[art]["seeds"]
    return [M.erreicht_bei(d[s]) for s in sorted(d, key=int)]


def median_schritte(werte: list):
    """Median der Schritte; nicht erreicht zählt als unendlich. None, wenn der Median nicht erreicht ist."""
    v = sorted(float("inf") if w is None else float(w) for w in werte)
    n = len(v)
    m = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
    return None if m == float("inf") else m


def spanne(werte: list):
    ok = [w for w in werte if w is not None]
    return (min(ok) if ok else None), (max(ok) if ok else None), len(werte) - len(ok)


def median_kurve(art: str):
    """Gemeinsame Stützstellen (die wirklich gemessenen echten Schritte) und Median des Erfolgs über die Seeds."""
    d = lade()[art]["seeds"]
    stufen, karten = None, []
    for s in sorted(d, key=int):
        karte = {e["schritte"]: e["erfolg"] for e in d[s]}
        karten.append(karte)
        stufen = set(karte) if stufen is None else stufen & set(karte)
    x = sorted(stufen)
    return x, np.median(np.array([[k[t] for t in x] for k in karten]), axis=0)


def _laeufe_horizont(stand: int, beginn: int | None) -> dict:
    """{Seed: Eintrag} zum Stand; beginn None oder C.VORLAUF: Traum ab dem Vorlauf-Ende, sonst späterer Beginn mit vollem Gedächtnis."""
    h = lade()["horizont"]
    return h["staende"][str(stand)] if beginn is None or beginn == h["vorlauf"] else h["beginn"][str(beginn)][str(stand)]


def _median_eintraege(h: dict):
    fehler = np.median(np.array([h[s]["median_fehler"] for s in sorted(h, key=int)]), axis=0)
    erster = float(np.median([h[s]["erster_ueber_schwelle"] for s in h]))
    return fehler, erster


def horizont_median(stand: int, beginn: int | None = None):
    """Median über die Seeds: Traumfehler je Schritt (Median über die 100 Starts je Seed) und erster Schritt über der Schwelle."""
    return _median_eintraege(_laeufe_horizont(stand, beginn))


def horizont_spanne(stand: int, beginn: int | None = None):
    """(kleinster, größter) Wert des ersten Schritts über der Schwelle über die Seeds."""
    v = [e["erster_ueber_schwelle"] for e in _laeufe_horizont(stand, beginn).values()]
    return float(min(v)), float(max(v))


def horizont_spaeter(stand: int, beginne):
    """(kleinster, größter) Median des ersten Schritts über der Schwelle über die späteren Traumbeginne."""
    v = [horizont_median(stand, b)[1] for b in beginne]
    return min(v), max(v)


def horizont_gleicher_beginn(beginn: int) -> dict:
    """Letzter Stand, fester Traumbeginn: {Gedächtnislänge: Median des ersten Schritts über der Schwelle}."""
    h = lade()["horizont"]["vorlauf_gleicher_beginn"][str(beginn)]
    return {int(k): _median_eintraege(v)[1] for k, v in sorted(h.items(), key=lambda kv: int(kv[0]))}
