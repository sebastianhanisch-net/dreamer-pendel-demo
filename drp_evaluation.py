"""Verdikte (reine Funktionen: Zahlen hinein, (Art, Text) heraus), Zahlformate und die live gerechneten Teile der App."""

from __future__ import annotations

import math

import numpy as np

import drp_constants as C
import drp_messung as M
import drp_netze as D
import drp_welt as W


RASTER = M.RUNDE              # feiner lässt sich die Zahl echter Schritte nicht vergleichen


# ---------------------------------------------------------------- Zahlformate

def komma(x, stellen: int = 1) -> str:
    return f"{x:.{stellen}f}".replace(".", ",").replace("-", "−")


def ganz(x) -> str:
    return f"{int(round(x)):,}".replace(",", ".")


def prozent(x, stellen: int = 0) -> str:
    return f"{komma(100 * x, stellen)} %"


def schritte_text(x) -> str:
    return "nicht erreicht" if x is None else ganz(x)


def dauer_text(sekunden: float) -> str:
    """Rechenzeit: unter zwei Minuten in Sekunden, sonst in Minuten."""
    return f"{ganz(sekunden)} s" if sekunden < 120 else f"{komma(sekunden / 60, 1)} min"


# ---------------------------------------------------------------- Verdikte

def verdict_kern(med_dreamer, med_sac, med_ppo, zeit_dreamer: float, zeit_sac: float, zeit_ppo: float):
    """Kernfrage: echte Schritte bis 80 % Erfolg (Mediane) und die Rechenzeit."""
    zeiten = f"Rechenzeit eines Laufs: Dreamer {dauer_text(zeit_dreamer)}, SAC {dauer_text(zeit_sac)}, PPO {dauer_text(zeit_ppo)}."
    if med_dreamer is None:
        return "warning", f"**Der Dreamer erreicht 80 % Erfolg in den meisten Läufen nicht.** {zeiten}"
    sac = float("inf") if med_sac is None else med_sac
    ppo = float("inf") if med_ppo is None else med_ppo
    kopf = f"**Im Traum geübt: im Median {ganz(med_dreamer)} echte Schritte**"
    if med_dreamer < ppo and abs(med_dreamer - sac) <= RASTER:
        return "info", f"{kopf}: weniger als PPO ({schritte_text(med_ppo)}), etwa so viele wie SAC ({schritte_text(med_sac)}), das ohne Modell lernt. {zeiten}"
    if med_dreamer < ppo and med_dreamer >= sac:
        return "info", f"{kopf}: weniger als PPO ({schritte_text(med_ppo)}), nicht weniger als SAC ({schritte_text(med_sac)}), das ohne Modell lernt. {zeiten}"
    if med_dreamer < ppo and med_dreamer < sac:
        return "success", f"{kopf}: weniger als PPO ({schritte_text(med_ppo)}) und als SAC ({schritte_text(med_sac)}). {zeiten}"
    return "warning", f"{kopf}: nicht weniger als PPO ({schritte_text(med_ppo)}) und SAC ({schritte_text(med_sac)}). {zeiten}"


def verdict_traum(fehler_bei_voraus: float, erster_median: float, voraus: int, stand: int, spaeter: tuple, horizont: int = C.HORIZONT,
                  traum: int = C.TRAUM_HORIZONT, schwelle: float = W.ERFOLG_WINKEL):
    """Experiment 1: wie weit folgt der Traum der wahren Welt?

    erster_median gilt für Träume ab Schritt C.VORLAUF der Episode; spaeter = (kleinster, größter) Median über die späteren Traumbeginne."""
    erst = (f"im Median erst nach mehr als {horizont} Schritten" if erster_median > horizont
            else f"im Median ab Schritt {ganz(erster_median)}")
    lo, hi = math.floor(spaeter[0]), math.ceil(spaeter[1])
    bereich = f"ab Schritt {ganz(lo)}" if lo == hi else f"ab Schritt {ganz(lo)} bis {ganz(hi)}"
    basis = (f"Stand nach {ganz(stand)} echten Schritten, Median über die Läufe. Träume ab Schritt {C.VORLAUF} der Episode: Nach {voraus} geträumten "
             f"Schritten liegt der Winkel im Median {komma(fehler_bei_voraus, 2)} rad neben dem wahren; die Schwelle {komma(schwelle, 1)} rad wird "
             f"{erst} überschritten. Beginnt der Traum später (Schritt {C.BEGINNE[0]} bis {C.BEGINNE[-1]}), dann im Median {bereich}.")
    if erster_median <= traum:
        return "warning", f"**Schon innerhalb der {traum} Schritte, die beim Lernen geträumt werden, läuft der Traum weg.** {basis}"
    if spaeter[0] <= traum:
        return "info", f"**Nur am Anfang der Episode hält der Traum länger als die {traum} Schritte, die beim Lernen geträumt werden.** {basis}"
    return "success", f"**Der Traum hält länger als die {traum} Schritte, die beim Lernen geträumt werden, auch bei späterem Beginn.** {basis}"


def verdict_stand(erfolg: float, stand: int, seed: int, median_erreicht):
    """Experiment 2: der gewählte Stand und Lauf."""
    kopf = f"**Zufalls-Seed {seed}, nach {ganz(stand)} echten Schritten: Erfolg auf 100 Teststarts {prozent(erfolg)}.**"
    if erfolg >= 0.8:
        rest = "" if median_erreicht is None or stand >= median_erreicht else " Dieser Lauf ist damit früher dran als der Median."
        return "success", f"{kopf} Die Aufgabe gilt als gelöst (ab 80 %).{rest}"
    if erfolg > 0.0:
        return "warning", f"{kopf} Noch unter 80 %: an manchen Starts steht das Pendel am Ende nicht oben."
    return "warning", f"{kopf} Von keinem Teststart aus steht das Pendel am Ende stabil oben."


# ---------------------------------------------------------------- live gerechnet

def episode(dreamer: D.Dreamer, startlage: str, seed: int, schritte: int = C.PENDEL_SCHRITTE):
    """Ein Pendel ab der Startlage, gesteuert von der Politik (mit echten Beobachtungen). seed: Zufalls-Seed des Laufs (zieht den verborgenen
    Zustand, wie bei der Messung)."""
    th, om = C.STARTWERTE[startlage]
    lauf = W.fahre(D.Fahrer(dreamer, seed), np.array([th]), np.array([om]), schritte)
    erfolg = bool(W.erfolg_je_start(lauf["theta"])[0]) if schritte >= W.T_EP else None
    return {"theta": lauf["theta"][:, 0], "aktion": lauf["aktion"][:, 0], "erfolg": erfolg}


def traum_beispiel(dreamer: D.Dreamer, startlage: str, voraus: int, seed: int, vorlauf: int = C.VORLAUF):
    """Vorlauf in der wahren Welt, dann `voraus` Schritte im Traum; die Züge laufen in der wahren Welt mit."""
    th, om = C.STARTWERTE[startlage]
    t = D.traum_und_wahrheit(dreamer, np.array([th]), np.array([om]), voraus, vorlauf, seed)
    return {"wahr": W.winkel(t["winkel_wahr"][:, 0]), "traum": t["winkel_traum"][:, 0], "aktion": t["aktion"][:, 0], "fehler": t["fehler"][:, 0]}
