"""Jede Zahl aus README und festem App-Text, aus den gespeicherten Messreihen (drp_daten.json) nachgerechnet.

Die Messreihen selbst prüft `python tools/drp_erzeugen.py --check`; hier laufen dazu nur kleine Stichproben neu."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

import drp_constants as C
import drp_evaluation as ev
import drp_messung as M
import drp_netze as D
import drp_tabelle as T
import drp_welt as W

WURZEL = Path(__file__).resolve().parent.parent
README = (WURZEL / "README.md").read_text(encoding="utf-8")
APP = (WURZEL / "app.py").read_text(encoding="utf-8")
DATEN = T.lade()


def _werte(art):
    return T.erreicht_alle(art)


def _erfolge(stand):
    return [next(e["erfolg"] for e in DATEN["dreamer"]["seeds"][str(s)] if e["stand"] == stand) for s in C.SEEDS]


def test_echte_schritte():
    assert _werte("dreamer") == [1000, 2252, 1000, 1752, 1252, 1000, 1252, 1500, 2252, 1252]
    assert _werte("sac") == [3000, 1250, 750, 1000, 1000, 1500, 1250, 1250, 1000, 2500]
    assert _werte("ppo") == [4608, 3072, 4608, 3584, 4608, 4608, 6144, 5120, 5120, 4608]
    assert T.median_schritte(_werte("dreamer")) == 1252 and T.spanne(_werte("dreamer")) == (1000, 2252, 0)
    assert T.median_schritte(_werte("sac")) == 1250 and T.spanne(_werte("sac")) == (750, 3000, 0)
    assert T.median_schritte(_werte("ppo")) == 4608 and T.spanne(_werte("ppo")) == (3072, 6144, 0)
    assert "Dreamer im Median 1.252 (zwischen 1.000 und 2.252), SAC 1.250 (zwischen 750 und 3.000), PPO 4.608 (zwischen 3.072 und 6.144)" in README


def test_botschaft_des_planes():
    """Weniger echte Schritte als PPO, nicht weniger als SAC, und mehr Rechenzeit."""
    med = {art: T.median_schritte(_werte(art)) for art in T.ARTEN}
    assert med["dreamer"] < med["ppo"] and med["dreamer"] >= med["sac"]
    zeit = DATEN["zeit"]["lauf_s"]
    assert zeit["dreamer"] > zeit["sac"] > zeit["ppo"]
    art, text = ev.verdict_kern(med["dreamer"], med["sac"], med["ppo"], zeit["dreamer"], zeit["sac"], zeit["ppo"])
    assert art == "info" and "etwa so viele wie SAC" in text


def test_laeufe_je_stand():
    for stand, gut in ((500, 0), (1000, 3), (1500, 7), (2000, 8), (3000, 10)):
        assert sum(e >= 0.8 for e in _erfolge(stand)) == gut, stand
    assert max(_erfolge(500)) == 0.0
    assert "500 Schritte: 0 von 10; 1.000: 3; 1.500: 7; 2.000: 8; 3.000: 10" in README


def test_traum_am_fertigen_stand():
    """Träume ab Schritt 5 einer Episode."""
    fehler, erster = T.horizont_median(3000)
    assert erster == 19.0 and T.horizont_spanne(3000) == (16.0, 21.0)
    assert len(DATEN["horizont"]["staende"]["3000"]) == 10
    assert fehler[15] == pytest.approx(0.20, abs=0.005) and fehler[30] == pytest.approx(1.0, abs=0.05)
    assert "Träume ab Schritt 5 einer Episode" in README and "ab Schritt 19 (zwischen den Läufen 16 bis 21)" in README
    assert "0,20 rad" in README and "1,0 rad" in README
    assert erster > C.TRAUM_HORIZONT
    art, text = ev.verdict_traum(float(fehler[15]), erster, 15, 3000, T.horizont_spaeter(3000, C.BEGINNE))
    assert art == "info" and "ab Schritt 14 bis 15" in text


def test_traum_bei_spaeterem_beginn():
    assert C.BEGINNE == (15, 30, 60, 100, 150) and set(DATEN["horizont"]["beginn"]) == {str(b) for b in C.BEGINNE}
    erste = [T.horizont_median(3000, b)[1] for b in C.BEGINNE]
    assert erste == [14.0, 14.25, 14.0, 14.0, 14.5]
    f15 = [float(T.horizont_median(3000, b)[0][15]) for b in C.BEGINNE]
    f30 = [float(T.horizont_median(3000, b)[0][30]) for b in C.BEGINNE]
    assert (round(min(f15), 2), round(max(f15), 2)) == (0.33, 0.40)
    assert (round(min(f30), 1), round(max(f30), 1)) == (1.1, 1.6)
    assert all(len(DATEN["horizont"]["beginn"][str(b)]["3000"]) == 10 for b in C.BEGINNE)
    assert "ab Schritt 14 bis 15" in README and "0,33 bis 0,40 rad" in README and "1,1 bis 1,6 rad" in README


def test_traum_frueh_im_lernen():
    for stand, erst in ((500, 3.0), (750, 8.0), (1000, 17.0)):
        assert T.horizont_median(stand)[1] == erst, stand
        assert len(DATEN["horizont"]["staende"][str(stand)]) == 3
    assert [DATEN["horizont"]["staende"]["1000"][s]["erster_ueber_schwelle"] for s in ("1", "2", "3")] == [18.0, 17.0, 11.0]
    assert "ab Schritt 3 weg, nach 750 ab Schritt 8, nach 1.000 ab Schritt 17 (je Lauf 18, 17 und 11)" in README


def test_vorlauf_bei_gleichem_traumbeginn():
    """Ein paar Schritte helfen, mehr als 5 nicht: fester Beginn, Gedächtnis aus den letzten k Schritten."""
    assert C.GLEICHE_BEGINNE == (15, 30) and C.VORLAEUFE == (1, 5, 15)
    bei15, bei30 = T.horizont_gleicher_beginn(15), T.horizont_gleicher_beginn(30)
    assert bei15 == {1: 11.25, 5: 14.0, 15: 14.0} and bei30 == {1: 11.75, 5: 14.5, 15: 14.25}
    for werte in (bei15, bei30):
        assert werte[1] < werte[5] and werte[15] <= werte[5]
    assert all(len(v) == 10 for je in DATEN["horizont"]["vorlauf_gleicher_beginn"].values() for v in je.values())
    assert DATEN["horizont"]["vorlauf_gleicher_beginn"]["15"]["15"] == DATEN["horizont"]["beginn"]["15"]["3000"]
    assert "Mit 1 Schritt hält der Traum bis Schritt 11, mit 5 und mit 15 bis Schritt 14" in README
    assert "bei Beginn nach Schritt 30: 12, 14,5 und 14" in README


def test_traum_haelt_aber_nicht_jeder_lauf_loest_die_aufgabe():
    h = DATEN["horizont"]["staende"]["1000"]
    assert h["2"]["erster_ueber_schwelle"] == 17.0 and T.stand_eintrag(2, 1000)["erfolg"] == 0.0
    assert h["3"]["erster_ueber_schwelle"] == 11.0 and T.stand_eintrag(3, 1000)["erfolg"] == 1.0
    assert "der Traum von Lauf 2 (ab Schritt 5) 17 Schritte, die Politik löst trotzdem keinen Teststart; Lauf 3 mit 11 Schritten löst alle" in README


def test_fortschritt_ist_nicht_stetig():
    v = {e["schritte"]: e["erfolg"] for e in DATEN["dreamer"]["seeds"]["8"]}
    assert v[1500] == pytest.approx(0.98) and v[1752] == 0.0 and v[2000] == 1.0
    assert "98 % Erfolg, bei 1.750 bei 0 %" in README


def test_handregler_und_gewichte():
    assert W.auswerten(W.Handregler())[0] == 1.0
    assert DATEN["zeit"]["gewichte_fahren"] == 62915 == D.anzahl_gewichte(T.dreamer(1, 3000).w)
    assert "62.915 Gewichte" in README


def test_app_nennt_die_abstimmung_richtig():
    zeilen = [z.split() for z in (WURZEL / "tools" / "abstimmung_vorarbeit.txt").read_text(encoding="utf-8").splitlines() if not z.startswith("#")]
    namen = {art: {z[2] for z in zeilen if z[0] == art} for art in ("ppo", "sac", "dreamer")}
    assert [len(namen[a]) for a in ("ppo", "sac", "dreamer")] == [31, 8, 4]
    assert {z[1] for z in zeilen if z[0] == "dreamer"} == {"11"}
    assert "PPO über 31, SAC über 8, Dreamer über 4" in APP


def test_ohne_modell_sind_dieselben_reihen_wie_im_schwesterstueck():
    """Nur, wenn das Schwesterstück daneben liegt (lokal); in der CI übersprungen."""
    anderes = WURZEL.parent / "modell-vorausplanen-demo" / "mvp_daten.json"
    if not anderes.exists():
        pytest.skip("Schwesterstück nicht vorhanden")
    a = json.loads(anderes.read_text(encoding="utf-8"))
    assert a["sac"]["seeds"] == DATEN["sac"]["seeds"] and a["ppo"]["seeds"] == DATEN["ppo"]["seeds"]


def test_stichprobe_neu_gerechnet():
    """Gespeicherte Gewichte erneut ausgewertet (gleiche Welt, gleiche Züge aus SplitMix64); Toleranz wegen BLAS."""
    for seed in C.SEEDS_GEWICHTE:
        e = T.stand_eintrag(seed, 3000)
        assert W.auswerten(D.Fahrer(T.dreamer(seed, 3000), seed))[0] == pytest.approx(e["erfolg"], abs=0.05)
    med, erster = M.traumfehler(T.dreamer(1, 3000), 50, 5, 1)
    gespeichert = DATEN["horizont"]["staende"]["3000"]["1"]
    assert erster == pytest.approx(gespeichert["erster_ueber_schwelle"], abs=2)


def test_keine_zahl_aus_der_vormessung_im_readme():
    assert not re.search(r"Vormessung", README)


def test_rechenzeit():
    zeit = DATEN["zeit"]["lauf_s"]
    assert [ev.dauer_text(zeit[a]) for a in ("dreamer", "sac", "ppo")] == ["19,0 min", "5,3 min", "48 s"]
    assert "Dreamer 19,0 min, SAC 5,3 min" in README and "PPO 48 s (bis 10.240)" in README
    assert max(e["schritte"] for e in DATEN["ppo"]["seeds"]["1"]) == 10240
    assert max(e["schritte"] for e in DATEN["sac"]["seeds"]["1"]) == max(e["schritte"] for e in DATEN["dreamer"]["seeds"]["1"]) == 3000


def test_laeufe_gut_wie_in_der_app_gezaehlt():
    assert [T.laeufe_gut(s) for s in (500, 1000, 1500, 2000, 3000)] == [0, 3, 7, 8, 10]
    assert T.laeufe_gut(C.DEFAULT_STAND) == 10
    assert ev.episode(T.dreamer(C.DEFAULT_SEED, C.DEFAULT_STAND), C.DEFAULT_START, C.DEFAULT_SEED)["erfolg"]
