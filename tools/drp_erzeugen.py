"""Erzeugt `drp_daten.json` (alle vorgerechneten Messreihen), `drp_modelle.npz` (Gewichte) und `tests/torch_referenz.npz` bzw. prüft sie.

    python tools/drp_erzeugen.py                          # alles rechnen und schreiben (etwa eine Stunde auf vier Kernen)
    python tools/drp_erzeugen.py --nur horizont           # nur diese Abschnitte
    python tools/drp_erzeugen.py --jobs 4                 # so viele Rechenprozesse nebeneinander
    python tools/drp_erzeugen.py --check [--nur ...]      # neu rechnen und mit den Dateien vergleichen (mit Toleranz)
    python tools/drp_erzeugen.py --nur dreamer --laeufe ORDNER   # fertige Trainingsläufe (dreamer_train.py) übernehmen statt neu zu trainieren

Abschnitte: dreamer, horizont, ppo, sac, zeit. „dreamer“, „ppo“ und „sac“ brauchen PyTorch (Umgebungsvariable TORCH_PYTHON oder ../_venvs/torch);
ohne PyTorch werden sie übersprungen. „horizont“ braucht die Gewichte. „zeit“ misst Rechenzeiten und wird bei --check nicht verglichen."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import numpy as np  # noqa: E402

import drp_messung as M  # noqa: E402
import drp_netze as D  # noqa: E402
import drp_welt as W  # noqa: E402

DATEN = WURZEL / "drp_daten.json"
MODELLE = WURZEL / "drp_modelle.npz"
REFERENZ = WURZEL / "tests" / "torch_referenz.npz"
SEEDS = tuple(range(1, 11))                                   # Zufalls-Seeds der Messung
SEEDS_GEWICHTE = (1, 2, 3)                                    # für diese liegen alle Zwischenstände im Repo
STAENDE = (500, 750, 1000, 1250, 1500, 2000, 3000)
HORIZONT, VORLAUF = 50, 5
BEGINNE = (15, 30, 60, 100, 150)                              # spätere Traumbeginne (volles Gedächtnis)
GLEICHE_BEGINNE, VORLAEUFE = (15, 30), (1, 5, 15)             # Gedächtnislängen bei gleichem Traumbeginn
ABSCHNITTE = ("dreamer", "horizont", "ppo", "sac", "zeit")


def torch_python() -> str | None:
    p = os.environ.get("TORCH_PYTHON")
    if p:
        return p
    for kandidat in (WURZEL.parent / "_venvs" / "torch" / "Scripts" / "python.exe", WURZEL.parent / "_venvs" / "torch" / "bin" / "python"):
        if kandidat.exists():
            return str(kandidat)
    return None


def lade_modelle() -> dict:
    with np.load(MODELLE) as z:
        return {k: z[k] for k in z.files}


def dreamer_aus(modelle: dict, seed: int, stand: int) -> D.Dreamer:
    vor = f"s{seed}_n{stand}_"
    return D.Dreamer({k[len(vor):]: v for k, v in modelle.items() if k.startswith(vor)})


def staende_von(seed: int) -> tuple:
    return STAENDE if seed in SEEDS_GEWICHTE else (STAENDE[-1],)


# ---------------------------------------------------------------- Dreamer trainieren

def trainiere(ordner: Path, jobs: int) -> None:
    py = torch_python()

    def lauf(seed):
        subprocess.run([py, "-X", "utf8", "-B", str(WURZEL / "tools" / "dreamer_train.py"), str(seed), str(ordner)], check=True,
                       stdout=subprocess.DEVNULL)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lauf, SEEDS))


def uebernimm(ordner: Path):
    """Aus den Dateien der Läufe: Daten, Gewichte (nur die gespeicherten Stände) und die PyTorch-Referenz."""
    verlaeufe, sekunden, gewichte = {}, {}, {}
    for seed in SEEDS:
        d = json.loads((ordner / f"lauf_{seed}.json").read_text(encoding="utf-8"))
        verlaeufe[str(seed)] = d["punkte"]
        sekunden[str(seed)] = d["sekunden"]
        with np.load(ordner / f"gewichte_{seed}.npz") as z:
            for stand in staende_von(seed):
                vor = f"n{stand}_"
                for k in z.files:
                    if k.startswith(vor):
                        gewichte[f"s{seed}_n{stand}_{k[len(vor):]}"] = z[k]
    with np.load(ordner / "referenz.npz") as z:
        referenz = {k: z[k] for k in z.files}
    return {"seeds": verlaeufe, "sekunden": sekunden, "runde": M.RUNDE, "test_seed": W.TEST_SEED}, gewichte, referenz


def abschnitt_dreamer(jobs, laeufe: str | None):
    if laeufe:
        return uebernimm(Path(laeufe))
    if torch_python() is None:
        print("dreamer: PyTorch nicht gefunden, übersprungen", flush=True)
        return None
    with tempfile.TemporaryDirectory() as ordner:
        trainiere(Path(ordner), jobs)
        return uebernimm(Path(ordner))


# ---------------------------------------------------------------- Traum gegen Wahrheit

def _horizont(auftrag):
    """(Stand, Seed, Traumbeginn, Gedächtnislänge): Traumfehler; gezogen wird mit dem Zufalls-Seed des Laufs."""
    stand, seed, beginn, vorlauf = auftrag
    med, erster = M.traumfehler(dreamer_aus(lade_modelle(), seed, stand), HORIZONT, vorlauf, seed, beginn)
    return auftrag, {"median_fehler": [round(float(x), 5) for x in med], "erster_ueber_schwelle": erster}


def abschnitt_horizont(jobs):
    """Je Stand die Läufe mit gespeicherten Gewichten (1 bis 3), beim letzten Stand alle zehn.

    staende: Traumbeginn nach VORLAUF Schritten. beginn: spätere Traumbeginne mit vollem Gedächtnis. vorlauf_gleicher_beginn: letzter Stand,
    fester Traumbeginn, Gedächtnis nur aus den letzten k Schritten."""
    laeufe = [(st, s) for st in STAENDE for s in (SEEDS if st == STAENDE[-1] else SEEDS_GEWICHTE)]
    auftraege = [(st, s, VORLAUF, VORLAUF) for st, s in laeufe]
    auftraege += [(st, s, b, b) for b in BEGINNE for st, s in laeufe]
    auftraege += [(STAENDE[-1], s, b, k) for b in GLEICHE_BEGINNE for k in VORLAEUFE for s in SEEDS if k < b]
    with ProcessPoolExecutor(jobs) as pool:
        ergebnisse = dict(pool.map(_horizont, auftraege))
    out = {str(st): {} for st in STAENDE}
    spaeter = {str(b): {str(st): {} for st in STAENDE} for b in BEGINNE}
    gleich = {str(b): {str(k): {} for k in VORLAEUFE} for b in GLEICHE_BEGINNE}
    for st, s in laeufe:
        out[str(st)][str(s)] = ergebnisse[(st, s, VORLAUF, VORLAUF)]
        for b in BEGINNE:
            spaeter[str(b)][str(st)][str(s)] = ergebnisse[(st, s, b, b)]
    for b in GLEICHE_BEGINNE:
        for k in VORLAEUFE:
            for s in SEEDS:
                gleich[str(b)][str(k)][str(s)] = ergebnisse[(STAENDE[-1], s, b, k)]
    return {"schritte": HORIZONT, "schwelle": W.ERFOLG_WINKEL, "vorlauf": VORLAUF, "staende": out, "beginn": spaeter,
            "vorlauf_gleicher_beginn": gleich}


# ---------------------------------------------------------------- ohne Modell

def abschnitt_ohne_modell(art, jobs):
    py = torch_python()
    if py is None:
        print(f"{art}: PyTorch nicht gefunden, übersprungen", flush=True)
        return None
    with tempfile.TemporaryDirectory() as ordner:
        def lauf(seed):
            ziel = Path(ordner) / f"{art}_{seed}.json"
            subprocess.run([py, "-X", "utf8", "-B", str(WURZEL / "tools" / "ohne_modell.py"), art, str(seed), str(ziel)], check=True)
            return str(seed), json.loads(ziel.read_text(encoding="utf-8"))

        with ThreadPoolExecutor(jobs) as pool:
            ergebnisse = dict(pool.map(lauf, SEEDS))
    return {"seeds": {s: e["punkte"] for s, e in ergebnisse.items()}, "sekunden": {s: e["sekunden"] for s, e in ergebnisse.items()}}


# ---------------------------------------------------------------- Rechenzeit

def abschnitt_zeit():
    """Rechenzeit je Entscheidung (ein Pendel, ein Thread) auf diesem Rechner."""
    d = dreamer_aus(lade_modelle(), 1, STAENDE[-1])
    f = D.Fahrer(d, 0)
    f.start(1)
    obs = W.beobachtung(np.array([2.5]), np.array([0.3]))
    t = time.perf_counter()
    for _ in range(2000):
        f.akt(obs)
    entscheidung = (time.perf_counter() - t) / 2000 * 1000
    out = {"entscheidung_ms": round(entscheidung, 4), "gewichte_fahren": D.anzahl_gewichte(d.w), "gewichte_alle": D.anzahl_gewichte(d.w, False)}
    out["lauf_s"] = lauf_zeiten()
    return out


def lauf_zeiten() -> dict:
    """Ein ganzer Lernlauf (Zufalls-Seed 1) je Verfahren, nacheinander und ohne Nebenläufe dieses Skripts, mit den Auswertungen."""
    py = torch_python()
    if py is None:
        return {}
    out = {}
    with tempfile.TemporaryDirectory() as ordner:
        aufrufe = {"dreamer": [str(WURZEL / "tools" / "dreamer_train.py"), "1", ordner],
                   "sac": [str(WURZEL / "tools" / "ohne_modell.py"), "sac", "1", str(Path(ordner) / "sac.json")],
                   "ppo": [str(WURZEL / "tools" / "ohne_modell.py"), "ppo", "1", str(Path(ordner) / "ppo.json")]}
        for art, argumente in aufrufe.items():
            t = time.perf_counter()
            subprocess.run([py, "-X", "utf8", "-B", *argumente], check=True, stdout=subprocess.DEVNULL)
            out[art] = round(time.perf_counter() - t, 1)
    return out


# ---------------------------------------------------------------- Vergleich

def vergleiche(neu, alt, pfad, fehler, rel=0.05, absolut=0.035):
    """Zahlen mit Toleranz (Rundung von BLAS und C-Bibliothek), Struktur exakt."""
    if isinstance(alt, dict):
        if not isinstance(neu, dict) or set(neu) != set(alt):
            fehler.append(f"{pfad}: andere Schlüssel")
            return
        for k in alt:
            vergleiche(neu[k], alt[k], f"{pfad}/{k}", fehler)
    elif isinstance(alt, list):
        if not isinstance(neu, list) or len(neu) != len(alt):
            fehler.append(f"{pfad}: andere Länge")
            return
        for i, (a, b) in enumerate(zip(neu, alt)):
            vergleiche(a, b, f"{pfad}[{i}]", fehler)
    elif isinstance(alt, float):
        if not isinstance(neu, (int, float)) or not math.isclose(neu, alt, rel_tol=rel, abs_tol=absolut):
            fehler.append(f"{pfad}: {neu} statt {alt}")
    elif neu != alt:
        fehler.append(f"{pfad}: {neu!r} statt {alt!r}")


def lies_daten() -> dict:
    return json.loads(DATEN.read_text(encoding="utf-8")) if DATEN.exists() else {}


def schreibe_daten(daten: dict) -> None:
    DATEN.write_text(json.dumps(daten, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--nur", nargs="+", choices=ABSCHNITTE)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--check", action="store_true")
    p.add_argument("--laeufe", help="Ordner mit fertigen Läufen von dreamer_train.py")
    a = p.parse_args(argv)
    namen = a.nur or list(ABSCHNITTE)
    daten, fehler = lies_daten(), []
    for name in namen:
        t = time.perf_counter()
        gewichte = referenz = None
        if name == "dreamer":
            e = abschnitt_dreamer(a.jobs, a.laeufe)
            if e is None:
                continue
            neu, gewichte, referenz = e
        elif name == "horizont":
            neu = abschnitt_horizont(a.jobs)
        elif name in ("ppo", "sac"):
            neu = abschnitt_ohne_modell(name, a.jobs)
            if neu is None:
                continue
        elif a.check:
            print("zeit: wird nicht verglichen")
            continue
        else:
            neu = abschnitt_zeit()
        neu = json.loads(json.dumps(neu))
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
        if a.check:
            alt = daten.get(name)
            if name in ("dreamer", "ppo", "sac"):
                neu, alt = neu["seeds"], alt["seeds"]
            vergleiche(neu, alt, name, fehler)
            if gewichte is not None:
                gespeichert = lade_modelle()
                for k, v in gewichte.items():
                    if k not in gespeichert or not np.allclose(v, gespeichert[k], rtol=1e-2, atol=1e-3):
                        fehler.append(f"Gewichte {k}")
        else:
            daten = lies_daten()
            daten[name] = neu
            schreibe_daten(daten)
            if gewichte is not None:
                np.savez_compressed(MODELLE, **gewichte)
                np.savez_compressed(REFERENZ, **referenz)
    for f in fehler[:40]:
        print("FEHLER", f)
    print(f"GESAMT: {len(fehler)} Abweichungen")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
