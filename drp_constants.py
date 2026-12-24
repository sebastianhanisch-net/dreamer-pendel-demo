"""Konstanten: Regler-Werte, feste Annahmen, Startlagen, Presets und Farben."""

import math

STAENDE = (500, 750, 1000, 1250, 1500, 2000, 3000)     # gespeicherte Zwischenstände (echte Schritte)
DEFAULT_STAND = 3000
SEEDS = tuple(range(1, 11))                            # Zufalls-Seeds der Lernläufe
SEEDS_GEWICHTE = (1, 2, 3)                             # für diese liegen alle Zwischenstände im Repo
DEFAULT_SEED = 1
VORAUS = (5, 10, 15, 20, 30, 50)                       # geträumte Schritte in Experiment 1
DEFAULT_VORAUS = 15
TRAUM_HORIZONT = 15                                    # so weit wird beim Lernen geträumt
VORLAUF = 5                                            # echte Schritte, bevor geträumt wird
BEGINNE = (15, 30, 60, 100, 150)                       # spätere Traumbeginne (Schritt der Episode), volles Gedächtnis
GLEICHE_BEGINNE = (15, 30)                             # feste Traumbeginne für den Vergleich der Gedächtnislängen
VORLAEUFE = (1, 5, 15)                                 # so viele letzte Schritte sieht das Gedächtnis dabei
HORIZONT = 50                                          # so weit ist der Traumfehler vorgerechnet

STARTLAGEN = ("haengend", "waagrecht", "schwingend", "fastoben")
STARTLAGE_NAMEN = {"haengend": "hängt unten, in Ruhe", "waagrecht": "waagrecht, in Ruhe", "schwingend": "unten, schwingt",
                   "fastoben": "schräg oben, in Ruhe"}
STARTWERTE = {"haengend": (math.pi, 0.0), "waagrecht": (math.pi / 2, 0.0), "schwingend": (-2.6, 1.0), "fastoben": (0.6, 0.0)}
DEFAULT_START = "haengend"

PENDEL_SCHRITTE = 200
BILDER_JE = 4

COLOR_DREAMER = "#2F6B65"
COLOR_SAC = "#c0564b"
COLOR_PPO = "#4c78a8"
COLOR_WAHR = "#9b7fd1"
COLOR_TRAUM = "#d99a3d"
COLOR_BAND = "rgba(47,107,101,0.14)"
FARBEN_STAENDE = {500: "#c0564b", 750: "#d99a3d", 1000: "#b5a642", 1250: "#6aa84f", 1500: "#2F6B65", 2000: "#4c78a8", 3000: "#9b7fd1"}

PRESETS = {
    "Fertig gelernt (Voreinstellung)": {},
    "Früh im Lernen (500 Schritte)": {"stand": 500},
    "Halb gelernt (1.000 Schritte)": {"stand": 1000},
    "Länger träumen (50 Schritte)": {"voraus": 50},
    "Aus der Waagrechten": {"start": "waagrecht"},
}
PRESET_HELP = {
    "Fertig gelernt (Voreinstellung)": "Stand nach 3.000 echten Schritten, Zufalls-Seed 1, Start unten in Ruhe.",
    "Früh im Lernen (500 Schritte)": "Nach 500 echten Schritten: erst die Zufallszüge und 108 Lernschritte.",
    "Halb gelernt (1.000 Schritte)": "Stand nach 1.000 echten Schritten.",
    "Länger träumen (50 Schritte)": "Experiment 1: 50 Schritte im Traum, mehr als beim Lernen (15).",
    "Aus der Waagrechten": "Das Pendel startet waagrecht in Ruhe.",
}
