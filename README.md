# Üben im Traum – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-dreamer-pendel-demo.streamlit.app/)**

Stück 4 der Konzeptreihe „Planen mit Modell“. Die anderen Stücke suchen beim Entscheiden in einem Modell; hier wird nicht gesucht: Ein kleiner Agent nach dem Verfahren **Dreamer** lernt ein Modell und darin
eine Politik, die beim Entscheiden direkt antwortet. Das Schwesterstück `modell-vorausplanen-demo` benutzt dieselbe Welt (Pendel), probiert aber beim Entscheiden 81 Zugfolgen aus vier Blöcken im Netz aus. Nachbarn ohne
Modell sind `actor-critic-demo` und die Reihe zu stetigen Aktionen; `dyna-q-demo` ist der Tabellenfall.

## Warum dieses Problem

Echte Versuche sind oft teuer. Wenn man ein Modell der Welt lernt, kann man in gedachten Verläufen weiterüben. Offen ist, wie viele echte Schritte das spart und wie weit ein gelernter Traum überhaupt trägt.

## Kernfrage

Spart das Üben im Traum echte Schritte gegenüber Verfahren ohne Modell, und was kostet es?

## Modell

* **Welt (Pendel):** Winkel θ (0 = oben), Drehgeschwindigkeit ω mit |ω| ≤ 8, drei Züge Drehmoment −2, 0, +2, Takt 0,05 s, g = 10, ω' = ω + (15 sin θ + 3u)·0,05, θ' = θ + ω'·0,05. Keine Störung.
* **Beobachtung:** (cos θ, sin θ, ω/8). **Belohnung:** −(θ² + 0,1 ω² + 0,001 u²). Episode: 200 Schritte.
* **Erfolg:** |θ| < 0,3 in jedem Schritt 151 bis 200, als Anteil von 100 Teststarts (Zufalls-Seed 1000).
* **Echte Schritte bis 80 %:** erste Auswertung mit mindestens 80 % Erfolg, etwa alle 250 Schritte (PPO alle 512).

Die Formeln stehen im 📐-Expander der App.

## Methodik

| Baustein | Inhalt |
|---|---|
| Weltmodell | Gedächtnis (GRU, 64 Zahlen), verborgener Zustand aus 8 Variablen zu je 8 Klassen, Vorhersage von Beobachtung und Belohnung |
| Üben im Traum | Actor-Critic in gedachten Verläufen über 15 Schritte ab Zuständen aus echten Daten |
| Training | 500 Zufallsschritte, 100 Lernschritte Vortraining, dann zwei Lernschritte je echtem Schritt; vier Pendel nebeneinander; bis 3.000 echte Schritte; PyTorch, `tools/dreamer_train.py` |
| App | Politik und Traum in reinem numpy (62.915 Gewichte zum Fahren); ein Test vergleicht numpy gegen gespeicherte PyTorch-Ausgaben |
| Ohne Modell | PPO und SAC in PyTorch auf demselben Pendel (`tools/ohne_modell.py`); dieselben Messreihen wie in `modell-vorausplanen-demo` |
| Zufall | SplitMix64 für Welt, Starts und die Ziehungen des verborgenen Zustands in App und Messung (Zufalls-Seed des Laufs); beim Lernen stammen Gewichte, Ziehungen und Stapel von PyTorch |

Das ist ein stark verkleinerter Aufbau nach Hafner u. a. (DreamerV3, arXiv 2301.04104): winzige Netze, kein Kopf für das Ende einer Episode (das Pendel hat keins), der Wert lernt nur an gedachten
Verläufen, beim Auswerten der wahrscheinlichste Zug statt eines gezogenen (der verborgene Zustand wird weiter gezogen); außerdem zählt der Fehler der Beobachtung mal 100, die Eingänge werden nicht
symlog-transformiert und gelernt wird mit Adam.

Die Einstellungen wurden auf eigenen Zufalls-Seeds gewählt, gemessen wird auf den Zufalls-Seeds 1 bis 10. Die Messreihen liegen in `drp_daten.json`, die Gewichte in `drp_modelle.npz` (alle Zwischenstände für die
Zufalls-Seeds 1 bis 3, der letzte für 4 bis 10); `tools/drp_erzeugen.py` rechnet alles neu und prüft mit `--check`.

## Befunde (gemessen, keine Behauptungen)

Die Zahlen werden von `tests/test_claims.py` aus `drp_daten.json` nachgerechnet.

| Frage | Befund |
|---|---|
| Wie viele echte Schritte bis 80 % Erfolg? | Dreamer im Median 1.252 (zwischen 1.000 und 2.252), SAC 1.250 (zwischen 750 und 3.000), PPO 4.608 (zwischen 3.072 und 6.144); alle zehn Läufe je Verfahren erreichen 80 % |
| Wie viele Läufe sind wann so weit? (Dreamer, Läufe ab 80 %) | 500 Schritte: 0 von 10; 1.000: 3; 1.500: 7; 2.000: 8; 3.000: 10 |
| Wie weit trägt der Traum? (Stand 3.000, Median über 10 Läufe, Träume ab Schritt 5 einer Episode) | Der Winkelfehler überschreitet 0,3 rad im Median ab Schritt 19 (zwischen den Läufen 16 bis 21); nach 15 Schritten liegt er bei 0,20 rad, nach 30 bei 1,0 rad |
| Und wenn der Traum später beginnt? (Stand 3.000, Beginn nach Schritt 15, 30, 60, 100 oder 150) | Die Schwelle wird im Median schon ab Schritt 14 bis 15 überschritten; nach 15 Schritten liegt der Fehler bei 0,33 bis 0,40 rad, nach 30 bei 1,1 bis 1,6 rad |
| Und früh im Lernen? (Läufe 1 bis 3, Träume ab Schritt 5) | Nach 500 Schritten läuft der Traum ab Schritt 3 weg, nach 750 ab Schritt 8, nach 1.000 ab Schritt 17 (je Lauf 18, 17 und 11) |
| Wie viele Schritte Vorlauf braucht das Gedächtnis? (Stand 3.000, Traumbeginn nach Schritt 15, das Gedächtnis sieht die letzten 1, 5 oder 15 Schritte) | Mit 1 Schritt hält der Traum bis Schritt 11, mit 5 und mit 15 bis Schritt 14: ein paar Schritte helfen, mehr als 5 nicht (bei Beginn nach Schritt 30: 12, 14,5 und 14) |
| Was kostet es an Rechenzeit? (ein Lauf, Zufalls-Seed 1) | Dreamer 19,0 min, SAC 5,3 min (beide bis 3.000 echte Schritte), PPO 48 s (bis 10.240); nacheinander auf einem Prozessorkern |
| Geht es ohne Lernen? | Ein Regler von Hand mit denselben drei Zügen schafft auf den 100 Teststarts 100 % |

## Befunde und Korrekturen gegenüber dem Plan

* **Die Botschaft des Plans hält:** weniger echte Schritte als PPO, nicht weniger als SAC (1.252 gegen 1.250, im Raster der Auswertungen gleich), und mehr Rechenzeit.
* **Der Punkt „geträumter gegen wahren Winkel“ war vorher nicht gemessen.** Ergebnis: Der fertige Traum trägt etwa so weit, wie beim Lernen geträumt wird (15 Schritte), nur am Anfang einer Episode etwas
  weiter; nach 30 Schritten liegt er 1 rad oder mehr daneben. Wie weit er trägt, hängt davon ab, wann er beginnt.
* **Ein haltender Traum genügt nicht:** Nach 1.000 echten Schritten hält der Traum von Lauf 2 (ab Schritt 5) 17 Schritte, die Politik löst trotzdem keinen Teststart; Lauf 3 mit 11 Schritten löst alle.
* **Der Fortschritt ist nicht stetig:** Zufalls-Seed 8 steht nach 1.500 Schritten bei 98 % Erfolg, bei 1.750 bei 0 % und bei 2.000 wieder bei 100 %.

## Ehrliche Grenzen

* **Die Einstellungen wurden ungleich lang gesucht:** PPO über 31, SAC über 8 (Zufalls-Seeds 11 und 12, die ersten Versuche nur auf 11), Dreamer über 4 auf einem Zufalls-Seed; eine weitere mit größerem Gedächtnis wurde abgebrochen (`tools/abstimmung_vorarbeit.txt`).
* **Ein leichtes Pendel:** Ein Regler von Hand löst es. Über schwerere Aufgaben, Bilder als Eingabe oder verrauschte Welten sagt die Demo nichts.
* **Rechenzeiten** gelten für den Messrechner (ein Kern, Rechner nicht leer).
* **Training mit PyTorch-Zufall:** Auf einem anderen Rechner können die Läufe anders ausgehen.
* **Wann Einfacheres reicht:** Sind echte Schritte billig (Simulator), nimmt man ein Verfahren ohne Modell; hier rechnet PPO am schnellsten (48 s je Lauf).

## Verifikation

* **Kern:** numpy-Netze gegen PyTorch-Ausgaben, GRU gegen eine Schleife Zahl für Zahl, Ziehen gegen `np.searchsorted`, Traum gegen Schritt-für-Schritt-Rechnung, Traum mit gekürztem Gedächtnis gegen eine eigene Schleife, Traumfehler gegen eine Schleife.
* **Randfälle:** ein Pendel, null Schritte, kein Vorlauf, knapp über und unter der Schwelle, nie erreicht.
* **Verdikte** als reine Funktionen, **Presets**, **Layout**, **AppTest** (jedes Preset, jeder Regler am Rand, Permalink, PDF erst auf Klick), **Footer**, Laufzeit-Importe, Modul-Frische.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `drp_welt.py`, `drp_rng.py` | Pendel, SplitMix64 |
| `drp_netze.py` | Weltmodell und Politik in numpy, Traum |
| `drp_messung.py`, `drp_tabelle.py` | Messregeln, Zugriff auf die Reihen |
| `drp_evaluation.py` | Verdikte und live gerechnete Teile |
| `drp_constants.py`, `drp_presets.py`, `drp_layout.py`, `drp_visualization.py`, `drp_pdf_export.py` | Regler, Permalink, Kopf, Abbildungen, PDF |
| `drp_daten.json`, `drp_modelle.npz` | Messreihen und Gewichte |
| `tools/drp_erzeugen.py`, `tools/dreamer_train.py`, `tools/ohne_modell.py`, `tools/abstimmung_vorarbeit.txt` | Messung neu rechnen; Training (PyTorch); Protokoll der Einstellungssuche |
| `tests/torch_referenz.npz` | PyTorch-Ausgaben für den Vergleich |
| `modul_frisch.py` | Neu laden nach einem Update |

## Bewusst nicht umgesetzt

Stetige Aktionen, Bilder als Eingabe, größere Netze, der Vorhersagekopf für das Episodenende, Suche beim Entscheiden (dafür `modell-vorausplanen-demo`).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy; PyTorch nur in `tools/` zum Trainieren.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
