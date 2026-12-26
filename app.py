"""Üben im Traum – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein kleiner Agent nach Dreamer lernt am Pendel zweierlei: ein Modell, das in einem verborgenen Zustand vorhersagt, und eine Politik, die nur in
gedachten Verläufen dieses Modells geübt wird. Verglichen mit PPO und SAC in echten Schritten. Trainiert wird vorab (PyTorch, `tools/`); die
Gewichte liegen in `drp_modelle.npz`, die Messreihen in `drp_daten.json`. Das Pendel und der Traum werden live in numpy gerechnet.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import drp_constants as C
import drp_evaluation as ev
import drp_tabelle as T
from drp_evaluation import dauer_text, ganz, komma, prozent, schritte_text
from drp_layout import dunkles_design, kopf_css
from drp_pdf_export import bericht
from drp_presets import init_session_state_defaults, load_permalink_settings, sidebar_presets, sync_query_params
from drp_visualization import figur_horizont, figur_lernkurven, figur_pendel, figur_traum, figur_winkel

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Üben im Traum – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _episode(seed, stand, startlage):
    return ev.episode(T.dreamer(seed, stand), startlage, seed)


@st.cache_data(show_spinner=False)
def _traum(seed, stand, startlage, voraus):
    return ev.traum_beispiel(T.dreamer(seed, stand), startlage, voraus, seed)


st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("💭 Üben im Traum")

st.markdown(
    """
Ein **Pendel** soll aus dem Hängen nach oben geschwungen und dort gehalten werden. Ein kleiner Agent nach dem Verfahren **Dreamer** lernt zuerst aus echten Schritten ein **Modell** der Welt. Dann **übt er
in diesem Modell**: Er spielt Verläufe im Kopf durch (er „träumt“) und verbessert daran seine **Politik**, also die Regel, welcher Zug bei welcher Lage kommt. Beim Entscheiden rechnet er dann nichts voraus.

Die Frage: **Spart das echte Schritte** gegenüber Verfahren, die ohne Modell direkt aus echten Schritten lernen (PPO und SAC)? Weiter unten: **Was träumt das Modell?** und **Wie viele echte Schritte kostet es?**,
dann **Wo die Annahmen enden**, **Annahmen und Grenzen** und die **Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/ueben-im-kopf-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Pendel soll aus dem Hängen nach oben geschwungen und dort gehalten werden. Ein Programm lernt aus echten Versuchen, wie das Pendel auf seine Züge antwortet. Diese Nachbildung nennt man Modell. Darin übt es: Es spielt Verläufe durch, ohne das Pendel anzufassen. Je länger ein gedachter Verlauf läuft, desto weiter kann er von der Wirklichkeit abweichen, weil kein Blick auf das echte Pendel ihn korrigiert. Geübt wird in kurzen Stücken. Die Demo zeigt, wie lange der gedachte Winkel nah am wahren bleibt, ob das Üben echte Schritte spart und was es an Rechenzeit kostet. Die Aufgabe ist klein: Auch eine von Hand geschriebene Steuerregel löst sie.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/ueben-im-kopf-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Üben im Traum", expanded=True):
    st.markdown(
        f"""
1. **Die Welt:** Ein Pendel mit den drei Zügen **links, nichts, rechts**. Beobachtet werden cos θ, sin θ und die Drehgeschwindigkeit ω; θ = 0 heißt oben. Eine **Episode** hat 200 Schritte zu 0,05 s.
**Erfolg** heißt: In den letzten 50 Schritten bleibt der Winkel unter 0,3 rad.
2. **Weltmodell:** Ein Netz mit **Gedächtnis** (es trägt die Vergangenheit mit) sagt einen kleinen **verborgenen Zustand** voraus und daraus Beobachtung und Belohnung.
3. **Traum:** Vom Zustand einer echten Lage aus rechnet das Modell {C.TRAUM_HORIZONT} Schritte weiter, **ohne neue Beobachtung**. An diesen gedachten Verläufen lernt die Politik (ein kleines Netz für die Züge und eines für den Wert).
4. **Abwechselnd:** echte Schritte sammeln, Modell lernen, im Traum üben. Gezählt werden nur die echten Schritte.
5. **Ohne Modell:** PPO und SAC lernen aus echten Schritten direkt, welcher Zug bei welcher Beobachtung gut ist.
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Stand und Start")
    stand = st.select_slider("Trainingsstand (echte Schritte)", options=C.STAENDE, key="stand_wahl", format_func=ganz,
                             help="So viele echte Schritte hatte der Agent gesehen.")
    seed = st.select_slider("Zufalls-Seed (Lernlauf)", options=C.SEEDS_GEWICHTE, key="seed_wahl",
                            help="Drei Lernläufe mit verschiedenen Zufalls-Seeds, deren Zwischenstände gespeichert sind. Die Mediane unten gelten für zehn Läufe.")
    startlage = st.selectbox("Startlage", options=C.STARTLAGEN, key="start_wahl", format_func=C.STARTLAGE_NAMEN.get)
    st.header("⚙️ Experiment 1: Traum")
    voraus = st.select_slider("Geträumte Schritte", options=C.VORAUS, key="voraus_wahl",
                              help=f"So weit träumt das Modell hier. Beim Lernen sind es {C.TRAUM_HORIZONT} Schritte.")

sync_query_params({"stand_wahl": stand, "seed_wahl": seed, "start_wahl": startlage, "voraus_wahl": voraus})

daten = T.lade()
erreicht = {art: T.erreicht_alle(art) for art in T.ARTEN}
med = {art: T.median_schritte(erreicht[art]) for art in T.ARTEN}
zeiten = daten["zeit"]["lauf_s"]      # ein Lernlauf je Verfahren, nacheinander gemessen

# --- Ergebnis --------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
eintrag = T.stand_eintrag(seed, stand)
m1, m2, m3 = st.columns(3)
m1.metric("Erfolg auf 100 Teststarts", prozent(eintrag["erfolg"]), delta=f"nach {ganz(stand)} echten Schritten", delta_color="off")
m2.metric("Mittlere Belohnung je Episode", komma(eintrag["belohnung"], 0), delta="näher an 0 ist besser", delta_color="off")
m3.metric("Lernschritte bis hierher", ganz(eintrag["lernschritte"]), delta="Netz-Anpassungen", delta_color="off")

with st.spinner("Das Pendel wird gesteuert …"):
    lauf = _episode(seed, stand, startlage)
st.caption(f"Das ist ein Lauf (Zufalls-Seed {seed}). Von den {len(erreicht['dreamer'])} Läufen lösen nach {ganz(stand)} echten Schritten {T.laeufe_gut(stand)} die Aufgabe (mindestens 80 % Erfolg).")
links, rechts = st.columns([2, 3])
with links:
    st.plotly_chart(figur_pendel(lauf["theta"], lauf["aktion"]), width="stretch", key="bild_pendel")
with rechts:
    st.plotly_chart(figur_winkel(lauf["theta"]), width="stretch", key="bild_winkel")
    if lauf["erfolg"]:
        st.success(f"Von dieser Startlage aus steht das Pendel in den letzten 50 Schritten oben (Stand {ganz(stand)} Schritte, Zufalls-Seed {seed}).")
    else:
        st.warning(f"Von dieser Startlage aus gelingt es nicht: Das Pendel steht am Ende nicht stabil oben (Stand {ganz(stand)} Schritte, Zufalls-Seed {seed}).")
st.caption(f"Live gerechnet: {C.PENDEL_SCHRITTE} Schritte ab „{C.STARTLAGE_NAMEN[startlage]}“. Die Politik sieht die echten Beobachtungen und rechnet nichts voraus. "
           "Der verborgene Zustand wird wie in der Messung mit dem Zufalls-Seed des Laufs gezogen.")

st.markdown("## ❓ Kernfrage: Spart das Üben im Traum echte Schritte?")
st.markdown(f"**Echte Schritte bis 80 % Erfolg**, Median aus {len(erreicht['dreamer'])} Läufen:")
k1, k2, k3 = st.columns(3)
k1.metric("Dreamer (im Traum)", schritte_text(med["dreamer"]))
k2.metric("SAC (ohne Modell)", schritte_text(med["sac"]))
k3.metric("PPO (ohne Modell)", schritte_text(med["ppo"]))
kern_art, kern_text = ev.verdict_kern(med["dreamer"], med["sac"], med["ppo"], zeiten["dreamer"], zeiten["sac"], zeiten["ppo"])
getattr(st, kern_art)(kern_text)
st.caption("Die Einstellungen wurden ungleich lang gesucht: PPO über 31, SAC über 8, Dreamer über 4 Einstellungen. Wann Einfacheres reicht: Wenn echte Schritte billig sind "
           f"(eine Simulation), nimmt man ein Verfahren ohne Modell; hier rechnet PPO am schnellsten ({dauer_text(zeiten['ppo'])} je Lauf).")

# Der PDF-Bericht sammelt die Verdikte, die weiter unten entstehen; er wird erst auf Klick erzeugt.
pdf_bereich = st.container()

st.markdown("---")

# --- Experiment 1 -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was träumt das Modell?")
st.caption("Regler: geträumte Schritte und Startlage; Trainingsstand und Zufalls-Seed aus der oberen Gruppe gelten auch.")
fehler_kurve, erster = T.horizont_median(stand)
art1, text1 = ev.verdict_traum(float(fehler_kurve[voraus]), erster, voraus, stand, T.horizont_spaeter(stand, C.BEGINNE))
getattr(st, art1)(text1)
with st.spinner("Das Modell träumt …"):
    beispiel = _traum(seed, stand, startlage, voraus)
a, b = st.columns(2)
with a:
    st.markdown("**Geträumter gegen wahren Winkel (dieser Lauf)**")
    st.plotly_chart(figur_traum(beispiel["wahr"], beispiel["traum"]), width="stretch", key="bild_traum")
    st.caption(f"Erst {C.VORLAUF} echte Schritte ab der Startlage (Gedächtnis füllen), dann wählt die Politik die Züge aus dem geträumten Zustand; dieselben Züge laufen in der wahren Welt mit.")
with b:
    st.markdown("**Winkelfehler über die geträumten Schritte, je Trainingsstand**")
    st.plotly_chart(figur_horizont({s: T.horizont_median(s)[0] for s in C.STAENDE}, 0.3), width="stretch", key="bild_horizont")
    st.caption(f"Träume ab Schritt {C.VORLAUF} der Episode. Median über 100 Teststarts, dann über die Läufe (3 Läufe je Stand, beim letzten 10). "
               "Gestrichelt: 0,3 rad und der Traum beim Lernen.")

st.markdown(f"**Wie weit der Traum trägt, wenn er später beginnt** (Stand {ganz(stand)} Schritte)")
st.table([{"Traum beginnt nach Schritt": b, "Schwelle 0,3 rad im Median ab Schritt": f"{T.horizont_median(stand, b)[1]:g}".replace(".", ","),
           "Winkelfehler nach 15 geträumten Schritten (rad)": komma(float(T.horizont_median(stand, b)[0][C.TRAUM_HORIZONT]), 2)}
          for b in (C.VORLAUF, *C.BEGINNE)])
gleich = T.horizont_gleicher_beginn(C.GLEICHE_BEGINNE[0])
st.caption(f"Bis zum Traumbeginn steuert die Politik mit vollem Gedächtnis. Wie viele Schritte Vorlauf das Gedächtnis braucht, ist nur am Stand {ganz(C.STAENDE[-1])} gemessen: "
           f"Beginnt der Traum nach Schritt {C.GLEICHE_BEGINNE[0]} und das Gedächtnis sieht nur die letzten "
           + " oder ".join([", ".join(map(str, list(gleich)[:-1])), str(list(gleich)[-1])])
           + " Schritte, wird die Schwelle im Median ab Schritt "
           + " bzw. ".join([", ".join(ganz(v) for v in list(gleich.values())[:-1]), ganz(list(gleich.values())[-1])]) + " überschritten.")

st.markdown("---")

# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie viele echte Schritte kostet es?")
st.caption("Regler: Trainingsstand, Zufalls-Seed. Erfolgsquote auf 100 Teststarts über die echten Schritte; Dreamer und SAC alle 250, PPO nach jedem Stapel von 512 Schritten.")
art2, text2 = ev.verdict_stand(eintrag["erfolg"], stand, seed, med["dreamer"])
getattr(st, art2)(text2)
kurven, einzeln = {}, {}
x_max = 0
for art in T.ARTEN:
    x, m = T.median_kurve(art)
    kurven[art] = (x, m)
    v = T.verlauf(art, seed)
    einzeln[art] = ([e["schritte"] for e in v], [e["erfolg"] for e in v])
    x_max = max(x_max, max(e["schritte"] for e in v), max(x))
st.plotly_chart(figur_lernkurven(kurven, einzeln, x_max, stand), width="stretch", key="bild_lernkurven")
zeilen = []
for art in T.ARTEN:
    kl, gr, ohne = T.spanne(erreicht[art])
    zeilen.append({"Verfahren": T.NAMEN[art], "Median": schritte_text(med[art]), "kleinster Lauf": schritte_text(kl), "größter Lauf": schritte_text(gr),
                   "Läufe ohne 80 %": ohne, "Läufe": len(erreicht[art]), "Rechenzeit je Lauf": dauer_text(zeiten[art])})
st.table(zeilen)
zeit = daten["zeit"]
st.caption(f"Zufalls-Seeds 1 bis 10. Der Dreamer zählt in Schritten zu vier parallelen Pendeln, daher 1.252 statt 1.250. Die Rechenzeit ist je ein ganzer Lauf (Zufalls-Seed 1) nacheinander auf einem Prozessorkern, mit Auswertungen; "
           f"Dreamer und SAC bis 3.000 echte Schritte, PPO bis 10.240. Sie hängt vom Gerät ab. "
           f"Zum Fahren braucht der Dreamer {ganz(zeit['gewichte_fahren'])} Gewichte und {komma(zeit['entscheidung_ms'], 2)} ms je Entscheidung.")

st.markdown("---")

# --- Grenzen ----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Echte Schritte sind teuer** | Sind sie billig (eine Simulation), zählt die Rechenzeit: Dann ist ein Verfahren ohne Modell schneller. |
| **Kleine Beobachtung** (drei Zahlen) | Die Arbeiten zu Dreamer lernen auch aus Bildern und an viel größeren Aufgaben; das ist hier nicht nachgestellt und nicht gemessen. |
| **Ruhige Welt** | Die Welt hat keinen Zufall in der Bewegung. Störungen sind nicht gemessen. |
| **Kurzer Traum genügt** | Geträumt wird 15 Schritte weit; was danach kommt, schätzt der Wert. Bei einer Belohnung, die erst spät kommt, ist das nicht geprüft. |
| **Winzige Netze, wenige Einstellungen** | Nur vier Einstellungen wurden zu Ende gerechnet, auf einem Zufalls-Seed; eine bessere Wahl könnte andere Zahlen ergeben. |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
**Annahmen.** Ein Pendel mit drei Zügen, ohne Störungen; alle Verfahren werden auf denselben 100 Teststarts gemessen.

**Grenzen.** Das ist ein stark verkleinertes Dreamer: winzige Netze, kein Kopf für das Ende einer Episode (das Pendel hat keins), der Wert lernt nur an gedachten Verläufen, der Fehler der Beobachtung zählt
mal 100, die Eingänge ohne symlog, Adam. Nur dieses Pendel; über schwierigere Aufgaben sagt die Demo nichts.

**Bekannte Probleme und Unsicherheiten.** Die Einstellungen wurden ungleich lang gesucht (PPO über 31, SAC über 8, Dreamer über 4 auf einem Zufalls-Seed; eine weitere mit größerem Gedächtnis wurde abgebrochen).
Beim Lernen stammen die Zufallszahlen von PyTorch; auf einem anderen Rechner können die Läufe anders ausgehen. Gemessen wird mit dem wahrscheinlichsten Zug; der verborgene Zustand wird dabei weiter gezogen
(Zufalls-Seed des Laufs).
"""
    )

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/ueben-im-kopf-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind Beobachtungen $o_t$, Aktionen $a_t$ (eine von drei) und Belohnungen $r_t$ aus der wahren Welt. Gesucht ist eine Politik, die die Summe der Belohnungen groß macht, mit wenigen echten Schritten.

| Symbol | Bedeutung |
|---|---|
| $o_t$ | Beobachtung $(\cos\theta_t,\ \sin\theta_t,\ \omega_t/8)$: Winkel und Drehgeschwindigkeit des Pendels |
| $h_t$ | Gedächtnis (64 Zahlen) |
| $z_t$ | verborgener Zustand: 8 Variablen zu je 8 Klassen |
| $\hat o_t,\ \hat r_t$ | vorhergesagte Beobachtung und Belohnung |
| $\pi_\psi(a\mid h,z)$ | Politik: welcher Zug bei welcher Lage |
| $v_\xi(h,z)$ | Wert: wie gut eine Lage ist |
| $\gamma,\ \lambda$ | Abzinsung 0,98 und Mischfaktor 0,95 |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/ueben-im-kopf-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: Beobachtungen $o_t$, Aktionen $a_t$ (eine von drei) und Belohnungen $r_t$ aus der wahren Welt. Gesucht: eine Politik, die die Summe der Belohnungen groß macht, mit wenigen echten Schritten.

| Symbol | Bedeutung |
|---|---|
| $o_t$ | Beobachtung $(\cos\theta_t,\ \sin\theta_t,\ \omega_t/8)$ |
| $h_t$ | Gedächtnis (64 Zahlen) |
| $z_t$ | verborgener Zustand: 8 Variablen zu je 8 Klassen |
| $\hat o_t,\ \hat r_t$ | vorhergesagte Beobachtung und Belohnung |
| $\pi_\psi(a\mid h,z)$ | Politik |
| $v_\xi(h,z)$ | Wert |
| $\gamma,\ \lambda$ | Abzinsung 0,98, Mischfaktor 0,95 |

**Weltmodell.** $h_t=\mathrm{GRU}(h_{t-1},z_{t-1},a_{t-1})$; mit Beobachtung $z_t\sim q(z\mid h_t,o_t)$, ohne Beobachtung $\hat z_t\sim p(z\mid h_t)$. Verlust:
$$\mathcal L = 100\,\lVert\hat o_t-o_t\rVert^2 + \ell(\hat r_t,r_t) + \max\big(1,\mathrm{KL}(\mathrm{sg}\,q\,\Vert\,p)\big) + 0{,}1\,\max\big(1,\mathrm{KL}(q\,\Vert\,\mathrm{sg}\,p)\big),$$
$\ell$ die Kreuzentropie über 101 Stützstellen (symlog-Skala), sg: kein Gradient.

**Traum.** Ab $(h,z)$ aus echten Daten werden $H=15$ Schritte mit $\hat z$ und $a\sim\pi_\psi$ gerechnet. Ziel (λ-Return):
$$R_t=\hat r_{t+1}+\gamma\big((1-\lambda)\,v(s_{t+1})+\lambda\,R_{t+1}\big),\qquad R_H=v(s_H).$$
**Politik:** maximiert $\sum_t \frac{R_t-v(s_t)}{\max(1,S)}\log\pi_\psi(a_t\mid s_t)+0{,}001\,\mathrm{Entropie}$, $S$ die gleitende Spanne der $R$ (5 % bis 95 %).

**Erfolg** eines Starts: $|\theta_t|<0{,}3$ für alle $t=151,\dots,200$.

**Literatur.** D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap: *Mastering Diverse Domains through World Models*, arXiv 2301.04104 (in Teilen gelesen).
D. Hafner, T. Lillicrap, J. Ba, M. Norouzi: *Dream to Control: Learning Behaviors by Latent Imagination*, ICLR 2020, arXiv 1912.01603 (in Teilen gelesen).
        """
    )

with pdf_bereich:
    zeilen_pdf = [("Trainingsstand (echte Schritte)", ganz(stand)), ("Zufalls-Seed", str(seed)), ("Startlage", C.STARTLAGE_NAMEN[startlage]),
                  ("Erfolg auf 100 Teststarts", prozent(eintrag["erfolg"])), ("Median echte Schritte bis 80 %, Dreamer", schritte_text(med["dreamer"])),
                  ("Median SAC", schritte_text(med["sac"])), ("Median PPO", schritte_text(med["ppo"])), ("Geträumte Schritte (Experiment 1)", str(voraus))]
    stand_pdf = (stand, seed, startlage, voraus)
    if st.button("📄 PDF erstellen", key="pdf_knopf"):
        st.session_state["pdf"] = (bericht("Üben im Traum", zeilen_pdf, [kern_text, text1, text2]), stand_pdf)
    if st.session_state.get("pdf", (None, None))[1] == stand_pdf:
        st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="ueben-im-traum.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
