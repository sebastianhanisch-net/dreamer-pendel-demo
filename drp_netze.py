"""Der kleine Dreamer in reinem numpy: Weltmodell (Kodierer, Gedächtnis, Vorhersagen) und die Politik, die im Traum gelernt hat.

Aufbau (wie beim Training in PyTorch, tools/dreamer_train.py):
  Kodierer    Beobachtung (3) -> 64 -> 64 -> 64
  Gedächtnis  GRU mit 64 Zahlen h; Eingang: (letzter Zustand z, letzte Aktion) -> 64
  Nachher     (h, Kodierung) -> 8 Variablen zu je 8 Klassen: z mit echter Beobachtung
  Vorher      h -> 8 x 8: z ohne Beobachtung (so wird geträumt)
  Dekodierer  (h, z) -> Beobachtung (3)
  Belohnung   (h, z) -> Verteilung über 101 Stützstellen (symlog)
  Politik     (h, z) -> 3 Aktionen
Die Zustände z werden gezogen; die Ziehungen kommen aus SplitMix64 (drp_rng), bei gleichem Zufalls-Seed also immer gleich."""

from __future__ import annotations

import numpy as np

import drp_rng as R
import drp_welt as W

ZV, ZK = 8, 8                                  # Zustand z: 8 Variablen zu je 8 Klassen
BINS = np.linspace(-10.0, 10.0, 101).astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def symexp(x):
    return np.sign(x) * np.expm1(np.abs(x))


class Dreamer:
    """Gewichte (dict mit den Namen aus PyTorch) und die Rechnung der einzelnen Teile."""

    def __init__(self, gewichte: dict):
        self.w = gewichte
        self.hd = gewichte["welt.gru.weight_hh"].shape[1]

    def linear(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def netz(self, name, x, schichten):
        """Folge aus `schichten` SiLU-Schichten und einer linearen Ausgabe; die Gewichtsnamen sind name.0, name.2, ..."""
        for i in range(schichten):
            x = silu(self.linear(f"{name}.{2 * i}", x))
        return self.linear(f"{name}.{2 * schichten}", x)

    def kodiere(self, obs):
        return self.netz("welt.kod", obs, 2)

    def kern(self, h, z, a_eins):
        """Ein GRU-Schritt: neues Gedächtnis aus altem Gedächtnis, Zustand z und Aktion (als 0/1-Vektor)."""
        x = silu(self.linear("welt.ein.0", np.concatenate([z, a_eins], 1)))
        ein = x @ self.w["welt.gru.weight_ih"].T + self.w["welt.gru.bias_ih"]
        verb = h @ self.w["welt.gru.weight_hh"].T + self.w["welt.gru.bias_hh"]
        ir, iz, i_n = np.split(ein, 3, axis=1)
        hr, hz, h_n = np.split(verb, 3, axis=1)
        r, z_tor = sigmoid(ir + hr), sigmoid(iz + hz)
        neu = np.tanh(i_n + r * h_n)
        return (1 - z_tor) * neu + z_tor * h

    def verteilung(self, logits):
        """Klassenwahrscheinlichkeiten (N, 8, 8) mit 1 % Gleichverteilung beigemischt."""
        return 0.99 * softmax(logits.reshape(-1, ZV, ZK)) + 0.01 / ZK

    def nachher(self, h, obs):
        return self.verteilung(self.netz("welt.post", np.concatenate([h, self.kodiere(obs)], 1), 1))

    def vorher(self, h):
        return self.verteilung(self.netz("welt.prior", h, 1))

    def ziehe(self, p, u):
        """p (N, 8, 8), u (N*8,) gleichverteilt: je Variable eine Klasse; Ergebnis (N, 64) mit 0/1."""
        c = np.cumsum(p.reshape(-1, ZK), axis=1)
        idx = np.minimum((c < u[:, None] * c[:, -1:]).sum(1), ZK - 1)
        eins = np.zeros((len(idx), ZK), np.float32)
        eins[np.arange(len(idx)), idx] = 1.0
        return eins.reshape(len(p), ZV * ZK)

    def beobachtung_aus_zustand(self, h, z):
        return self.netz("welt.dek", np.concatenate([h, z], 1), 2)

    def belohnung_aus_zustand(self, h, z):
        logits = self.netz("welt.bel", np.concatenate([h, z], 1), 2)
        return symexp(softmax(logits) @ BINS)

    def politik(self, h, z):
        return self.netz("pi", np.concatenate([h, z], 1), 2)


def zufallszahlen(seed: int, n: int, zaehler: int, strom: int = R.STROM_POLITIK):
    """n*8 gleichverteilte Zahlen für die Ziehungen eines Schritts (Lauf = Umgebung, Zähler = Schritt*8 + Variable)."""
    lauf = np.repeat(np.arange(n), ZV)
    z = zaehler * ZV + np.tile(np.arange(ZV), n)
    return R.uniform(seed, strom, lauf, z)


class Fahrer:
    """Politik im echten Pendel: führt Gedächtnis h und Zustand z selbst fort. Gierig: die wahrscheinlichste Aktion."""

    def __init__(self, dreamer: Dreamer, seed: int = 0):
        self.d, self.seed = dreamer, seed

    def start(self, n):
        self.h = np.zeros((n, self.d.hd), np.float32)
        self.z = np.zeros((n, ZV * ZK), np.float32)
        self.a = np.zeros((n, W.N_AKT), np.float32)
        self.k = 0

    def beobachte(self, obs):
        """Gedächtnis fortschreiben und den Zustand aus der echten Beobachtung ziehen (noch ohne Aktion)."""
        self.h = self.d.kern(self.h, self.z, self.a)
        self.z = self.d.ziehe(self.d.nachher(self.h, obs), zufallszahlen(self.seed, len(obs), self.k))
        self.k += 1

    def waehle(self):
        a = self.d.politik(self.h, self.z).argmax(1)
        self.a = np.eye(W.N_AKT, dtype=np.float32)[a]
        return a

    def akt(self, obs):
        self.beobachte(obs)
        return self.waehle()


def traeume(dreamer: Dreamer, h, z, schritte: int, seed: int = 0, aktionen=None):
    """Ab dem Zustand (h, z) ohne Beobachtungen weiterrechnen.

    aktionen: (schritte, n) oder None; bei None wählt die Politik aus dem geträumten Zustand. Gibt dict mit
    beobachtung (schritte+1, n, 3), winkel (schritte+1, n), aktion (schritte, n) und belohnung (schritte, n) zurück."""
    n = len(h)
    obs = np.empty((schritte + 1, n, 3), np.float32)
    akt = np.empty((schritte, n), np.int64)
    bel = np.empty((schritte, n), np.float32)
    obs[0] = dreamer.beobachtung_aus_zustand(h, z)
    for t in range(schritte):
        a = dreamer.politik(h, z).argmax(1) if aktionen is None else np.asarray(aktionen[t])
        akt[t] = a
        h = dreamer.kern(h, z, np.eye(W.N_AKT, dtype=np.float32)[a])
        z = dreamer.ziehe(dreamer.vorher(h), zufallszahlen(seed, n, t, R.STROM_SUCHE))
        obs[t + 1] = dreamer.beobachtung_aus_zustand(h, z)
        bel[t] = dreamer.belohnung_aus_zustand(h, z)
    return {"beobachtung": obs, "winkel": np.arctan2(obs[:, :, 1], obs[:, :, 0]), "aktion": akt, "belohnung": bel}


def traum_und_wahrheit(dreamer: Dreamer, theta0, omega0, schritte: int, vorlauf: int = 5, seed: int = 0, beginn: int | None = None):
    """Erst echte Schritte, dann träumen; die im Traum gewählten Züge laufen in der wahren Welt mit.

    beginn:  nach so vielen echten Schritten (gesteuert von der Politik mit vollem Gedächtnis) beginnt der Traum; None heißt beginn = vorlauf.
    vorlauf: so viele echte Schritte vor dem Traumbeginn sieht das Gedächtnis. Ist vorlauf kleiner als beginn, startet es leer und bekommt nur die
             letzten `vorlauf` Schritte (Beobachtungen und ausgeführte Züge). Die Bahn bis zum Traumbeginn ist dieselbe wie bei vollem Gedächtnis.

    Gibt dict mit winkel_wahr und winkel_traum (schritte+1, n) ab dem Traumbeginn, aktion (schritte, n) und dem Winkelfehler."""
    n = len(theta0)
    beginn = vorlauf if beginn is None else beginn
    if not 0 <= vorlauf <= beginn:
        raise ValueError("vorlauf muss zwischen 0 und beginn liegen")
    fahrer = Fahrer(dreamer, seed)
    fahrer.start(n)
    theta, omega = np.array(theta0, float), np.array(omega0, float)
    beobachtungen, zuege = [], []
    for _ in range(beginn):
        beobachtungen.append(W.beobachtung(theta, omega))
        zuege.append(fahrer.akt(beobachtungen[-1]))
        theta, omega = W.naechster(theta, omega, W.MOMENTE[zuege[-1]])
    beobachtungen.append(W.beobachtung(theta, omega))
    if vorlauf < beginn:                                                # Gedächtnis neu, nur die letzten Schritte
        fahrer.start(n)
        fahrer.k = beginn - vorlauf                                     # dieselben Zufallszahlen je Schritt wie bei vollem Gedächtnis
        for t in range(beginn - vorlauf, beginn):
            fahrer.beobachte(beobachtungen[t])
            fahrer.a = np.eye(W.N_AKT, dtype=np.float32)[zuege[t]]
    fahrer.beobachte(beobachtungen[beginn])                             # Zustand zum Traumbeginn
    traum = traeume(dreamer, fahrer.h, fahrer.z, schritte, seed)
    wahr = np.empty((schritte + 1, n))
    wahr[0] = theta
    for t in range(schritte):
        theta, omega = W.naechster(theta, omega, W.MOMENTE[traum["aktion"][t]])
        wahr[t + 1] = theta
    fehler = np.abs(W.winkel(traum["winkel"] - wahr))
    return {"winkel_wahr": wahr, "winkel_traum": traum["winkel"], "aktion": traum["aktion"], "fehler": fehler,
            "belohnung_traum": traum["belohnung"]}


GEWICHT_TEILE = ("welt.ein", "welt.gru", "welt.kod", "welt.post", "pi.")


def anzahl_gewichte(gewichte: dict, nur_fahren: bool = True) -> int:
    """Zahl der Gewichte; nur_fahren: ohne die Teile, die nur beim Träumen und Lernen gebraucht werden."""
    return int(sum(v.size for k, v in gewichte.items() if not nur_fahren or k.startswith(GEWICHT_TEILE)))
