"""Trainiert den kleinen Dreamer (PyTorch, nur CPU) am Pendel und speichert je Zwischenstand die Gewichte.

Gelernt wird in derselben Welt wie in der App (drp_welt, Starts aus SplitMix64); die Zufallszahlen beim Lernen kommen von PyTorch. Ausgewertet
wird mit dem numpy-Nachbau (drp_netze.Fahrer, Ziehungen aus SplitMix64, gierige Aktion) auf den 100 Teststarts der Messung.

Aufbau nach DreamerV3 (Hafner u. a., arXiv 2301.04104), stark verkleinert: verborgener Zustand aus Gedächtnis (GRU) und 8 x 8 Klassen, Verluste
für Beobachtung, Belohnung und KL mit freien Bits bei 1 nat, Actor-Critic in gedachten Verläufen mit Horizont 15. Abweichungen von der Arbeit:
winzige Netze, Belohnung und Wert als Verteilung über symlog-Stützstellen ohne Wertverlust auf gespeicherten Verläufen, Fehler der Beobachtung
mal 100, kein Fortsetzungs-Kopf (die Welt hat keinen Endzustand). Einstellungen aus der Vorarbeit (tools/abstimmung_vorarbeit.txt).

Aufruf:  python tools/dreamer_train.py SEED ORDNER [MINDEST_SCHRITTE MAXIMUM]"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import drp_netze as D  # noqa: E402
import drp_welt as W  # noqa: E402

torch.set_num_threads(1)

CFG = dict(n_umg=4, ups=2.0, batch=16, laenge=16, hor=15, hd=64, br=64, zv=8, zk=8, lr_w=4e-3, lr_pi=1e-3, lr_v=3e-3, gamma=0.98,
           ent=1e-3, rekon=100.0, vorlauf=500, vortraining=100, traum=64, kurve=3000, maximum=6000)
RUNDE, SCHWELLE = 250, 0.8
STAENDE = (500, 750, 1000, 1250, 1500, 2000, 3000)          # Zwischenstände, deren Gewichte gespeichert werden

BINS = torch.linspace(-10.0, 10.0, 101)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def lese(logits):
    return symexp(logits.softmax(-1) @ BINS)


def zweiheiss(logits, ziel):
    """Kreuzentropie gegen die auf zwei Stützstellen verteilte symlog-Zielzahl."""
    x = (symlog(ziel).clamp(-10, 10) + 10) * 5.0
    u = x.floor().clamp(0, 99).long()
    ob = x - u
    lp = logits.log_softmax(-1)
    return -((1 - ob) * lp.gather(-1, u[..., None])[..., 0] + ob * lp.gather(-1, (u + 1)[..., None])[..., 0])


def mlp(ein, aus, br, schichten=1, null=False):
    teile = [nn.Linear(ein, br), nn.SiLU()]
    for _ in range(schichten - 1):
        teile += [nn.Linear(br, br), nn.SiLU()]
    letzte = nn.Linear(br, aus)
    if null:
        with torch.no_grad():
            letzte.weight *= 0
            letzte.bias *= 0
    return nn.Sequential(*teile, letzte)


class Welt(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.zv, self.zk, self.hd = c["zv"], c["zk"], c["hd"]
        br, zz = c["br"], c["zv"] * c["zk"]
        self.kod = mlp(W.D_OBS, br, br, 2)
        self.ein = nn.Sequential(nn.Linear(zz + W.N_AKT, br), nn.SiLU())
        self.gru = nn.GRUCell(br, self.hd)
        self.post = mlp(self.hd + br, zz, br)
        self.prior = mlp(self.hd, zz, br)
        s = self.hd + zz
        self.dek = mlp(s, W.D_OBS, br, 2)
        self.bel = mlp(s, len(BINS), br, 2, null=True)

    def verteilung(self, logits):
        return 0.99 * logits.reshape(-1, self.zv, self.zk).softmax(2) + 0.01 / self.zk

    def ziehe(self, p, gen=None):
        c = p.detach().reshape(-1, self.zk).cumsum(1)
        u = torch.rand(c.shape[0], 1, generator=gen) * c[:, -1:]
        idx = (c < u).sum(1, keepdim=True).clamp(max=self.zk - 1)
        eins = torch.zeros(idx.shape[0], self.zk).scatter_(1, idx, 1.0).reshape(p.shape)
        return (eins + p - p.detach()).reshape(p.shape[0], -1)

    def kern(self, h, z, a):
        return self.gru(self.ein(torch.cat([z, a], 1)), h)


class Sammler:
    """Fährt beim Datensammeln im echten Pendel (gezogene Aktion) und führt Gedächtnis und Zustand fort."""

    def __init__(self, welt, pi, seed):
        self.w, self.pi = welt, pi
        self.gen = torch.Generator().manual_seed(seed)

    def start(self, n):
        self.h = torch.zeros(n, self.w.hd)
        self.z = torch.zeros(n, self.w.zv * self.w.zk)
        self.a = torch.zeros(n, W.N_AKT)

    def akt(self, obs):
        with torch.no_grad():
            self.h = self.w.kern(self.h, self.z, self.a)
            p = self.w.verteilung(self.w.post(torch.cat([self.h, self.w.kod(torch.from_numpy(obs))], 1)))
            self.z = self.w.ziehe(p, self.gen)
            a = torch.multinomial(self.pi(torch.cat([self.h, self.z], 1)).softmax(1), 1, generator=self.gen)[:, 0]
            self.a = Fn.one_hot(a, W.N_AKT).float()
            return a.numpy()

    def merke(self, a, ende):
        self.a = Fn.one_hot(torch.from_numpy(a), W.N_AKT).float()
        m = torch.from_numpy(~ende)[:, None].float()
        self.h, self.z, self.a = self.h * m, self.z * m, self.a * m


class Speicher:
    """Je Umgebung eine Folge: Beobachtung, Aktion davor, Belohnung beim Ankommen, erster Schritt."""

    def __init__(self, n, cap, gen):
        self.o = np.zeros((n, cap, W.D_OBS), np.float32)
        self.a = np.zeros((n, cap, W.N_AKT), np.float32)
        self.r = np.zeros((n, cap), np.float32)
        self.erst = np.zeros((n, cap), np.float32)
        self.len = np.zeros(n, np.int64)
        self.gen = gen

    def dazu(self, i, o, a, r, erst):
        t = self.len[i]
        self.o[i, t], self.r[i, t], self.erst[i, t] = o, r, erst
        if a >= 0:
            self.a[i, t, a] = 1
        self.len[i] += 1

    def zug(self, batch, laenge):
        n = torch.randint(0, len(self.len), (batch,), generator=self.gen).numpy()
        t = (torch.rand(batch, generator=self.gen, dtype=torch.float64).numpy() * (self.len[n] - laenge + 1)).astype(np.int64)
        idx = t[:, None] + np.arange(laenge)

        def hol(x):
            return torch.from_numpy(x[n[:, None], idx])

        return hol(self.o), hol(self.a), hol(self.r), hol(self.erst)


def gewichte_numpy(welt: Welt, pi: nn.Module) -> dict:
    d = {f"welt.{k}": v.detach().numpy().astype(np.float32).copy() for k, v in welt.state_dict().items()}
    d.update({f"pi.{k}": v.detach().numpy().astype(np.float32).copy() for k, v in pi.state_dict().items()})
    return d


def lauf(seed: int, c: dict = CFG, melde=None) -> tuple:
    """Gibt (Auswertungspunkte, {stand: gewichte}, welt, pi) zurück."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 7)
    n, BATCH, L, HOR, gamma = c["n_umg"], c["batch"], c["laenge"], c["hor"], c["gamma"]
    welt_e = W.Pendel(n, seed)
    w = Welt(c)
    zz = c["zv"] * c["zk"]
    s = c["hd"] + zz
    pi = mlp(s, W.N_AKT, c["br"], 2, null=True)
    v = mlp(s, len(BINS), c["br"], 2, null=True)
    v_ema = mlp(s, len(BINS), c["br"], 2, null=True)
    v_ema.load_state_dict(v.state_dict())
    opt_w = torch.optim.Adam(w.parameters(), c["lr_w"], eps=1e-8, fused=True)
    opt_pi = torch.optim.Adam(pi.parameters(), c["lr_pi"], eps=1e-5, fused=True)
    opt_v = torch.optim.Adam(v.parameters(), c["lr_v"], eps=1e-5, fused=True)
    sp = Speicher(n, c["maximum"] // n + c["maximum"] // (n * W.T_EP) + 200, gen)
    obs = welt_e.beob()
    for i in range(n):
        sp.dazu(i, obs[i], -1, 0.0, 1.0)
    fahrer = Sammler(w, pi, seed + 100)
    fahrer.start(n)
    spanne = None
    schritte, nup, schuld = 0, 0, 0.0
    naechste, erreicht = RUNDE, False
    punkte, staende = [], {}
    while True:
        a = fahrer.akt(obs)
        if schritte < c["vorlauf"]:
            a = torch.randint(0, W.N_AKT, (n,), generator=gen).numpy()
        obs, r, ende, letzte = welt_e.schritt(a)
        for i in range(n):
            if ende[i]:
                sp.dazu(i, letzte[i], a[i], r[i], 0.0)
                sp.dazu(i, obs[i], -1, 0.0, 1.0)
            else:
                sp.dazu(i, obs[i], a[i], r[i], 0.0)
        fahrer.merke(a, ende)
        schritte += n
        if schritte >= c["vorlauf"]:
            schuld += n * c["ups"]
            if nup == 0:
                schuld += c["vortraining"]
        while schuld >= 1:
            schuld -= 1
            nup += 1
            O, A, R, E = sp.zug(BATCH, L)
            # ---- Weltmodell
            enc = w.kod(O.reshape(-1, W.D_OBS)).reshape(BATCH, L, -1)
            h, z = torch.zeros(BATCH, c["hd"]), torch.zeros(BATCH, zz)
            H, Z, QS = [], [], []
            for t in range(L):
                m = 1 - E[:, t, None]
                h = w.kern(h * m, z * m, A[:, t] * m)
                q = w.verteilung(w.post(torch.cat([h, enc[:, t]], 1)))
                z = w.ziehe(q)
                H.append(h)
                Z.append(z)
                QS.append(q)
            H, Z, Q = torch.stack(H, 1), torch.stack(Z, 1), torch.stack(QS, 1)
            S = torch.cat([H, Z], 2).reshape(BATCH * L, -1)
            P = w.verteilung(w.prior(H.reshape(BATCH * L, -1)))
            Q = Q.reshape(BATCH * L, c["zv"], c["zk"])
            lP, lQ = P.log(), Q.log()
            dyn = (Q.detach() * (lQ.detach() - lP)).sum((1, 2))
            dar = (Q * (lQ - lP.detach())).sum((1, 2))
            rek = ((w.dek(S) - O.reshape(-1, W.D_OBS)) ** 2).sum(1)
            bel = zweiheiss(w.bel(S), R.reshape(-1)) * (1 - E.reshape(-1))
            verlust = (c["rekon"] * rek + bel + dyn.clamp(min=1.0) + 0.1 * dar.clamp(min=1.0)).mean()
            opt_w.zero_grad()
            verlust.backward()
            nn.utils.clip_grad_norm_(w.parameters(), 100.0)
            opt_w.step()
            # ---- Träumen
            with torch.no_grad():
                s0 = S.detach()[:: max(1, BATCH * L // c["traum"])]  # so viele Zustände als Traumbeginn
                h, z = s0[:, : c["hd"]], s0[:, c["hd"] :]
                zust, akte = [s0], []
                for t in range(HOR):
                    ak = torch.multinomial(pi(zust[-1]).softmax(1) * 0.99 + 0.01 / W.N_AKT, 1)[:, 0]
                    h = w.kern(h, z, Fn.one_hot(ak, W.N_AKT).float())
                    z = w.ziehe(w.verteilung(w.prior(h)))
                    zust.append(torch.cat([h, z], 1))
                    akte.append(ak)
                X = torch.stack(zust)                      # [HOR+1, N, s]
                AK = torch.stack(akte)                     # [HOR, N]
                rw = lese(w.bel(X[1:]))
                Wt = lese(v(X))
                ret = Wt[-1]
                RET = [None] * HOR
                for t in reversed(range(HOR)):
                    ret = rw[t] + gamma * (0.05 * Wt[t + 1] + 0.95 * ret)
                    RET[t] = ret
                RET = torch.stack(RET)
                q5, q95 = torch.quantile(RET, torch.tensor([0.05, 0.95]))
                neu = float(q95 - q5)
                spanne = neu if spanne is None else 0.98 * spanne + 0.02 * neu
                adv = (RET - Wt[:-1]) / max(1.0, spanne)
                ema = lese(v_ema(X[:-1]))
            p = pi(X[:-1]).softmax(2) * 0.99 + 0.01 / W.N_AKT
            lp = p.log()
            v_pi = -(adv * lp.gather(2, AK[..., None])[..., 0] - c["ent"] * (p * lp).sum(2)).mean()
            opt_pi.zero_grad()
            v_pi.backward()
            nn.utils.clip_grad_norm_(pi.parameters(), 100.0)
            opt_pi.step()
            lv = v(X[:-1])
            v_v = (zweiheiss(lv, RET) + zweiheiss(lv, ema)).mean()
            opt_v.zero_grad()
            v_v.backward()
            nn.utils.clip_grad_norm_(v.parameters(), 100.0)
            opt_v.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(v_ema.parameters()), list(v.parameters()), 0.02)
        if schritte >= naechste:
            stand = (schritte // RUNDE) * RUNDE
            naechste = (schritte // RUNDE + 1) * RUNDE
            g = gewichte_numpy(w, pi)
            erfolg, r_mittel, _ = W.auswerten(D.Fahrer(D.Dreamer(g), seed))
            punkt = {"schritte": int(schritte), "stand": int(stand), "erfolg": erfolg, "belohnung": round(r_mittel, 2),
                     "lernschritte": int(nup)}
            punkte.append(punkt)
            if stand in STAENDE:
                staende[stand] = g
            erreicht = erreicht or erfolg >= SCHWELLE
            if melde is not None:
                melde(punkt)
            if (schritte >= c["kurve"] and erreicht) or schritte >= c["maximum"]:
                break
    return punkte, staende, w, pi


def referenz(welt: Welt, pi: nn.Module, zahl: int = 6) -> dict:
    """Ausgaben aller Teile in PyTorch zu festen Eingaben: daran wird der numpy-Nachbau im Test geprüft."""
    g = torch.Generator().manual_seed(1234)
    obs = torch.rand(zahl, 3, generator=g) * 2 - 1
    h = torch.rand(zahl, welt.hd, generator=g) * 2 - 1
    z = Fn.one_hot(torch.randint(0, 8, (zahl, 8), generator=g), 8).float().reshape(zahl, 64)
    a = Fn.one_hot(torch.randint(0, 3, (zahl,), generator=g), 3).float()
    with torch.no_grad():
        kod = welt.kod(obs)
        aus = {"obs": obs, "h": h, "z": z, "a": a, "kod": kod, "kern": welt.kern(h, z, a),
               "nachher": welt.verteilung(welt.post(torch.cat([h, kod], 1))), "vorher": welt.verteilung(welt.prior(h)),
               "dek": welt.dek(torch.cat([h, z], 1)), "bel": lese(welt.bel(torch.cat([h, z], 1))), "pi": pi(torch.cat([h, z], 1))}
    return {k: v.numpy().astype(np.float32) for k, v in aus.items()}


if __name__ == "__main__":
    seed, ordner = int(sys.argv[1]), Path(sys.argv[2])
    cfg = dict(CFG)
    if len(sys.argv) > 4:
        cfg["kurve"], cfg["maximum"] = int(sys.argv[3]), int(sys.argv[4])
    t = time.time()

    def melde(p):
        print(f"Seed {seed} Schritte {p['schritte']}: Erfolg {p['erfolg']:.2f}, Belohnung {p['belohnung']:.0f}, {time.time() - t:.0f} s",
              flush=True)

    punkte, staende, welt, pi = lauf(seed, cfg, melde)
    ordner.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ordner / f"gewichte_{seed}.npz",
                        **{f"n{st}_{k}": v for st, g in staende.items() for k, v in g.items()})
    if seed == 1:
        ref = referenz(welt, pi)
        g = gewichte_numpy(welt, pi)
        np.savez_compressed(ordner / "referenz.npz", **{f"ref_{k}": v for k, v in ref.items()}, **{f"w_{k}": v for k, v in g.items()})
    (ordner / f"lauf_{seed}.json").write_text(json.dumps({"seed": seed, "sekunden": round(time.time() - t, 1), "punkte": punkte}), encoding="utf-8")
    print(f"Seed {seed} fertig nach {time.time() - t:.0f} s", flush=True)
