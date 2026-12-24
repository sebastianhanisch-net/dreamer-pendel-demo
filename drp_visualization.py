"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import drp_constants as C
import drp_welt as W


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360, unten=-0.25):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=unten),
                      plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _stab(theta):
    """Endpunkt des Pendels: theta = 0 zeigt nach oben."""
    return float(np.sin(theta)), float(np.cos(theta))


def figur_pendel(theta, aktion, je: int = C.BILDER_JE, dt: float = W.DT):
    """Film des Pendels (im Browser abspielbar). Das Drehmoment steht als Zeichen am Lager: links, keins, rechts."""
    zeichen = {0: "◀ dreht links herum", 1: "kein Drehmoment", 2: "dreht rechts herum ▶"}
    stellen = list(range(0, len(theta), je))
    if stellen[-1] != len(theta) - 1:
        stellen.append(len(theta) - 1)

    def spuren(i):
        x, y = _stab(theta[i])
        a = aktion[min(i, len(aktion) - 1)]
        zeit = f"{i * dt:.1f}".replace(".", ",")
        return [go.Scatter(x=[0, x], y=[0, y], mode="lines", line=dict(color=C.COLOR_WAHR, width=6), hoverinfo="skip", showlegend=False),
                go.Scatter(x=[x], y=[y], mode="markers", marker=dict(size=26, color=C.COLOR_DREAMER), hoverinfo="skip", showlegend=False),
                go.Scatter(x=[0], y=[-1.35], mode="text", text=[f"Zeit {zeit} s · {zeichen[int(a)]}"], hoverinfo="skip", showlegend=False)]

    fig = go.Figure(data=spuren(0))
    fig.frames = [go.Frame(data=spuren(i), name=str(i)) for i in stellen]
    fig.add_shape(type="circle", x0=-1, x1=1, y0=-1, y1=1, line=dict(color="rgba(130,130,130,0.45)", dash="dot"))
    fig.add_shape(type="line", x0=0, x1=0, y0=1, y1=1.18, line=dict(color=C.COLOR_DREAMER, width=3))
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=0.0, y=1.12, xanchor="left",
                          buttons=[dict(label="▶ Abspielen", method="animate",
                                        args=[None, dict(frame=dict(duration=int(1000 * dt * je), redraw=False), fromcurrent=False,
                                                         transition=dict(duration=0))]),
                                   dict(label="⏸ Anhalten", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])])
    fig.update_xaxes(range=[-1.5, 1.5], visible=False)
    fig.update_yaxes(range=[-1.55, 1.35], visible=False, scaleanchor="x")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _winkel_linie(theta, start: int = 0, dt=W.DT):
    """Winkelverlauf auf [-pi, pi); an Sprüngen über ±pi wird die Linie unterbrochen."""
    w = W.winkel(np.asarray(theta, float))
    x = (np.arange(len(w)) + start) * dt
    ys, xs = [w[0]], [x[0]]
    for i in range(1, len(w)):
        if abs(w[i] - w[i - 1]) > np.pi:
            ys.append(None)
            xs.append((x[i] + x[i - 1]) / 2)
        ys.append(w[i])
        xs.append(x[i])
    return xs, ys


def _winkelachse(fig):
    fig.update_yaxes(title_text="Winkel (rad, 0 = oben)", range=[-3.35, 3.35], tickvals=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
                     ticktext=["−π", "−π/2", "0", "π/2", "π"])


def figur_winkel(theta):
    """Winkel über die Zeit mit dem Erfolgsband (|Winkel| < 0,3 in den Schritten 151 bis 200)."""
    fig = go.Figure()
    fig.add_shape(type="rect", x0=W.ERFOLG_AB * W.DT, x1=W.T_EP * W.DT, y0=-W.ERFOLG_WINKEL, y1=W.ERFOLG_WINKEL,
                  fillcolor=C.COLOR_BAND, line_width=0, layer="below")
    x, y = _winkel_linie(theta)
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=C.COLOR_DREAMER, width=2.5), name="Winkel"))
    _winkelachse(fig)
    fig.update_xaxes(title_text="Zeit (s)")
    fig.add_annotation(x=(W.ERFOLG_AB + W.T_EP) / 2 * W.DT, y=0.75, text="Erfolgsfenster", showarrow=False,
                       font=dict(color=C.COLOR_DREAMER))
    return _base(fig, 300)


def figur_traum(wahr, traum, traum_horizont: int = C.TRAUM_HORIZONT):
    """Winkel der wahren Welt gegen den im Traum vorhergesagten (dieselben Züge); Zeit 0 = Beginn des Traums."""
    fig = go.Figure()
    for theta, farbe, name, strich in ((wahr, C.COLOR_WAHR, "wahre Welt", "solid"), (traum, C.COLOR_TRAUM, "geträumt", "dash")):
        x, y = _winkel_linie(theta)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=farbe, width=2.5, dash=strich), name=name))
    if len(wahr) - 1 > traum_horizont:
        fig.add_vline(x=traum_horizont * W.DT, line=dict(color="gray", dash="dot", width=1))
        fig.add_annotation(x=traum_horizont * W.DT, y=3.1, text=f"so weit wird beim Lernen geträumt ({traum_horizont} Schritte)", showarrow=False,
                           xanchor="left", font=dict(size=11))
    _winkelachse(fig)
    fig.update_xaxes(title_text="Zeit seit Traumbeginn (s)")
    return _base(fig, 320)


def figur_horizont(kurven: dict, schwelle: float):
    """kurven {stand: Medianfehler je Schritt}."""
    fig = go.Figure()
    for stand, f in kurven.items():
        fig.add_trace(go.Scatter(x=list(range(len(f))), y=[max(float(v), 1e-3) for v in f], mode="lines",
                                 line=dict(color=C.FARBEN_STAENDE[stand], width=2), name=f"{stand}"))
    fig.add_hline(y=schwelle, line=dict(color="gray", dash="dot"))
    fig.add_vline(x=C.TRAUM_HORIZONT, line=dict(color="gray", dash="dot", width=1))
    fig.update_xaxes(title_text="geträumte Schritte")
    fig.update_yaxes(title_text="Winkelfehler (rad, Median)", type="log", tickvals=[0.001, 0.01, 0.03, 0.1, 0.3, 1, 3])
    fig.update_layout(legend_title_text="echte Schritte")
    return _base(fig, 420, unten=-0.45)


def figur_lernkurven(kurven: dict, einzeln: dict, x_max: int, stand: int):
    """kurven {art: (x, median)}; einzeln {art: (x, werte)} für den gewählten Zufalls-Seed; Linie beim gewählten Stand."""
    farben = {"dreamer": C.COLOR_DREAMER, "sac": C.COLOR_SAC, "ppo": C.COLOR_PPO}
    namen = {"dreamer": "Dreamer (im Traum geübt)", "sac": "SAC (ohne Modell)", "ppo": "PPO (ohne Modell)"}
    fig = go.Figure()
    for art, (x, med) in kurven.items():
        fig.add_trace(go.Scatter(x=list(x), y=list(med), mode="lines", line=dict(color=farben[art], width=3), name=f"{namen[art]}, Median"))
    for art, (x, w) in einzeln.items():
        fig.add_trace(go.Scatter(x=list(x), y=list(w), mode="lines+markers", line=dict(color=farben[art], width=1, dash="dot"),
                                 marker=dict(size=5), name=f"{namen[art]}, gewählter Seed"))
    fig.add_hline(y=0.8, line=dict(color="gray", dash="dash"))
    fig.add_vline(x=stand, line=dict(color=C.COLOR_DREAMER, dash="dot", width=1))
    fig.update_xaxes(title_text="echte Schritte (Logarithmus)", type="log", range=[np.log10(230), np.log10(x_max * 1.05)],
                     tickvals=[250, 500, 1000, 2000, 3000, 5000, 10000, 20000], ticktext=["250", "500", "1.000", "2.000", "3.000", "5.000", "10.000", "20.000"])
    fig.update_yaxes(title_text="Erfolgsquote", range=[-0.03, 1.05])
    return _base(fig, 420, -0.3)
