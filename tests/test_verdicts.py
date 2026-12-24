"""Verdikte als reine Funktionen: jede Verzweigung an gesetzten Werten, mit den Zahlen im Text."""

import drp_evaluation as ev


def test_zahlformate():
    assert ev.komma(-1.25, 2) == "−1,25"
    assert ev.ganz(3584) == "3.584"
    assert ev.prozent(0.834, 1) == "83,4 %"
    assert ev.schritte_text(None) == "nicht erreicht"
    assert ev.dauer_text(45) == "45 s" and ev.dauer_text(660) == "11,0 min"


def test_kern_weniger_als_ppo_aber_nicht_sac():
    art, text = ev.verdict_kern(1600, 1000, 4000, 600, 40, 30)
    assert art == "info"
    assert "im Median 1.600 echte Schritte" in text and "weniger als PPO (4.000)" in text
    assert "nicht weniger als SAC (1.000)" in text and "10,0 min" in text and "40 s" in text


def test_kern_etwa_so_viele_wie_sac():
    art, text = ev.verdict_kern(1252, 1250, 4608, 600, 40, 30)
    assert art == "info" and "etwa so viele wie SAC (1.250)" in text
    assert "etwa so viele" in ev.verdict_kern(1000, 1250, 4608, 600, 40, 30)[1]      # ein Raster darunter
    assert "etwa so viele" not in ev.verdict_kern(1600, 1250, 4608, 600, 40, 30)[1]


def test_kern_weniger_als_beide():
    art, text = ev.verdict_kern(500, 1000, 4000, 600, 40, 30)
    assert art == "success" and "als SAC (1.000)" in text


def test_kern_nicht_weniger():
    art, text = ev.verdict_kern(5000, 1000, 4000, 600, 40, 30)
    assert art == "warning" and "nicht weniger als PPO" in text


def test_kern_nicht_erreicht():
    art, text = ev.verdict_kern(None, 1000, 4000, 600, 40, 30)
    assert art == "warning" and "nicht" in text
    assert ev.verdict_kern(500, None, None, 600, 40, 30)[0] == "success"


def test_traum_haelt_oder_laeuft_weg():
    art, text = ev.verdict_traum(0.05, 40.0, 15, 3000, (30.0, 35.0))
    assert art == "success" and "länger als die 15" in text and "auch bei späterem Beginn" in text
    assert "0,05 rad" in text and "ab Schritt 40" in text and "Träume ab Schritt 5" in text and "ab Schritt 30 bis 35" in text
    art, text = ev.verdict_traum(0.2, 19.0, 15, 3000, (14.0, 14.5))
    assert art == "info" and "Nur am Anfang der Episode" in text and "ab Schritt 14 bis 15" in text
    assert ev.verdict_traum(0.2, 19.0, 15, 3000, (15.0, 15.0))[0] == "info"      # genau am Traumhorizont reicht nicht
    art, text = ev.verdict_traum(0.6, 8.0, 15, 500, (2.0, 2.0))
    assert art == "warning" and "ab Schritt 8" in text and "nach 500 echten" in text and "dann im Median ab Schritt 2." in text
    assert "erst nach mehr als 50 Schritten" in ev.verdict_traum(0.05, 51.0, 50, 3000, (20.0, 20.0))[1]
    assert ev.verdict_traum(0.1, 15.0, 15, 3000, (20.0, 20.0))[0] == "warning"          # genau am Traumhorizont reicht nicht


def test_stand():
    art, text = ev.verdict_stand(1.0, 3000, 2, 1500)
    assert art == "success" and "Zufalls-Seed 2" in text and "3.000 echten Schritten" in text and "100 %" in text
    art, text = ev.verdict_stand(0.9, 1000, 1, 1500)
    assert art == "success" and "früher dran" in text
    assert ev.verdict_stand(0.5, 1000, 1, 1500)[0] == "warning"
    assert "Von keinem Teststart" in ev.verdict_stand(0.0, 500, 1, None)[1]
    assert ev.verdict_stand(0.8, 2000, 1, None)[0] == "success"
