#!/bin/bash
# Versuch auf der Runpod-Grafikkarte: Encoder-Zweig nachtrainieren (ml/server/train_zweig.py). Die letzten 6 von 12 Encoder-Blöcken
# lernen als eigener Zweig für Häuser (Start = Modell v8), Antippen mit SAM bleibt unverändert. Fotos zufällig gespiegelt/ausgeschnitten.
# Ergebnis: Branch modell-flaechen-<zeit> mit hausprobe_zweig.onnx, bericht.txt, vergleich.jpg.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q && git log --oneline -1
MAXH=4 MAX_MIN=150 SKRIPT=train_zweig.py ZWEIG="n=6,ep=15,bs=16,lr=0.0001,hlr=0.0003,crop=50" bash /root/hausprobe/ml/server/gpu_train.sh
