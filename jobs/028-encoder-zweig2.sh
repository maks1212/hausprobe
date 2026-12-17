#!/bin/bash
# Wie Auftrag 026, aber jetzt lernen die letzten 6 Encoder-Blöcke wirklich mit (in 026 waren sie versehentlich eingefroren).
# Markierungen: Lehrer 1. Kosten etwa 2-3 $ Runpod-Guthaben. Ergebnis: Branch modell-flaechen-<zeit> mit hausprobe_zweig.onnx und bericht.txt.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q; git log --oneline -1
grep -q 'for p in br.parameters():p.requires_grad=True' ml/server/train_zweig.py || { echo "FEHLER: Korrektur fehlt, Training nicht gestartet"; exit 1; }
MAXH=4 MAX_MIN=150 SKRIPT=train_zweig.py ZWEIG="n=6,ep=25,bs=16,lr=0.0002,hlr=0.0003,crop=60" bash /root/hausprobe/ml/server/gpu_train.sh
