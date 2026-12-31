#!/bin/bash
# Feinmodell 512 (train_fein.py): v9 bleibt fest, ein kleines Modell schärft die Flächen auf 512 × 512 nach dem Foto.
# Kosten etwa 2-3 $ Runpod-Guthaben. Ergebnis: Branch modell-flaechen-<zeit> mit hausprobe_fein.onnx, bericht.txt, vergleich.jpg.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q; git log --oneline -1
[ -f ml/server/train_fein.py ] || { echo "FEHLER: train_fein.py fehlt, Training nicht gestartet"; exit 1; }
MAXH=3 MAX_MIN=110 SKRIPT=train_fein.py FEIN="ep=12,bs=16,lr=0.001" bash /root/hausprobe/ml/server/gpu_train.sh
