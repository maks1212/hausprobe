#!/bin/bash
# Wie 031 (dort fehlte v9: models/ enthält seit v10 das Feinmodell). Feinmodell mit 225 Lernfotos von Hand, 4× zusätzlich.
# Kosten etwa 1 $ Runpod-Guthaben. Ergebnis: Branch modell-flaechen-<zeit>.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q; git log --oneline -1
grep -q hand_x ml/server/train_fein.py && [ -f ml/start/hausprobe_flaechen_v9.onnx ] || { echo "FEHLER: train_fein.py ohne hand_x, Training nicht gestartet"; exit 1; }
MAXH=3 MAX_MIN=110 SKRIPT=train_fein.py FEIN="ep=12,bs=16,lr=0.001,hand_x=4" bash /root/hausprobe/ml/server/gpu_train.sh
