#!/bin/bash
# Feinmodell 512 wie 029/030, jetzt mit 225 von Claude korrigierten Lernfotos (daten: lernfotos/, 4× zusätzlich) und 199 Prüffotos.
# Kosten etwa 1 $ Runpod-Guthaben. Ergebnis: Branch modell-flaechen-<zeit>.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q; git log --oneline -1
grep -q hand_x ml/server/train_fein.py || { echo "FEHLER: train_fein.py ohne hand_x, Training nicht gestartet"; exit 1; }
MAXH=3 MAX_MIN=110 SKRIPT=train_fein.py FEIN="ep=12,bs=16,lr=0.001,hand_x=4" bash /root/hausprobe/ml/server/gpu_train.sh
