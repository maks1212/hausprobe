#!/bin/bash
# Versuch auf der Runpod-Grafikkarte: feinere Erkennung. Das Modell lernt zusätzlich auf 2×2 Ausschnitten der Fotos (kachel=1),
# damit die App später ganzes Foto + Ausschnitte mischen kann. Bericht: "Fein ... ganz" vs. "mit Kacheln". -> Branch modell-flaechen-<zeit>.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q && git log --oneline -1
MAXH=4 MAX_MIN=170 VARIANTEN="ch=192,tiefe=6,ep=40,flip=1,bs=16,lr=0.0015,kachel=1" bash /root/hausprobe/ml/server/gpu_train.sh
