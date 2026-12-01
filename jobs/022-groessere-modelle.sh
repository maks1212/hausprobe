#!/bin/bash
# Versuch auf der Runpod-Grafikkarte: größere/längere Modelle und gespiegelte Fotos. Beste Variante -> Branch modell-flaechen-<zeit>.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q && git log --oneline -1
MAXH=4 MAX_MIN=150 VARIANTEN="ch=96,ep=60,flip=1,bs=8;ch=192,tiefe=6,ep=60,flip=1,bs=16,lr=0.0015;ch=128,tiefe=4,ep=45,flip=1,bs=8" bash /root/hausprobe/ml/server/gpu_train.sh
