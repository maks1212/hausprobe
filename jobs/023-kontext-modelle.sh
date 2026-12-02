#!/bin/bash
# Versuch auf der Runpod-Grafikkarte: Kopf mit Bildzusammenhang (ppm = Pyramiden-Mittelwerte, att = Selbstaufmerksamkeit)
# und stärkerer Regularisierung, weil v7 stark überangepasst war (Verlust 0,23, Dach kaum besser). Beste Variante -> Branch modell-flaechen-<zeit>.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q && git log --oneline -1
MAXH=4 MAX_MIN=170 VARIANTEN="ch=128,tiefe=4,ep=45,flip=1,bs=8,ppm=1,att=1,drop=20;ch=192,tiefe=6,ep=60,flip=1,bs=16,lr=0.0015,ppm=1;ch=192,tiefe=6,ep=60,flip=1,bs=16,lr=0.0015,ppm=1,att=2,drop=20,wd=5" bash /root/hausprobe/ml/server/gpu_train.sh
