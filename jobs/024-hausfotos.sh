#!/bin/bash
# Versuch auf der Runpod-Grafikkarte: Einstellung von v7, aber Fotos mit groß sichtbarem Haus und Dach öfter trainiert (haus=N).
# Neu im Bericht: Wertung auf diesen Hausfotos (näher an dem, was Nutzer in der App fotografieren). Beste Variante -> Branch modell-flaechen-<zeit>.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q && git log --oneline -1
MAXH=4 MAX_MIN=170 VARIANTEN="ch=192,tiefe=6,ep=60,flip=1,bs=16,lr=0.0015,haus=2;ch=192,tiefe=6,ep=60,flip=1,bs=16,lr=0.0015,haus=5" bash /root/hausprobe/ml/server/gpu_train.sh
