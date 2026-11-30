#!/bin/bash
# Zweiter Versuch: Training-Lauf auf der gemieteten Runpod-Grafikkarte (Test). Ergebnis: Branch modell-flaechen-<zeit>.
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q
echo "runpod: $(command -v runpod || ls /root/runpod-venv/bin/runpod)"
bash /root/hausprobe/ml/server/gpu_train.sh
