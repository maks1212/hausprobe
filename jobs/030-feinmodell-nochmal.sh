#!/bin/bash
# Wie 029. Dort war der Runpod-Schlüssel ungültig ("Unauthorized"). Wartet bis zu 48 h, bis ein gültiger Schlüssel
# in ~/.runpod/config.toml steht (alle 10 min prüfen), und trainiert dann.
export PATH="/usr/local/bin:/root/runpod-venv/bin:$PATH"
for k in $(seq 1 288); do
  out="$(timeout 120 runpod pod list --json 2>&1)"
  printf '%s' "$out" | python3 -c 'import sys,json;json.load(sys.stdin)' 2>/dev/null && break
  [ "$k" = 1 ] && echo "$(date '+%F %T') Runpod-Schlüssel noch ungültig, warte auf neuen Schlüssel"
  [ "$k" = 288 ] && { echo "FEHLER: nach 48 h noch kein gültiger Runpod-Schlüssel"; exit 1; }
  sleep 600
done
echo "$(date '+%F %T') Runpod-Schlüssel gültig, Training startet"
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q; git log --oneline -1
MAXH=3 MAX_MIN=110 SKRIPT=train_fein.py FEIN="ep=12,bs=16,lr=0.001" bash /root/hausprobe/ml/server/gpu_train.sh
