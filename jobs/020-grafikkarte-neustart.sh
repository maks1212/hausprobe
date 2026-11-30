#!/bin/bash
# Lauf 019 rechnet die Merkmale versehentlich auf dem Prozessor (zu langsam): Grafikkarte löschen, mit Korrektur neu starten.
export PATH="/usr/local/bin:$PATH"
for id in $(runpod pod list --name hausprobe-train --json | python3 -c 'import sys,json;[print(p["id"]) for p in json.load(sys.stdin)]'); do echo "lösche $id"; runpod pod delete -y "$id"; done
for t in $(seq 60); do pgrep -f gpu_train.sh >/dev/null || break; sleep 10; done
pkill -f gpu_train.sh; sleep 5
cd /root/hausprobe && git switch -q main && timeout 120 git pull -q && git log --oneline -1
bash /root/hausprobe/ml/server/gpu_train.sh
