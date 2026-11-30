#!/usr/bin/env bash
# Läuft auf der gemieteten Runpod-Grafikkarte, gestartet von gpu_train.sh (Server).
# Trainiert wie run.sh, nur mit Grafikkarte und ohne Hochladen. Das Ergebnis holt der Server per scp ab.
set -euo pipefail
MAXH="${MAXH:-3}"
# Notbremse: Falls der Server die Grafikkarte nicht löscht (Absturz, Netz weg), löscht sie sich nach MAXH Stunden + 30 min selbst.
# Runpod gibt jedem Pod RUNPOD_POD_ID und einen eigenen Schlüssel für runpodctl mit (in der Umgebung von Prozess 1).
setsid nohup bash -c '
  while IFS= read -r l; do export "$l"; done < <(tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(POD_ID|API_KEY)=")
  sleep $(( '"$MAXH"' * 3600 + 1800 ))
  runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"' >/dev/null 2>&1 </dev/null &
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "Prozessoren: $(nproc)   Arbeitsspeicher: $(free -g | awk '/Mem:/{print $2}') GB"
cd "$(dirname "$0")/../.."
GPU=1 LEHRER=1 PUSH=0 W=/root/w bash ml/server/run.sh
