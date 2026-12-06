#!/bin/bash
# Wartet, bis der Lehrer Version 2 (GitHub-Workflow lehrer2) alle Pakete neu markiert hat (Branch lehrer2-ergebnis),
# dann Training wie Modell v8 (Kopf, Ausschnitte) mit diesen Markierungen auf der Runpod-Grafikkarte -> Branch modell-flaechen-<zeit>.
# Unsichere Dachflächen (255) zählen nicht. Bericht enthält "IoU Prüfsatz", sobald handkorrigierte Fotos auf "daten" liegen.
cd /root/hausprobe || exit 1
for t in $(seq 1 36); do
  timeout 300 git fetch -q origin "+refs/heads/lehrer2-ergebnis:refs/remotes/origin/lehrer2-ergebnis" 2>/dev/null
  n=$(git ls-tree -r --name-only refs/remotes/origin/lehrer2-ergebnis 2>/dev/null | grep -c 'lehrer-paket-.*\.zip$')
  echo "$(date '+%F %T') Lehrer-2-Pakete: $n"
  [ "$n" -ge 195 ] && break
  sleep 1800
done
[ "$n" -ge 195 ] || { echo "FEHLER: Lehrer 2 nach 18 h nicht fertig"; exit 1; }
git switch -q main && timeout 120 git pull -q && git log --oneline -1
LEHRER_BRANCH=lehrer2-ergebnis MAXH=4 MAX_MIN=170 VARIANTEN="ch=192,tiefe=6,ep=40,flip=1,bs=16,lr=0.0015,kachel=1" bash /root/hausprobe/ml/server/gpu_train.sh
