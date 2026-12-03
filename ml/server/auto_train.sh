#!/bin/bash
# Autopilot (nachts per cron): neu trainieren, sobald genug neue vom Lehrer markierte Fotos da sind.
# Ergebnis wie bei jedem Training: Branch modell-flaechen-<zeit> mit bericht.txt. Übernommen in die App wird es
# erst nach Prüfung (Vergleich mit dem bisherigen Modell auf denselben Prüffotos, Sichtprüfung an Testhäusern).
# Alles in { } gelesen, bevor es läuft: git pull ersetzt diese Datei sonst mitten im Lauf (so lief am 2.12. noch die alte Einstellung).
{
set -uo pipefail
mkdir -p /root/auftraege/results; exec >>/root/auftraege/results/autopilot.log 2>&1   # der Briefkasten lädt das Protokoll hoch
echo "== $(date '+%F %T') Autopilot"
{ pgrep -f train_flaechen.py || pgrep -f gpu_train.sh; } >/dev/null && { echo "Training läuft schon"; exit 0; }
cd /root/hausprobe && git switch -q main 2>/dev/null; timeout 120 git pull -q || exit 0
timeout 300 git fetch -q origin "+refs/heads/lehrer-ergebnis:refs/remotes/origin/lehrer-ergebnis" || exit 0
n=$(git ls-tree -r --name-only refs/remotes/origin/lehrer-ergebnis | grep -c 'lehrer-paket-.*\.zip$')
alt=$(cat /root/.auto_train_pakete 2>/dev/null || echo 0)
echo "Lehrer-Pakete: $n (beim letzten Training $alt)"
[ "$n" -ge $((alt+3)) ] || [ "${1:-}" = "jetzt" ] || exit 0
# Zuerst auf der gemieteten Runpod-Grafikkarte (schnell, etwa 1 $). Abschalten: touch /root/.kein_gpu
if [ ! -e /root/.kein_gpu ] && [ -s /root/.runpod/config.toml ] && { command -v runpod || [ -x /root/runpod-venv/bin/runpod ]; } >/dev/null; then
  # Einstellung des Modells v8 (größerer Kopf, gespiegelte Fotos, Ausschnitte); auf dem Server selbst wäre das zu langsam.
  VARIANTEN="${VARIANTEN:-ch=192,tiefe=6,ep=40,flip=1,bs=16,lr=0.0015,kachel=1}" MAX_MIN="${MAX_MIN:-170}" MAXH=4 bash /root/hausprobe/ml/server/gpu_train.sh && { echo "$n" > /root/.auto_train_pakete; exit 0; }
  echo "Grafikkarte hat nicht geklappt, trainiere wie bisher auf dem Server"
fi
pkill -STOP -f mapillary_fetch.py && echo "Sammlung angehalten"
trap 'pkill -CONT -f mapillary_fetch.py && echo "Sammlung läuft weiter"' EXIT
LEHRER=1 bash /root/hausprobe/ml/server/run.sh && echo "$n" > /root/.auto_train_pakete
exit
}
