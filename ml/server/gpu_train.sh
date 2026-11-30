#!/usr/bin/env bash
# Training auf einer stundenweise gemieteten Runpod-Grafikkarte. Läuft auf dem Server (aus auto_train.sh).
# Voraussetzung (einmalig): runpod-Anmeldung auf dem Server (runpod login), Guthaben im Runpod-Konto.
# Ablauf: Grafikkarte mieten -> dort Repo klonen und pod_train.sh -> Ergebnis per scp holen -> Grafikkarte löschen -> Branch hochladen.
# Sicherungen: Grafikkarte wird immer gelöscht (trap), Training höchstens MAXH Stunden, Reste früherer Läufe werden zuerst gelöscht,
# und auf der Grafikkarte selbst läuft eine Notbremse (siehe pod_train.sh).
set -uo pipefail
export PATH="/usr/local/bin:/root/runpod-venv/bin:$PATH"
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
NAME=hausprobe-train; MAXH="${MAXH:-3}"; KEY="$HOME/.ssh/hausprobe_runpod"
GPUS="${GPUS:-4090 3090 a5000 l4 a40}"
# Runpod-Abbilder mit PyTorch und CUDA, das erste vorhandene wird genommen.
IMAGES="${IMAGES:-runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404 runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04 runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04}"
RP() { timeout 120 runpod "$@"; }
command -v runpod >/dev/null || { echo "FEHLER: runpod nicht installiert"; exit 2; }
echo "== $(date '+%F %T') Grafikkarte mieten"

# Reste früherer Läufe löschen (z. B. wenn der Server mitten im Training neu gestartet wurde).
for id in $(RP pod list --name "$NAME" --json | python3 -c 'import sys,json;[print(p["id"]) for p in json.load(sys.stdin)]'); do
  echo "Alte Grafikkarte $id löschen"; RP pod delete -y "$id"
done

# Eigener SSH-Schlüssel nur für Runpod, einmalig im Konto hinterlegen.
mkdir -p "$HOME/.ssh"; chmod 700 "$HOME/.ssh"
[ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N '' -f "$KEY" -C hausprobe-server
if [ ! -e "$KEY.runpod" ]; then RP ssh add --key-file "$KEY.pub" && touch "$KEY.runpod" || { echo "FEHLER: SSH-Schlüssel konnte nicht hinterlegt werden"; exit 1; }; fi

ID=""; GPU=""
for g in $GPUS; do for c in community secure; do for img in $IMAGES; do
  # PUBLIC_KEY: die Runpod-Abbilder tragen den Schlüssel beim Start für SSH ein (auch wenn das Konto keinen kennt).
  out="$(RP pod create "$NAME" --gpu "$g" --cloud "$c" --image "$img" --disk 120 --ssh -p 22/tcp -e "PUBLIC_KEY=$(cat "$KEY.pub")" --json 2>"$HOME/.rp_err")" || true
  ID="$(printf '%s' "$out" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("id",""))' 2>/dev/null)"
  [ -n "$ID" ] && { GPU="$g ($c, $img)"; break 3; }
  grep -v "no ssh keys" "$HOME/.rp_err" | tail -2
  grep -q "not found on the registry" "$HOME/.rp_err" || break   # Abbild ist da, nur keine Grafikkarte frei: nächste Grafikkarte
done; echo "$g ($c): gerade nicht verfügbar"; done; done
[ -n "$ID" ] || { echo "FEHLER: keine Grafikkarte bekommen (Guthaben leer oder alles belegt)"; exit 1; }
trap 'echo "Grafikkarte $ID löschen"; RP pod delete -y "$ID"' EXIT
COST="$(printf '%s' "$out" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("costPerHr") or d.get("cost") or "?")' 2>/dev/null)"
echo "Gemietet: $GPU, Pod $ID, $COST \$/h"

# Warten, bis SSH erreichbar ist (höchstens 30 min; das Abbild muss erst geladen werden).
IP=""; PORT=""; T0=$(date +%s); LAST=""
SSHO=(-i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=60 -o ServerAliveCountMax=10)
while [ $(( $(date +%s)-T0 )) -lt 1800 ]; do
  RP pod get "$ID" --json > "$HOME/.rp_pod.json" 2>/dev/null
  read -r ST IP PORT < <(python3 - "$HOME/.rp_pod.json" <<'PY' 2>/dev/null
import sys,json
d=json.load(open(sys.argv[1]));st=d.get("status") or d.get("desiredStatus") or "?"
dr=(d.get("ssh") or {}).get("direct") or {}
if dr.get("host") and dr.get("port"):print(st,dr["host"],dr["port"]);raise SystemExit
ps=[p for p in ((d.get("runtime") or {}).get("ports") or []) if p.get("private")==22 and p.get("ip") and p.get("public")]
ps.sort(key=lambda p:not p.get("isIpPublic",True))
if ps:print(st,ps[0]["ip"],ps[0]["public"]);raise SystemExit
pm=d.get("portMappings") or {}
print(st,d.get("publicIp") or "-",pm.get("22") or "-")
PY
)
  [ "$IP" = "-" ] && IP=""
  [ "$ST $IP" != "$LAST" ] && { echo "$(date '+%T') Status $ST ${IP:+$IP:$PORT}"; LAST="$ST $IP"; }
  [ -n "$IP" ] && ssh "${SSHO[@]}" -p "$PORT" "root@$IP" true </dev/null 2>/dev/null && break
  IP=""; sleep 15
done
if [ -z "$IP" ]; then
  echo "FEHLER: Grafikkarte nach 30 min nicht erreichbar. Letzte Angaben:"
  python3 -c 'import sys,json;d=json.load(open(sys.argv[1]));print({k:d.get(k) for k in ("status","desiredStatus","ssh","runtime","publicIp","portMappings","ports","lastStatusChange")})' "$HOME/.rp_pod.json" 2>&1 | cut -c1-1500
  RP logs "$ID" 2>&1 | tail -15
  exit 1
fi
echo "== $(date '+%F %T') Verbunden nach $(( ($(date +%s)-T0)/60 )) min, Training startet"

T1=$(date +%s)
timeout "$((MAXH*3600))" ssh "${SSHO[@]}" -p "$PORT" "root@$IP" \
  "rm -rf /root/hp && git clone -q --depth 1 https://github.com/maks1212/hausprobe.git /root/hp && MAXH=$MAXH bash /root/hp/ml/server/pod_train.sh" </dev/null
rc=$?
MIN=$(( ($(date +%s)-T1)/60 ))
[ "$rc" = 0 ] || { echo "FEHLER: Training auf der Grafikkarte mit Code $rc beendet nach $MIN min"; exit 1; }

mkdir -p "$REPO/ml/ergebnis"
scp "${SSHO[@]}" -P "$PORT" "root@$IP:/root/hp/ml/ergebnis/*" "$REPO/ml/ergebnis/" </dev/null || { echo "FEHLER: Ergebnis nicht abgeholt"; exit 1; }
RP pod delete -y "$ID" && trap - EXIT && echo "Grafikkarte gelöscht"
echo "Trainiert auf Runpod $GPU in $MIN min ($COST \$/h)" >> "$REPO/ml/ergebnis/bericht.txt"

echo "== $(date '+%F %T') Ergebnis ins Repo hochladen"
B="modell-flaechen-$(date +%Y%m%d-%H%M)"
cd "$REPO" && git switch -c "$B" && git add ml/ergebnis \
  && git -c user.name="Hausprobe Server" -c user.email="server@hausprobe.local" commit -q -m "Flächenmodell von der Grafikkarte ($(date +%F))" \
  && git push -u origin "$B" && echo "Hochgeladen auf Branch $B" || { echo "Hochladen hat nicht geklappt. Die Dateien liegen in $REPO/ml/ergebnis."; git -C "$REPO" switch -q main; exit 1; }
git -C "$REPO" switch -q main
echo "== $(date '+%F %T') FERTIG"
