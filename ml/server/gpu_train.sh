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

SSHO=(-i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=60 -o ServerAliveCountMax=10)

# Wartet, bis die Grafikkarte per direktem SSH erreichbar ist (höchstens 15 min). Bricht früh ab, wenn der Container
# auf dem Rechner nicht startet oder es keine direkte Verbindung gibt (der Runpod-Vermittler ssh.runpod.io kann kein scp).
wait_ssh() {
  local T0 LAST="" ST UP; T0=$(date +%s); IP=""; PORT=""
  while [ $(( $(date +%s)-T0 )) -lt 900 ]; do
    RP pod get "$ID" --json > "$HOME/.rp_pod.json" 2>/dev/null
    read -r ST UP IP PORT < <(python3 - "$HOME/.rp_pod.json" <<'PY' 2>/dev/null
import sys,json
d=json.load(open(sys.argv[1]));st=d.get("status") or d.get("desiredStatus") or "?";up=(d.get("runtime") or {}).get("uptime") or 0
dr=(d.get("ssh") or {}).get("direct") or {}
if dr.get("host") and dr.get("port"):print(st,up,dr["host"],dr["port"]);raise SystemExit
ps=[p for p in ((d.get("runtime") or {}).get("ports") or []) if p.get("private")==22 and p.get("ip") and p.get("public") and p.get("isIpPublic",True)]
if ps:print(st,up,ps[0]["ip"],ps[0]["public"]);raise SystemExit
print(st,up,"-","-")
PY
)
    [ "$IP" = "-" ] && IP=""
    [ "$ST $IP" != "$LAST" ] && { echo "$(date '+%T') Status $ST ${IP:+$IP:$PORT}"; LAST="$ST $IP"; }
    [ -n "$IP" ] && ssh "${SSHO[@]}" -p "$PORT" "root@$IP" true </dev/null 2>/dev/null && return 0
    if [ $(( $(date +%s)-T0 )) -gt 60 ]; then
      RP logs "$ID" --type system --tail 20 > "$HOME/.rp_log" 2>&1
      if [ "$(grep -c 'error starting container' "$HOME/.rp_log")" -ge 3 ]; then
        echo "Container startet auf diesem Rechner nicht:"; grep 'error starting container' "$HOME/.rp_log" | tail -1 | cut -c1-300; IP=""; return 1
      fi
      if [ "${UP:-0}" -gt 180 ] && [ -z "$IP" ]; then echo "Keine direkte SSH-Verbindung (keine öffentliche Adresse)"; return 1; fi
    fi
    IP=""; sleep 15
  done
  echo "Nach 15 min nicht erreichbar:"
  python3 -c 'import sys,json;d=json.load(open(sys.argv[1]));print({k:d.get(k) for k in ("status","ssh","runtime","ports")})' "$HOME/.rp_pod.json" 2>&1 | cut -c1-800
  RP logs "$ID" --tail 8 2>&1 | cut -c1-300
  IP=""; return 1
}

ID=""; GPU=""; IP=""; TRIES=0; BAD=""
trap '[ -n "$ID" ] && { echo "Grafikkarte $ID löschen"; RP pod delete -y "$ID"; }' EXIT
T0=$(date +%s)
for c in secure community; do for g in $GPUS; do for img in $IMAGES; do
  case " $BAD " in *" $img "*) continue;; esac
  [ "$TRIES" -ge 4 ] && break 3
  # PUBLIC_KEY: die Runpod-Abbilder tragen den Schlüssel beim Start für SSH ein (auch wenn das Konto keinen kennt).
  out="$(RP pod create "$NAME" --gpu "$g" --cloud "$c" --image "$img" --disk 120 --ssh -p 22/tcp -e "PUBLIC_KEY=$(cat "$KEY.pub")" --json 2>"$HOME/.rp_err")" || true
  ID="$(printf '%s' "$out" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("id",""))' 2>/dev/null)"
  if [ -z "$ID" ]; then
    grep -v "no ssh keys" "$HOME/.rp_err" | tail -1 | cut -c1-200
    grep -q "not found on the registry" "$HOME/.rp_err" && { BAD="$BAD $img"; continue; }
    echo "$g ($c): gerade nicht verfügbar"; break
  fi
  TRIES=$((TRIES+1)); GPU="$g ($c, $img)"
  COST="$(printf '%s' "$out" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("costPerHr") or d.get("cost") or "?")' 2>/dev/null)"
  echo "Gemietet: $GPU, Pod $ID, $COST \$/h"
  wait_ssh && break 3
  echo "Grafikkarte $ID gelöscht, nächster Versuch"; RP pod delete -y "$ID" >/dev/null; ID=""
  break
done; done; done
[ -n "$IP" ] || { echo "FEHLER: keine nutzbare Grafikkarte bekommen ($TRIES Versuche; Guthaben leer, alles belegt oder Runpod-Störung)"; exit 1; }
echo "== $(date '+%F %T') Verbunden nach $(( ($(date +%s)-T0)/60 )) min, Training startet"

T1=$(date +%s)
# Einstellungen für das Training an die Grafikkarte weiterreichen (z. B. VARIANTEN für Versuche mit größeren Modellen).
PASS=""; for v in VARIANTEN MAX_MIN EPOCHS MLY_X SKRIPT ZWEIG FEIN LEHRER_BRANCH; do [ -n "${!v:-}" ] && PASS="$PASS $v=$(printf '%q' "${!v}")"; done
[ -n "$PASS" ] && echo "Einstellungen:$PASS"
timeout "$((MAXH*3600))" ssh "${SSHO[@]}" -p "$PORT" "root@$IP" \
  "rm -rf /root/hp && git clone -q --depth 1 https://github.com/maks1212/hausprobe.git /root/hp && MAXH=$MAXH$PASS bash /root/hp/ml/server/pod_train.sh" </dev/null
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
