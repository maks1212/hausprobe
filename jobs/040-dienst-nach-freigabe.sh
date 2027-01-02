#!/bin/bash
# Flächen-Dienst: Container war privat (ghcr 404 ohne Anmeldung), darum startete der Runpod-Arbeiter nie.
# Wartet bis zu 48 h, bis der Nutzer ihn öffentlich gestellt hat (alle 5 min prüfen), dann Endpunkt auf höchstens 1 Arbeiter und Probefoto.
# Klappt die Probe nicht, wird der Endpunkt wieder pausiert (0 Arbeiter, kostet nichts). Gibt keinen Schlüssel aus.
for k in $(seq 1 576); do
  T=$(curl -s "https://ghcr.io/token?scope=repository:maks1212/hausprobe-dienst:pull" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("token",""))' 2>/dev/null)
  c=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $T" -H "Accept: application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.v2+json" https://ghcr.io/v2/maks1212/hausprobe-dienst/manifests/latest)
  [ "$c" = 200 ] && break
  [ "$k" = 1 ] && echo "$(date '+%F %T') Container noch privat (HTTP $c), warte auf Freigabe"
  [ "$k" = 576 ] && { echo "FEHLER: nach 48 h noch nicht öffentlich"; exit 1; }
  sleep 300
done
echo "$(date '+%F %T') Container öffentlich"
setw() { /root/runpod-venv/bin/python - "$1" <<'PY'
import re,json,sys,runpod
from runpod.api.graphql import run_graphql_query
runpod.api_key=re.search(r'api_?key\s*=\s*"([^"]+)"',open('/root/.runpod/config.toml').read(),re.I).group(1)
f=dict(id='1nmks4wazcx3iy',name='hausprobe-dienst',templateId='grnrwt5jzw',gpuIds='ADA_24,AMPERE_24,AMPERE_16',workersMin=0,workersMax=int(sys.argv[1]),idleTimeout=30,scalerType='QUEUE_DELAY',scalerValue=4)
inp=', '.join(f'{a}: {json.dumps(b)}' for a,b in f.items())
print('Arbeiter höchstens',run_graphql_query(f'mutation {{ saveEndpoint(input: {{ {inp} }}) {{ id workersMax }} }}').get('data'),flush=True)
PY
}
setw 1; sleep 20
bash /root/auftraege/jobs/034-dienst-test.sh | tee /tmp/dienst_probe.txt
grep -q "Ergebnis COMPLETED" /tmp/dienst_probe.txt && grep -q "'haus': True" /tmp/dienst_probe.txt && echo "DIENST LÄUFT" || { echo "Probe nicht erfolgreich, Endpunkt wieder pausiert"; setw 0; }
