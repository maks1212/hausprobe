#!/bin/bash
# Flächen-Dienst: Arbeiter startet nicht ("unhealthy"). Bis zur Klärung wieder pausieren (höchstens 0 Arbeiter, kostet nichts),
# wartende Probe abbrechen und prüfen, ob der Container ohne Anmeldung ladbar (öffentlich) ist. Gibt keinen Schlüssel aus.
/root/runpod-venv/bin/python - <<'PY'
import re,json,runpod,urllib.request
from runpod.api.graphql import run_graphql_query
k=re.search(r'api_?key\s*=\s*"([^"]+)"',open('/root/.runpod/config.toml').read(),re.I).group(1);runpod.api_key=k
f=dict(id='1nmks4wazcx3iy',name='hausprobe-dienst',templateId='grnrwt5jzw',gpuIds='ADA_24,AMPERE_24,AMPERE_16',workersMin=0,workersMax=0,idleTimeout=30,scalerType='QUEUE_DELAY',scalerValue=4)
inp=', '.join(f'{a}: {json.dumps(b)}' for a,b in f.items())
print('pausiert',run_graphql_query(f'mutation {{ saveEndpoint(input: {{ {inp} }}) {{ id workersMin workersMax }} }}').get('data'),flush=True)
E='https://api.runpod.ai/v2/1nmks4wazcx3iy/';H={'Authorization':'Bearer '+k}
for p in ('purge-queue','health'):
    try:print(p,json.load(urllib.request.urlopen(urllib.request.Request(E+p,headers=H,method='POST' if p=='purge-queue' else 'GET',data=b'' if p=='purge-queue' else None),timeout=60)),flush=True)
    except Exception as e:print(p,'Fehler',e,flush=True)
PY
echo "== Container öffentlich?"
T=$(curl -s "https://ghcr.io/token?scope=repository:maks1212/hausprobe-dienst:pull" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("token",""))')
curl -s -o /dev/null -w "Manifest ohne Anmeldung: HTTP %{http_code}\n" -H "Authorization: Bearer $T" -H "Accept: application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.v2+json" https://ghcr.io/v2/maks1212/hausprobe-dienst/manifests/latest
