#!/bin/bash
# Wie 035 (dort falsche REST-Adresse): Endpunkt über die GraphQL-Schnittstelle auf höchstens 1 Arbeiter stellen, dann Probefoto (Auftrag 034).
/root/runpod-venv/bin/python - <<'PY'
import re,json,runpod
from runpod.api.graphql import run_graphql_query
runpod.api_key=re.search(r'api_?key\s*=\s*"([^"]+)"',open('/root/.runpod/config.toml').read(),re.I).group(1)
e=[x for x in runpod.get_endpoints() if x['id']=='1nmks4wazcx3iy'][0]
print('vorher',{k:e.get(k) for k in ('name','templateId','gpuIds','workersMin','workersMax','idleTimeout','scalerType','scalerValue')},flush=True)
f=dict(id=e['id'],name=e['name'],templateId=e['templateId'],gpuIds=e['gpuIds'],workersMin=0,workersMax=1,idleTimeout=e.get('idleTimeout') or 30,
       scalerType=e.get('scalerType') or 'QUEUE_DELAY',scalerValue=e.get('scalerValue') or 4)
inp=', '.join(f'{k}: {json.dumps(v)}' for k,v in f.items())
r=run_graphql_query(f'mutation {{ saveEndpoint(input: {{ {inp} }}) {{ id workersMin workersMax }} }}')
print('nachher',r.get('data'),r.get('errors'),flush=True)
PY
sleep 20
bash /root/auftraege/jobs/034-dienst-test.sh
