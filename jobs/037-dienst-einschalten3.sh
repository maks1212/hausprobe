#!/bin/bash
# Wie 036 (get_endpoints liefert die Felder nicht, darum Werte aus Auftrag 033): Endpunkt über die GraphQL-Schnittstelle auf höchstens 1 Arbeiter stellen, dann Probefoto (Auftrag 034).
/root/runpod-venv/bin/python - <<'PY'
import re,json,runpod
from runpod.api.graphql import run_graphql_query
runpod.api_key=re.search(r'api_?key\s*=\s*"([^"]+)"',open('/root/.runpod/config.toml').read(),re.I).group(1)
f=dict(id='1nmks4wazcx3iy',name='hausprobe-dienst',templateId='grnrwt5jzw',gpuIds='ADA_24,AMPERE_24,AMPERE_16',workersMin=0,workersMax=1,idleTimeout=30,scalerType='QUEUE_DELAY',scalerValue=4)
inp=', '.join(f'{k}: {json.dumps(v)}' for k,v in f.items())
r=run_graphql_query(f'mutation {{ saveEndpoint(input: {{ {inp} }}) {{ id workersMin workersMax flashboot }} }}')
print('nachher',r.get('data'),r.get('errors'),flush=True)
PY
sleep 20
bash /root/auftraege/jobs/034-dienst-test.sh
