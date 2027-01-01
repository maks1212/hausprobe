#!/bin/bash
# Flächen-Dienst: Runpod-Serverless-Vorlage und -Endpunkt anlegen (oder vorhandenen weiterverwenden).
# Container ghcr.io/maks1212/hausprobe-dienst:latest (muss öffentlich sein). Höchstens 1 Arbeiter, 0 wenn unbenutzt (kostet dann nichts).
# Gibt nur die Kennung des Endpunkts aus (kein Geheimnis). Der Schlüssel bleibt in ~/.runpod/config.toml.
/root/runpod-venv/bin/python - <<'PY'
import re,runpod
runpod.api_key=re.search(r'api_?key\s*=\s*"([^"]+)"',open('/root/.runpod/config.toml').read(),re.I).group(1)
eps=[e for e in runpod.get_endpoints() if e.get('name','').startswith('hausprobe-dienst')]
if eps:print('Endpunkt vorhanden:',eps[0]['id']);raise SystemExit
t=runpod.create_template(name='hausprobe-dienst',image_name='ghcr.io/maks1212/hausprobe-dienst:latest',is_serverless=True,container_disk_in_gb=20)
print('Vorlage',t['id'])
e=runpod.create_endpoint(name='hausprobe-dienst',template_id=t['id'],gpu_ids='ADA_24,AMPERE_24,AMPERE_16',workers_min=0,workers_max=1,idle_timeout=30,flashboot=True)
print('Endpunkt angelegt:',e['id'])
PY
