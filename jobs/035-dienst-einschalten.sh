#!/bin/bash
# Flächen-Dienst: Endpunkt war pausiert (max_workers=0). Höchstens 1 Arbeiter wieder erlauben (REST v1), dann Probefoto. Gibt keinen Schlüssel aus.
cd /root/hausprobe && timeout 120 git fetch -q origin "+refs/heads/daten:refs/remotes/origin/daten"
git show refs/remotes/origin/daten:pruefsatz/korrigiert-1.zip > /tmp/p.zip
/root/runpod-venv/bin/python - <<'PY'
import re,json,time,base64,zipfile,urllib.request
k=re.search(r'api_?key\s*=\s*"([^"]+)"',open('/root/.runpod/config.toml').read(),re.I).group(1)
E='https://api.runpod.ai/v2/1nmks4wazcx3iy/';H={'Authorization':'Bearer '+k,'Content-Type':'application/json'}
def call(p,body=None):
    r=urllib.request.Request(E+p,data=json.dumps(body).encode() if body else None,headers=H,method='POST' if body else 'GET')
    try:return json.load(urllib.request.urlopen(r,timeout=120))
    except urllib.error.HTTPError as e:return {'http':e.code,'text':e.read()[:300].decode('utf8','replace')}
print('Zustand',call('health'),flush=True)
def rest(m,body=None):
    r=urllib.request.Request('https://rest.runpod.io/v1/endpoints/1nmks4wazcx3iy',data=json.dumps(body).encode() if body else None,headers=H,method=m)
    try:return json.load(urllib.request.urlopen(r,timeout=120))
    except urllib.error.HTTPError as e:return {'http':e.code,'text':e.read()[:400].decode('utf8','replace')}
def kurz(d):return {x:d.get(x) for x in ('workersMin','workersMax','idleTimeout','gpuTypeIds','templateId','http','text')} if isinstance(d,dict) else d
print('Endpunkt vorher',kurz(rest('GET')),flush=True)
print('Endpunkt nachher',kurz(rest('PATCH',{'workersMin':0,'workersMax':1})),flush=True)
time.sleep(20)
z=zipfile.ZipFile('/tmp/p.zip');n=[x for x in z.namelist() if x.startswith('images/')][0]
t=time.time();j=call('run',{'input':{'image':base64.b64encode(z.read(n)).decode()}});print('Auftrag',{a:b for a,b in j.items()},flush=True)
while j.get('id') and j.get('status') in ('IN_QUEUE','IN_PROGRESS',None) and time.time()-t<600:
    time.sleep(15);j=call('status/'+j['id']);print(round(time.time()-t),'s',j.get('status'),flush=True)
o=j.get('output') or {}
print('Ergebnis',j.get('status'),{a:b for a,b in o.items() if a!='png'} if isinstance(o,dict) else str(o)[:300],'Fehler',str(j.get('error',''))[:500])
print('Zustand danach',call('health'))
PY
