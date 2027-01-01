# Flächen-Dienst: der Lehrer (Grounding DINO + SAM, Version 2, beide Apache 2.0) als Runpod-Serverless-Arbeiter.
# Eingang {"image": JPEG als base64 (längste Seite höchstens 1024)}. Ausgang {"w","h","png": Flächenkarte als PNG base64
# (0 Hintergrund, 1 Dach, 2 Wand, 3 Fenster, 4 Tür), "anteile", "sekunden"} oder {"haus": false}.
# Die App ruft ihn über /api/flaechen auf (Vercel), der Runpod-Schlüssel liegt nur dort als Umgebungsvariable.
import os,sys,io,time,base64
os.environ.setdefault('LEHRER_V','2')
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','lehrer'))
import numpy as np
from PIL import Image
import lehrer   # lädt die Modelle einmal beim Start des Arbeiters

def run(inp):
    t=time.time()
    im=Image.open(io.BytesIO(base64.b64decode(inp['image']))).convert('RGB')
    if max(im.size)>1024:s=1024/max(im.size);im=im.resize((round(im.width*s),round(im.height*s)),Image.BILINEAR)
    lab,st=lehrer.label(im)
    if lab is None:return {'haus':False,'sekunden':round(time.time()-t,2)}
    lab=np.where(lab>4,0,lab).astype(np.uint8)          # 255 (zweifelhaftes Dach) -> Hintergrund
    b=io.BytesIO();Image.fromarray(lab).save(b,'PNG')
    return {'haus':True,'w':im.width,'h':im.height,'png':base64.b64encode(b.getvalue()).decode(),'anteile':st,'sekunden':round(time.time()-t,2)}

def handler(job):
    try:return run(job['input'])
    except Exception as e:return {'error':str(e)[:300]}

if __name__=='__main__':
    if len(sys.argv)>1:   # Probe: python3 handler.py foto.jpg
        r=run({'image':base64.b64encode(open(sys.argv[1],'rb').read()).decode()});print({k:v for k,v in r.items() if k!='png'})
    else:
        import runpod;runpod.serverless.start({'handler':handler})
