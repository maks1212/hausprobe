# Wertet app_messen.js aus: IoU gesamt, Median je Foto und Anteil der Fotos unter 0,5 (nach Kanten, Schattenregel, Vorsprungregel).
import sys,glob,json,os,numpy as np
from PIL import Image
P=sys.argv[1];I=np.zeros((3,5));U=np.zeros((3,5));pp=[[[] for _ in range(5)] for _ in range(3)]
fs=glob.glob(P+'/app/*.json')
for f in fs:
    d=json.load(open(f));n=os.path.basename(f)[:-5];g=np.array(Image.open(f'{P}/labels/{n}.png').convert('L').resize((d['w'],d['h']),0));ok=g<5
    for j,s in enumerate(d['s']):
        a=np.frombuffer(s.encode(),np.uint8).reshape(d['h'],d['w'])-48
        for k in range(1,5):
            i=((a==k)&(g==k)&ok).sum();u=(((a==k)|(g==k))&ok).sum();I[j,k]+=i;U[j,k]+=u
            if (g==k).sum()>.002*g.size:pp[j][k].append(i/u)
print(len(fs),'Fotos; Dach Wand Fenster Tuer')
for j,n in enumerate(['Kanten','+Schatten','+Vorsprung=App']):print(n,(I[j,1:]/U[j,1:]).round(3),'Median je Foto',[round(float(np.median(x)),2) for x in pp[j][1:]],'Anteil<.5',[round(float(np.mean(np.array(x)<.5)),2) for x in pp[j][1:]])
