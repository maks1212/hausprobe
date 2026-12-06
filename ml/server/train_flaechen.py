# Flächenmodell für Hausprobe: Dach, Wand, Fenster, Tür als Kopf auf den EfficientSAM-Bildmerkmalen.
# Schritt 1 berechnet die Merkmale (einmal je Foto, wird zwischengespeichert), Schritt 2 trainiert, Schritt 3 exportiert ONNX.
# Aufruf: python3 train_flaechen.py <modelle-ordner> <arbeitsordner>
# Ergebnis: <arbeitsordner>/out/hausprobe_flaechen.onnx, bericht.txt und Vorschaubilder.
import sys,os,json,math,time,random,numpy as np,onnxruntime as ort,torch,torch.nn as nn,torch.nn.functional as F
from PIL import Image
TH=int(os.environ.get('THREADS',str(os.cpu_count() or 2)));torch.set_num_threads(TH);torch.manual_seed(0);random.seed(0);np.random.seed(0)
# Grafikkarte nutzen, wenn vorhanden (Runpod), sonst Prozessor wie bisher.
DEV=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEV.type=='cuda' and hasattr(ort,'preload_dlls'):
    try:ort.preload_dlls()
    except Exception as ex:print('preload_dlls',ex,flush=True)
PROV=(['CUDAExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() and DEV.type=='cuda' else [])+['CPUExecutionProvider']
print('Rechnet auf',torch.cuda.get_device_name(0) if DEV.type=='cuda' else 'Prozessor',flush=True)
M,W=sys.argv[1],sys.argv[2];OUT=W+'/out';FEAT=W+'/feat';os.makedirs(OUT,exist_ok=True);os.makedirs(FEAT,exist_ok=True)
EPOCHS=int(os.environ.get('EPOCHS','30'));R=128;G=64;NC=5;NAMES=['sonstiges','Dach','Wand','Fenster','Tür']
man=json.load(open(W+'/manifest.json'));ids=[it['id'] for it in man['items'] if os.path.exists(f"{W}/images/{it['id']}.jpg")]

# 1) Merkmale wie in der App: längste Seite 1024, RGB/255.
so=ort.SessionOptions();so.intra_op_num_threads=TH
enc=None;t0=time.time();todo=[i for i in ids if not os.path.exists(f'{FEAT}/{i}.npy')]
for k,i in enumerate(todo):
    if enc is None:
        enc=ort.InferenceSession(M+'/efficient_sam_vitt_encoder.onnx',so,providers=PROV);print('Merkmale mit',enc.get_providers()[0],flush=True)
        if DEV.type=='cuda' and enc.get_providers()[0]!='CUDAExecutionProvider':sys.exit('FEHLER: Merkmale würden auf dem Prozessor gerechnet (onnxruntime findet CUDA nicht), Abbruch statt stundenlang Grafikkarte zu bezahlen')
    try:im=Image.open(f'{W}/images/{i}.jpg').convert('RGB')
    except Exception:continue
    sc=1024/max(im.size);x=np.asarray(im.resize((max(8,round(im.width*sc)),max(8,round(im.height*sc))),Image.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/255
    np.save(f'{FEAT}/{i}.npy',enc.run(None,{'batched_images':x})[0][0].astype(np.float16))
    if k%100==0:
        el=time.time()-t0;print(f'Merkmale {k}/{len(todo)}  noch etwa {round(el/max(1,k)*(len(todo)-k)/60)} min',flush=True)
enc=None
ids=[i for i in ids if os.path.exists(f'{FEAT}/{i}.npy')]
def quelle(i):return 'CMP' if i.startswith('cmp_') else 'Mapillary' if i.startswith('mly') else 'COCO'
random.shuffle(ids)
# Prüfung: 10 % COCO/CMP, aber 20 % der Mapillary-Fotos (die zählen am meisten). Korrigierte Fotos kommen immer zuerst in die Prüfung.
SPLIT={it['id']:it.get('split','') for it in man['items']}
# Die Mapillary-Prüffotos sind fest (nach Prüfsumme der Foto-Nummer), damit jedes neue Training auf denselben Fotos gemessen wird.
import zlib
def pruef(i):return SPLIT.get(i)=='korrigiert' or zlib.crc32(i.encode())%5==0
mly=[i for i in ids if quelle(i)=='Mapillary'];rest=[i for i in ids if quelle(i)!='Mapillary']
nv=max(20,len(rest)//10)
va=[i for i in mly if pruef(i)]+rest[:nv];tr=rest[nv:]+[i for i in mly if not pruef(i)]*int(os.environ.get('MLY_X','3'))   # Mapillary im Training mehrfach, weil es genau unsere Fotos sind
# Handkorrigierter Prüfsatz (pruefsatz_prep.py): nie im Training, eigener Maßstab
PR=sorted(f[:-4] for f in os.listdir(W+'/pruef/labels')) if os.path.isdir(W+'/pruef/labels') else [];PR=[i for i in PR if i in set(ids)];PRS=set(PR)
tr=[i for i in tr if i not in PRS]
print('Training',len(tr),'Prüfung',len(va),flush=True)
def label(i):  # gestreckt auf das Gitter, wie der Encoder das Bild sieht
    return np.array(Image.open(f'{W}/labels/{i}.png').resize((R,R),Image.NEAREST),dtype=np.uint8)
LAB={i:label(i) for i in ids}
def gross(i):  # Haus groß im Bild (Wand+Dach+Fenster+Tür ≥ 20 %) und Dach sichtbar (≥ 1 %; auf Mapillary meist nur ein Streifen), so wie Nutzer ihr Haus fotografieren
    h=np.bincount(LAB[i].ravel(),minlength=NC)[:NC]/LAB[i].size;return h[1:].sum()>=.2 and h[1]>=.01
cnt=np.zeros(NC)
for i in tr:cnt+=np.bincount(LAB[i].ravel(),minlength=NC)[:NC]
wt=torch.tensor((cnt.sum()/(NC*np.maximum(cnt,1)))**.5,dtype=torch.float32);wt=(wt/wt.mean()).to(DEV)
print('Anteile',{NAMES[k]:round(float(cnt[k]/cnt.sum()),3) for k in range(NC)},'Gewichte',[round(float(v),2) for v in wt],flush=True)

class Ctx(nn.Module):  # Bildzusammenhang: Pyramiden-Mittelwerte (ganzes Bild, Hälften, Viertel, Achtel), hilft bei großen Flächen wie Dach
    def __init__(s,ch):
        super().__init__();c=max(8,ch//4)
        s.br=nn.ModuleList([nn.Sequential(nn.Conv2d(ch,c,1),nn.ReLU(inplace=True)) for _ in (1,2,4,8)])
        s.fuse=nn.Sequential(nn.Conv2d(ch+4*c,ch,1),nn.GroupNorm(8,ch),nn.ReLU(inplace=True))
    def forward(s,x):
        return s.fuse(torch.cat([x]+[F.interpolate(b(F.avg_pool2d(x,G//k)),size=(G,G),mode='bilinear',align_corners=False) for b,k in zip(s.br,(1,2,4,8))],1))
class Att(nn.Module):  # Selbstaufmerksamkeit auf 32x32 (jede Stelle sieht das ganze Bild), selbst geschrieben, damit der ONNX-Export sicher klappt
    def __init__(s,ch,heads=8):
        super().__init__();s.h=heads;s.n1=nn.LayerNorm(ch);s.qkv=nn.Linear(ch,3*ch);s.o=nn.Linear(ch,ch)
        s.n2=nn.LayerNorm(ch);s.ff=nn.Sequential(nn.Linear(ch,2*ch),nn.GELU(),nn.Linear(2*ch,ch));s.pos=nn.Parameter(torch.zeros(1,(G//2)**2,ch))
    def forward(s,x):
        B,C,_,_=x.shape;t=F.avg_pool2d(x,2).flatten(2).transpose(1,2)+s.pos;N=t.shape[1];d=C//s.h
        q,k,v=s.qkv(s.n1(t)).reshape(B,N,3,s.h,d).permute(2,0,3,1,4)
        a=torch.softmax(q@k.transpose(-1,-2)/math.sqrt(d),-1)
        t=t+s.o((a@v).transpose(1,2).reshape(B,N,C));t=t+s.ff(s.n2(t))
        return x+F.interpolate(t.transpose(1,2).reshape(B,C,G//2,G//2),size=(G,G),mode='bilinear',align_corners=False)
class Head(nn.Module):
    def __init__(s,ch=96,tiefe=3,ppm=0,att=0):
        super().__init__()
        s.inp=nn.Sequential(nn.Conv2d(256,ch,1),nn.GroupNorm(8,ch),nn.ReLU(inplace=True))
        L=[]
        for d in [1,2,4,8,1,2,4,8][:tiefe]:L+=[nn.Conv2d(ch,ch,3,padding=d,dilation=d),nn.GroupNorm(8,ch),nn.ReLU(inplace=True)]
        s.body=nn.Sequential(*L)
        s.ctx=nn.Sequential(*([Ctx(ch)] if ppm else [])+[Att(ch) for _ in range(att)])
        s.up=nn.Sequential(nn.ConvTranspose2d(ch,48,2,stride=2),nn.GroupNorm(8,48),nn.ReLU(inplace=True),nn.Conv2d(48,48,3,padding=1),nn.ReLU(inplace=True))
        s.out=nn.Conv2d(48,NC,1)
    def forward(s,e):
        x=s.inp(e*30.0);x=x+s.body(x);x=s.ctx(x);return s.out(s.up(x))
class Export(nn.Module):  # liefert Wahrscheinlichkeiten je Klasse
    def __init__(s,h):super().__init__();s.h=h
    def forward(s,e):return torch.softmax(s.h(e),1)

# Varianten: VARIANTEN="ch=96,ep=60,flip=1,bs=16;ch=192,tiefe=6,ep=60,flip=1,bs=16" (je Variante ein Training, die beste
# nach Prüffotos wird exportiert). Ohne Angabe genau das bisherige Training.
def parse(v):
    d=dict(ch=96,tiefe=3,ep=EPOCHS,flip=0,bs=8,lr=1e-3,ppm=0,att=0,drop=10,wd=1,haus=0,kachel=0)   # drop in %, wd in 1e-4
    for kv in v.split(','):
        if '=' in kv:k,x=kv.split('=');d[k.strip()]=float(x) if k.strip() in ('lr','wd') else int(x)
    return d
VAR=[parse(v) for v in os.environ.get('VARIANTEN','').split(';') if v.strip()] or [parse('')]

# Gespiegelte Fotos als zusätzliche Trainingsbeispiele: eigene Merkmale des gespiegelten Fotos, Markierung gespiegelt.
if any(v['flip'] for v in VAR):
    so2=ort.SessionOptions();so2.intra_op_num_threads=TH;enc=None;todo=[i for i in sorted(set(tr)) if not os.path.exists(f'{FEAT}/{i}_f.npy')];t0=time.time()
    for k,i in enumerate(todo):
        if enc is None:enc=ort.InferenceSession(M+'/efficient_sam_vitt_encoder.onnx',so2,providers=PROV)
        im=Image.open(f'{W}/images/{i}.jpg').convert('RGB').transpose(Image.FLIP_LEFT_RIGHT)
        sc=1024/max(im.size);x=np.asarray(im.resize((max(8,round(im.width*sc)),max(8,round(im.height*sc))),Image.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/255
        np.save(f'{FEAT}/{i}_f.npy',enc.run(None,{'batched_images':x})[0][0].astype(np.float16))
        if k%500==0:print(f'Gespiegelte Merkmale {k}/{len(todo)} nach {round(time.time()-t0)} s',flush=True)
    enc=None
    for i in set(tr):LAB[i+'_f']=np.ascontiguousarray(LAB[i][:,::-1])

# Kacheln: die App kann das Foto zusätzlich in 2×2 überlappenden Ausschnitten ansehen (feineres Gitter). Damit das Modell
# diese Vergrößerung kennt, lernt es mit kachel=N auch auf Ausschnitten der Mapillary-Fotos (N-mal je Ausschnitt).
def kacheln(w,h,n=2,ov=.25):
    tw=w/(n-(n-1)*ov);th=h/(n-(n-1)*ov)
    return [(round(b*tw*(1-ov)),round(a*th*(1-ov)),round(min(w,b*tw*(1-ov)+tw)),round(min(h,a*th*(1-ov)+th))) for a in range(n) for b in range(n)]
ENC1=[None]
def emb(im):
    if ENC1[0] is None:so3=ort.SessionOptions();so3.intra_op_num_threads=TH;ENC1[0]=ort.InferenceSession(M+'/efficient_sam_vitt_encoder.onnx',so3,providers=PROV)
    sc=1024/max(im.size);x=np.asarray(im.resize((max(8,round(im.width*sc)),max(8,round(im.height*sc))),Image.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/255
    return ENC1[0].run(None,{'batched_images':x})[0][0].astype(np.float16)
def kachel_feats(i):  # Merkmale der 4 Ausschnitte (zwischengespeichert)
    fs=[f'{FEAT}/{i}_k{n}.npy' for n in range(4)]
    if not all(os.path.exists(f) for f in fs):
        im=Image.open(f'{W}/images/{i}.jpg').convert('RGB')
        for f,bx in zip(fs,kacheln(*im.size)):np.save(f,emb(im.crop(bx)))
    return [i+f'_k{n}' for n in range(4)]
KTR=[]
if any(v['kachel'] for v in VAR):
    t0=time.time();src=sorted(i for i in set(tr) if quelle(i)=='Mapillary')
    for k,i in enumerate(src):
        try:ks=kachel_feats(i)
        except Exception:continue
        g=Image.open(f'{W}/labels/{i}.png')
        for kid,bx in zip(ks,kacheln(*g.size)):LAB[kid]=np.array(g.crop(bx).resize((R,R),Image.NEAREST),dtype=np.uint8);KTR.append(kid)
        if k%1000==0:print(f'Kachel-Merkmale {k}/{len(src)} nach {round(time.time()-t0)} s',flush=True)

# Auf der Grafikkarte bleiben die Merkmale nach dem ersten Lesen im Arbeitsspeicher (float16), soweit der Platz reicht.
def mem_limit():
    try:
        v=open('/sys/fs/cgroup/memory.max').read().strip()
        if v!='max':return int(v)
    except Exception:pass
    try:return int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1])*1024
    except Exception:return 8<<30
CACHE={};USE_CACHE=DEV.type=='cuda';CACHE_MAX=int(mem_limit()*.6);CACHE_N=[0]
if USE_CACHE:print('Zwischenspeicher bis',CACHE_MAX>>30,'GB',flush=True)
def feat16(i):
    a=CACHE.get(i)
    if a is None:
        a=np.load(f'{FEAT}/{i}.npy')
        if USE_CACHE and CACHE_N[0]+a.nbytes<CACHE_MAX:CACHE[i]=a;CACHE_N[0]+=a.nbytes
    return torch.from_numpy(a)
def feat(i):return feat16(i).float()
def batch(b):return torch.stack([feat16(i) for i in b]).to(DEV).float()
def iou(model,data):
    model.eval();I=np.zeros(NC);U=np.zeros(NC)
    with torch.no_grad():
        for s in range(0,len(data),8):
            b=data[s:s+8];p=model(batch(b)).argmax(1).cpu().numpy()
            for j,i in enumerate(b):
                g=LAB[i];v=g!=255
                for k in range(1,NC):I[k]+=((p[j]==k)&(g==k)&v).sum();U[k]+=(((p[j]==k)|(g==k))&v).sum()
    model.train();return {NAMES[k]:round(float(I[k]/max(1,U[k])),3) for k in range(1,NC)}
def wertung(r):return r['Dach']+r['Wand']+.5*(r['Fenster']+r['Tür'])
PLAB={i:np.array(Image.open(f'{W}/pruef/labels/{i}.png').resize((R,R),Image.NEAREST),dtype=np.uint8) for i in PR}
def iou_pr(model):  # gegen die Handkorrektur, Dachvorsprung/Rinne (255) zählen nicht
    I=np.zeros(NC);U=np.zeros(NC)
    with torch.no_grad():
        for i in PR:
            p=model(feat(i)[None].to(DEV)).argmax(1)[0].cpu().numpy();g=PLAB[i];v=g!=255
            for k in range(1,NC):I[k]+=((p==k)&(g==k)&v).sum();U[k]+=(((p==k)|(g==k))&v).sum()
    return {NAMES[k]:round(float(I[k]/max(1,U[k])),3) for k in range(1,NC)}
vam=[i for i in va if quelle(i)=='Mapillary'] or va

BUDGET=60*float(os.environ.get('MAX_MIN','120'));T_ALL=time.time();log=[];best_all=None
for vn,v in enumerate(VAR):
    name=','.join(f'{k}={v[k]}' for k in ('ch','tiefe','ep','flip','bs','lr','ppm','att','drop','wd','haus','kachel'));print(f'== Variante {vn+1}/{len(VAR)}: {name}',flush=True)
    torch.manual_seed(vn);random.seed(vn)
    trv=tr+[i for i in set(tr) if quelle(i)=='Mapillary' and gross(i)]*v['haus']+KTR*v['kachel']   # haus=N: Fotos, auf denen ein Haus groß zu sehen ist (wie in der App), N-mal zusätzlich
    if v['haus']:print('Training mit Hausfotos-Zusatz',len(trv),flush=True)
    bs=v['bs'];E=v['ep'];model=Head(v['ch'],v['tiefe'],v['ppm'],v['att']).to(DEV);opt=torch.optim.AdamW(model.parameters(),lr=v['lr'],weight_decay=v['wd']*1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=v['lr'],total_steps=E*math.ceil(len(trv)/bs));best=-1;t0=time.time();pt=f'{OUT}/variante{vn}.pt';ok=True
    for ep in range(E):
        random.shuffle(trv);tot=0
        for s in range(0,len(trv),bs):
            b=[i+'_f' if v['flip'] and random.random()<.5 and i+'_f' in LAB else i for i in trv[s:s+bs]]
            e=F.dropout2d(batch(b),v['drop']/100);y=torch.from_numpy(np.stack([LAB[i] for i in b]).astype(np.int64)).to(DEV)
            o=model(e);vm=(y!=255).unsqueeze(1).float();p=torch.softmax(o,1)*vm;oh=F.one_hot(y.clamp(max=NC-1)*(y!=255),NC).permute(0,3,1,2).float()*vm   # 255 = unbekannt (Lehrer 2), zählt nicht
            dice=1-(2*(p*oh).sum((2,3))+1)/((p+oh).sum((2,3))+1)
            loss=F.cross_entropy(o,y,weight=wt,ignore_index=255)+dice[:,1:].mean()
            opt.zero_grad();loss.backward();opt.step();sched.step();tot+=loss.item()*len(b)
            if ep==0 and s//bs%500==0:print(f'  Schritt {s//bs}/{math.ceil(len(trv)/bs)} nach {round(time.time()-t0)} s',flush=True)
        msg=f'Durchgang {ep+1}/{E} Verlust {tot/len(trv):.3f} {round((time.time()-t0)/60)} min'
        if ep%3==2 or ep==E-1:
            r=iou(model,vam);msg+=f' IoU Mapillary {r}';sc=wertung(r)
            if sc>best:best=sc;torch.save(model.state_dict(),pt);msg+=' (bester Stand)'
        print(msg,flush=True)
        # Auf der Grafikkarte nicht stundenlang zahlen: Variante abbrechen, wenn sie das Zeitbudget sprengen würde.
        if ep==1 and DEV.type=='cuda' and time.time()-T_ALL+(time.time()-t0)/2*(E-2)>BUDGET:
            msg=f'Variante {name}: würde etwa {round((time.time()-t0)/2*E/60)} min dauern, übersprungen';print(msg,flush=True);log.append(msg);ok=False;break
    if not ok or best<0:continue
    model.load_state_dict(torch.load(pt,map_location=DEV));r=iou(model,vam)
    log.append(f'Variante {name}: IoU Mapillary {r} ({round((time.time()-t0)/60)} min)');print(log[-1],flush=True)
    if best_all is None or wertung(r)>best_all[0]:best_all=(wertung(r),vn,v,name)
if best_all is None:sys.exit('FEHLER: keine Variante fertig geworden')
_,vn,v,name=best_all
if len(VAR)>1:log.append(f'Gewählt: {name} (Auswahl auf den Prüffotos, Zahlen dadurch leicht geschönt)')
model=Head(v['ch'],v['tiefe'],v['ppm'],v['att']).to(DEV);model.load_state_dict(torch.load(f'{OUT}/variante{vn}.pt',map_location=DEV));model.eval();final=iou(model,va)
torch.save(model.state_dict(),OUT+'/hausprobe_flaechen.pt')
# Getrennt nach Quelle, damit sichtbar ist, ob ganze Häuser (COCO) unter den Fassadenausschnitten (CMP) leiden.
for name in ('COCO','CMP','Mapillary'):
    sel=[i for i in va if quelle(i)==name]
    if sel:r=iou(model,sel);log.append(f'IoU nur {name} ({len(sel)} Fotos): {r}');print(log[-1],flush=True)
HF=[i for i in va if quelle(i)=='Mapillary' and gross(i)]
if HF:log.append(f'IoU Hausfotos (Mapillary, Haus groß und Dach sichtbar, {len(HF)} Fotos): {iou(model,HF)}');print(log[-1],flush=True)
if PR:model.eval();log.append(f'IoU Prüfsatz (handkorrigiert, {len(PR)} Fotos): {iou_pr(model)}');print(log[-1],flush=True)
# Wie in der App mit Kacheln: ganzes Foto + 2×2 Ausschnitte gemischt, gemessen auf 256 Bildpunkten gegen die Original-Markierung.
def iou_fein(run,data,kach):
    I=np.zeros(NC);U=np.zeros(NC)
    def up(p,w,h):return F.interpolate(torch.from_numpy(np.asarray(p,np.float32))[None],size=(h,w),mode='bilinear',align_corners=False)[0].numpy()
    for i in data:
        g0=Image.open(f'{W}/labels/{i}.png');sc=256/max(g0.size);w,h=max(8,round(g0.width*sc)),max(8,round(g0.height*sc))
        g=np.array(g0.resize((w,h),Image.NEAREST));p=up(run(feat(i)[None])[0],w,h)
        if kach:
            acc=np.zeros_like(p);cnt=np.zeros((h,w),np.float32)
            for kid,bx in zip(kachel_feats(i),kacheln(*g0.size)):
                X0,Y0,X1,Y1=[round(c*sc) for c in bx];X1=min(w,X1);Y1=min(h,Y1)
                if X1-X0<2 or Y1-Y0<2:continue
                wt_=np.outer(np.hanning(Y1-Y0+2)[1:-1],np.hanning(X1-X0+2)[1:-1]).astype(np.float32)+1e-3
                acc[:,Y0:Y1,X0:X1]+=up(run(feat(kid)[None])[0],X1-X0,Y1-Y0)*wt_;cnt[Y0:Y1,X0:X1]+=wt_
            p=.5*p+.5*acc/np.maximum(cnt,1e-6)
        l=p.argmax(0);v=g!=255
        for k in range(1,NC):I[k]+=((l==k)&(g==k)&v).sum();U[k]+=(((l==k)|(g==k))&v).sum()
    return {NAMES[k]:round(float(I[k]/max(1,U[k])),3) for k in range(1,NC)}
def run_new(e):
    with torch.no_grad():return torch.softmax(model(e.to(DEV)),1).cpu().numpy()
FEIN=[i for i in va if quelle(i)=='Mapillary'][:600]
if FEIN:
    for nm,sel in (('Mapillary',FEIN),('Hausfotos',[i for i in FEIN if gross(i)])):
        if sel:log.append(f'Fein {nm} ({len(sel)} Fotos) neues Modell ganz: {iou_fein(run_new,sel,False)}  mit Kacheln: {iou_fein(run_new,sel,True)}');print(log[-1],flush=True)
# Zum Vergleich das bisherige App-Modell auf denselben Prüffotos.
if os.path.exists(M+'/hausprobe_flaechen_alt.onnx'):
    alt=ort.InferenceSession(M+'/hausprobe_flaechen_alt.onnx',so,providers=PROV)
    class Alt:
        def eval(s):pass
        def train(s):pass
        def __call__(s,e):return torch.cat([torch.from_numpy(alt.run(None,{'image_embeddings':e[k:k+1].cpu().numpy()})[0]) for k in range(len(e))])
    # Fair nur auf Prüffotos, die das bisherige Modell nicht im Training hatte (Liste liegt neben dem Modell).
    tf=M+'/hausprobe_flaechen_alt.train.txt';seen=set(open(tf).read().split()) if os.path.exists(tf) else None
    if seen is None:log.append('ACHTUNG: bisheriges Modell ohne Trainingsliste, es kann Prüffotos im Training gehabt haben. Vergleich nicht fair, nur Sichtprüfung zählt.')
    for name in ('COCO','Mapillary'):
        sel=[i for i in va if quelle(i)==name and (seen is None or i not in seen)]
        if sel:
            log.append(f'IoU bisheriges Modell, nur {name} ({len(sel)} Fotos): {iou(Alt(),sel)}')
            if seen is not None:log.append(f'IoU neues Modell auf denselben {len(sel)} Fotos: {iou(model,sel)}')
    sel=[i for i in HF if seen is None or i not in seen]
    if sel:log.append(f'IoU bisheriges Modell, Hausfotos ({len(sel)} Fotos): {iou(Alt(),sel)}');log.append(f'IoU neues Modell, dieselben Hausfotos: {iou(model,sel)}')
    if PR:log.append(f'IoU bisheriges Modell, Prüfsatz ({len(PR)} Fotos): {iou_pr(Alt())}')
    def run_alt(e):return alt.run(None,{'image_embeddings':e.cpu().numpy()})[0]
    for nm,sel in (('Mapillary',FEIN),('Hausfotos',[i for i in FEIN if gross(i)])):
        sel=[i for i in sel if seen is None or i not in seen]
        if sel:log.append(f'Fein {nm} ({len(sel)} Fotos) bisheriges Modell ganz: {iou_fein(run_alt,sel,False)}  mit Kacheln: {iou_fein(run_alt,sel,True)}')
for l in log[-14:]:print(l,flush=True)
model=model.cpu()   # Export und Vorschau auf dem Prozessor
XA=dict(input_names=['image_embeddings'],output_names=['classes'],opset_version=17)
try:torch.onnx.export(Export(model),(torch.zeros(1,256,G,G),),OUT+'/hausprobe_flaechen.onnx',dynamo=False,**XA)
except TypeError:torch.onnx.export(Export(model),(torch.zeros(1,256,G,G),),OUT+'/hausprobe_flaechen.onnx',**XA)   # ältere torch-Fassung ohne dynamo
# Vorschau: 12 Prüffotos mit eingefärbten Klassen
COL=np.array([[0,0,0],[224,72,58],[60,127,214],[242,194,48],[54,179,126]],np.uint8);tiles=[]
with torch.no_grad():
    for i in ([i for i in va if quelle(i)=='Mapillary'][:8]+[i for i in va if quelle(i)=='COCO'][:4] or va[:12])[:12]:
        im=Image.open(f'{W}/images/{i}.jpg').convert('RGB').resize((320,240));p=model(feat(i)[None]).argmax(1)[0].numpy().astype(np.uint8)
        m=Image.fromarray(COL[p]).resize((320,240),Image.NEAREST);a=Image.fromarray(np.where(np.array(Image.fromarray(p).resize((320,240),Image.NEAREST))[...,None]>0,(np.array(im)*.45+np.array(m)*.55).astype(np.uint8),np.array(im)))
        tiles.append(a)
g=Image.new('RGB',(320*4,240*3),'white')
for k,t in enumerate(tiles):g.paste(t,((k%4)*320,(k//4)*240))
g.save(OUT+'/vorschau.jpg',quality=85)
open(OUT+'/hausprobe_flaechen.train.txt','w').write('\n'.join(sorted(set(tr)))+'\n')
open(OUT+'/bericht.txt','w').write('\n'.join(log+[f'Endstand IoU {final}',f'Fotos Training {len(tr)} Prüfung {len(va)}',man['source']])+'\n')
print('FERTIG',OUT+'/hausprobe_flaechen.onnx',final,flush=True)
