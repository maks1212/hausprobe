# Flächenmodell mit nachtrainiertem Encoder-Zweig (Auftrag 026). Nur auf der Grafikkarte sinnvoll.
# Bisher: Kopf auf festen EfficientSAM-Merkmalen (64x64), seit 5 Versuchen ausgereizt (Dach ~.43, Wand ~.72).
# Jetzt: die letzten N Encoder-Blöcke werden als eigener Zweig für Häuser nachtrainiert (Start = genau Modell v8),
# das Antippen mit SAM bleibt unverändert (fester Weg). Fotos werden dabei zufällig gespiegelt, ausgeschnitten und aufgehellt.
# Aufruf: python3 train_zweig.py <modelle-ordner> <arbeitsordner>
# Ergebnis: <arbeitsordner>/out/hausprobe_zweig.onnx (Eingang batched_images, Ausgänge image_embeddings + classes), bericht.txt,
# vorschau.jpg, vergleich.jpg (Foto | bisher | neu), hausprobe_zweig.train.txt
import sys,os,json,math,time,random,zlib,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from PIL import Image
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import esam_zweig as Z
torch.manual_seed(0);random.seed(0);np.random.seed(0)
DEV=torch.device('cuda' if torch.cuda.is_available() else 'cpu');AMP=DEV.type=='cuda'
torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
print('Rechnet auf',torch.cuda.get_device_name(0) if AMP else 'Prozessor',flush=True)
M,W=sys.argv[1],sys.argv[2];OUT=W+'/out';os.makedirs(OUT,exist_ok=True)
R=128;NC=5;NAMES=['sonstiges','Dach','Wand','Fenster','Tür']
def parse(v):
    d=dict(n=6,ep=12,bs=16,lr=1e-4,hlr=3e-4,crop=50,max=0)   # crop: Anteil Fotos in % mit zufälligem Ausschnitt; max: nur so viele Fotos (Test)
    for kv in v.split(','):
        if '=' in kv:k,x=kv.split('=');d[k.strip()]=float(x) if k.strip() in('lr','hlr') else int(x)
    return d
V=parse(os.environ.get('ZWEIG',''));print('Einstellung',V,flush=True)
THR=int(os.environ.get('THREADS','8'))
try:
    st=os.statvfs('/dev/shm');shm=st.f_bavail*st.f_frsize/2**30;print(f'/dev/shm frei {shm:.1f} GB',flush=True)
    if shm<1.5:THR=0;print('Wenig gemeinsamer Speicher: Fotos werden ohne Hilfsprozesse geladen (langsamer)',flush=True)
except Exception:pass

man=json.load(open(W+'/manifest.json'));ids=[it['id'] for it in man['items'] if os.path.exists(f"{W}/images/{it['id']}.jpg") and os.path.exists(f"{W}/labels/{it['id']}.png")]
def quelle(i):return 'CMP' if i.startswith('cmp_') else 'Mapillary' if i.startswith('mly') else 'COCO'
random.shuffle(ids)
if V['max']:ids=ids[:V['max']]
# Prüffotos genau wie in train_flaechen.py: Mapillary fest nach Prüfsumme, damit die Zahlen vergleichbar sind.
SPLIT={it['id']:it.get('split','') for it in man['items']}
def pruef(i):return SPLIT.get(i)=='korrigiert' or zlib.crc32(i.encode())%5==0
mly=[i for i in ids if quelle(i)=='Mapillary'];rest=[i for i in ids if quelle(i)!='Mapillary'];nv=max(20,len(rest)//10)
va=[i for i in mly if pruef(i)]+rest[:nv];tr=rest[nv:]+[i for i in mly if not pruef(i)]*int(os.environ.get('MLY_X','3'))
PR=sorted(f[:-4] for f in os.listdir(W+'/pruef/labels')) if os.path.isdir(W+'/pruef/labels') else [];PR=[i for i in PR if os.path.exists(f'{W}/images/{i}.jpg')];PRS=set(PR)
tr=[i for i in tr if i not in PRS]   # handkorrigierter Prüfsatz nie im Training
vam=[i for i in va if quelle(i)=='Mapillary'] or va
print('Training',len(tr),'Prüfung',len(va),flush=True)
LAB={}
for i in ids:LAB[i]=np.array(Image.open(f'{W}/labels/{i}.png').resize((R,R),Image.NEAREST),dtype=np.uint8)
def gross(i):h=np.bincount(LAB[i].ravel(),minlength=NC)[:NC]/LAB[i].size;return h[1:].sum()>=.2 and h[1]>=.01
HF=[i for i in vam if gross(i)]
cnt=np.zeros(NC)
for i in set(tr):cnt+=np.bincount(LAB[i].ravel(),minlength=NC)[:NC]
wt=torch.tensor((cnt.sum()/(NC*np.maximum(cnt,1)))**.5,dtype=torch.float32);wt=(wt/wt.mean()).to(DEV)

class DS(torch.utils.data.Dataset):
    def __init__(s,items,aug,labdir=None):s.items=items;s.aug=aug;s.ld=labdir or W+'/labels'
    def __len__(s):return len(s.items)
    def __getitem__(s,k):
        i=s.items[k];im=Image.open(f'{W}/images/{i}.jpg').convert('RGB');lb=Image.open(f'{s.ld}/{i}.png')
        if lb.size!=im.size:lb=lb.resize(im.size,Image.NEAREST)
        if s.aug:
            if random.random()<.5:im=im.transpose(Image.FLIP_LEFT_RIGHT);lb=lb.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random()<V['crop']/100:   # Ausschnitt 55-100 % der Seitenlängen, wie ein näher fotografiertes Haus
                w,h=im.size;f=random.uniform(.55,1);cw,ch=max(32,int(w*f)),max(32,int(h*random.uniform(max(.55,f-.15),min(1,f+.15))))
                x0,y0=random.randint(0,w-cw),random.randint(0,h-ch);im=im.crop((x0,y0,x0+cw,y0+ch));lb=lb.crop((x0,y0,x0+cw,y0+ch))
        sc=1024/max(im.size);im=im.resize((max(8,round(im.width*sc)),max(8,round(im.height*sc))),Image.BILINEAR)   # wie in der App
        x=torch.from_numpy(np.asarray(im,dtype=np.uint8).copy()).permute(2,0,1)
        y=torch.from_numpy(np.array(lb.resize((R,R),Image.NEAREST),dtype=np.int64));y[(y>4)&(y!=255)]=0
        return x,y
def coll(b):return [x for x,_ in b],torch.stack([y for _,y in b])
def loader(items,aug,bs,shuffle,labdir=None):
    return torch.utils.data.DataLoader(DS(items,aug,labdir),batch_size=bs,shuffle=shuffle,num_workers=THR,collate_fn=coll,pin_memory=AMP,drop_last=shuffle,persistent_workers=False,prefetch_factor=2 if THR else None)
def to_img(xs):  # einzeln auf 1024x1024 strecken (wie das Original), dann als Stapel
    return torch.cat([F.interpolate(x.to(DEV,non_blocking=True).float()[None]/255,(1024,1024),mode='bilinear') for x in xs])

wpath=M+'/efficient_sam_vitt.pt'
trunk=Z.Trunk(V['n']).load_sam(wpath).to(DEV).eval()
for p in trunk.parameters():p.requires_grad=False
# v9 besteht aus drei Köpfen und lässt sich nicht als ein Kopf zurücklesen: Start und Vergleich sind darum v8 (ml/start/).
START=M+'/hausprobe_start.onnx'
v8=Z.head_from_onnx(START)
alt=Z.Branch(trunk,v8).to(DEV).eval()                      # = bisheriges Modell v8 (fester Weg + v8-Kopf)
br=Z.Branch(trunk,Z.head_from_onnx(START)).to(DEV)   # Start genau bei v8
for p in alt.parameters():p.requires_grad=False
for p in br.parameters():p.requires_grad=True               # die Kopie übernimmt sonst das Einfrieren vom trunk (Fehler in Auftrag 026: nur der Kopf lernte)
print('Lernende Werte: Blöcke+Hals',sum(p.numel() for n,p in br.named_parameters() if p.requires_grad and not n.startswith('head.')),'Kopf',sum(p.numel() for p in br.head.parameters()),flush=True)

def iou(model,data,bs=16,labdir=None):
    model.eval();I=np.zeros(NC);U=np.zeros(NC)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=AMP):
        for xs,y in loader(data,False,bs,False,labdir):
            p=model(trunk.shared(to_img(xs))).argmax(1).cpu().numpy();y=y.numpy();v=y!=255
            for k in range(1,NC):I[k]+=((p==k)&(y==k)&v).sum();U[k]+=(((p==k)|(y==k))&v).sum()
    model.train();return {NAMES[k]:round(float(I[k]/max(1,U[k])),3) for k in range(1,NC)}
def wertung(r):return r['Dach']+r['Wand']+.5*(r['Fenster']+r['Tür'])

log=[];T0=time.time()
tf=M+'/hausprobe_flaechen_alt.train.txt';seen=set(open(tf).read().split()) if os.path.exists(tf) else None
if seen is None:log.append('ACHTUNG: bisheriges Modell ohne Trainingsliste, Vergleich nicht fair.')
vfair=[i for i in vam if seen is None or i not in seen];hfair=[i for i in HF if seen is None or i not in seen]
r_alt=iou(alt,vfair);h_alt=iou(alt,hfair) if hfair else None
print('bisheriges Modell',r_alt,'Hausfotos',h_alt,f'{round(time.time()-T0)} s',flush=True)

# Training: Zweig-Blöcke + Hals mit kleiner Lernrate, Kopf etwas größer. Zeitbudget MAX_MIN wird eingehalten (Durchgänge werden gekürzt).
BUDGET=60*float(os.environ.get('MAX_MIN','150'))
pb=[p for n,p in br.named_parameters() if not n.startswith('head.')];ph=list(br.head.parameters())
opt=torch.optim.AdamW([{'params':pb,'lr':V['lr'],'weight_decay':.05},{'params':ph,'lr':V['hlr'],'weight_decay':1e-4}])
base=[V['lr'],V['hlr']];steps_ep=len(tr)//V['bs'];TOTAL=[V['ep']*steps_ep];WARM=300;step=0
def set_lr():
    f=min(1,(step+1)/WARM)*.5*(1+math.cos(math.pi*min(1,step/max(1,TOTAL[0]))))
    for g,b in zip(opt.param_groups,base):g['lr']=b*f
best=wertung(iou(br,vam));torch.save(br.state_dict(),OUT+'/zweig.pt');print('Start (=v8) Wertung',round(best,3),flush=True)
E=V['ep'];ep=0;t_train=time.time()
while ep<E:
    tot=0;n=0;te=time.time()
    for xs,y in loader(tr,True,V['bs'],True):
        set_lr()
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=AMP):
            with torch.no_grad():x=trunk.shared(to_img(xs))
            o=br(x).float()
        y=y.to(DEV);vm=(y!=255).unsqueeze(1).float();p=torch.softmax(o,1)*vm;oh=F.one_hot(y.clamp(max=NC-1)*(y!=255),NC).permute(0,3,1,2).float()*vm   # 255 = unbekannt
        dice=1-(2*(p*oh).sum((2,3))+1)/((p+oh).sum((2,3))+1)
        loss=F.cross_entropy(o,y,weight=wt,ignore_index=255)+dice[:,1:].mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(br.parameters(),1.0);opt.step();step+=1;tot+=loss.item();n+=1
        if step==200:   # Zeit je Schritt messen und Durchgänge ans Budget anpassen
            dt=(time.time()-t_train)/200;rest=BUDGET-(time.time()-T0)-600;fit=int(rest/(dt*steps_ep*1.08))
            print(f'  {dt*1000:.0f} ms je Schritt, ein Durchgang etwa {dt*steps_ep/60:.0f} min, passen {fit}',flush=True)
            if fit<E:E=max(1,fit);TOTAL[0]=E*steps_ep;log.append(f'Durchgänge wegen Zeitbudget auf {E} gekürzt')
        if step%500==0:print(f'  Schritt {step} Verlust {tot/n:.3f} {round((time.time()-te)/60)} min',flush=True)
    ep+=1;r=iou(br,vam);sc=wertung(r);msg=f'Durchgang {ep}/{E} Verlust {tot/max(1,n):.3f} {round((time.time()-te)/60)} min IoU Mapillary {r}'
    if sc>best:best=sc;torch.save(br.state_dict(),OUT+'/zweig.pt');msg+=' (bester Stand)'
    print(msg,flush=True)
br.load_state_dict(torch.load(OUT+'/zweig.pt',map_location=DEV));br.eval()
name=','.join(f'{k}={V[k]}' for k in V)
r_all=iou(br,vam);log.append(f'Zweig {name}: Encoder-Blöcke nachtrainiert, {E} Durchgänge, {round((time.time()-T0)/60)} min')
log.append(f'IoU nur Mapillary ({len(vam)} Fotos): {r_all}')
if HF:log.append(f'IoU Hausfotos (Mapillary, Haus groß und Dach sichtbar, {len(HF)} Fotos): {iou(br,HF)}')
for nm in('COCO',):
    sel=[i for i in va if quelle(i)==nm]
    if sel:log.append(f'IoU nur {nm} ({len(sel)} Fotos): {iou(br,sel)}')
if PR:log.append(f'IoU Prüfsatz (handkorrigiert, {len(PR)} Fotos): {iou(br,PR,labdir=W+"/pruef/labels")}');log.append(f'IoU bisheriges Modell, Prüfsatz ({len(PR)} Fotos): {iou(alt,PR,labdir=W+"/pruef/labels")}')
log.append(f'IoU bisheriges Modell, nur Mapillary ({len(vfair)} Fotos): {r_alt}')
log.append(f'IoU neues Modell auf denselben {len(vfair)} Fotos: {iou(br,vfair)}')
if hfair:log.append(f'IoU bisheriges Modell, Hausfotos ({len(hfair)} Fotos): {h_alt}');log.append(f'IoU neues Modell, dieselben Hausfotos: {iou(br,hfair)}')
for l in log:print(l,flush=True)

# Export für die App: ein Modell statt Encoder + Kopf. Ausgang image_embeddings ist (bis auf Rundung) identisch mit dem bisherigen Encoder.
trunk=trunk.float().cpu();br=br.float().cpu();cm=Z.Combined(trunk,br).eval();Z.set_export(cm,True)
x=torch.rand(1,3,768,1024)
torch.onnx.export(cm,(x,),OUT+'/hausprobe_zweig.onnx',input_names=['batched_images'],output_names=['image_embeddings','classes'],
    dynamic_axes={'batched_images':{2:'h',3:'w'}},opset_version=17,dynamo=False)
try:
    import onnxruntime as ort
    s=ort.InferenceSession(OUT+'/hausprobe_zweig.onnx',providers=['CPUExecutionProvider']);e,c=s.run(None,{'batched_images':x.numpy()})
    e0=ort.InferenceSession(M+'/efficient_sam_vitt_encoder.onnx',providers=['CPUExecutionProvider']).run(None,{'batched_images':x.numpy()})[0]
    log.append(f'Export geprüft: image_embeddings weicht höchstens {float(np.abs(e-e0).max()):.1e} vom bisherigen Encoder ab, classes {list(c.shape)}, Datei {os.path.getsize(OUT+"/hausprobe_zweig.onnx")>>20} MB')
except Exception as ex:log.append(f'Exportprüfung fehlgeschlagen: {ex}')
print(log[-1],flush=True)

# Bilder: Vorschau (neu) und Vergleich Foto | bisher | neu auf Hausfotos
COL=np.array([[0,0,0],[224,72,58],[60,127,214],[242,194,48],[54,179,126]],np.uint8)
def over(im,p):
    m=np.array(Image.fromarray(COL[p]).resize(im.size,Image.NEAREST));k=np.array(Image.fromarray(p).resize(im.size,Image.NEAREST))[...,None]>0
    return Image.fromarray(np.where(k,(np.array(im)*.45+m*.55).astype(np.uint8),np.array(im)))
def pred(model,i):
    im=Image.open(f'{W}/images/{i}.jpg').convert('RGB');sc=1024/max(im.size)
    x=torch.from_numpy(np.asarray(im.resize((round(im.width*sc),round(im.height*sc))),dtype=np.float32).copy()).permute(2,0,1)[None]/255
    with torch.no_grad():return model(trunk.shared(F.interpolate(x,(1024,1024),mode='bilinear'))).argmax(1)[0].numpy().astype(np.uint8)
alt=alt.float().cpu()
sel=(hfair or vfair)[:8];g=Image.new('RGB',(3*320,240*len(sel)),'white')
for r_,i in enumerate(sel):
    im=Image.open(f'{W}/images/{i}.jpg').convert('RGB').resize((320,240))
    for c_,t in enumerate([im,over(im,pred(alt,i)),over(im,pred(br,i))]):g.paste(t,(c_*320,r_*240))
g.save(OUT+'/vergleich.jpg',quality=85)
tiles=[over(Image.open(f'{W}/images/{i}.jpg').convert('RGB').resize((320,240)),pred(br,i)) for i in vam[:12]];g=Image.new('RGB',(1280,720),'white')
for k,t in enumerate(tiles):g.paste(t,((k%4)*320,(k//4)*240))
g.save(OUT+'/vorschau.jpg',quality=85)
open(OUT+'/hausprobe_zweig.train.txt','w').write('\n'.join(sorted(set(tr)))+'\n')
open(OUT+'/bericht.txt','w').write('\n'.join(log+[f'Endstand IoU {r_all}',f'Fotos Training {len(tr)} Prüfung {len(va)}',man['source'],'EfficientSAM ViT-T (Apache 2.0, github.com/yformer/EfficientSAM), Zweig nachtrainiert'])+'\n')
print('FERTIG',flush=True)
