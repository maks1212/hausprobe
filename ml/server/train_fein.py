# Feinmodell (Auftrag 029): Flächen auf 512 × 512 statt 128 × 128.
# Grund: Auf dem 128er-Raster erreichen selbst fehlerfreie Markierungen nur Dach .89 / Wand .93 / Fenster .83 / Tür .88 (Prüfsatz),
# Ziel 0,90 ist damit unerreichbar. Auf 512 liegt diese Decke bei .97/.98/.95/.97.
# Aufbau: Das bisherige App-Modell (v9, fest, nicht verändert) liefert die groben Flächen. Ein kleines Feinmodell sieht zusätzlich
# das Foto in 512 × 512 und die Bildmerkmale und korrigiert die groben Flächen (Start: genau v9, letzte Schicht mit 0 initialisiert).
# Aufruf: python3 train_fein.py <modelle-ordner> <arbeitsordner>   (braucht efficient_sam_vitt_encoder.onnx und hausprobe_flaechen_alt.onnx = v9)
# Einstellung: FEIN="ep=12,bs=16,lr=0.001,max=0"
# Ergebnis: <arbeitsordner>/out/hausprobe_fein.onnx (Eingänge image_embeddings [1,256,64,64] und image [1,3,512,512] RGB/255 auf 512 gestreckt,
# Ausgang classes [1,5,512,512]), bericht.txt, vergleich.jpg (Foto | v9 | fein | Handkorrektur), hausprobe_fein.train.txt
import sys,os,json,math,time,random,zlib,numpy as np,onnxruntime as ort,torch,torch.nn as nn,torch.nn.functional as F
from PIL import Image
torch.manual_seed(0);random.seed(0);np.random.seed(0)
TH=int(os.environ.get('THREADS',str(os.cpu_count() or 2)));torch.set_num_threads(TH)
DEV=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEV.type=='cuda':
    torch.backends.cudnn.benchmark=True
    if hasattr(ort,'preload_dlls'):
        try:ort.preload_dlls()
        except Exception as ex:print('preload_dlls',ex,flush=True)
PROV=(['CUDAExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() and DEV.type=='cuda' else [])+['CPUExecutionProvider']
print('Rechnet auf',torch.cuda.get_device_name(0) if DEV.type=='cuda' else 'Prozessor',flush=True)
M,W=sys.argv[1],sys.argv[2];OUT=W+'/out';FEAT=W+'/feat';GROB=W+'/grob';os.makedirs(OUT,exist_ok=True);os.makedirs(FEAT,exist_ok=True);os.makedirs(GROB,exist_ok=True)
NC=5;R=128;S=512;NAMES=['sonstiges','Dach','Wand','Fenster','Tür']
def parse(v):
    d=dict(ep=12,bs=16,lr=1e-3,max=0,mly_x=2,pr_x=0,hand_x=0)
    for kv in v.split(','):
        if '=' in kv:k,x=kv.split('=');d[k.strip()]=float(x) if k.strip()=='lr' else int(x)
    return d
NSKIP=[0];V=parse(os.environ.get('FEIN',''));print('Einstellung',V,flush=True)

man=json.load(open(W+'/manifest.json'));ids=[it['id'] for it in man['items'] if os.path.exists(f"{W}/images/{it['id']}.jpg") and os.path.exists(f"{W}/labels/{it['id']}.png")]
def quelle(i):return 'CMP' if i.startswith('cmp_') else 'Mapillary' if i.startswith('mly') else 'COCO'
random.shuffle(ids)
if V['max']:ids=ids[:V['max']]
# Prüffotos genau wie in train_flaechen.py (fest nach Prüfsumme), handkorrigierter Prüfsatz nie im Training.
SPLIT={it['id']:it.get('split','') for it in man['items']}
def pruef(i):return SPLIT.get(i)=='korrigiert' or zlib.crc32(i.encode())%5==0
mly=[i for i in ids if quelle(i)=='Mapillary'];rest=[i for i in ids if quelle(i)!='Mapillary'];nv=max(20,len(rest)//10)
va=[i for i in mly if pruef(i)]+rest[:nv];tr=rest[nv:]+[i for i in mly if not pruef(i)]*V['mly_x']
# hand_x: von Hand korrigierte Lernfotos (split hand) zusätzlich so oft
tr+=[i for i in mly if SPLIT.get(i)=='hand' and not pruef(i)]*V['hand_x'];print('Lernfotos von Hand',sum(1 for i in mly if SPLIT.get(i)=='hand' and not pruef(i)),'x',V['hand_x'],flush=True)
PR=sorted(f[:-4] for f in os.listdir(W+'/pruef/labels')) if os.path.isdir(W+'/pruef/labels') else [];PR=[i for i in PR if os.path.exists(f'{W}/images/{i}.jpg')];PRS=set(PR)
tr=[i for i in tr if i not in PRS];va=[i for i in va if i not in PRS]
vam=([i for i in va if quelle(i)=='Mapillary'] or va)[:600]
print('Training',len(tr),'Prüfung',len(vam),'Prüfsatz',len(PR),flush=True)

# 1) Bildmerkmale wie in der App (längste Seite 1024, RGB/255) und 2) grobe Flächen des bisherigen App-Modells (v9).
so=ort.SessionOptions();so.intra_op_num_threads=TH
def img1024(i):
    im=Image.open(f'{W}/images/{i}.jpg').convert('RGB');sc=1024/max(im.size)
    return np.asarray(im.resize((max(8,round(im.width*sc)),max(8,round(im.height*sc))),Image.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/255
alle=sorted(set(tr)|set(vam)|PRS);todo=[i for i in alle if not os.path.exists(f'{GROB}/{i}.npy')]
enc=None;alt=None;t0=time.time()
for k,i in enumerate(todo):
    if enc is None:
        enc=ort.InferenceSession(M+'/efficient_sam_vitt_encoder.onnx',so,providers=PROV);alt=ort.InferenceSession(M+'/hausprobe_flaechen_alt.onnx',so,providers=PROV)
        print('Merkmale mit',enc.get_providers()[0],flush=True)
        if DEV.type=='cuda' and enc.get_providers()[0]!='CUDAExecutionProvider':sys.exit('FEHLER: Merkmale würden auf dem Prozessor gerechnet, Abbruch')
    fp=f'{FEAT}/{i}.npy'
    try:
        if os.path.exists(fp):e=np.load(fp).astype(np.float32)[None]
        else:e=enc.run(None,{'batched_images':img1024(i)})[0];np.save(fp,e[0].astype(np.float16))
        np.save(f'{GROB}/{i}.npy',alt.run(None,{'image_embeddings':e})[0][0].astype(np.float16))
    except Exception as ex:
        print('übersprungen',i,ex,flush=True);NSKIP[0]+=1
        if NSKIP[0]>=50:sys.exit('FEHLER: 50 Fotos übersprungen, Abbruch (falsches Ausgangsmodell?)')
    if k%500==0:print(f'Merkmale {k}/{len(todo)}  noch etwa {round((time.time()-t0)/max(1,k)*(len(todo)-k)/60)} min',flush=True)
enc=None;alt=None
ok=lambda i:os.path.exists(f'{GROB}/{i}.npy') and os.path.exists(f'{FEAT}/{i}.npy')
tr=[i for i in tr if ok(i)];vam=[i for i in vam if ok(i)];PR=[i for i in PR if ok(i)]

class DS(torch.utils.data.Dataset):
    def __init__(s,items,aug,labdir=None):s.items=items;s.aug=aug;s.ld=labdir or W+'/labels'
    def __len__(s):return len(s.items)
    def __getitem__(s,k):
        i=s.items[k];im=Image.open(f'{W}/images/{i}.jpg').convert('RGB').resize((S,S),Image.BILINEAR)   # gestreckt wie die Merkmale
        y=np.array(Image.open(f'{s.ld}/{i}.png').convert('L').resize((S,S),Image.NEAREST),dtype=np.uint8);y[(y>4)&(y!=255)]=0   # uint8: wenig gemeinsamer Speicher
        x=np.asarray(im,dtype=np.uint8).transpose(2,0,1).copy()
        if s.aug and random.random()<.5:   # Helligkeit/Kontrast nur am Foto: das Feinmodell soll Kanten sehen, nicht Farben auswendig lernen
            a=random.uniform(.75,1.25);b=random.uniform(-20,20);x=np.clip(x.astype(np.float32)*a+b,0,255).astype(np.uint8)
        return torch.from_numpy(np.load(f'{FEAT}/{i}.npy')),torch.from_numpy(np.load(f'{GROB}/{i}.npy')),torch.from_numpy(x),torch.from_numpy(y)
NW=min(8,os.cpu_count() or 1) if DEV.type=='cuda' else 0
try:
    st=os.statvfs('/dev/shm');shm=st.f_bavail*st.f_frsize/2**30;print(f'/dev/shm frei {shm:.1f} GB',flush=True)
    if shm<2:NW=min(NW,2)
    if shm<.6:NW=0;print('Wenig gemeinsamer Speicher: Fotos ohne Hilfsprozesse laden (langsamer)',flush=True)
except Exception:pass
def loader(items,aug,bs,shuffle,labdir=None):
    return torch.utils.data.DataLoader(DS(items,aug,labdir),batch_size=bs,shuffle=shuffle,num_workers=NW,pin_memory=DEV.type=='cuda',drop_last=shuffle and len(items)>bs,prefetch_factor=2 if NW else None)

def cbr(a,b,st=1,k=3):return nn.Sequential(nn.Conv2d(a,b,k,stride=st,padding=k//2),nn.GroupNorm(4 if b>=16 else 1,b),nn.ReLU(inplace=True))
class Fein(nn.Module):
    def __init__(s):
        super().__init__()
        s.s1=cbr(3,16);s.s2=cbr(16,32,2);s.s3=cbr(32,64,2)                    # Foto: 512, 256, 128
        s.e=nn.Sequential(nn.Conv2d(256,64,1),nn.GroupNorm(4,64),nn.ReLU(inplace=True))   # Bildmerkmale 64 -> 128
        s.m128=nn.Sequential(cbr(64+64+NC,96),cbr(96,96),nn.Conv2d(96,32,1))
        s.m256=nn.Sequential(cbr(32+32,32),cbr(32,32),nn.Conv2d(32,16,1))
        s.m512=nn.Sequential(cbr(16+16,16));s.out=nn.Conv2d(16,NC,1)
        nn.init.zeros_(s.out.weight);nn.init.zeros_(s.out.bias)             # Start: genau die groben Flächen von v9
    def forward(s,e,img,grob):
        x=img-.5;f512=s.s1(x);f256=s.s2(f512);f128=s.s3(f256)
        lg=torch.log(grob.clamp_min(1e-4))
        h=s.m128(torch.cat([f128,F.interpolate(s.e(e*30.0),scale_factor=2.0,mode='bilinear',align_corners=False),lg],1))
        h=s.m256(torch.cat([F.interpolate(h,scale_factor=2.0,mode='bilinear',align_corners=False),f256],1))
        h=s.m512(torch.cat([F.interpolate(h,scale_factor=2.0,mode='bilinear',align_corners=False),f512],1))
        return F.interpolate(lg,scale_factor=4.0,mode='bilinear',align_corners=False)+s.out(h)
class Export(nn.Module):
    def __init__(s,m):super().__init__();s.m=m
    def forward(s,e,img,grob):return torch.softmax(s.m(e,img,grob),1)

def prep(b):
    e,g,x,y=b;return e.to(DEV,non_blocking=True).float(),g.to(DEV,non_blocking=True).float(),x.to(DEV,non_blocking=True).float()/255,y.to(DEV,non_blocking=True).long()
def iou(model,items,labdir=None):   # neues Modell und v9 (grob, bilinear vergrößert) auf 512 gegen dieselben Markierungen
    model.eval();I=np.zeros((2,NC));U=np.zeros((2,NC))
    with torch.no_grad():
        for b in loader(items,False,8,False,labdir):
            e,g,x,y=prep(b);v=y!=255
            for j,p in enumerate((model(e,x,g).argmax(1),F.interpolate(g,size=(S,S),mode='bilinear',align_corners=False).argmax(1))):
                for k in range(1,NC):I[j,k]+=((p==k)&(y==k)&v).sum().item();U[j,k]+=(((p==k)|(y==k))&v).sum().item()
    model.train();return [{NAMES[k]:round(float(I[j,k]/max(1,U[j,k])),3) for k in range(1,NC)} for j in (0,1)]
def wertung(r):return sum(r.values())

cnt=np.zeros(NC)
for i in random.sample(sorted(set(tr)),min(2000,len(set(tr)))):cnt+=np.bincount(np.array(Image.open(f'{W}/labels/{i}.png').convert('L').resize((R,R),Image.NEAREST)).ravel(),minlength=256)[:NC]
wt=torch.tensor((cnt.sum()/(NC*np.maximum(cnt,1)))**.5,dtype=torch.float32);wt=(wt/wt.mean()).to(DEV)
print('Gewichte',[round(float(v),2) for v in wt],flush=True)

model=Fein().to(DEV);E=V['ep'];bs=V['bs'];dl=loader(tr,True,bs,True)
opt=torch.optim.AdamW(model.parameters(),lr=V['lr'],weight_decay=1e-4)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=V['lr'],total_steps=max(1,E*len(dl)))
BUDGET=60*float(os.environ.get('MAX_MIN','120'));T0=time.time();best=-1;log=[]
r0=iou(model,vam);print('Start (= v9 vergrößert)',r0[0],flush=True)
for ep in range(E):
    tot=0;n=0;t0=time.time()
    for st,b in enumerate(dl):
        e,g,x,y=prep(b);o=model(e,x,g)
        vm=(y!=255).unsqueeze(1).float();p=torch.softmax(o,1)*vm;oh=F.one_hot(y.clamp(max=NC-1)*(y!=255),NC).permute(0,3,1,2).float()*vm
        dice=1-(2*(p*oh).sum((2,3))+1)/((p+oh).sum((2,3))+1)
        loss=F.cross_entropy(o,y,weight=wt,ignore_index=255)+dice[:,1:].mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step();tot+=loss.item()*len(y);n+=len(y)
        if ep==0 and st%200==0:print(f'  Schritt {st}/{len(dl)} nach {round(time.time()-t0)} s',flush=True)
    r=iou(model,vam)[0];msg=f'Durchgang {ep+1}/{E} Verlust {tot/max(1,n):.3f} {round((time.time()-t0)/60,1)} min IoU Mapillary 512 {r}'
    if wertung(r)>best:best=wertung(r);torch.save(model.state_dict(),OUT+'/fein.pt');msg+=' (bester Stand)'
    print(msg,flush=True)
    el=time.time()-T0
    if DEV.type=='cuda' and ep<E-1 and el+(el/(ep+1))>BUDGET:log.append(f'Zeitbudget: nach {ep+1} von {E} Durchgängen beendet');print(log[-1],flush=True);break
model.load_state_dict(torch.load(OUT+'/fein.pt',map_location=DEV));model.eval()
log.insert(0,f'Feinmodell 512 auf v9: ep={E},bs={bs},lr={V["lr"]}, {round((time.time()-T0)/60)} min')
n,a=iou(model,vam);log.append(f'IoU Mapillary 512 ({len(vam)} Fotos, Lehrer-Markierung): neu {n}  v9 vergrößert {a}')
if PR:n,a=iou(model,PR,W+'/pruef/labels');log.append(f'IoU Prüfsatz 512 (handkorrigiert, {len(PR)} Fotos): neu {n}  v9 vergrößert {a}')
for l in log:print(l,flush=True)

# Export: Feinmodell mit v9 zu einer Datei verbinden (Eingänge image_embeddings + image, Ausgang classes 512 × 512).
import onnx
from onnx import helper as h,compose
model=model.cpu();ex=Export(model)
XA=dict(input_names=['image_embeddings','image','grob'],output_names=['classes'],opset_version=17)
args=(torch.zeros(1,256,64,64),torch.zeros(1,3,S,S),torch.full((1,NC,R,R),.2))
try:torch.onnx.export(ex,args,OUT+'/fein_teil.onnx',dynamo=False,**XA)
except TypeError:torch.onnx.export(ex,args,OUT+'/fein_teil.onnx',**XA)
fm=compose.add_prefix(onnx.load(OUT+'/fein_teil.onnx'),'f_');vm9=compose.add_prefix(onnx.load(M+'/hausprobe_flaechen_alt.onnx'),'v_')
nodes=[h.make_node('Identity',['image_embeddings'],['v_image_embeddings']),*vm9.graph.node,
       h.make_node('Identity',['image_embeddings'],['f_image_embeddings']),h.make_node('Identity',['image'],['f_image']),h.make_node('Identity',['v_classes'],['f_grob']),
       *fm.graph.node,h.make_node('Identity',['f_classes'],['classes'])]
TF=onnx.TensorProto.FLOAT
g=h.make_graph(nodes,'hausprobe_fein',[h.make_tensor_value_info('image_embeddings',TF,[1,256,64,64]),h.make_tensor_value_info('image',TF,[1,3,S,S])],
               [h.make_tensor_value_info('classes',TF,[1,NC,S,S])],list(vm9.graph.initializer)+list(fm.graph.initializer))
op=max([o.version for o in fm.opset_import if o.domain in('','ai.onnx')]+[o.version for o in vm9.opset_import if o.domain in('','ai.onnx')])
mm=h.make_model(g,opset_imports=[h.make_opsetid('',op)]);mm.ir_version=max(fm.ir_version,vm9.ir_version)
onnx.checker.check_model(mm);onnx.save(mm,OUT+'/hausprobe_fein.onnx');os.remove(OUT+'/fein_teil.onnx')
# Prüfen: Datei = v9 + Feinmodell in PyTorch
i=(PR or vam)[0];e=np.load(f'{FEAT}/{i}.npy').astype(np.float32)[None]
x=np.asarray(Image.open(f'{W}/images/{i}.jpg').convert('RGB').resize((S,S),Image.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/255
yo=ort.InferenceSession(OUT+'/hausprobe_fein.onnx').run(None,{'image_embeddings':e,'image':x})[0]
gr=ort.InferenceSession(M+'/hausprobe_flaechen_alt.onnx').run(None,{'image_embeddings':e})[0]
with torch.no_grad():yt=ex(torch.from_numpy(e),torch.from_numpy(x),torch.from_numpy(gr)).numpy()
log.append(f'Export geprüft: Abweichung {abs(yo-yt).max():.1e}, classes {list(yo.shape)}, Datei {os.path.getsize(OUT+"/hausprobe_fein.onnx")/1e6:.1f} MB')
print(log[-1],flush=True)

# Vergleich: Foto | v9 | fein | Handkorrektur (bis 8 Prüfsatz-Fotos)
COL=np.array([[0,0,0],[224,72,58],[60,127,214],[242,194,48],[54,179,126]],np.uint8);rows=[]
def over(im,l):m=COL[np.minimum(l,4)];return Image.fromarray(np.where((l>0)[...,None]&(l<5)[...,None],(np.array(im)*.45+m*.55).astype(np.uint8),np.array(im)))
with torch.no_grad():
    for i in (PR or vam)[:8]:
        e,g,x,_=prep([t[None] for t in DS([i],False,W+'/pruef/labels' if PR else None)[0]]);e,g,x=e.cpu(),g.cpu(),x.cpu()
        im=Image.open(f'{W}/images/{i}.jpg').convert('RGB');w=300;hh=round(im.height*w/im.width);im=im.resize((w,hh))
        a=F.interpolate(g,size=(S,S),mode='bilinear').argmax(1)[0].numpy().astype(np.uint8);b=model(e,x,g).argmax(1)[0].numpy().astype(np.uint8)
        gt=np.array(Image.open(f'{W}/pruef/labels/{i}.png' if PR else f'{W}/labels/{i}.png').convert('L'))
        sz=lambda l:np.array(Image.fromarray(l).resize((w,hh),Image.NEAREST))
        r=Image.new('RGB',(4*w,hh));[r.paste(t,(k*w,0)) for k,t in enumerate([im,over(im,sz(a)),over(im,sz(b)),over(im,sz(gt))])];rows.append(r)
if rows:
    G=Image.new('RGB',(rows[0].width,sum(r.height for r in rows)),'white');y0=0
    for r in rows:G.paste(r,(0,y0));y0+=r.height
    G.save(OUT+'/vergleich.jpg',quality=85)
open(OUT+'/hausprobe_fein.train.txt','w').write('\n'.join(sorted(set(tr)))+'\n')
open(OUT+'/bericht.txt','w').write('\n'.join(log+[f'Fotos Training {len(set(tr))} Prüfung {len(vam)}',man.get('source','')])+'\n')
print('FERTIG',OUT+'/hausprobe_fein.onnx',flush=True)
