# EfficientSAM ViT-T Bild-Encoder (Apache 2.0, github.com/yformer/EfficientSAM) mit einem zweiten, trainierbaren Zweig.
# Die ersten Blöcke sind gemeinsam und fest. Danach gibt es zwei Wege:
#   fest:   die letzten N Blöcke + Hals wie im Original -> image_embeddings (für das Antippen mit SAM, unverändert)
#   Zweig:  Kopie der letzten N Blöcke + Hals, nachtrainiert, plus Flächen-Kopf -> classes (Dach, Wand, Fenster, Tür)
# So bleibt das Antippen exakt wie bisher, und die Flächenerkennung bekommt Merkmale, die für Häuser gelernt sind.
import math,copy,torch,torch.nn as nn,torch.nn.functional as F
WEIGHTS_URL='https://github.com/yformer/EfficientSAM/raw/main/weights/efficient_sam_vitt.pt'
DIM,HEADS,DEPTH,G=192,3,12,64

class LayerNorm2d(nn.Module):
    def __init__(s,c,eps=1e-6):super().__init__();s.weight=nn.Parameter(torch.ones(c));s.bias=nn.Parameter(torch.zeros(c));s.eps=eps
    def forward(s,x):
        u=x.mean(1,keepdim=True);v=(x-u).pow(2).mean(1,keepdim=True)
        return s.weight[:,None,None]*((x-u)/torch.sqrt(v+s.eps))+s.bias[:,None,None]
class Attention(nn.Module):
    def __init__(s,dim,heads):super().__init__();s.h=heads;s.qkv=nn.Linear(dim,dim*3,bias=True);s.proj=nn.Linear(dim,dim)
    def forward(s,x):
        B,N,C=x.shape;q,k,v=s.qkv(x).reshape(B,N,3,s.h,C//s.h).permute(2,0,3,1,4)
        if s.training or not getattr(s,'export',False):o=F.scaled_dot_product_attention(q,k,v)   # schnell auf der Grafikkarte
        else:o=torch.softmax((q@k.transpose(-2,-1))*(C//s.h)**-.5,-1)@v                     # ONNX-Export wie im Original
        return s.proj(o.transpose(1,2).reshape(B,N,C))
class Mlp(nn.Module):
    def __init__(s,d,h):super().__init__();s.fc1=nn.Linear(d,h);s.act=nn.GELU();s.fc2=nn.Linear(h,d)
    def forward(s,x):return s.fc2(s.act(s.fc1(x)))
class Block(nn.Module):
    def __init__(s,dim,heads):super().__init__();s.norm1=nn.LayerNorm(dim,eps=1e-6);s.attn=Attention(dim,heads);s.norm2=nn.LayerNorm(dim,eps=1e-6);s.mlp=Mlp(dim,dim*4)
    def forward(s,x):x=x+s.attn(s.norm1(x));return x+s.mlp(s.norm2(x))
def neck():return nn.Sequential(nn.Conv2d(DIM,256,1,bias=False),LayerNorm2d(256),nn.Conv2d(256,256,3,padding=1,bias=False),LayerNorm2d(256))

class Trunk(nn.Module):
    """Original-Encoder, aufgeteilt in gemeinsamen Teil (Blöcke 0..12-N) und festen Rest."""
    def __init__(s,n):
        super().__init__();s.n=n;s.patch=nn.Conv2d(3,DIM,16,16);s.pos_embed=nn.Parameter(torch.zeros(1,197,DIM))
        s.blocks=nn.ModuleList([Block(DIM,HEADS) for _ in range(DEPTH)]);s.neck=neck()
        s.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1),False);s.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1),False)
    def load_sam(s,path):
        sd=torch.load(path,map_location='cpu');sd=sd.get('model',sd);m={}
        for k,v in sd.items():
            if not k.startswith('image_encoder.'):continue
            k=k[14:].replace('patch_embed.proj.','patch.');m[k]=v
        missing,unexp=s.load_state_dict(m,strict=False);assert not [k for k in missing if k not in('mean','std')] and not unexp,(missing,unexp)
        # Positionen fest auf 64x64 umrechnen (wie get_abs_pos im Original), dann ist der Export einfach.
        p=s.pos_embed.data[:,1:].reshape(1,14,14,DIM).permute(0,3,1,2)
        s.register_buffer('pos64',F.interpolate(p,size=(G,G),mode='bicubic',align_corners=False).permute(0,2,3,1).reshape(1,G*G,DIM).contiguous(),False)
        return s
    def shared(s,img):  # img: [B,3,H,W] RGB 0..1, beliebige Größe (wird wie im Original auf 1024x1024 gestreckt)
        if img.shape[2]!=1024 or img.shape[3]!=1024:img=F.interpolate(img,(1024,1024),mode='bilinear')
        x=s.patch((img-s.mean)/s.std).flatten(2).transpose(1,2)+s.pos64
        for b in s.blocks[:DEPTH-s.n]:x=b(x)
        return x            # [B,4096,192]
    def tail(s,x):
        for b in s.blocks[DEPTH-s.n:]:x=b(x)
        return s.neck(x.transpose(1,2).reshape(x.shape[0],DIM,G,G))

class Branch(nn.Module):
    """Trainierbare Kopie der letzten N Blöcke und des Halses, danach der Flächen-Kopf."""
    def __init__(s,trunk,head):
        super().__init__();s.blocks=copy.deepcopy(trunk.blocks[DEPTH-trunk.n:]);s.neck=copy.deepcopy(trunk.neck);s.head=head
    def forward(s,x):
        for b in s.blocks:x=b(x)
        return s.head(s.neck(x.transpose(1,2).reshape(x.shape[0],DIM,G,G)))   # Logits [B,5,128,128]

class Combined(nn.Module):
    """Für die App: ein Modell, Eingang batched_images, Ausgänge image_embeddings (unverändert) und classes (Wahrscheinlichkeiten)."""
    def __init__(s,trunk,branch):super().__init__();s.t=trunk;s.b=branch
    def forward(s,img):
        x=s.t.shared(img);return s.t.tail(x),torch.softmax(s.b(x),1)
def set_export(m,on=True):
    for mod in m.modules():
        if isinstance(mod,Attention):mod.export=on

class Head(nn.Module):  # wie in train_flaechen.py (ohne ppm/att), damit das Modell v8 als Startpunkt geladen werden kann
    def __init__(s,ch=192,tiefe=6,NC=5):
        super().__init__()
        s.inp=nn.Sequential(nn.Conv2d(256,ch,1),nn.GroupNorm(8,ch),nn.ReLU(inplace=True))
        L=[]
        for d in [1,2,4,8,1,2,4,8][:tiefe]:L+=[nn.Conv2d(ch,ch,3,padding=d,dilation=d),nn.GroupNorm(8,ch),nn.ReLU(inplace=True)]
        s.body=nn.Sequential(*L)
        s.up=nn.Sequential(nn.ConvTranspose2d(ch,48,2,stride=2),nn.GroupNorm(8,48),nn.ReLU(inplace=True),nn.Conv2d(48,48,3,padding=1),nn.ReLU(inplace=True))
        s.out=nn.Conv2d(48,NC,1)
    def forward(s,e):
        x=s.inp(e*30.0);x=x+s.body(x);return s.out(s.up(x))
def head_from_onnx(path):
    """Kopf aus dem bisherigen App-Modell (ONNX) zurücklesen. GroupNorm-Gewichte stehen dort als Mul/Add-Konstanten in Reihenfolge."""
    import onnx;from onnx import numpy_helper as nh
    g=onnx.load(path).graph;W={t.name:torch.from_numpy(nh.to_array(t).copy()) for t in g.initializer}
    ch=W['h.inp.0.weight'].shape[0];tiefe=sum(1 for k in W if k.startswith('h.body.') and k.endswith('.weight'))
    h=Head(ch,tiefe);sd={}
    for k,v in W.items():
        if k.startswith('h.'):sd[k[2:]]=v
    gn=[m for m in h.modules() if isinstance(m,nn.GroupNorm)]
    # Konstanten der GroupNorms (Mul=Gewicht, Add=Versatz) in Reihenfolge des Graphen
    cs=[];seen=set()
    for n in g.node:
        if n.op_type in('Mul','Add'):
            for i in n.input:
                if i.startswith('onnx::') and i in W and i not in seen and W[i].dim()==3:seen.add(i);cs.append(W[i])
    assert len(cs)==2*len(gn),(len(cs),len(gn))
    names={id(m):n for n,m in h.named_modules()}
    for k,m in enumerate(gn):sd[names[id(m)]+'.weight']=cs[2*k].flatten();sd[names[id(m)]+'.bias']=cs[2*k+1].flatten()
    h.load_state_dict(sd);return h
