# Test 2: Dachvorsprung über den Dachumriss finden. Grounding DINO + SAM liefern Dach und Haus; entlang der
# Unterkante des Dachs (dort, wo darunter Wand ist) bekommt SAM Punkte und einen schmalen Kasten und schneidet
# das Band aus Stirnbrett, Untersicht und Rinne aus.
import sys,os,glob,torch,numpy as np
from PIL import Image,ImageDraw
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,SamModel,SamProcessor
torch.set_num_threads(os.cpu_count() or 2)
dp=AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-base');dm=AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-base').eval()
sp=SamProcessor.from_pretrained('facebook/sam-vit-large');sm=SamModel.from_pretrained('facebook/sam-vit-large').eval()
@torch.no_grad()
def sam(im,emb,boxes=None,points=None,multi=False):
  kw={}
  if boxes is not None:kw['input_boxes']=[boxes]
  if points is not None:kw['input_points']=[points];kw['input_labels']=[[[1]*len(p) for p in points]]
  bi=sp(im,return_tensors='pt',**kw);bi.pop('pixel_values',None)
  a={'image_embeddings':emb,'multimask_output':multi}
  for k in('input_boxes','input_points','input_labels'):
    if k in bi:a[k]=bi[k]
  o=sm(**a);m=sp.image_processor.post_process_masks(o.pred_masks,bi['original_sizes'],bi['reshaped_input_sizes'])[0].numpy()
  return m,o.iou_scores[0].numpy()
@torch.no_grad()
def run(im):
  W,H=im.size;inp=dp(images=im,text='house. building. roof.',return_tensors='pt');out=dm(**inp)
  r=dp.post_process_grounded_object_detection(out,inp.input_ids,threshold=.25,text_threshold=.2,target_sizes=[(H,W)])[0]
  B=[[max(0,b[0]),max(0,b[1]),min(W,b[2]),min(H,b[3])] for b in r['boxes'].tolist()];T=[str(t) for t in r.get('text_labels',r['labels'])]
  a=np.asarray(im).astype(np.float32).copy()
  if not B:return Image.fromarray(a.astype(np.uint8)),Image.fromarray(a.astype(np.uint8))
  si=sp(im,return_tensors='pt');emb=sm.get_image_embeddings(si['pixel_values'])
  M,_=sam(im,emb,boxes=B);M=M[:,0]
  roof=np.zeros((H,W),bool);bld=np.zeros((H,W),bool)
  for m,t in zip(M,T):
    if 'roof' in t:roof|=m
    else:bld|=m
  wall=bld&~roof
  b=a.copy();b[roof]=b[roof]*.5+np.array([220,60,40])*.5;b[wall]=b[wall]*.6+np.array([240,200,60])*.4
  # Unterkante des Dachs mit Wand darunter
  d=max(2,H//100);xs=[];ys=[]
  for x in range(W):
    c=np.where(roof[:,x])[0]
    if len(c)==0:continue
    y=c.max()
    if y+3*d<H and wall[y+d:y+3*d,x].mean()>.5:xs.append(x);ys.append(y)
  runs=[];cur=[]
  for x,y in zip(xs,ys):
    if cur and (x-cur[-1][0]>4 or abs(y-cur[-1][1])>H*.04):runs.append(cur);cur=[]
    cur.append((x,y))
  if cur:runs.append(cur)
  runs=[r_ for r_ in runs if len(r_)>W*.04]
  band=np.zeros((H,W),bool);dr=[]
  for r_ in runs:
    x0=r_[0][0];x1=r_[-1][0];yy=[p[1] for p in r_];h=max(6,int(H*.035))
    box=[x0,max(0,min(yy)-h),x1,min(H-1,max(yy)+h)]
    pts=[[float(x),float(y)] for x,y in r_[::max(1,len(r_)//4)][:5]]
    m,s=sam(im,emb,boxes=[box],points=[pts],multi=True);m=m[0]
    # kleinste plausible Maske, die schmal und lang ist
    best=None
    for k in range(m.shape[0]):
      mk=m[k]&(~np.zeros_like(m[k]));ar=mk.sum()
      if ar<20:continue
      if ar>(box[2]-box[0])*(box[3]-box[1])*1.5:continue
      if best is None or ar<best[1]:best=(k,ar)
    if best:band|=m[best[0]]
    dr.append((box,pts))
  c=a.copy();c[roof&~band]=c[roof&~band]*.5+np.array([220,60,40])*.5;c[band]=c[band]*.3+np.array([255,0,255])*.7
  o1=Image.fromarray(b.astype(np.uint8));o2=Image.fromarray(c.astype(np.uint8));g=ImageDraw.Draw(o2)
  for box,pts in dr:
    g.rectangle(box,outline=(0,255,255),width=2)
    for x,y in pts:g.ellipse([x-4,y-4,x+4,y+4],fill=(0,255,0))
  return o1,o2
fs=sorted(glob.glob(sys.argv[1]+'/*.jpg'))
rows=[]
for f in fs:
  im=Image.open(f).convert('RGB');sc=900/max(im.size)
  if sc<1:im=im.resize((round(im.width*sc),round(im.height*sc)))
  row=[im,*run(im)];w=420
  rows.append([x.resize((w,round(w*im.height/im.width))) for x in row]);print(f,flush=True)
W=430*3;H=sum(r[0].height+6 for r in rows)+24
out=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(out)
for i,t in enumerate(['Foto','Dach (rot) / Wand (gelb)','Dachvorsprung (magenta)']):d.text((i*430+4,6),t,fill='black')
y=24
for r in rows:
  for i,t in enumerate(r):out.paste(t,(i*430,y))
  y+=r[0].height+6
out.save(sys.argv[2],quality=85)
