# Probe für Lehrer Version 3: Mask2Former (Swin-L, COCO-Panoptic; Code MIT, COCO-Markierungen CC BY 4.0) liefert eine
# vollständige Flächenkarte mit den COCO-Klassen roof, house, building, wall-*, window-*, door-stuff. Wird an den handkorrigierten
# Prüffotos gemessen (daten: pruefsatz/korrigiert-*.zip), bevor er alle Pakete markiert. Kein ADE20K.
# Ergebnis je Foto: <id>.png (COCO-Klassennummer je Bildpunkt) und <id>.npz (Wahrscheinlichkeiten der Gruppen auf 256 px).
# Aufruf: python3 lehrer3_probe.py <ordner mit korrigiert-*.zip> <ausgabeordner>   (TEIL/TEILE teilen die Fotos auf)
import sys,os,io,json,time,zipfile,numpy as np,torch
from PIL import Image
torch.set_num_threads(os.cpu_count() or 2)
IN,OUT=sys.argv[1],sys.argv[2];os.makedirs(OUT,exist_ok=True)
M=os.environ.get('M2F','facebook/mask2former-swin-large-coco-panoptic')
from transformers import AutoImageProcessor,Mask2FormerForUniversalSegmentation
t0=time.time();pp=AutoImageProcessor.from_pretrained(M);mm=Mask2FormerForUniversalSegmentation.from_pretrained(M).eval()
L=mm.config.id2label;print('Modell geladen',round(time.time()-t0),'s',len(L),'Klassen',flush=True)
def grp(n):
    n=n.lower()
    if n.startswith('roof'):return 1
    if n.startswith('window'):return 3
    if n.startswith('door'):return 4
    if n.startswith('wall') or n.startswith('house') or n.startswith('building'):return 2
    return 0
G=np.array([grp(L[k]) for k in range(len(L))]);json.dump({str(k):L[k] for k in range(len(L))},open(OUT+'/klassen.json','w'))
print('Gruppen:',{g:[L[k] for k in range(len(L)) if G[k]==g] for g in (1,2,3,4)},flush=True)
TE=int(os.environ.get('TEILE','1'));TI=int(os.environ.get('TEIL','0'));n=0
for f in sorted(x for x in os.listdir(IN) if x.endswith('.zip')):
    z=zipfile.ZipFile(f'{IN}/{f}');items=json.loads(z.read('manifest.json'))['items']
    for it in items[TI::TE]:
        i=it['id'];im=Image.open(io.BytesIO(z.read(f'images/{i}.jpg'))).convert('RGB');W,H=im.size;t1=time.time()
        with torch.no_grad():
            x=pp(images=im,return_tensors='pt');o=mm(**x)
            cl=o.class_queries_logits.softmax(-1)[0,:,:-1];mk=o.masks_queries_logits[0].sigmoid()
            seg=torch.einsum('qc,qhw->chw',cl,mk)                      # wie post_process_semantic_segmentation
            big=torch.nn.functional.interpolate(seg[None],size=(H,W),mode='bilinear',align_corners=False)[0]
            ids=big.argmax(0).numpy().astype(np.uint8)
            s256=torch.nn.functional.interpolate(seg[None],size=(256,256),mode='bilinear',align_corners=False)[0].numpy()
        gp=np.stack([s256[G==g].sum(0) for g in range(5)]);gp=gp/np.maximum(gp.sum(0,keepdims=True),1e-6)
        Image.fromarray(ids).save(f'{OUT}/{i}.png');np.savez_compressed(f'{OUT}/{i}.npz',p=(gp*255).astype(np.uint8))
        n+=1;print(n,i,f'{time.time()-t1:.1f} s',np.bincount(G[ids].ravel(),minlength=5)/ids.size,flush=True)
print('FERTIG',n,'Fotos in',round((time.time()-t0)/60,1),'min',flush=True)
