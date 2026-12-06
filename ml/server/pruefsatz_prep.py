# Handkorrigierten Prüfsatz (Branch "daten", Ordner pruefsatz/, Dateien korrigiert-*.zip = Export der Label-Seite) auspacken.
# Diese Fotos sind der Maßstab für die Erkennung: nie im Training, nur zum Messen.
# Ergebnis: <arbeitsordner>/pruef/labels/<id>.png (0-4, 255 = nicht werten: Dachvorsprung, Rinne) und, falls nötig, images/<id>.jpg.
# Die id ist die Mapillary-Nummer (die Label-Seite speichert sie als name).
# Aufruf: python3 pruefsatz_prep.py <arbeitsordner> <repo>
import sys,os,io,json,zipfile,subprocess,numpy as np
from PIL import Image
W,REPO=sys.argv[1],sys.argv[2];D=W+'/pruef'
def git(*a):return subprocess.run(['git','-C',REPO,*a],capture_output=True,check=False)
if git('fetch','-q','origin','+refs/heads/daten:refs/remotes/origin/daten').returncode:print('kein Branch daten');sys.exit(0)
fs=sorted(f for f in git('ls-tree','-r','--name-only','refs/remotes/origin/daten').stdout.decode().split() if f.startswith('pruefsatz/korrigiert') and f.endswith('.zip'))
if not fs:print('Prüfsatz: noch keine korrigierten Fotos');sys.exit(0)
os.makedirs(D+'/labels',exist_ok=True);os.makedirs(W+'/images',exist_ok=True);n=0
for f in fs:
    z=zipfile.ZipFile(io.BytesIO(git('show',f'refs/remotes/origin/daten:{f}').stdout))
    for it in json.loads(z.read('manifest.json'))['items']:
        i=it.get('name') or it['id'];i=os.path.splitext(os.path.basename(str(i)))[0]
        if f'labels/{it["id"]}.png' not in z.namelist():continue
        lab=np.array(Image.open(io.BytesIO(z.read(f'labels/{it["id"]}.png'))).convert('L'));lab[lab>4]=255
        Image.fromarray(lab.astype(np.uint8)).save(f'{D}/labels/{i}.png')
        if not os.path.exists(f'{W}/images/{i}.jpg'):open(f'{W}/images/{i}.jpg','wb').write(z.read(f'images/{it["id"]}.jpg'))
        n+=1
print('Prüfsatz:',n,'handkorrigierte Fotos',flush=True)
