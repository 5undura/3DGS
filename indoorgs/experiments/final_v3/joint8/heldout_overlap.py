"""joint7h held-out images (Brush --eval-split-every 8 over joint/data images.bin sorted by name, i%8==0)
vs section-training eval sets (sections/<s>/data_eval/split.json eval_stable+eval_extra)."""
import json, os, sys, collections
sys.path.insert(0,'C:/3DGS/repo/indoorgs/src')
from indoorgs.colmap import model as cm
from pathlib import Path
ims=cm._read_images_bin(Path('C:/3DGS/final_v3/joint/data/sparse/0/images.bin'))
names=sorted(i.name for i in (ims.values() if isinstance(ims,dict) else ims))
have=set(os.listdir('C:/3DGS/final_v3/joint/data/images'))
held=[n for i,n in enumerate(names) if i%8==0]
print('registered',len(names),'with files',sum(n in have for n in names),'held-out',len(held))
ev={}
for s in os.listdir('C:/3DGS/final_v3/sections'):
    f=f'C:/3DGS/final_v3/sections/{s}/data_eval/split.json'
    if os.path.exists(f):
        d=json.load(open(f)); ev[s]=set(d.get('eval_stable',[]))|set(d.get('eval_extra',[]))
c=collections.Counter(); o=collections.Counter()
for n in held:
    s,b=n.split('__',1); c[s]+=1
    if b in ev.get(s,()): o[s]+=1
for s in sorted(c): print(f'{s}: held {c[s]}, also held out in section training {o[s]} ({100*o[s]/c[s]:.0f}%)')
json.dump(held,open('C:/3DGS/final_v3/joint8_heldout_list.json','w'))
