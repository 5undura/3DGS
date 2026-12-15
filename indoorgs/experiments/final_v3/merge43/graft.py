"""merge43: joint7 NaN-free copy + boxes grafted from merge41.
Inside each box: drop joint7 splats, take merge41 splats. Same 38-float layout in both."""
import os as _os, sys as _sys
PROJ = _os.environ.get("INDOORGS_PROJECT") or _sys.exit("set INDOORGS_PROJECT to the final_v3 project folder")   # was a lab-PC path
import json, sys, numpy as np
BASE=PROJ + '/joint7/joint7_nonan.ply'
DONOR=PROJ + '/merged/building.ply'
OUT=PROJ + '/merged_m43/building.ply'
def box(n,x0,x1,y0,y1,z0,z1): return dict(name=n,x=[x0,x1],y=[y0,y1],z=[z0,z1])
BOXES=[box('r4_door_leaf',21.95,22.45,12.95,13.84,0.05,1.78),
       box('r6_streak_ywall0',30.40,34.35,15.55,16.10,0.10,1.85)]
for x in (28.05,):            BOXES.append(box(f'r6_paper_y0_{x}',x-.3,x+.3,15.55,16.0,0.6,1.5))
for x in (26.35,27.85,29.6,32.1,33.35): BOXES.append(box(f'r6_paper_y1_{x}',x-.3,x+.3,17.85,18.35,0.6,1.6))
def load(p):
    with open(p,'rb') as f:
        h=b''
        while not h.endswith(b'end_header\n'): h+=f.readline()
    n=int([l for l in h.split(b'\n') if l.startswith(b'element vertex')][0].split()[-1])
    return h,np.memmap(p,dtype='<f4',mode='r',offset=len(h),shape=(n,38))
def inside(xyz):
    m=np.zeros(len(xyz),bool)
    for b in BOXES:
        m|=((xyz[:,0]>=b['x'][0])&(xyz[:,0]<b['x'][1])&(xyz[:,1]>=b['y'][0])&(xyz[:,1]<b['y'][1])&(xyz[:,2]>=b['z'][0])&(xyz[:,2]<b['z'][1]))
    return m
hb,a=load(BASE); hd,d=load(DONOR)
ma=inside(np.asarray(a[:,35:38])); md=inside(np.asarray(d[:,35:38]))
keep=np.array(a[~ma]); take=d[md]
# joint7 has opacity logit +inf rows (renders as opacity 1); clamp so Unity gets finite values
ninf=int(np.isinf(keep[:,27]).sum()); keep[:,27]=np.clip(np.nan_to_num(keep[:,27],posinf=20.0,neginf=-20.0),-20,20)
assert np.isfinite(keep).all()
assert np.isfinite(take).all()
n=len(keep)+len(take)
hdr=hb.decode('ascii')
hdr=hdr.replace('comment Exported from Brush\n','comment Exported from Brush\ncomment merge43: joint7_nonan + merge41 graft boxes\n')
import re; hdr=re.sub(r'element vertex \d+',f'element vertex {n}',hdr)
with open(OUT,'wb') as f:
    f.write(hdr.encode('ascii')); np.ascontiguousarray(keep).tofile(f); np.ascontiguousarray(take).tofile(f)
info=dict(base=BASE,donor=DONOR,out=OUT,boxes=BOXES,dropped_base=int(ma.sum()),taken_donor=int(md.sum()),opacity_inf_clamped=ninf,total=n)
json.dump(info,open(OUT.replace('.ply','.graft.json'),'w'),indent=1)
print(json.dumps({k:v for k,v in info.items() if k!='boxes'}))
