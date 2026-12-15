"""merge50 (= merge45 boxes, base joint7_nonan -> joint9 [no NaN/inf]): joint7 NaN-free copy + boxes grafted from merge41.
Inside each box: drop joint7 splats, take merge41 splats. Same 38-float layout in both."""
import os as _os, sys as _sys
PROJ = _os.environ.get("INDOORGS_PROJECT") or _sys.exit("set INDOORGS_PROJECT to the final_v3 project folder")   # was a lab-PC path
import json, sys, numpy as np
BASE=PROJ + '/joint9/out/export_30000.ply'
DONOR=PROJ + '/merged/building.ply'
OUT=PROJ + '/merged_m50/building.ply'
def box(n,x0,x1,y0,y1,z0,z1): return dict(name=n,x=[x0,x1],y=[y0,y1],z=[z0,z1])
BOXES=[box('r4_door_leaf',21.95,22.45,12.95,13.84,0.05,1.78),
       box('r6_streak_ywall0',30.40,34.35,15.55,16.10,0.10,1.85)]
# merge44: paper boxes tightened to merge41 red-splat extent (+-5cm x, +-6cm y), paper height only
PAPERS=[('y0',28.111,28.212,15.782,15.835,0.68,1.10),('y1',26.223,26.542,18.186,18.299,0.85,1.17),
        ('y1',27.851,27.993,18.177,18.206,0.85,1.17),('y1',29.319,29.63,18.165,18.311,0.85,1.17),
        ('y1',32.109,32.247,18.136,18.158,0.85,1.17),('y1',33.304,33.453,18.114,18.207,0.85,1.17)]
# merge45: papers widened x +-12cm and ~20cm into the room (wall side +-6cm kept), z unchanged
for w,x0,x1,y0,y1,z0,z1 in PAPERS:
    ya,yb=(y0-.06,y1+.20) if w=='y0' else (y0-.20,y1+.06)
    BOXES.append(box(f'r6_paper_{w}_{x0:.2f}',x0-.12,x1+.12,ya,yb,z0,z1))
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
hdr=hdr.replace('comment Exported from Brush\n','comment Exported from Brush\ncomment merge50: joint9 + merge41 graft boxes (papers widened inward)\n')
import re; hdr=re.sub(r'element vertex \d+',f'element vertex {n}',hdr)
with open(OUT,'wb') as f:
    f.write(hdr.encode('ascii')); np.ascontiguousarray(keep).tofile(f); np.ascontiguousarray(take).tofile(f)
info=dict(base=BASE,donor=DONOR,out=OUT,boxes=BOXES,dropped_base=int(ma.sum()),taken_donor=int(md.sum()),opacity_inf_clamped=ninf,total=n)
json.dump(info,open(OUT.replace('.ply','.graft.json'),'w'),indent=1)
print(json.dumps({k:v for k,v in info.items() if k!='boxes'}))
