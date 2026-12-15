# overlap.py <merged dir> [cell] : voxels (cell m) occupied by splats (opacity>0.1) of more than one section, from merged/parts
import sys, numpy as np, glob, os
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))   # this repo's src
from indoorgs import plyio
d=sys.argv[1]; cell=float(sys.argv[2]) if len(sys.argv)>2 else 0.05
keys={}; names=[]
for f in sorted(glob.glob(os.path.join(d,"parts","*.ply"))):
    n=os.path.basename(f)[:-4]; names.append(n)
    F=plyio.read_fields(f,["x","y","z","opacity"]); P=np.stack([F["x"],F["y"],F["z"]],1); op=1/(1+np.exp(-F["opacity"]))
    for thr,tag in [(0.1,"t")]:
        k=np.unique(np.floor(P[op>thr]/cell).astype(np.int64),axis=0); keys[n]=k
    print(n, len(P), "vox", len(keys[n]))
# count sections per voxel
allk=np.concatenate([np.c_[keys[n], np.full(len(keys[n]),i)] for i,n in enumerate(names)])
v,inv,cnt=np.unique(allk[:,:3],axis=0,return_inverse=True,return_counts=True)
multi=cnt>1
print(f"voxels {len(v):,}  shared by >1 section {multi.sum():,} ({multi.mean()*100:.2f}%)")
inv=inv.ravel()
for i,n in enumerate(names):
    m=allk[:,3]==i; sh=multi[inv[m]]
    print(f"  {n}: {sh.sum():,} of {m.sum():,} voxels shared ({sh.mean()*100:.1f}%)")
# where: xy histogram of shared voxels (0.5 m bins) top 12
c=v[multi][:,:2]*cell; b=np.floor(c/0.5)*0.5
u,cc=np.unique(b,axis=0,return_counts=True); o=np.argsort(-cc)[:12]
print("hot spots (x,y 0.5 m):", [(float(u[j,0]),float(u[j,1]),int(cc[j])) for j in o])
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)),"overlap_last.npy"), v[multi]*cell)
