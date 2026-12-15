# slice.py layout room x0 x1 y0 y1 z0 z1 out.png [px_per_m] [xform.json]  -> corridor gray/blue, room red; overlap = magenta
import sys, json, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))   # this repo's src
from indoorgs import plyio
L=json.load(open(sys.argv[1]))["sections"]; room=sys.argv[2]
x0,x1,y0,y1,z0,z1=map(float,sys.argv[3:9]); out=sys.argv[9]; ppm=float(sys.argv[10]) if len(sys.argv)>10 else 100
X=json.load(open(sys.argv[11])) if len(sys.argv)>11 else None
def load(n):
    s=L[n]; M=np.array(s["matrix_4x4"]); f=plyio.read_fields(s["ply"],["x","y","z","opacity"])
    P=np.stack([f["x"],f["y"],f["z"]],1).astype(float); op=1/(1+np.exp(-f["opacity"])); P=P[op>0.5]@M[:3,:3].T+M[:3,3]
    return P
def xf(P,X):
    piv=np.array(X["pivot"]); x=X["x"]; s=x[4] if len(x)>4 else 1; c,sn=np.cos(x[2]),np.sin(x[2]); d=(P[:,:2]-piv)*s; q=P.copy()
    q[:,0]=piv[0]+c*d[:,0]-sn*d[:,1]+x[0]; q[:,1]=piv[1]+sn*d[:,0]+c*d[:,1]+x[1]; q[:,2]=P[:,2]*s+x[3]; return q
W=int((x1-x0)*ppm); H=int((y1-y0)*ppm)
img=np.zeros((H,W,3),np.float32)
for n,ch in [("corridor12",2),(room,0)]:
    P=load(n)
    if n==room and X: P=xf(P,X)
    P=P[(P[:,2]>z0)&(P[:,2]<z1)]
    i=((P[:,0]-x0)*ppm).astype(int); j=((y1-P[:,1])*ppm).astype(int); ok=(i>=0)&(j>=0)&(i<W)&(j<H)
    a=np.zeros((H,W)); np.add.at(a,(j[ok],i[ok]),1); a=np.clip(a/np.percentile(a[a>0],90),0,1)
    img[:,:,ch]=a
    if ch==2: img[:,:,1]=a*0.5
im=Image.fromarray((255*np.clip(img,0,1)).astype(np.uint8)); d=ImageDraw.Draw(im)
for gx in np.arange(np.ceil(x0*10)/10,x1,0.1):
    u=int((gx-x0)*ppm); d.line([(u,0),(u,6 if abs(gx-round(gx))>1e-6 else 16)],fill=(255,255,255))
    if abs(gx-round(gx))<1e-6: d.text((u+2,16),f"{gx:.0f}",fill=(255,255,255))
for gy in np.arange(np.ceil(y0*10)/10,y1,0.1):
    v=int((y1-gy)*ppm); d.line([(0,v),(6 if abs(gy-round(gy))>1e-6 else 16,v)],fill=(255,255,255))
    if abs(gy-round(gy))<1e-6: d.text((18,v-6),f"{gy:.0f}",fill=(255,255,255))
im.save(out); print(out, im.size)
