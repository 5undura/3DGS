# vslice.py layout room x0 x1 ylo yhi out.png ppm : x-z elevation of points with ylo<y<yhi
import sys, json, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))   # this repo's src
from indoorgs import plyio
L=json.load(open(sys.argv[1]))["sections"]; room=sys.argv[2]; x0,x1,ya,yb=map(float,sys.argv[3:7]); out=sys.argv[7]; ppm=float(sys.argv[8])
z0,z1=(float(sys.argv[9]),float(sys.argv[10])) if len(sys.argv)>10 else (-0.2,3.2); W=int((x1-x0)*ppm); H=int((z1-z0)*ppm); img=np.zeros((H,W,3),np.float32)
for n,ch in [("corridor12",2),(room,0)]:
    s=L[n]; M=np.array(s["matrix_4x4"]); f=plyio.read_fields(s["ply"],["x","y","z","opacity"])
    P=np.stack([f["x"],f["y"],f["z"]],1).astype(float); op=1/(1+np.exp(-f["opacity"])); P=P[op>0.5]@M[:3,:3].T+M[:3,3]
    P=P[(P[:,1]>ya)&(P[:,1]<yb)]
    i=((P[:,0]-x0)*ppm).astype(int); j=((z1-P[:,2])*ppm).astype(int); ok=(i>=0)&(j>=0)&(i<W)&(j<H)
    a=np.zeros((H,W)); np.add.at(a,(j[ok],i[ok]),1); a=np.clip(a/np.percentile(a[a>0],90),0,1); img[:,:,ch]=a
    if ch==2: img[:,:,1]=a*0.5
im=Image.fromarray((255*img).astype(np.uint8)); d=ImageDraw.Draw(im)
for gz in np.arange(np.ceil(z0*10)/10,z1,0.1):
    v=int((z1-gz)*ppm); d.line([(0,v),(W,v)],fill=(70,70,70)); d.text((2,v-11),f"z{gz:.1f}",fill=(255,255,255))
for gx in np.arange(np.ceil(x0),x1,0.5):
    u=int((gx-x0)*ppm); d.line([(u,H-10),(u,H)],fill=(255,255,255)); d.text((u+2,H-22),f"{gx:.1f}",fill=(255,255,255))
im.save(out); print(out, im.size)
