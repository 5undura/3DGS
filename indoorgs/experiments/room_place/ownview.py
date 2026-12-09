import sys, numpy as np
from PIL import Image, ImageDraw
z=np.load(sys.argv[1]+".npz"); a=np.load(sys.argv[1]+".img.npy"); lo=z["lo"]; cell=float(z["cell"]); H=a.shape[0]
x0,x1,y0,y1=map(float,sys.argv[3:7]); s=int(sys.argv[7]) if len(sys.argv)>7 else 3
i0,i1=int((x0-lo[0])/cell),int((x1-lo[0])/cell); r0,r1=H-int((y1-lo[1])/cell),H-int((y0-lo[1])/cell)
c=a[r0:r1,i0:i1]; im=Image.fromarray(c).resize((c.shape[1]*s,c.shape[0]*s),Image.NEAREST); d=ImageDraw.Draw(im)
for gx in range(int(np.ceil(x0)),int(x1)+1):
    u=int((gx-x0)/cell*s); d.line([(u,0),(u,8)],fill=(255,255,255)); d.text((u+2,8),str(gx),fill=(255,255,255))
for gy in range(int(np.ceil(y0)),int(y1)+1):
    v=int((y1-gy)/cell*s); d.line([(0,v),(8,v)],fill=(255,255,255)); d.text((10,v-5),str(gy),fill=(255,255,255))
d.text((10,im.size[1]-14)," ".join(f"{n}" for n in z["names"])+"  = gray red green blue yellow purple",fill=(255,255,255))
im.save(sys.argv[2]); print(im.size)
