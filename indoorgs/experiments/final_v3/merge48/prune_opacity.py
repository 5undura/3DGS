"""Drop splats with opacity (sigmoid of logit) below a threshold. No retraining.
usage: prune_opacity.py <in.ply> <out.ply> <threshold> <label>"""
import sys, re, json, numpy as np
src,dst,t,lab=sys.argv[1],sys.argv[2],float(sys.argv[3]),sys.argv[4]
with open(src,'rb') as f:
    h=b''
    while not h.endswith(b'end_header\n'): h+=f.readline()
n=int([l for l in h.split(b'\n') if l.startswith(b'element vertex')][0].split()[-1])
a=np.memmap(src,dtype='<f4',mode='r',offset=len(h),shape=(n,38))
op=1/(1+np.exp(-np.asarray(a[:,27],dtype=np.float64))); keep=op>=t
b=np.asarray(a[keep]); assert np.isfinite(b).all()
hd=h.decode('ascii'); hd=re.sub(r'element vertex \d+',f'element vertex {len(b)}',hd)
hd=hd.replace('comment Exported from Brush\n',f'comment Exported from Brush\ncomment {lab}: dropped opacity < {t}\n')
with open(dst,'wb') as f: f.write(hd.encode('ascii')); b.tofile(f)
opk=op[keep]; info=dict(src=src,out=dst,threshold=t,before=n,dropped=int(n-len(b)),after=int(len(b)),translucent_after=round(100*float((opk<0.5).mean()),1))
json.dump(info,open(dst.replace('.ply','.prune.json'),'w'),indent=1); print(json.dumps(info))
