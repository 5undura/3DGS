"""joint9 init: joint7 init.ply (merge34, Brush header) with opacity logit clamped to <= 15 (only change).
usage: clamp_init.py <in.ply> <out.ply> [max_logit]"""
import sys, numpy as np
src,dst=sys.argv[1],sys.argv[2]; mx=float(sys.argv[3]) if len(sys.argv)>3 else 15.0
with open(src,'rb') as f:
    h=b''
    while not h.endswith(b'end_header\n'): h+=f.readline()
n=int([l for l in h.split(b'\n') if l.startswith(b'element vertex')][0].split()[-1])
a=np.array(np.memmap(src,dtype='<f4',mode='r',offset=len(h),shape=(n,38)))
k=int((a[:,27]>mx).sum()); a[:,27]=np.minimum(a[:,27],mx)
with open(dst,'wb') as f: f.write(h); a.tofile(f)
print(f'{n} splats, clamped {k} opacity logits to {mx}')
