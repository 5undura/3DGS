"""Per-export health table: splat count, NaN rows, opacity +-inf rows, translucent (opacity<0.5) share.
usage: nan_table.py <out_dir> [label]  -> markdown rows to stdout"""
import sys, glob, os, numpy as np
d=sys.argv[1]; lab=sys.argv[2] if len(sys.argv)>2 else os.path.basename(os.path.dirname(d))
print(f'| run | export | splats | NaN rows | opacity +inf | opacity -inf | other inf rows | translucent |')
print('|---|---|---|---|---|---|---|---|')
for p in sorted(glob.glob(os.path.join(d,'export_*.ply'))):
    with open(p,'rb') as f:
        h=b''
        while not h.endswith(b'end_header\n'): h+=f.readline()
    n=int([l for l in h.split(b'\n') if l.startswith(b'element vertex')][0].split()[-1])
    a=np.memmap(p,dtype='<f4',mode='r',offset=len(h),shape=(n,38))
    nanr=0; pinf=0; ninf=0; oth=0; tr=0; fin=0
    for i in range(0,n,2_000_000):
        b=np.asarray(a[i:i+2_000_000]); nanm=np.isnan(b).any(1); nanr+=int(nanm.sum())
        o=b[:,27]; pinf+=int(np.isposinf(o).sum()); ninf+=int(np.isneginf(o).sum())
        inf_other=np.isinf(np.delete(b,27,axis=1)).any(1); oth+=int(inf_other.sum())
        ok=~nanm; op=1/(1+np.exp(-np.clip(o[ok],-50,50))); tr+=int((op<0.5).sum()); fin+=int(ok.sum())
    print(f'| {lab} | {os.path.basename(p)[7:12]} | {n:,} | {nanr:,} | {pinf:,} | {ninf:,} | {oth:,} | {100*tr/fin:.1f}% |', flush=True)
