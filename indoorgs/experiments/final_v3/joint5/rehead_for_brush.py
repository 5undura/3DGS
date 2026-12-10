import sys, shutil
src, dst = sys.argv[1], sys.argv[2]
with open(src,'rb') as f:
    h=b''
    while not h.endswith(b'end_header\n'): h+=f.readline()
    lines=[l for l in h.split(b'\n') if l and not l.startswith(b'comment')]
    new=[lines[0],lines[1],b'comment Exported from Brush',b'comment Vertical axis: y',b'comment SH degree: 2']+lines[2:]
    with open(dst,'wb') as g:
        g.write(b'\n'.join(new)+b'\n'); shutil.copyfileobj(f,g,1<<24)
