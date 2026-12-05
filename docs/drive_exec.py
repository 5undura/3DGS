# drive_plan.P 와 ID_MOVES 를 rclone 으로 실행 (드라이브 안 이동, 링크 ID 유지). 로그 C:/3DGS/drive_exec.log.
# 원래 후보가 모두 없고 새 위치가 있으면 이미 옮긴 것으로 보고 건너뜀. --dry 는 확인만.
import subprocess, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from drive_plan import P
RC = r'C:\Users\CAU\AppData\Local\Microsoft\WinGet\Packages\Rclone.Rclone_Microsoft.Winget.Source_8wekyb3d8bbwe\rclone-v1.76.0-windows-amd64\rclone.exe'
ROOT = 'gdrive:3DGS/'
# 3_학습결과/5차_IndoorGS_5090/3차 안 사용자가 드라이브에서 푼 폴더 (같은 이름 ext_c1_v3 가 2개라 ID 로).
# (폴더 ID, 그 안의 경로 또는 '' = 남은 전부, 새 위치)
V3, V3X, V3B, DS = '1oLoT2iL5m7zxYj7_uTnZib2QICBDgfxI', '1GPv3SKChVhYL0AlXE2gvxjHIzzPeHQXj', '14VlZrH9rKgt5O7LzgB466X0WRW0pE2sV', '1y9Cmz3KkFRVFN-7kyBL_KHojBI9Wu3vR'
ID_MOVES = [
    (V3, 'sections/corridor1/train/lichtfeld_default_3', '3_학습결과/5차_LingBot/1_v3_LichtFeld_default'),
    (V3, '', '2_정합데이터/5차_LingBot/1_v3'),
    (V3X, '', '2_정합데이터/5차_LingBot/1_v3_추가'),
    (V3B, 'sections/corridor1/train/lichtfeld_default_4', '3_학습결과/5차_LingBot/1_v3b_LichtFeld_default'),
    (V3B, '', '2_정합데이터/5차_LingBot/1_v3b'),
    (DS, '', '2_정합데이터/5차_LingBot/1_LingBot_깊이샘플'),
]
AFTER = [('3_학습결과/5차_LingBot/1_v3_LichtFeld_default/splat.ply', '3_학습결과/5차_LingBot/1_v3_LichtFeld_default/1_LichtFeld_default_v3.ply'),
         ('3_학습결과/5차_LingBot/1_v3b_LichtFeld_default/splat.ply', '3_학습결과/5차_LingBot/1_v3b_LichtFeld_default/1_LichtFeld_default_v3b.ply')]
log = open('C:/3DGS/drive_exec.log', 'a', encoding='utf-8')
def rc(*a):
    r = subprocess.run([RC, *a], capture_output=True, text=True, encoding='utf-8', errors='replace')
    out = '\n'.join(l for l in (r.stdout + r.stderr).splitlines() if 'client_id' not in l)
    return r.returncode, out.strip()
_ls = {}   # 폴더 -> 그 안 이름들 (한 번만 물어봄)
def _names(d):
    if d not in _ls:
        import json
        code, out = rc('lsjson', ROOT + d, '--no-modtime', '--no-mimetype')
        try: _ls[d] = {e['Name'] for e in json.loads(out[out.index('['):])} if code == 0 else set()
        except ValueError: _ls[d] = set()
    return _ls[d]
def exists(p):
    d, _, n = p.rstrip('/').rpartition('/')
    return n in _names(d)
def moved(a, b):
    for p, add in ((a, False), (b, True)):
        d, _, n = p.rstrip('/').rpartition('/')
        if d in _ls: (_ls[d].add if add else _ls[d].discard)(n)
    _ls.pop(a.rstrip('/'), None)
def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()
dry = '--dry' in sys.argv
bad = 0
for i, (t, cands, b) in enumerate(P, 1):
    a = next((c for c in cands if exists(c)), None)
    if t.startswith('삭제'):
        if a is None: msg = '이미 없음'
        elif dry: msg = 'dry'
        else:
            code, out = rc('purge', ROOT + a)   # 휴지통으로 (drive_use_trash 기본 true)
            msg = f'rc {code} {out[-200:]}'; bad += code != 0
    elif a is None:
        msg = '건너뜀: 이미 옮김' if exists(b) else '원래 없음!'; bad += msg.startswith('원래')
    elif exists(b):
        msg = '새 위치가 이미 있음 - 건너뜀!'; bad += 1
    elif dry: msg = f'dry ok ({a})'
    else:
        code, out = rc('moveto', ROOT + a, ROOT + b)
        if code == 0: moved(a, b)
        msg = f'rc {code} {out[-200:]}'; bad += code != 0
    say(f'{i:3d} {t} {cands[0]} -> {b}: {msg}')
for fid, sub, b in ID_MOVES:
    src = f'gdrive,root_folder_id={fid}:{sub}'
    if dry:
        code, out = rc('size', src); msg = 'dry ' + out.replace('\n', ' ')[-120:]
    else:
        code, out = rc('move', src, ROOT + b, '--drive-server-side-across-configs', '--delete-empty-src-dirs', '--transfers', '8', '-v')
        srv = out.count('server-side') + out.count('Moved')
        msg = f'rc {code} (moved lines {srv}) {out[-200:]}'; bad += code != 0
    say(f'ID {fid[:8]}/{sub} -> {b}: {msg}')
for a, b in AFTER:
    if dry: msg = 'dry'
    elif exists(a):
        code, out = rc('moveto', ROOT + a, ROOT + b); moved(a, b); msg = f'rc {code} {out[-200:]}'; bad += code != 0
    else: msg = '건너뜀' if exists(b) else '없음!'
    say(f'이름 {a} -> {b}: {msg}')
say(f'문제 {bad}')
