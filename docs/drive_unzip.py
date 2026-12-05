# 드라이브의 zip 을 받아 풀고, 풀린 내용을 제자리에 올린 뒤 원본 zip 은 _zip/ 으로 옮김 (지우지 않음).
# zip 안이 폴더 하나로 시작하면 그 폴더 안 내용을 올림. 올린 뒤 rclone check 로 맞는지 확인하고 나서만 zip 을 옮김.
# 로그 C:/3DGS/drive_unzip.log. 받은 파일·푼 파일은 C:/3DGS/dl/uz/<번호> (끝나면 지움).
import subprocess, sys, os, zipfile, shutil
RC = r'C:\Users\CAU\AppData\Local\Microsoft\WinGet\Packages\Rclone.Rclone_Microsoft.Winget.Source_8wekyb3d8bbwe\rclone-v1.76.0-windows-amd64\rclone.exe'
ROOT = 'gdrive:3DGS/'
TMP = 'C:/3DGS/dl/uz'
# (zip 위치 후보들, 풀어서 넣을 곳, _zip 안 이름)
Z = [
    (['2_정합데이터/5차_LingBot/1/1_LingBot_자세_2499장.zip'], '2_정합데이터/5차_LingBot/1_LingBot_자세_2499장', '1_LingBot_자세_2499장.zip'),
    (['2_정합데이터/5차_LingBot/1/1_external입력_small.zip'], '2_정합데이터/5차_LingBot/1_external입력_small', '1_external입력_small.zip'),
    (['2_정합데이터/5차_LingBot/2/2_LingBot_깊이샘플.zip'], '2_정합데이터/5차_LingBot/2_LingBot_깊이샘플', '2_LingBot_깊이샘플.zip'),
    (['4_실험/사진절반_510장/1_사진절반_정합.zip'], '2_정합데이터/5차_사진절반_510장', '1_사진절반_정합.zip'),
    (['4_게임빌드/NoClip_AfterSchool_VR.zip'], '4_게임빌드/NoClip_AfterSchool_VR', 'NoClip_AfterSchool_VR.zip'),
    (['4_게임빌드/RTX 50시리즈용 LichtFeld/LichtFeld-Studio-v0.5.4.3-sm120.zip'], '4_게임빌드/RTX 50시리즈용 LichtFeld/LichtFeld-Studio-v0.5.4.3-sm120', 'LichtFeld-Studio-v0.5.4.3-sm120.zip'),
    (['1_촬영영상/3차/3.zip'], '1_촬영영상/3차', '3차_촬영_3.zip'),
]
log = open('C:/3DGS/drive_unzip.log', 'a', encoding='utf-8')
def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()
def rc(*a):
    r = subprocess.run([RC, *a], capture_output=True, text=True, encoding='utf-8', errors='replace')
    return r.returncode, '\n'.join(l for l in (r.stdout + r.stderr).splitlines() if 'client_id' not in l).strip()
def exists(p):
    return rc('lsjson', '--stat', ROOT + p)[0] == 0
def name_of(info):
    n = info.filename
    if not (info.flag_bits & 0x800):          # UTF-8 표시 없으면 한글은 cp949 로 저장된 것
        try: n = n.encode('cp437').decode('cp949')
        except UnicodeError: pass
    return n
def extract(zp, out):
    with zipfile.ZipFile(zp) as z:
        infos = z.infolist()
        names = [name_of(i).replace('\\', '/') for i in infos]
        tops = {n.split('/')[0] for n in names if n.strip('/')}
        strip = len(tops) == 1 and all('/' in n.strip('/') or n.endswith('/') for n in names if n.strip('/'))
        for info, n in zip(infos, names):
            parts = [p for p in n.split('/') if p not in ('', '.', '..')]
            if strip: parts = parts[1:]
            if not parts: continue
            dst = os.path.join(out, *parts)
            if n.endswith('/'):
                os.makedirs(dst, exist_ok=True); continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(info) as s, open(dst, 'wb') as d: shutil.copyfileobj(s, d, 1 << 20)
        return len(infos), strip, sorted(tops)[:3]
bad = 0
for k, (cands, dst, zname) in enumerate(Z, 1):
    src = next((c for c in cands if exists(c)), None)
    if src is None:
        say(f'[{k}] {cands[0]}: zip 없음 (' + ('이미 _zip 에 있음' if exists('_zip/' + zname) else '확인 필요!') + ')')
        bad += not exists('_zip/' + zname); continue
    w = f'{TMP}/{k}'; shutil.rmtree(w, ignore_errors=True); os.makedirs(w + '/x')
    say(f'[{k}] 받기 {src}')
    code, out = rc('copyto', ROOT + src, f'{w}/a.zip', '--drive-chunk-size', '64M')
    if code: say(f'[{k}] 받기 실패 {out[-300:]}'); bad += 1; continue
    n, strip, tops = extract(f'{w}/a.zip', f'{w}/x')
    say(f'[{k}] 풀기 {n}개 (맨 위 {tops}, 맨 위 폴더 벗김 {strip}) -> 올리기 {dst}')
    code, out = rc('copy', f'{w}/x', ROOT + dst, '--transfers', '8', '--checkers', '16', '--drive-chunk-size', '64M')
    if code: say(f'[{k}] 올리기 실패 {out[-300:]}'); bad += 1; continue
    code, out = rc('check', f'{w}/x', ROOT + dst, '--one-way')
    say(f'[{k}] 확인 rc {code} {out.splitlines()[-1] if out else ""}')
    if code: bad += 1; continue
    code, out = rc('moveto', ROOT + src, ROOT + '_zip/' + zname)
    say(f'[{k}] zip -> _zip/{zname}: rc {code} {out[-200:]}'); bad += code != 0
    shutil.rmtree(w, ignore_errors=True)
say(f'문제 {bad}')
