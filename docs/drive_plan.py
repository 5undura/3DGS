# 드라이브 3DGS 정리 계획 (rclone). 항목 = (종류, [원래 후보...], 새 위치). 경로는 3DGS/ 아래.
# 폴더 = <차수>_<내용> (3차 -> 4차 -> 5차 순으로 정렬됨), 파일 = <구간>_<학습기>_<설정>.ply, 구간 = 번호.
# 원래 후보가 여럿인 것은 12-05 첫 실행(1~28번)에서 중간 위치로 옮겨진 것.
# 3차 풀린 폴더(같은 이름 ext_c1_v3 2개)는 ID 로 옮기므로 drive_exec.py 의 ID_MOVES 에.
# zip 은 drive_unzip.py 가 풀어서 넣고 원본 zip 은 _zip/ 으로.
P = []
def mv(a, b):
    P.append(('이동', a if isinstance(a, list) else [a], b))
def rm(a, why):
    P.append(('삭제(휴지통)', [a], why))

R3, R4 = '3_학습결과', '2_정합데이터'
# 2_정합데이터: 4차_COLMAP, 5차_COLMAP 은 첫 실행에서 끝남 (구간 폴더 1~6 은 images+sparse 라 그대로)
# 3_학습결과/3차_Brush
for k in '1234567':
    mv([f'{R3}/3차_Brush/{k}.ply', f'{R3}/3차_COLMAP/{k}/{k}_Brush_기본.ply'], f'{R3}/3차_Brush/{k}_Brush_기본.ply')
    mv([f'{R3}/3차_Brush_fill/{k}.ply', f'{R3}/3차_COLMAP/{k}/{k}_Brush_fill.ply'], f'{R3}/3차_Brush/{k}_Brush_fill.ply')
    mv([f'{R3}/3차_Brush_fill/floater_removed/{k}.ply', f'{R3}/3차_COLMAP/{k}/{k}_Brush_fill_부유물제거.ply'], f'{R3}/3차_Brush/{k}_Brush_fill_부유물제거.ply')
# 4차_Brush
for n in '123456':
    mv(f'{R3}/4차_Brush_기본/{n}.ply', f'{R3}/4차_Brush/{n}_Brush_기본.ply')
    mv(f'{R3}/4차_Brush_E설정/{n}.ply', f'{R3}/4차_Brush/{n}_Brush_E설정.ply')
    mv(f'{R3}/4차_Brush_fill/{n}.ply', f'{R3}/4차_Brush/{n}_Brush_fill.ply')
    mv(f'{R3}/4차_Brush_fill/floater_removed/{n}.ply', f'{R3}/4차_Brush/{n}_Brush_fill_부유물제거.ply')
    mv(f'{R3}/4차_Brush_fill_clean_nobd/{n}.ply', f'{R3}/4차_Brush/{n}_Brush_fill_clean_nobd.ply')
for n in '12':
    mv(f'{R3}/4차_Brush_기본/{n}_{n}.ply', f'{R3}/4차_Brush/{n}_Brush_기본_600만.ply')
mv(f'{R3}/4차_Brush_열쇠방_재정합/5.ply', f'{R3}/4차_Brush/5_Brush_기본_재정합.ply')
rm(f'{R3}/4차_Brush_fill_clean', '= 4차_Brush_fill/floater_removed (6개 MD5 같음) -> 4차_Brush/N_Brush_fill_부유물제거.ply')
# 4차_LichtFeld
mv(f'{R3}/4차_LichtFeld/1.ply', f'{R3}/4차_LichtFeld/1_LichtFeld_default.ply')
mv(f'{R3}/4차_LichtFeld_fill/1.ply', f'{R3}/4차_LichtFeld/1_LichtFeld_fill.ply')
# 4차_colab_2DGS_Difix
for s in ['corridor1', 'corridor1_fill', 'room6']:
    mv(f'{R3}/4차_colab/out/{s}', f'{R3}/4차_colab_2DGS_Difix/{s}')
mv(f'{R3}/비교이미지', f'{R3}/4차_colab_2DGS_Difix/비교이미지')
# 5차_LichtFeld
for n in '123456':
    mv(f'{R3}/5차_LichtFeld/{n}.ply', f'{R3}/5차_LichtFeld/{n}_LichtFeld_default.ply')
for n in '123':
    mv(f'{R3}/5차_LichtFeld_4K/{n}.ply', f'{R3}/5차_LichtFeld/{n}_LichtFeld_4K.ply')
# 5차_IndoorGS 실행 1·2 (12-03, RTX 5090)
O = f'{R3}/5차_IndoorGS_5090'
for r, d in [('1차', '5차_IndoorGS_실행1'), ('2차', '5차_IndoorGS_실행2')]:
    for n in '12':
        mv(f'{O}/{r}/{n}.ply', f'{R3}/{d}/{n}_LichtFeld_default.ply')
    mv(f'{O}/{r}/1-2_merged.ply', f'{R3}/{d}/합침_LichtFeld_default.ply')
mv(f'{O}/1차/1-2_merged_fix.ply', f'{R3}/5차_IndoorGS_실행1/합침_LichtFeld_default_fix.ply')
# 5차_사진절반_510장
mv(f'{O}/1_half.ply', f'{R3}/5차_사진절반_510장/1_LichtFeld_default_510장.ply')
# 5차_LingBot (학습 결과)
T = f'{O}/3차'
mv(f'{T}/building.ply', f'{R3}/5차_LingBot/합침_LichtFeld_default_v3.ply')
mv(f'{T}/building_c09.ply', f'{R3}/5차_LingBot/합침_LichtFeld_default_v3_c09.ply')
mv(f'{T}/c2_ext_c2_v3.ply', f'{R3}/5차_LingBot/2_LichtFeld_default_v3.ply')
mv(f'{T}/c2_ext_c2_v3b.ply', f'{R3}/5차_LingBot/2_LichtFeld_default_v3b.ply')
B = f'{T}/PC_B'
for v, n in [('ext_c1', 'v1'), ('ext_c1_v2', 'v2')]:
    mv(f'{B}/{v}/sections/corridor1/train/lichtfeld_default', f'{R3}/5차_LingBot/1_{n}_LichtFeld_default')
    mv(f'{R3}/5차_LingBot/1_{n}_LichtFeld_default/splat.ply', f'{R3}/5차_LingBot/1_{n}_LichtFeld_default/1_LichtFeld_default_{n}.ply')
    mv(f'{B}/{v}', f'{R4}/5차_LingBot/1_{n}')          # 학습 폴더 뺀 나머지 (정합)
mv(f'{B}/lingbot/out_corridor1_depth', f'{R4}/5차_LingBot/1_LingBot_깊이_전체')
# 5차 실험 (한 가지만 바꿈, 복도 1)
for v, d, sp, nm in [('ext_c1_bgrand', '5차_배경_random', 'lichtfeld_default_5', 'bgrandom'),
                     ('ext_c1_opd0', '5차_opacity_decay_0', 'lichtfeld_default', 'opd0')]:
    mv(f'{B}/{v}', f'{R3}/{d}')
    mv(f'{R3}/{d}/sections/corridor1/train/{sp}/splat.ply', f'{R3}/{d}/sections/corridor1/train/{sp}/1_LichtFeld_{nm}.ply')
# 정합만 다시 한 실험·깊이 분석은 학습 결과가 아니라 정합 쪽으로
mv(f'{B}/ext_c1_rs2', f'{R4}/5차_재방문보정_10_4')
mv(f'{B}/depth_c1', f'{R4}/5차_LingBot/깊이_천장높이/1')
mv(f'{B}/depth_c2', f'{R4}/5차_LingBot/깊이_천장높이/2_20장')
# 게임빌드는 이름 그대로 (4_게임빌드)

if __name__ == '__main__':
    import collections
    c = collections.Counter(t for t, _, _ in P)
    with open(__file__.replace('drive_plan.py', 'drive_plan.md'), 'w', encoding='utf-8') as f:
        f.write('# 드라이브 3DGS 정리 (바꾸기 전 → 후)\n\n'
                '폴더 `<차수>_<내용>` (3차→4차→5차 순), 파일 `<구간>_<학습기>_<설정>.ply`, 구간은 번호 (4·5차 1~6, 3차 1~7). '
                '이동·이름 바꾸기는 드라이브 안에서 (rclone, 링크 ID 유지). 지우는 것은 MD5 같은 중복 한 폴더뿐 (휴지통). '
                'zip 은 풀어서 제자리에 넣고 원본은 `_zip/` (drive_unzip.py). 3차에서 이미 풀린 폴더는 ID 로 옮김 (drive_exec.py ID_MOVES).\n\n'
                '| # | 종류 | 바꾸기 전 | 바꾼 뒤 |\n|---|---|---|---|\n')
        for i, (t, a, b) in enumerate(P, 1):
            f.write(f'| {i} | {t} | `{a[0]}` | `{b}` |\n')
    print(c)
