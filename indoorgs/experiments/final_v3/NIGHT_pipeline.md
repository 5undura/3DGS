# indoorgs link · joint · qa 첫 실제 실행 (PC_CHECKLIST 5⅞, 12-13 밤)

## 여섯 번째 실행 (12-14 20:16 → 20:42) — 대체 경로도 merge 경계로 잘라 시작: 고쳐짐, pipe3 와 동급
**결론: joint 코드 수정 (`stages/joint.py` `bounds_keep`: `merged/parts` 가 없으면 구간 PLY 를 `merge.split_bounds` 경계로 잘라 시작) 으로
pipe5 의 문제 사라짐. 시작 13,305,163 (상한 안 넘음), 결과 15M·반투명 87.3%·NaN 0, qa `ok: true`. PSNR 29.46 (pipe5 29.18, pipe3 29.23).
문 안개는 pipe5 대비 −27%, pipe3 대비 +17% (joint10c 대비 +7%). SuperSplat 문 9곳 pipe3 와 구분 안 됨. Fable: 고쳐짐, pipe3 와 동급, 대체 말고 옆에.**

실행: link 는 네 번째 실행 결과 그대로, `merged/parts` 는 `merged_skip/` 그대로. `indoorgs run C:\3DGS\final_v3_pipe --rerun joint`. `pipeline_run/run6/`.
- 코드: 잘림 = merge 와 같은 판정 (구간 PLY 를 merge 배치로 옮겨 자기 영역 밖에 중심이 있는 것 버림). squash 는 안 함 (joint 학습이 모서리 정리).
  `merge.split_bounds` 가 없거나 그 구간 영역이 없으면 예전처럼 통째로. 테스트 2개 추가 (`test_q_link_joint.py`).
  전체 테스트: 실패 15개 + `test_prior_stage_runs_on_demo` 는 수정 전에도 똑같이 실패 (tools_detect·corridor_match 등, 이번 변경과 무관).

### joint init
```
joint init: no merged/parts/corridor12.ply -> holes_backdrop.ply cut at merge bounds: kept 6,152,441, cut 271,665 centered outside
joint init: no merged/parts/room3.ply -> holes_backdrop.ply cut at merge bounds: kept 1,596,723, cut 1,447,953 centered outside
joint init: no merged/parts/room4.ply -> holes_backdrop.ply cut at merge bounds: kept 1,723,327, cut 1,303,683 centered outside
joint init: no merged/parts/room5.ply -> holes_backdrop.ply cut at merge bounds: kept 1,757,923, cut 1,270,333 centered outside
joint init: no merged/parts/room6.ply -> holes_backdrop.ply cut at merge bounds: kept 2,074,749, cut 977,533 centered outside
joint: 7,192 images (link placement), init 13305163
```
- 남긴 수가 merge 의 `layout.json` notes ("wall bounds kept 6,152,441 …") 와 정확히 같음 → merge 와 같은 잘림.
- `joint.json`: init.count 13,305,163, capped_dropped 0, clamped_opacity 41,370. joint 25분.
- 결과: 15,000,000, 반투명 87.3%, NaN 0. qa ok: true (경고 0).

### 평가 (pipe5 와 같은 카메라 `eval_data_run5`; 문은 pipe3 좌표로 옮겨서도 잼 = `_in3`)
| run | 전체 | 문 | 길 | 복도 | r3 | r4 | r5 | r6 | 문 7곳 안개/외톨이/카메라길 | 반투명 | 스플랫 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pipe3 | 29.23 | 29.31 | 29.20 | 24.73 | 32.15 | 31.98 | 31.45 | 29.31 | 642,607 / 4,109 / 88,923 | 88.1% | 15,000,000 |
| pipe5 | 29.18 | 29.38 | 29.07 | 24.67 | 32.32 | 30.70 | 31.67 | 29.64 | (in3) 1,019,535 / 5,065 / 139,105 | 93.1% | 16,000,000 |
| **pipe6** | **29.46** | 29.54 | 29.41 | 24.75 | 32.82 | 32.33 | 31.57 | 29.42 | 자기 728,578 / 4,301 / 142,280 · **in3 748,863 / 3,273 / 117,843** | 87.3% | 15,000,000 |
| joint10c | 29.19 | 29.24 | 29.16 | 24.63 | 32.02 | 31.87 | 31.59 | 29.30 | 697,106 / 3,843 / 111,754 | 87.4% | 15,000,000 |
- 문별 안개 pipe3 → pipe5_in3 → pipe6_in3: 16.16 96,913 / 167,361 / 111,589 · 18.70 70,311 / 91,728 / 92,830 · 22.27 130,253 / 217,257 / 160,011 ·
  23.59 107,095 / 196,362 / 121,400 · 26.28 97,510 / 117,292 / 109,011 · 28.63 67,156 / 97,643 / 72,774 · 29.87 73,369 / 131,892 / 81,248.
- pipe5 → pipe6 (같은 카메라): 전체 +0.28, r4 +1.63 dB, 문 안개 −27%, 반투명 −5.8%p.
- pipe3 대비 PSNR +0.23 은 link 카메라가 달라 우열 근거로 약함. 문 안개는 7곳 모두 +8~32% (체계적).

### SuperSplat (`C:\3DGS\final_v3_pipe\eval\pipe6\cmp\cmp_pipe6_doors_a·b.jpg` 왼쪽 pipe3 / 오른쪽 pipe6, `cmp_pipe6_rooms.jpg`; jpg 는 git 제외)
- 문 통과 9장 모두 통과, pipe3 와 구분 안 됨. 방 안 8장·복도 2장 깨끗 (`corr_w` 벽 가까운 번짐은 pipe5 와 같음).

### Fable
- **수정은 효과 있음** (pipe5 실패 원인 = 자르지 않은 구간 PLY 의 겹침, 확인).
- **pipe6 은 pipe3·joint10c 와 동급, 문 안개만 약간 나쁨 → 대체 말고 옆에 두기.** "merged/parts 없이도 재현됨" 경로 검증으로는 합격.
- 다음: pipe6 과 같은 설정을 run3 link (pipe3 와 같은 카메라·좌표) 로 학습해 직접 비교. 그래도 문 안개 +10% 넘게 남으면 문 근처 잘림 경계 차이 추적.
- 드라이브 업로드 안 함 (새 최선 아님).

## 다섯 번째 실행 (12-14 18:07 → 18:34) — 구간 PLY 대체 경로로 joint 끝까지 돎, pipe3 보다 약간 못함
**결론: 06e417b 로 `merged/parts` 없이도 joint 가 돎 (각 구간 `sections/<s>/fill/holes_backdrop.ply` 로 시작). PSNR 은 pipe3 와 같은 수준 (29.18 vs 29.23)
이지만 문 7곳 안개 +56%, room4 −1.28 dB, 16M·반투명 93.1% 로 qa `ok: false`. SuperSplat 문 9곳은 pipe3 와 구분 안 됨. pipe3 유지 (Fable 같은 의견).**

실행: `merged/parts` 는 `merged_skip/` 그대로. `indoorgs run C:\3DGS\final_v3_pipe --rerun joint` (joint·qa·report). link 는 네 번째 실행 결과 (기준 room5).
로그·json·그림: `pipeline_run/run5/`.

### joint init
```
joint init: layout.json ply C:\3DGS\final_v3\merged\bounds_after_ft\corridor12.ply missing -> C:\3DGS\final_v3_pipe\sections\corridor12\fill\holes_backdrop.ply
joint init: no merged/parts/corridor12.ply -> holes_backdrop.ply (not split at the boundaries; joint training cleans the overlap, but it starts with more splats)
(room3·4·5·6 도 같음: layout.json 의 merged\bounds_inset\<s>.ply 없음 -> sections\<s>\fill\holes_backdrop.ply)
joint init: 18,576,330 splats > 16,000,000 -> dropped the 2,576,330 least opaque
joint: 7,192 images (link placement), init 16000000
```
- `joint.json`: init.count **16,000,000** (corridor12 6,424,106 / room3 3,044,676 / room4 3,027,010 / room5 3,028,256 / room6 3,052,282, 모두 `section_ply (unsplit)`),
  **capped_dropped 2,576,330**, **clamped_opacity 41,863**. (pipe3 는 parts 13,180,460 시작, 방마다 1.6~2.1M.)
- 결과 PLY: **16,000,000**, 반투명 **93.1%**, NaN **0**. 시간 joint 27분.
- qa: **ok: false** — gate budget (16M > VR 예산 15M), translucent (93.1% > 92%) 실패. health·link 는 true.

### 평가 (`sfmjoint/eval_all.py`, pipe3 와 같은 방식)
평가 카메라는 새 link (기준 room5) 라 `final_v3_pipe/eval_data_run5` 를 `build_eval_data.py --poses joint/data/sparse/0` 로 새로 만듦 (720장).

| run | 전체 | 문 | 길 | 복도 | r3 | r4 | r5 | r6 | 문 7곳 안개/외톨이/카메라길 | 반투명 | 스플랫 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pipe3 | **29.23** | 29.31 | 29.20 | 24.73 | 32.15 | **31.98** | 31.45 | 29.31 | **642,607 / 4,109 / 88,923** | 88.1% | 15,000,000 |
| pipe5 | 29.18 | 29.38 | 29.07 | 24.67 | 32.32 | 30.70 | 31.67 | 29.64 | 1,001,511 / 6,098 / 169,984 | 93.1% | 16,000,000 |
| joint10c | 29.19 | 29.24 | 29.16 | 24.63 | 32.02 | 31.87 | 31.59 | 29.30 | 697,106 / 3,843 / 111,754 | 87.4% | 15,000,000 |
- 문별 안개 pipe3 → pipe5: room3 16.16 96,913→122,572 / 18.70 70,311→87,831 / room4 22.27 130,253→221,334 / room5 23.59 107,095→204,204 /
  room6 26.28 97,510→136,198 / 28.63 67,156→111,108 / 29.87 73,369→118,264. 7곳 모두 늘어남 (+25~91%).
- 주의: 문 좌표는 final_v3 merge_bounds (건물 좌표). 이번 link 는 기준이 room5 라 corridor12 가 pipe3 대비 약 0.26 m·×0.987 어긋남
  → 안개 증가 일부는 측정 위치 차이일 수 있음 (반투명 +5%p·외톨이 +48%·room4 하락은 실제 차이).

### SuperSplat (분홍 배경, pipe3 와 같은 시점)
- **문 통과 9장 모두 통과** (`C:\3DGS\final_v3_pipe\eval\pipe5\cmp\cmp_pipe5_doors_a·b.jpg` (jpg 는 git 제외), 왼쪽 pipe3 / 오른쪽 pipe5). 문틀·안쪽 벽·바닥 정상, 이중 벽·안개 덩어리 안 보임. pipe3 와 구분 안 됨 (0.26 m 어긋남만큼 시점이 약간 다름).
- 방 안 8장 + 복도 2장 (`C:\3DGS\final_v3_pipe\eval\pipe5\cmp\cmp_pipe5_rooms.jpg`): r3·r4·r5·r6 깨끗. `corr_w` 왼쪽 벽 가까이 번짐 (카메라가 벽에 붙은 시점).

### Fable
- **pipe5 는 통과 가능하지만 pipe3 보다 약간 열세 → pipe3 유지.** room4 −1.28 dB 는 실제 하락, 16M·93.1% 로 VR 납품물 기준 불합격.
- 주원인: 경계에서 자르지 않은 구간 PLY 로 시작 (방마다 3.0M, 문 너머 복도까지 겹침) → 25분 학습으로 겹침이 다 안 지워지고 반투명 층으로 남음.
  16M 상한 (가장 투명한 것부터 버림) 은 안개 원인 아님. 반투명 비율은 증상.
- 다음: 대체 경로에서도 구간 PLY 를 merge 경계로 잘라 시작 (parts 상당, 약 13M). 그 전에 문 좌표를 이번 link 좌표로 바꿔 안개만 다시 재면 진짜 증가분 확정 가능 (재학습 없음).
- 드라이브 업로드 안 함 (새 최선 아님).

### 후속: 문 좌표 맞춰 다시 잼 (재학습 없음) — 안개 증가는 진짜
- pipe5 PLY 를 pipe3 (run3 link) 좌표로 옮김: 같은 사진 1,440장 카메라 중심으로 닮음 변환 (×1.0129, yaw −0.10°, t (−0.33, −0.16, 0.00) m, 잔차 중앙 0.54 cm / p90 0.77 cm).
  `pipeline_run/run5/to_run3.py`, `r5_to_r3.json`. 옮긴 PLY 로 `eval_all.py --skip-render` (문만, `pipe5_in3`).

| run | 문 7곳 안개 | 외톨이 | 카메라 길 |
|---|---|---|---|
| pipe3 | 642,607 | 4,109 | 88,923 |
| pipe5 (그대로) | 1,001,511 | 6,098 | 169,984 |
| **pipe5_in3 (좌표 맞춤)** | **1,019,535 (+59%)** | 5,065 (+23%) | 139,105 (+56%) |
- 문별 안개 (pipe3 → pipe5_in3): 16.16 96,913→167,361 / 18.70 70,311→91,728 / 22.27 130,253→217,257 / 23.59 107,095→196,362 / 26.28 97,510→117,292 / 28.63 67,156→97,643 / 29.87 73,369→131,892.
- **안개 증가는 좌표 어긋남이 아니라 실제** (맞춰도 +59%, 7곳 모두 늘어남). 좌표 차이가 설명한 건 외톨이 일부 (6.1k→5.1k)·카메라 길 일부 (170k→139k) 뿐.
  → Fable 진단 (경계 안 자른 시작 → 겹침이 반투명 층으로 남음) 과 맞음. 대체 경로도 merge 경계로 잘라 시작해야 함.
- 옮긴 PLY (2.4 GB) 는 재현 가능해서 지움.


## 네 번째 실행 (12-14 09:44 → 17:46) — link 는 됨, joint 는 시작에서 실패
**결론: dcda84d (도면 문은 그 방들 사이에만 + 정렬 검사·재시도) 로 `plan_doors` 기본값 (true) 에서도 link 가 맞게 끝남.
room3 은 복도 기준 +0.13° / ×0.988 로 step2 (+0.06° / 0.987) 와 맞고, 세 번째 실행 (+0.13° / 0.989) 과도 같음.
joint 는 `merged/parts` 가 없을 때 쓰는 구간 PLY (`merged/layout.json` 의 `ply`) 가 원본 프로젝트 경로
(`C:\3DGS\final_v3\merged\bounds_after_ft\corridor12.ply`) 를 가리키고, 그 파일이 없어서 바로 실패. 고치지 않음 (지시대로).
그래서 pipe3 (29.23) 와 비교할 joint 결과는 없음. qa 는 merge 결과 (`merged/building.ply`) 로 돌아 ok: true.**

바꾼 것: `project.yaml` 의 `link:` 블록 (plan_doors: false) 지움 → 기본 true. `merged/parts` → `merged_skip/parts`.
`indoorgs run C:\3DGS\final_v3_pipe --rerun link` (link 이후 모두 다시). 로그·json: `pipeline_run/run4/`.
- 공간: 앞 link 의 `align_room*_contacts` (23 GB, 중간 파일), `db.db` (6.8 GB), `link_plandoors` (8 GB, 두 번째 실행) 지움. 결과 json 은 run2·run3 에 있음.

### 도면 문
- 로그: `link: plan doors usable as contacts 3/5 (sections in plan rooms: {'corr1_1': ['corridor12', 'room3', 'room4'], 'corr1_2': ['corridor12', 'room5', 'room6'], 'corr1_3': ['room5']})`
- 접점 14개 = 도면 문 13 + 카메라 1 (corridor12–room3 (18.37, 13.16), 공유 점 1,885).
- 도면 문 자리는 여전히 실제 문이 아님 ((23.53, 14.89) (22.33, 15.20) (23.53, 16.53)). 그래도 복도–방 쌍에는 공유 점이 있음
  (corridor12–room4 3,062 / –room5 8,019·7,282·7,735 / –room6 389). 방끼리 7개와 corridor12–room3 도면 문 1개는 0~3 → 경고가 아니라 notes 8줄.
- 기준 구간이 room5 로 바뀜 (order room5, corridor12, room3, room4, room6).

### room3 attempts (`init_align.json`)
- 시도 1개: `contacts` — 920장 등록, inliers 636, 회전 0.90°, 위치 3.58 cm, 퍼짐 1.07 m, **rejected: null** → **used: contacts**.
  거부된 시도 없음 (재시도 사다리 안 돎). 접점 4개.
- 다른 방도 모두 첫 시도 사용: corridor12 668장 (0.41°, 2.4 cm), room4 984장 (0.67°, 2.4 cm), room6 478장 (0.43°, 1.6 cm).

### link vs step2 (복도 기준으로 바꿈: 방 − corridor12)
로그 `vs start` 는 room5 기준 (corridor12 +0.07° ×0.987, room3 +0.20° ×0.975, room4 −0.10° ×1.008, room6 +0.94° ×0.991).

| 방 | 네 번째 | 세 번째 | step2 |
|---|---|---|---|
| room3 | **+0.13° / 0.988** | +0.13° / 0.989 | +0.06° / 0.987 |
| room4 | −0.17° / 1.021 | −0.19° / 1.022 | −0.19° / 1.021 |
| room5 | −0.07° / 1.013 | +0.06° / 1.014 | +0.04° / 1.017 |
| room6 | +0.87° / 1.004 | +0.81° / 1.003 | +0.76° / 1.002 |
- 7,192 장, 점 2,641,463, 재투영 1.092 px (room3 0.841). 경고 0.
- room5 yaw 만 부호가 다름 (0.13° 차이, 작음).

### 시간·크기
- link 8시간 2분 (특징 재사용; 매칭 09:50→10:02, 방 정렬 →12:43, 번들 조정 2회 12:58→17:46).
- link 폴더 29 GB (img 20 GB 는 하드링크라 실제 새 공간 아님; db.db 6.8 GB, full 1.1 GB, building 1.1 GB). 세 번째 실행은 55 GB (align 중간 파일 23 GB 포함) → dcda84d 의 정리로 align 폴더가 남지 않음.

### joint 실패
```
[17:46:04] joint: rerun (--rerun)
[17:46:04] joint: previous folder -> joint_prev_20261214_174604
[17:46:20] joint: failed joint init: C:\3DGS\final_v3_pipe\merged\parts\corridor12.ply and the section PLY (C:\3DGS\final_v3\merged\bounds_after_ft\corridor12.ply) missing
```
- `merged/layout.json` 은 원본 final_v3 에서 복사한 것이라 `ply` 경로가 원본 프로젝트를 가리킴. 원본에도 `merged/bounds_after_ft/` 는 없음 (지워진 중간 폴더).
- 결과: `result: FAILED`. 이전 joint (pipe3) 는 `joint_prev_20261214_174604/` 로 옮겨져 그대로 있음.
- qa: `merged/building.ply` 13,180,460, 반투명 63.1%, gates 모두 true, **ok: true** (link 경고 0 — weak 접점이 notes 로 바뀐 덕). joint 결과에 대한 qa 아님.
- report 는 만들어짐 (`report.html`).

## 세 번째 실행 (12-13 19:19 → 12-14 03:21) — 끝까지 돎, joint10c 와 같은 수준
**결론: 두 가지 고친 뒤 link → joint → qa → report 모두 끝 (exit 0). room3 이 step2 와 맞음 (+0.13°, ×0.989).
joint 결과는 joint10c 와 PSNR 같은 수준 (+0.04 dB), 문 7곳 안개 −8%, 카메라 길 −20%.**

고친 것 (두 가지, 사용자 승인):
1. **`merged/parts` 만들기** — 이 merge 는 `write_parts` 이전이라 parts 가 없음. `pipeline_run/make_parts.py`:
   `merged/building.ply` 는 layout 순서로 이어 붙인 뒤 door_clean 이 줄만 뺀 것 (순서 유지) → 구간마다 연속 구간.
   경계 4곳만 찾음 (빠진 줄 123,644 개 안에서, 방 사각형 ±0.35 m 라벨로 맞는 줄 수 최대).
   corridor12 6,120,527 (자기 영역 0.79 — 나머지는 방 안쪽까지 들어간 복도 학습분) / room3 1,554,003 (1.0) / room4 1,705,376 (1.0) / room5 1,745,553 (0.996) / room6 2,055,001 (1.0). `run3/make_parts.json`.
2. **`link.plan_doors` 설정 추가** (기본 true, 사본에서 false) — `plan.json` 방 위치가 구간 배치와 다름
   (room3 카메라 99% 가 도면 corr1_1 안 → 모든 방 쌍에 도면 문 4곳이 붙어 room3 −46°).
   false = 카메라끼리 2.5 m 안 접점만. 처음엔 문↔구간 규칙을 넣어봤으나 도면 자체가 어긋나 효과 없어 되돌림.
   joint (holdout) · qa 는 여전히 plan_doors 를 씀 (안 바꿈).

- 시간: link 7시간 37분 (특징 재사용, 새 쌍 매칭 + 방 정렬 19:19→22:28, 번들 조정 2회 →02:56), joint 25분, qa·report 1분.
- 로그·결과: `pipeline_run/run3/`.

### link vs step2
| 방 | link yaw / scale (시작 대비) | step2 | 
|---|---|---|
| room3 | **+0.13° / 0.989** | +0.06° / 0.987 |
| room4 | −0.19° / 1.022 | −0.19° / 1.021 |
| room5 | +0.06° / 1.014 | +0.04° / 1.017 |
| room6 | +0.81° / 1.003 | +0.76° / 1.002 |
- 7,192 장, 점 2,632,434, 재투영 1.094 px (room3 0.841).

### 접점 6개 — 모두 실제 문 근처
| 쌍 | 위치 | 공유 3D 점 |
|---|---|---|
| corridor12–room3 | (18.37, 13.16) — 실제 문 (18.70, 13.26) | 1,913 |
| corridor12–room4 | (21.78, 14.40) — r4 문 22.27 | 9,175 |
| corridor12–room5 | (23.44, 14.80) — r5 문 23.59 | 7,420 |
| corridor12–room6 | (27.15, 14.82) — r6 문 26.28·28.63 사이 | 7,279 |
| room4–room5 | (22.71, 13.24) | 1 (경고 weak tie) |
| room5–room6 | (23.89, 16.49) | 0 (경고 weak tie) |
- 방끼리 접점 2개는 사실상 빈 접점. 방 4개 모두 복도 접점으로 붙어서 결과엔 영향 없음. room3 의 문 하나 (16.16) 는 접점 없음 (같은 방이라 하나면 충분).

### joint vs joint10c
같은 평가 (`sfmjoint/eval_all.py`, held-out 720장 — 둘 다 학습에 씀 = 유리). 평가 자세: pipe3 = 자기 link 카메라 (`final_v3_pipe/eval_data`), joint10c = step2 합친 모델 (`eval_sfm`).

| run | 전체 | 문 | 길 | 복도 | r3 | r4 | r5 | r6 | 문 7곳 안개/외톨이/카메라길 | NaN | 반투명 | 스플랫 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pipe3 | **29.23** | 29.31 | 29.20 | 24.73 | 32.15 | 31.98 | 31.45 | 29.31 | **642,607** / 4,109 / **88,923** | 0 | 88.1% | 15,000,000 |
| joint10c | 29.19 | 29.24 | 29.16 | 24.63 | 32.02 | 31.87 | 31.59 | 29.30 | 697,106 / 3,843 / 111,754 | 0 | 87.4% | 15,000,000 |
| joint10c_p | 28.60 | 28.82 | 28.49 | 24.53 | 30.87 | 31.41 | 30.51 | 28.86 | 407,453 / 3,405 / 60,465 | 0 | 82.5% | 10,776,511 |

- 차이: joint10c 는 step2 배치 + merge34 스플랫 시작, pipe3 는 link 배치 + 사본의 `merged/building.ply` (13,180,460) 를 parts 로 나눠 시작. 학습 설정 같음 (Brush 1920, SH2, 30,000, 상한 1500만).
- qa 경고 2개 (위 weak tie) → gate `link: false`, `ok: false` (health·budget·translucent 는 true). 파이프라인 자체는 `result: ok`.
  두 접점은 벽 너머 카메라가 가까워 생긴 가짜 접점이라 사실상 오탐. qa 의 door_fog 는 어긋난 plan 문 좌표를 써서 이 프로젝트에선 의미 없음.

### SuperSplat (분홍 배경, joint10c 와 같은 시점)
- 문 통과 9곳 (드라이브 `5차_최종_v3\pipe3\cmp_pipe3_doors_a·b.jpg`, 왼쪽 joint10c / 오른쪽 pipe3): 구분이 안 될 만큼 같음. 문틀·안쪽 벽·바닥 정상, 이중 벽·안개 덩어리 없음.
- 방 안 8장 + 복도 2장 (드라이브 `pipe3\cmp_pipe3_rooms.jpg`): r3·r4·r5·r6 안쪽 벽·바닥·문짝 깨끗, 어긋남 없음. 천장 형광등 둘레 약간 번짐 (joint10c 와 같은 종류).

### 후속 (12-14): 교차 평가 + pipe3_p
| run | 평가 카메라 | 전체 | 문 | 길 | 복도 | r3 | r4 | r5 | r6 | 문 안개/외톨이/카메라길 | 반투명 | 스플랫 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pipe3 | 자기 (link) | 29.23 | 29.31 | 29.20 | 24.73 | 32.15 | 31.98 | 31.45 | 29.31 | 642,607 / 4,109 / 88,923 | 88.1% | 15,000,000 |
| joint10c | 자기 (step2 eval_sfm) | 29.19 | 29.24 | 29.16 | 24.63 | 32.02 | 31.87 | 31.59 | 29.30 | 697,106 / 3,843 / 111,754 | 87.4% | 15,000,000 |
| joint10c_xpipe3 | pipe3 link 카메라 | 26.87 | 26.61 | 27.00 | 22.87 | 29.15 | 28.26 | 28.64 | 28.21 | (같음) | | |
| pipe3_xsfm | step2 eval_sfm | 26.85 | 26.63 | 26.96 | 22.84 | 29.09 | 28.26 | 28.64 | 28.19 | (같음) | | |
| **pipe3_p** | 자기 (link) | **28.63** | 28.78 | 28.55 | 24.59 | 31.07 | 31.34 | 30.44 | 28.87 | **377,424** / 4,053 / **47,454** | 83.3% | 10,670,559 |
| joint10c_p | 자기 | 28.60 | 28.82 | 28.49 | 24.53 | 30.87 | 31.41 | 30.51 | 28.86 | 407,453 / 3,405 / 60,465 | 82.5% | 10,776,511 |

- 교차 평가는 **대칭** (서로 상대 카메라로 −2.3 dB, 26.87 vs 26.85) → 두 모델은 자기 카메라 배치에 맞춰 학습된 것일 뿐 품질은 동급. 확정.
  (link 와 step2 카메라 배치 차이가 2.3 dB 만큼 — 각도 0.07° 안이어도 cm 단위 위치 차가 크게 먹힘.)
- pipe3_p (`C:\3DGS\final_v3_pipe\pipe3_p\building.ply`, `merge47/prune_opacity.py` 0.1, 4,329,441 지움): joint10c_p 대비 PSNR +0.03, 문 안개 −7%, 카메라 길 −22%, 스플랫 −10만. 외톨이만 +650.

- SuperSplat pipe3_p (드라이브 `5차_최종_v3\pipe3_p\cmp_pipe3p_doors_a·b.jpg` 왼쪽 joint10c_p / 오른쪽 pipe3_p, `cmp_pipe3p_rooms.jpg`): 문 9곳 구분 안 됨, 방 안 구멍·덩어리 없음.
  `corr_e` 칸은 시작점 (15.0, 13.8) 이 room3 사각형 안이라 실제로는 room3 안에서 동쪽을 본 화면 (라벨 잘못). 어둡게 보이는 문짝은 room3 문 (r3_in_e 와 같은 것).
- 외톨이 +650 은 문 7곳에 고르게 퍼짐 (문마다 +6 ~ +148, 가장 많은 곳 room3 16.16: 430 vs 282). 안개는 문 7곳 모두 4~10% 적음.
- Fable (후속): **동급 확정.** pipe3_p 는 joint10c_p 를 대체하지 말고 옆에 "파이프라인 재현본" 후보로 (수치 우위는 오차 범위, 외톨이 +19%).
- 드라이브: `5차_최종_v3\pipe3\` (pipe3 PLY + 비교 그림), `5차_최종_v3\pipe3_p\` (pipe3_p PLY + 그림 + `README.txt`).

### Fable 검수
- **joint10c 와 동급 (재현 성공), 후보 가능.** +0.04 dB 는 오차 범위 — pipe3 는 자기 카메라로 평가해서 "우위" 가 아니라 "동급" 으로 읽어야 함.
- 우려: weak tie 경고가 qa gate 를 떨어뜨림 / `plan_doors` 기본 true 라 다른 프로젝트에서 같은 사고 가능 / make_parts 의 복도–room3 경계는 라벨로 검증이 약함 (절단 직전 2만 줄 복도 라벨 59%, 재학습되므로 영향 작음) / link 7.5시간 (번들 조정 2회가 4시간+).
- 권장 후속: ① joint10c 를 pipe3 카메라로 교차 평가 ② pipe3 − opacity<0.1 (pipe3_p) 로 joint10c_p 와 비교 ③ 공유 점 0–1 인 카메라 접점은 버리고, 어떤 구간에 강한 접점이 하나도 없을 때만 gate 실패 ④ plan 문은 구간 카메라가 그 plan 방 안에 있을 때만 쓰고, 초기 정렬이 시작 배치에서 크게 벗어나면 카메라 접점만으로 자동 재시도 ⑤ 새 프로젝트는 `merge.write_parts`, make_parts 는 옛 merge 용.

## 다시 실행 (12-13 10:24 → 16:08) — link 끝, joint 에러로 멈춤
**결론: link 는 끝남 (5시간 44분, 앞 실행의 특징·매칭·room3~5 초기 정렬 재사용). joint 는 `merged/parts/corridor12.ply missing` 으로 바로 실패 (예상대로).
qa·report 는 merge 의 `merged/building.ply` 로 돌았음 → joint10c 와의 비교는 여전히 못 함. room3 은 최종 결과에서도 틀림 (−46.4°, ×0.607, 3.2 m).**

- 공간: `sfmjoint/step2/align_room3~6` (21.6 GB, step2 방별 정렬 중간 파일, 최종은 `result.json`·`full/`) 지움 → C: 43 GB.
- 실행: `indoorgs run C:\3DGS\final_v3_pipe`, 로그 `pipeline_run/rerun/` (pipe_rerun.log, project_link.log, project_joint.log, link.json, contacts.json, init_align.json, qa.json).
- 시간: room6 정렬 10:24→11:18, 전체 번들 조정 2회 11:32→16:08.

### link 최종 (link.json, 시작 배치 대비) vs sfmjoint step2

| 방 | 등록 장수 | link yaw / scale / 이동 | step2 yaw / scale | 재투영 px |
|---|---|---|---|---|
| corridor12 (기준) | 2149 | 0 / 1 / 0 | 기준 | 1.089 |
| room3 | 1326 | **−46.38° / 0.607 / 3.29 m** | +0.06° / 0.987 | 0.841 |
| room4 | 984 | −0.19° / 1.023 / 0.02 m | −0.19° / 1.021 | 0.974 |
| room5 | 1387 | +0.09° / 1.014 / 0.02 m | +0.04° / 1.017 | 0.977 |
| room6 | 1346 | +0.91° / 1.004 / 0.02 m | +0.76° / 1.002 | 0.934 |

- 전체: 7,192 장, 점 2,636,481 개, 재투영 1.093 px (step2 와 비슷한 수준).
- room4·5·6 은 step2 와 yaw 0.15° 안, scale 0.003 안. **"room4 −91°" 는 둘 다 시작 대비 −0.19°** (−91° 는 시작 배치에 이미 들어 있는 회전).
- **room3: 처음 24장 (퍼짐 0.14 m) 초기 정렬이 틀린 채로 1326장이 그 위에 등록되고 번들 조정도 그 배치를 유지.** link 경고 ("start was off, or a wrong attachment: check doors") 는 나왔지만 weak/broad 재시도는 안 돎. 재투영이 낮아 (0.84 px) 재투영만으로는 못 잡음.
- qa gate: `link: false` (경고 20개), health·budget·translucent 는 true.

### 접점 (contacts) — 7개 문 근처인가: 아님
- 27개 모두 도면 문 4곳 (23.53,14.89) (22.33,15.20) (23.53,16.53) (13.30,15.20) 에 모든 방 쌍으로 붙음. 7개 실제 문 (room3 y0_16.16·18.70, room4 y1_22.27, room5 y0_23.59, room6 y0_26.28·28.63·29.87) 근처가 아님.
- 공유 3D 점 (tracks): corridor12–room4 4598/4981/1767, corridor12–room5 5635/5348/6352, corridor12–room6 351/0/137, room5–room6 38/0/0, **corridor12–room3 및 room3–* 전부 0**, room4–5·room4–6 0.
  → 실제로 연결을 만든 건 corridor12–room4/5 뿐. room3 은 어떤 접점에서도 공유 점이 없음.

### joint · qa
- joint 로그 끝:
```
[16:08:17] joint: previous folder -> joint_prev_20261213_160817
[16:08:32] joint: failed joint init: C:\3DGS\final_v3_pipe\merged\parts\corridor12.ply missing (merge.write_parts: true, or joint.init: points)
```
- qa (joint 결과가 없어 merge 의 `merged/building.ply` 를 봄): 13,180,460 스플랫, 반투명 63.1%, 경고 20 (모두 link). 전체 결과 `result: FAILED`, exit 1.
- joint10c 비교 (스플랫 수, 반투명, 문 안개, NaN): **joint 결과가 없어 못 함.** 지시대로 코드·설정 안 고침.

### 다음에 필요한 것 (판단은 사용자)
1. joint 시작점: `merge.write_parts: true` 로 merge 를 다시 돌리지 않고 parts 를 만드는 방법, 또는 `joint.init: points`.
2. room3 정렬: 도면 문 → 구간 대응을 고치거나, room3 초기 정렬에 퍼짐·inlier 검사 (24장/0.14 m 가 weak=False 로 통과).
3. 큰 이동 경고 (room3 3.3 m, ×0.6) 가 나오면 link 결과를 쓰지 않거나 멈추게 하기.

---
## 첫 실행 (12-13 02:46 → 05:39 실패)

**결론: link 단계가 05:39 에 에러로 멈춤 (`buffer is smaller than requested size`). 원인은 C: 디스크가 가득 참 (link 작업 폴더 46 GB).
joint 는 link 결과 없이 merge 배치로 넘어가려 해서 실행을 멈춤. qa 는 안 돌았음. 지시대로 코드는 고치지 않음.**
그 전까지 본 것: room4·room5 초기 정렬은 sfmjoint step2 와 거의 같음, **room3 은 틀림 (yaw −46°, scale 0.61)**, **접점 27개가 7개 문이 아니라 도면 문 4곳에 모든 방 쌍으로 생김 (카메라 쌍 0)**.

## 준비
- `git pull` (0f8200d: link, joint, qa 단계). `C:\3DGS\final_v3` 는 안 건드림.
- 사본 `C:\3DGS\final_v3_pipe`: project.yaml, merge_bounds.json 복사, `merged/`, `floorplan/`, `sections/<s>/data_clean` 하드링크
  (data_clean/images 는 원본과 같은 곳을 가리키는 junction).
- 처음 `indoorgs status` 사본: **merge = done**, 그러나 구간 단계 register·diagnose·train·fill 이 `-`(할 일) → 그대로 run 하면 구간 정합·학습부터 다시 돎.
  원본 status 는 모두 done 이라, 그 단계들의 결과물 (`data/sparse`, `diagnose.json`, `scope.json`, `train/lichtfeld_default/*` 파일, `fill/`, `walls/`) 도 하드링크 → 사본 status 가 원본과 같아짐 (merge done, link/joint/qa/report 할 일).
- 실행: `indoorgs run C:\3DGS\final_v3_pipe` (`chain_pipe.ps1`, 4차 학습 chain4 가 끝난 02:46 에 시작). 로그 `pipeline_run/` 에 복사.

## link (02:46 → 05:39 실패)
- `link: reference corridor12, order ['corridor12', 'room3', 'room4', 'room5', 'room6'], 27 contacts`. 특징 추출 → 매칭 → 방마다 접점 정렬 3라운드.

| 방 | 등록 장수 (라운드 1/2/3) | 맞춤 (n / inlier / 퍼짐) | link 초기값 vs 시작 (yaw / scale / 이동) | sfmjoint step2 (yaw vs ref / scale vs ref) |
|---|---|---|---|---|
| room3 | 2 / 10 / 24 | 24 / 17 / 0.14 m | **−46.4° / 0.607 / 3.29 m** (weak 표시 없음) | +0.06° / 0.987 |
| room4 | ? / 949 / 984 | 984 / 779 / 0.90 m | −0.20° / 1.022 / 0.01 m | −0.19° / 1.021 |
| room5 | 905 / 1315 / 1329 | 1329 / 958 / 0.91 m | +0.14° / 1.017 / 0.02 m | +0.04° / 1.017 |
| room6 | 210 / (reg2 쓰다 디스크 가득) | — | — | +0.76° / 1.002 |

- room4·room5 는 step2 와 yaw 0.1° 안, scale 0.001 안으로 같음. 체크리스트의 "room4 −91°" 는 step2 result.json 의 시작 대비 값으로는 −0.19° (−91° 는 시작 배치가 이미 담고 있는 방 회전으로 보임) → link 도 같은 값.
- **room3 은 24장 (퍼짐 0.14 m) 으로 정렬해 크게 틀림. 그런데 `weak=False`** → 최소 장수뿐 아니라 퍼짐·inlier 비율 검사가 필요해 보임.
- 접점 (`pipeline_run/contacts.json`): **27개 모두 `kind: door`, `n: 0`** (카메라 쌍 없음). 위치는 도면 문 4곳 (23.53,14.89) (22.33,15.20) (23.53,16.53) (13.30,15.20) 뿐이고,
  **모든 방 쌍 (corridor12–room3/4/5/6, room3–4, …) 에 같은 문이 붙음**. `floorplan/plan.json` 의 문은 `corr1_1, corr1_2, corr1_3, room5, room7` 사이 5개로 구간 이름과 안 맞음
  → 7개 실제 문 (step2: room3 y0_16.16·18.70, room4 y1_22.27, room5 y0_23.59, room6 y0_26.28·28.63·29.87) 근처가 아님. room3 정렬이 약했던 이유로 보임.
- broad 재시도: 로그에 없음 (room3 이 24장으로 weak 판정을 안 받아 안 돈 것으로 보임).
- 실패 로그 마지막:
```
[05:26:58] room6 (contacts) register round 1: 210 images
[05:26:58] colmap point_triangulator
[05:39:04] colmap image_registrator
[05:39:44] link: failed link failed: buffer is smaller than requested size (work kept in C:\3DGS\final_v3_pipe\link, rerun continues)
[05:39:44] joint.layout link: no link result (link off or not run) -> merge's placement
```
  `link/align_room6_contacts/reg2/points3D.bin` 이 171 MB 에서 잘림 (reg1 은 243 MB), 그 시각 C: 남은 공간 0 B. image_registrator 는 exit 0.
- 디스크: link 작업 폴더 46 GB (방마다 reg/tri 모델 1 GB 안팎 × 라운드). 지운 것: 내 디버그 PLY, 4차 시작점 원본 (`init_full.ply`, 다시 만들 수 있음), 4차 연결 중간 (`v4_up/sfmlink/align_*`, `full/ba1·tri*`). 지금 남은 공간 22 GB — 다시 돌리려면 더 비워야 함.

## joint · qa
- joint: link 실패 뒤 merge 배치로 시작 (`joint.layout link: no link result -> merge's placement`), 이미지 하드링크 중 멈춤 (내가 중단). 지시한 비교 (link 배치) 가 아니고 디스크도 없어서.
- `merged/parts/<구간>.ply` 가 사본·원본 모두 없음 → 그대로 갔으면 joint init 에서 `merged/parts/... missing (merge.write_parts: true, or joint.init: points)` 로 멈췄을 것 (코드 확인, 실행으로는 미확인).
- qa: 안 돌았음. joint10c 와의 비교 (스플랫 수, 반투명, 문 안개, NaN) 없음.

## 다음에 필요한 것 (고치지 않음, 판단은 사용자)
1. C: 공간 50 GB 이상 확보, 또는 link 가 끝난 라운드 모델을 지우게 하기.
2. 도면 문 → 구간 연결: plan.json 의 방 이름 (corr1_1, room7 …) 과 구간 이름 (corridor12, room3 …) 대응. 지금은 모든 쌍에 모든 문이 붙음.
3. 정렬 weak 판정에 퍼짐·inlier 비율 넣기 (room3 24장 / 0.14 m 가 통과).
4. joint 시작점: merge 다시 돌리지 않고 `merged/parts` 를 만드는 방법, 또는 `joint.init: points`.
5. 다시 돌리면 `indoorgs run C:\3DGS\final_v3_pipe` 가 link 를 이어 함 (로그: "work kept ..., rerun continues").
