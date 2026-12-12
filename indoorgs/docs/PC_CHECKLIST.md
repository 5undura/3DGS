# Windows PC 에서 확인할 것

리눅스 테스트로는 확인 못 한 것들. 위에서부터 순서대로 (앞 항목이 막히면 뒤도 못 함).
명령은 PowerShell 기준, `$C = "F:\Sample\tools\colmap\COLMAP.bat"`, `$IG = "<저장소>\.venv\Scripts\indoorgs.exe"`.
확인한 결과는 해당 코드 주석(`TODO(PC…`)을 지우고 버전·날짜를 적는다. 새 항목 찾기: `git grep -n "TODO(PC"`.

## 0. 설치·실행 파일 (G)
- [ ] `windows\install.bat` 더블클릭 → `.venv` 생김, 끝에 "Done". 두 번째 실행은 "already exists - skipped"
- [ ] `windows\new_project.bat` → `test1` 입력 → `project.yaml` 의 tools 3개가 `F:/Sample/tools/...` 로 채워짐. LichtFeld 는 `build\` 아래 실제 exe 경로인지
- [ ] `& $IG check <proj>` → "자동으로 찾은 다른 후보" 줄이 실제 다른 사본만 보여 줌 (예: 예전 COLMAP)
- [ ] `windows\IndoorGS.bat` 에 프로젝트 폴더 끌어다 놓기 → 브라우저가 열림. 한글 경로 폴더도 열리는지
- [ ] bat 실행 중 글자 깨짐 없음 (bat 은 ASCII, 파이썬 출력은 한국어)

## 1. COLMAP (A)
- [x] (11-29 확인: `indoorgs check` 가 4.2.1 로 읽음) `& $C help | Select -First 1` → `COLMAP 4.2.1 (Commit ...)` 형식. 다르면 `cli.py colmap_version` 정규식 수정
  (코드: `cli.py` `colmap_version`)
- [x] (11-29 확인: 실행됨, `--overwrite_priors_covariance arg (=0)`, prior_position_std_x/y/z 있음) `& $C pose_prior_mapper -h` → 명령이 있고 `--overwrite_priors_covariance` 옵션이 있음. 값을 `0`/`1` 로 받는지 (`true`/`false` 만 받으면 `register.py PRIOR_MAPPER_EXTRA` 수정)
  (코드: `stages/register.py` `CMD_PRIOR_MAPPER`, `PRIOR_MAPPER_EXTRA`)
- [~] (11-29: 옵션 있음 + quadratic_overlap 있음. 어휘 트리 자동 받기·오프라인 실패는 아직) `& $C sequential_matcher -h | Select-String loop_detection` → `--SequentialMatching.loop_detection` 있음. 처음 실행 때 어휘 트리를 자동으로 받는지, **오프라인에서는 실패하는지** (실패하면 `register: {loop_detection: false}` 안내가 맞는지)
  (코드: `stages/register.py` `OPT_SEQ_LOOP`)
- [~] (11-29: 옵션 이름 전부 있음, `--clear_points arg (=1)`. 점 없는 초기 모델 읽기는 아직) (anchored 실험 쓸 때만) `& $C matches_importer -h` → `--match_list_path`, `--match_type`; `& $C point_triangulator -h` → `--input_path --output_path --clear_points`;
  `& $C bundle_adjuster -h` → `--BundleAdjustmentCeres.max_num_iterations`, `--BundleAdjustmentCeres.use_gpu`; `& $C image_registrator -h` → `--input_path --output_path` (`--image_path` 없음);
  `& $C pose_prior_mapper -h | Select-String ba_use_gpu` → `--Mapper.ba_use_gpu`. 점 없는 초기 모델(frames.bin·rigs.bin 없이)을 point_triangulator 가 읽는지
  (코드: `stages/register.py` `CMD_MATCHES_IMPORTER` ~ `OPT_MAPPER_GPU`, `experiments/anchored/RESULTS.md`)
- [x] (11-29 확인: 셋 다 `arg (=-1)`) `& $C mapper -h | Select-String random_seed` → `--Mapper.random_seed` 있음 (2차 접힘 다시 할 때 씀). `pose_prior_mapper -h` 에도 있음.
  `global_mapper -h | Select-String random_seed` → `--GlobalMapper.random_seed` (pass2_mapper global 일 때만)
  (코드: `stages/register.py` `OPT_MAPPER_SEED`, `OPT_GLOBAL_SEED`)
- [~] (11-29: 옵션 있음, `--match_type arg (=pairs) {'pairs','raw','inliers'}`. strata_pairs 읽기는 아직) (11-29, `register.candidates: strata` 쓸 때만) `& $C matches_importer -h` → `--match_list_path`, `--match_type` (pairs). `colmap\strata_pairs.txt` 줄이 `이름1 이름2` 로 읽히는지 (로그에 짝 수)
- [~] (11-29) 2차 접힘 검사 문턱: 실제 영상 정상 정합의 `register.json` `pass2_attempts[0].fold` 값(`far_frac`, `resid_median_m`, `teleports`, `rot_frac`)이
  `register.fold_*` 문턱(0.2, 1.0 m, 5, 0.2)보다 충분히 작은지. 정상인데 접힘으로 보고 다시 돌면(2차 x3 시간) 문턱을 올릴 것 (`colmap/fold.py`)
  → 12-01 복도 1·2 (대충 그린 동선): 헛경고 (1 m 넘는 30%, 중앙 0.80 m / 0.62 m, 회전 50% / 28%). 문턱을 동선 오차에 맞추게 고침 → 아래 1¼ 에서 확인
- [x] (11-29 확인: 1.2초 만에 `-9`, colmap.exe 안 남음) `runner.run(timeout=...)` 이 Windows 에서 `COLMAP.bat` → `colmap.exe` 까지 끝내는지: `python -c "from indoorgs.colmap import runner; print(runner.run(['<COLMAP.bat>', 'mapper', '-h'], timeout=0.01).code)"`
  가 바로 `-9` 로 돌아오고 작업 관리자에 colmap.exe 가 안 남음 (코드: `colmap/runner.py` `_kill_tree`, POSIX 는 테스트로 확인)
- [ ] 공간+동선 있는 구간의 pose_prior_mapper 결과가 **도면 좌표**로 나오는지: `sections\<s>\colmap\sparse\0` 의 카메라 위치를 report.html 도면 위 점으로 보고 동선과 겹치는지 (기대: 어긋남 1m 이내)

## 1¼. 실제 영상 첫 실행 고침 확인 (12-01, 복도 1 다시) — [RESULT_5070_CORRIDOR12.md](RESULT_5070_CORRIDOR12.md) 5절 1·2·3·7
근거·합성 결과: `experiments/real_fixes/RESULTS_register.md`. 옵션 이름은 팀원이 이 PC 에서 돌린 `experiments/real_corridor12/1_refine_poses.py` 와 같음.
- [ ] **재방문 보정만 (정합 다시 안 함, 약 25~30분)**: 복도 1 의 첫 2차 정합 프로젝트(`corridor_fold1_check` 같은, `mapper.done` 있는 것)를 **복사한 폴더**에서
  `sections\corridor1\data` 를 `data_old` 로 이름 바꾸고 `& $IG run <복사본> --section corridor1 --until register`.
  - 로그(`logs\corridor1_register.log`): "재방문 보정: db.db 의 먼 짝 N개 중 같은 곳 … / 닮은 다른 곳 … 뺌" — 팀원 수동 결과(남김 30,566, 닮은 다른 곳 9,040)와 비슷한지
  - "재방문 보정 1/5 … 5/5" 가 돌고 "재방문 보정 씀: 같은 곳 짝 … 오차 중앙 A -> B px" 에서 B 가 1~2 px 안쪽인지 (수동: 25~59 → 0.8~0.9 px)
  - "어긋난 곳 (보정 전): #250~299 <-> #300~349 …" 처럼 소화전 구간이 나오는지
  - `colmap\sparse_refined\0` 생김, `register.json` `refine.applied: true`, `model: sparse_refined/0`. 카메라 이동 중앙 수 cm (수동: 3.5 cm, 최대 28 cm)
  - COLMAP 출력 로그(`logs\corridor1_register_colmap.log`)가 **실행 중에 줄마다** 늘어나는지 (예전엔 늦게 써짐, `runner.py` flush)
- [ ] 이어서 `& $IG run <복사본> --section corridor1 --rerun diagnose --until diagnose` →
  `diagnose.json` `revisit`: 보정한 모델이면 `warn: false`, 오차 중앙 ~1 px. **보정 전 모델(data_old 시절)로 돌리면 경고가 떠야 함** — 확인하려면
  `project.yaml` 에 `register: {refine_revisits: false}` 로 data 를 다시 만들고 diagnose → "재방문 일관성: … 어긋난 곳 #250~299 <-> #300~349 N cm·M px …" 가 나오는지 (이중상을 잡는지).
  3D 거리(cm)·에피폴라(px) 둘 중 어느 쪽으로 걸렸는지 적어 둘 것 (합성은 3D 거리로만 보였음). 맞은 구간이 걸리면 `diagnose.revisit_warn_m`(0.08)·`revisit_warn_px`(5) 조정
- [ ] 접힘 검사: 같은 로그의 "접힘 검사: 제약에서 X m 넘는 사진 …" 에서 X 가 1.5~3 m, **"접힌 것 같음" 이 안 뜨는지** (복도 1·2 모두. 새 판정은 register 를 다시 돌려야 나옴:
  보정만 돌린 경우는 `register.json` `pass2_attempts` 가 예전 값 그대로). 정합을 처음부터 다시 할 기회가 있으면 "참고: 제약에서 먼 구간 #a~#b" 가 동선을 대충 그린 곳과 맞는지
- [ ] 복도 2 (`corridor_test`)도 사본에서 보정만 → 보고서 4절 "#300~450 사이 약 21 cm 어긋남" 이 `refine.blocks_before` 에 나오고 보정 뒤 줄어드는지
- [ ] 보정한 복도 1 로 LichtFeld 재학습(같은 942장·설정) → PSNR 이 팀원 수동 보정 결과(27.03)와 비슷한지. 3D 로 소화전·대피도가 한 겹인지 직접 볼 것

## 1⁵⁄₁₆. 학습 사진 늘리기 확인 (12-03, 복도 1 다시) — 1,100장 중 약 820장만 쓰던 것
근거·합성 결과: `experiments/real_fixes/RESULTS_recover.md`. 새 기본: 앞뒤 프레임 재정합 `register.recover_neighbors: true`,
동선 거리로 안 뺌 `diagnose.exclude_by_position: false`, 최종 학습 사진 전부 `train.eval_split: false`. 1¼ 의 복사본(재방문 보정한 것)에 이어서 해도 됨.
- [ ] **재정합만 (정합 다시 안 함)**: 복사본에서 `sections\corridor1\data` 를 `data_old2` 로 이름 바꾸고 `& $IG run <복사본> --section corridor1 --until register`.
  - 로그(`logs\corridor1_register.log`) "앞뒤 프레임 재정합: 정합 안 된 사진 N장 (예전 83), 순간이동·회전 튐 …장 중 앞뒤와 안 맞음 … -> 대상 …장 중 예측 …장"
  - "앞뒤 프레임 재정합 씀: A -> B장 (빠진 사진 … + 틀린 자세 … 되살림 …), 못 살림 … (이유)". **B - A (되살린 수)** 와 이유별 수를 적기
    (기대: 83장 대부분. 못 살림이 "COLMAP 이 못 붙임"이 많으면 그 구간 사진이 흰 벽뿐인지, "예측 위치와 멂" 이 많으면 `recover_pos_tol_m` 0.3 이 빡빡한지 볼 것)
  - "원래 사진 이동 중앙 … 최대 …" 가 수 mm~cm 인지. 걸린 시간(`register.json` `recover.seconds`): image_registrator + 삼각측량 + BA 1번 (재방문 보정 한 번 정도, 수 분 예상)
  - `register.json` `recover.rejected_where` 구간을 3D 로 봐서 구멍이 거기 있는지
- [ ] `& $IG run <복사본> --section corridor1 --rerun diagnose --until diagnose` → `diagnose.json`:
  `excluded` 가 예전 75장보다 크게 줄었는지, `excluded_by` (순간이동·회전 튐·관측 부족·재투영 큼) 와 `position_warnings` (동선에서 멀어 경고만, 예전에 뺐던 것).
  경고 줄 "동선·도면에서 먼 사진 N장 (#a~#b …)" 구간을 3D 로: **사진이 정말 맞는 자리인지** (맞으면 동선을 대충 그린 것. 틀린 자리면 적어 두기 — 이번 판단의 근거)
- [ ] 보고서 `report.html` "사진 수" 표: 추출 1,100 → 정합됨 → 되살림 → 진단이 뺌 → **학습에 씀** (기대 1,050 안팎, 예전 약 820). 평가로 뺌 = "0 (사진 전부 학습)"
- [ ] 같은 설정(LichtFeld default, `eval_split: false`)으로 재학습 → 예전 결과(942장 − 평가 118)와 같은 시점 렌더 비교 (`render_views.py`):
  **구멍·뜬 스플랫이 줄었는지** (특히 예전 `excluded`·정합 안 됨 구간 = 로그의 #a~#b). PSNR 은 안 나옴 (사진 전부 학습).
  점수가 필요하면 따로 `train: {eval_split: true}` 로 학습 (그 학습을 합치기에 쓰지 말 것: 최신 폴더를 씀)
- [ ] Brush 기준선 재현 확인: `examples\first_run\project.yaml` (`eval_split: true` 그대로) 로 Brush default 학습 명령이 예전과 같은지
  (`train_log.txt` 첫 줄: `--max-splats 3000000 --sh-degree 2 --max-resolution 1920 --total-steps 30000 … --eval-split-every 8`)

## 1⅜. 합치기·정리 고침 확인 (12-01, 복도 1·2 다시 합치기) — [RESULT_5070_CORRIDOR12.md](RESULT_5070_CORRIDOR12.md) 5절 4·5·6·8
근거·합성 결과: `experiments/real_fixes/RESULTS_merge.md`. 원본 프로젝트는 읽기만, 새 폴더에 합침. 재학습·정합 없음 (몇 분).
- [ ] 새 코드로 다시 합치기: `python experiments\real_corridor12\3_merge_two_projects.py --out <IndoorGS_projects>\corridor_merge3`.
  만든 `corridor_merge3\project.yaml` 의 `cleanup:` 이 `enabled: true` 로 적혀 있으면 지우거나 `enabled: auto` 로 (LichtFeld 면 정리 안 함) — 고친 뒤
  `corridor_merge3\merged` 를 지우고 다시 (이 폴더는 방금 만든 것이라 지워도 됨). 로그에 구간마다 "바닥 수평 (기울기 …, 높이 …)", "수평 회전 …도",
  corridor2 "이음부 벽 맞춤 이동 [x, y] m", "촬영 위치 나누기 N개 남김, M개 뺌" 이 나오는지
  - 입력 PLY: `merged\layout.json` `sections.<구간>.ply` 가 **`splat.ply`** 인지 (예전 `fill\holes_backdrop.ply` 는 정리한 것으로 만들어 낡은 것으로 봄)
  - 바닥: `level.tilt_deg` 가 복도 1 에서 약 0.4, `dz_m` 이 팀원 값(12 cm)과 비슷한지. 수평 회전 `seam.yaw.yaw_deg` 가 복도 1 약 ±4.9 (도면 기준)
- [ ] 팀원 결과와 비교: `python experiments\real_fixes\compare_merge.py <IndoorGS_projects>\corridor_merge3` →
  "남쪽 벽(y)·끝 벽(x)·바닥(z) 차이" 가 팀원처럼 1~2 cm 안인지 (팀원 4_align 의 창 그대로). 구간별 "팀원 대비" 회전 차이는 두 구간이 **같이** 돌면
  (도면 벽 방향 기준이라) 0 이 아니어도 됨 — 두 구간의 차이가 같은지 볼 것. 남긴 수가 팀원(복도 1 294만 / 복도 2 259만)과 크게 다르면 이음부 배정 확인
  - 이음부 이동이 "안 함 (상관 봉우리가 뚜렷하지 않음)" 이면 `seam.shift.ratio_uv` 를 적어 두기 (문턱 1.15). `near_5cm` 전·후 값도
- [ ] 같은 시점 렌더 비교: `python experiments\real_corridor12\render_views.py corridor_merge3\merged\building.ply views_example.json new.png` 와
  팀원 `upload_raw2\building.ply` 렌더를 나란히. 이음부 네모 구역(문·게시판·천장)이 팀원처럼 선명한지 (팀원은 손으로 복도 1 에 줌).
  흐리면 `merge: {split_bias: {corridor1: -0.5}}` 로 다시 합쳐 비교하고 어느 쪽이 나은지 적기. 검은 구멍·초록 겹침이 없는지 3D 로도
- [ ] GUI: 정합이 끝나지 않은 구간이 있는 프로젝트에서 만들기 ▶ → "…: 사진 위치 맞추기 처음부터 다시 (2시간~7시간)" 확인 창이 뜨고, 취소하면 아무것도 안 도는지
- [ ] GUI 설정 > 학습 후 정리: "자동 (brush 만 켬)" 이 보이고 지금 학습기 LichtFeld 면 "정리 안 함" 으로 나오는지

## 1⁷⁄₁₆. 이음부 사진 맞춤 확인 (12-04, 실습실 5090, 2차 복도 1·2 다시 합치기) — [RESULTS_seam_image.md](../experiments/real_fixes/RESULTS_seam_image.md)
사용자 지적: 2차 1+2 합친 것의 이음부가 "이상하게 합쳐짐, 구조가 살짝 깨짐". 재학습·정합 없음 (합치기만, 이음부마다 수 분).
- [ ] `git pull` 뒤 `C:\3DGS\hall_c12_run2\project.yaml` 에 `tools: {colmap: …COLMAP.bat}` 가 있는지 (없으면 사진 맞춤 안 하고 예전 방식, 로그 "COLMAP 없음")
- [ ] `indoorgs run C:\3DGS\hall_c12_run2 --rerun merge` (이전 `building.ply` 는 `building_prev_<시각>.ply` 로 남음, 구간 결과는 안 건드림).
  로그에 "corridor2: 이음부 사진 맞춤 -> corridor1 (B 사진 N장 중 inlier M, 잔차 x cm / y도, 시작 배치와 이음부 … m·회전 …도·축척 x…)" 가 나오는지
  - `merged\layout.json` `sections.corridor2.seam_image_align`: `applied` true, `resid_cm.rms` ≤ 5, `inlier_frac`, `vs_start` 적기
    (`vs_start.scale_ratio` 가 1 에서 멀면 = 도면 축척 문제를 사진이 고친 것. 보고서 7절 x1.119 와 비교)
  - 안 됐으면 `reason` 적기. "이음부 사진 부족" 이면 `merge: {seam_image_dist: 5}` 로 한 번 더. "잔차 큼" 이면 `merged\seam_work\corridor2__corridor1\colmap.log`
    마지막 줄과 `registered_rounds` 를 적기 (흰 벽이라 특징점이 모자란지)
- [ ] 이음부 비교: 새 `building.ply` 와 `building_prev_*.ply` 를 SuperSplat 으로 같은 자리에서 (이음부 네모·문·게시판·바닥 줄눈). 벽 계단·두 겹·구멍이
  줄었는지. `python experiments\real_corridor12\render_views.py …\merged\building.ply views_example.json new.png` 로 같은 시점 그림도
- [ ] 예전 Unity 합치기(place.py + `tools/layout_v4.json` 손 행렬)와 비교해 어느 쪽이 나은지 적기. 손 행렬을 시작점으로도 해 보려면
  `merged\layout.json` 에 layout_v4 형식으로 넣고(도면 좌표가 아닌 구간만 씀) 다시 합침 → 사진 맞춤이 그 위에서 다듬음
- [ ] 걸린 시간 (`seam_image_align.seconds`) 적기

## 1¹⁵⁄₃₂. 방 3~6 길 없이 (12-05, 예전 정합 가져오기 + layout_v4 + 찍은 방 한 번) — [experiments/import_layout/RESULTS.md](../experiments/import_layout/RESULTS.md)
방 3~6 은 4차 예전 COLMAP 정합이 잘 됐음 → 다시 정합하지 않고 가져와서 도면 복도 1·2 옆에 붙임. 길·체크포인트 안 그림.
- [ ] 4차 정합 폴더 확인: `F:\Sample\4차\2_정합데이터\3b\data` ~ `6b\data` 에 `images\` + `sparse\0\` (PC 에 없으면 드라이브 `3DGS/2_정합데이터` 에서 받기).
  **읽기만 함** (사진은 프로젝트로 복사 — 방마다 수 GB. 디스크가 모자라면 `register.import_hardlink: true`, 단 하드 링크는 원본과 같은 파일). 프로젝트는 4차 폴더 밖(`F:\Sample\4차\up\…` 또는 `C:\3DGS\…`)
- [ ] 복도 1·2 가 도면 좌표로 끝난 프로젝트(예: `C:\3DGS\hall_c12_run2`)를 복사해 새 프로젝트 → `project.yaml` sections 끝에 (복도가 먼저):
  `- {name: room3, import_model: "F:/Sample/4차/2_정합데이터/3b/data"}` … `room6` 까지
- [ ] `tools\layout_v4.json` → `<프로젝트>\merged\layout.json` 복사, 맨 위에 `"section_keys": {"room3": "3", "room4": "4", "room5": "5", "room6": "6"},` 추가
  (이미 `merged\layout.json` 이 있으면 `merged\layout_prev_<날짜>.json` 으로 이름을 바꿔 둔 뒤 복사. 도면 좌표 복도는 이 파일을 안 읽음)
- [ ] GUI 에서 room3~6 마다 속성 "가져온 정합으로 진행 (길 필요 없음)" 이 보이는지 → **"이 영상은 어느 방? (방 누르기)" → 도면에서 그 방 한 번** (4개 = 4번)
- [ ] `indoorgs run <프로젝트>` (방마다 register 는 수 초 가져오기, 진단·학습·정리·채우기 → 합치기). 로그:
  - "room3: register 끝 N장 가져옴", walls "건너뜀"
  - merge: "예전 배치 -> 도면: 찍은 방 4곳으로 수평 회전 …도, 이동 … (방 중심 잔차 RMS … m)" — 잔차 RMS 가 2 m 넘으면 찍은 방을 잘못 눌렀는지
  - "room3: 이음부 사진 맞춤 -> corridor? (…)" 가 방마다 나오는지. 안 되면 `merged\layout.json sections.room3.seam_image_align.reason` 적기
    (시작 배치가 3 m·20° 넘게 틀리면 "시작 배치와 … 차이" → "위치 손보기"로 대충 옮기고 `--rerun merge`)
- [ ] `merged\layout.json`: `layout_input.axes_applied` = "-y -> z…", `to_plan.resid_m` 방마다, `sections.room*.source` 에 `+seamimg`
- [ ] SuperSplat 으로 `building.ply`: 방이 바닥 아래로 뒤집히거나 옆으로 누운 것 없는지 (y-down -> z-up 변환 확인), 문에서 복도와 이어지는지
- [ ] 걸린 시간 (방마다 학습 제외 register·merge) 적기
- (실험용) 5차 영상(드라이브 `1_촬영영상/5차/3~6.MP4`)으로 새로 하려면: `register.mode: external` + LingBot 설치(1⅞) 후 방마다 영상만 넣고 길 없이
  "이 영상은 어느 방?" 한 번 → prior 건너뜀, merge 가 방 힌트(수평·카메라 높이 축척·벽 방향 4개 중 하나)로 놓고 이음부 사진 맞춤. 합성만 확인, 4차 가져오기가 먼저.

## 1⁹⁄₁₆. 새 시점 비침 재기·학습 쪽 비침 옵션 (12-04) — [experiments/seethrough/RESULTS.md](../experiments/seethrough/RESULTS.md)

보고서 '벽 비침 0.0%' 는 학습 카메라 광선으로만 잰 값 (겹친 반투명 스플랫이 학습 시점에서는 불투명). 새 시점(옆 ±0.5 m·위아래 ±0.3 m·
좌우 ±30도·아래로) 비침을 실제 PLY 로 재 보기. CPU 만, GPU·학습기 필요 없음 (PLY 300만 개 기준 재기 2~4분 + 그림 4장 5~8분).

- [ ] 드라이브 2차 결과에 `measure.py` (원본은 읽기만 함, 결과는 `--out` 폴더에). 구간 PLY 는 그 구간 planes.json·모델 그대로:
  ```
  cd indoorgs\experiments\seethrough
  python measure.py <2차>\sections\corridor1\train\lichtfeld_default\splat.ply <2차>\sections\corridor1\walls\planes.json <2차>\sections\corridor1\data_clean --out F:\Sample\4차\up\seethrough\c1
  python measure.py <2차>\...\corridor2\...\splat.ply <corridor2 planes.json> <corridor2 data_clean> --out ...\c2
  python measure.py <2차>\merged\1-2_merged.ply <corridor1 planes.json> <corridor1 data_clean> --layout <2차>\merged\layout.json --section corridor1 --out ...\m12_c1
  ```
  (파일 이름 1.ply / 2.ply / 1-2_merged.ply 로 받았으면 그 경로로. 합친 PLY 는 `--layout --section` 으로 구간 4x4 를 면·카메라에 곱함.
  "면 근처 스플랫 15% 미만" 경고가 나오면 좌표가 안 맞은 것 -> 구간 PLY 숫자만 믿기. corridor2 로도 한 번 더.)
- [ ] 기록: 학습 시점 % / 새 시점 % (벽·바닥, 덮임<0.5 와 <0.9) / 반투명 비율, `*_crops.png` 3열(학습 카메라 | 새 시점 | 새 시점 면 층만) 이
  뷰어에서 본 비침과 맞는지. 1.ply·2.ply·합친 것 사이 차이 (합친 쪽이 다르면 겹침·나누기 영향).
- [ ] 같은 구간으로 fill 다시 (`fill.wall_judge: novel`, `wall_floor_ceiling: true` 가 새 기본): fill.json `wall_backdrop.seethrough_train_m2`
  (예전 판정) 대 `seethrough_m2` (새 판정), 원판 수 (예전 1.1만/1.8만), `holes_backdrop.ply` 를 measure.py 로 다시 재서 새 시점 % 가 줄었는지,
  VR/뷰어에서 벽·바닥이 덜 비치고 뭉개지지 않는지. 나쁘면 `fill: {wall_judge: train, wall_floor_ceiling: false}` 로 예전처럼.
- [ ] measure.py 의 **덮임<0.9 %** 가 높으면 (합성 '전체 반투명' Bh: 벽 38% / 바닥 63%) `fill: {wall_min_cover: 0.9}` 도 따로 비교
  (Bh +4.5 dB·렌더 비침 35→7%, 정상 장면 −0.8 dB·원판 수만 개라 무늬가 얼룩질 수 있음 → 뷰어로 판정).
- [ ] LichtFeld 비침 옵션 (v0.5.4.3 소스로는 확인, PC 에서 `LichtFeld-Studio.exe --help` 로 다시 확인):
  `--bg-mode` 값에 `random` 이 있는지 (지금 쓰는 `modulation` 은 학습 75% 뒤 검은 배경으로 돌아감). `--config` 가 있는지.
  해 볼 것 (한 번에 하나, 기준선 L7 = `--bg-mode=modulation` 결과 남기고, 3_train/README.md 표에):
  1. `--bg-mode=random` (나머지 그대로) -> 반투명 비율, PSNR, measure.py 새 시점 %.
  2. `--config opacity.json` (내용 `{"strategy": "mrnf", "opacity_decay": 0.0}`): MRNF 가 refine 마다 불투명도를 빼는 것을 끔. 
     --config 를 주면 json 이 최적화 설정을 통째로 정함(빠진 키는 전략 기본값) -> 나머지 CLI 옵션(--iter, --max-cap 등)이 그대로 먹는지 로그로 확인.
     (12-05: 이 json 은 "key 'iterations' not found" 로 실패함, 필수 12키. 이제 `train: {lichtfeld_overrides: {opacity_decay: 0}}` 로 — USAGE 3절)
  `opacity_reg` 는 MRNF 기본 0 (올리면 더 투명해지는 L1) -> 건드리지 않음.
- [ ] Brush: `brush_app.exe --help` 에 background/opac 관련 옵션 확인. 0.3.0 소스로는 배경이 검정 고정이고 옵션 없음,
  `--opac-loss-weight` (기본 1e-9) 는 불투명도를 낮추는 쪽이라 비침엔 도움 안 됨 -> Brush 는 바탕층(fill)으로만.

## 1¹⁹⁄₃₂. VR 시점 비침 다시 재기 (12-04 N1, REVIEW B7) — [experiments/seethrough/RESULTS_vr.md](../experiments/seethrough/RESULTS_vr.md)

예전 '새 시점 비침' 은 면 앞 6 cm ~ 뒤 50 cm 를 다 더해서 30 cm 뒤 안개·바닥 아래 거울상도 '덮임' 으로 셈, 시점도 학습 카메라를 조금 흔든 것뿐.
`--vr` 은 걸어 다닌 길 둘레 눈높이 1.6·1.2 m 에서 벽 정면·바닥 수직 아래를 보고 **면 ±5 cm 안만 막힘**으로 셈. CPU 만 (300만 개 6면 합성 약 50초,
실제 구간은 면 수에 비례해 수 분 + VR 그림 4장 x 2 약 5~8분). 원본 PLY 는 읽기만. 결과는 새 폴더 (`--out`).

- [ ] merge_v3 구간별 PLY (`merged\parts\<구간>.ply`, 건물 좌표) 에 (PC A):
  ```
  cd indoorgs\experiments\seethrough
  python measure.py C:\3DGS\merge_v3\merged\parts\corridor1.ply C:\3DGS\merge_v3\sections\corridor1\walls\planes.json C:\3DGS\merge_v3\sections\corridor1\data_clean --layout C:\3DGS\merge_v3\merged\layout.json --section corridor1 --vr --out C:\3DGS\seethrough_vr\merge_v3_c1 > C:\3DGS\seethrough_vr\merge_v3_c1.log 2>&1
  python measure.py C:\3DGS\merge_v3\merged\parts\corridor2.ply C:\3DGS\merge_v3\sections\corridor2\walls\planes.json C:\3DGS\merge_v3\sections\corridor2\data_clean --layout C:\3DGS\merge_v3\merged\layout.json --section corridor2 --vr --out C:\3DGS\seethrough_vr\merge_v3_c2 > C:\3DGS\seethrough_vr\merge_v3_c2.log 2>&1
  ```
  (구간 이름은 layout.json `sections` 키 그대로. 로그 첫 줄 "면 근처 스플랫 15% 미만" 경고면 좌표가 안 맞은 것 -> 구간 학습 PLY
  `sections\<구간>\train\<run>\splat.ply` 로 `--layout` 없이 다시. parts 가 없으면 building.ply + `--layout --section` 도 됨.)
- [ ] 같은 방법으로 `merge_v3_c09` (A4), `lichtfeld_default_4`·`_5` (bg random, PC B), B3 (`opacity_decay 0`) — PLY 하나에 5~30분.
- [ ] **복도 2 에서 `opacity_decay: 0` 다시 확인** (B3 는 복도 1 만: PSNR −0.04, 반투명 46.9 → 45.0%, VR 벽 <0.9 2.02 → 0.50%). 기본값으로 바꾸기 전에:
  복도 2 기준 LichtFeld 실행(평가 켬, training_config.json 있음) 옆에 `train: {trainer: lichtfeld, eval_split: true, lichtfeld_overrides: {opacity_decay: 0}}`
  + `indoorgs run --rerun train` (새 번호 폴더). 같은 평가 사진(`eval_list`)·같은 data 로, PSNR −0.1 안 + VR 비침이 줄면 기본 후보. 3_train/README.md 표에.
- [ ] 기록 (3_train/README.md 표, PLY 마다): 로그 끝 "VR 시점 비침" 줄의 벽·바닥 덮임<0.5 / <0.9 %, 그중 "뒤쪽 안개가 가림"·"바닥 아래 거울상이 가림" %,
  "최악" 면 id 와 %, 예전 새 시점 % (같은 로그 위쪽). `<ply>_vr_crops.png` = 행마다 VR 시점, 열 = 전체 | 면 ±5 cm 만 (분홍 = 비침).
- [ ] 눈 판정 (W1 을 했으면): 비침 10곳·멀쩡한 10곳이 crops·최악 면과 맞는지. 맞으면 이 값으로 bg random·c09·opd0 효과를 다시 판정.
  "뒤쪽 안개가 가림" 이 크면 = 벽이 면보다 뒤에 안개로 그려짐 (VR 에서 흐릿하게 비침), 바닥 "거울상" 이 크면 = 반사 바닥.
- [ ] 너무 느리면 `--vr-points 20 --max-cells 300 --vr-crops 2`. 면 맞춤이 어긋나 모든 면이 높게 나오면 `--band 0.08` 로 한 번 더 (기록에 band 적기).

## 1⅝. 멀리 뜬 스플랫 빼기 (12-01, `merge.far_crop` 기본 켬)
- [ ] 1⅜ 다시 합치기 결과에서 `merged\layout.json` `sections.<구간>.far_crop.dropped` 수와, SuperSplat 으로 복도 바깥 멀리 뜬 것이 없어졌는지
- [ ] 벽 바로 바깥(1 m 안) 스플랫은 남아야 함: 벽에 검은 구멍이 새로 생겼으면 `merge: {far_margin: 1.5}` 로 다시 합치고 비교

## 1⅞. LingBot-Map 2.0 시험 (실습실 RTX 5090, 12-02 실험용) — [experiments/lingbot/README.md](../experiments/lingbot/README.md)
COLMAP incremental 대신 LingBot-Map 2.0 영상 자세를 쓸 수 있는지. **CC BY-NC 4.0 (비상업)**: 연구·시험용만. `flashinfer-python` 이 Linux 전용이라 **WSL2 Ubuntu** 에서.
**시스템 설치(WSL·드라이버·CUDA·conda·apt)는 모두 먼저 물어보고.** 원본 프로젝트는 읽기만, 사본에서.
- [ ] (물어보고) WSL2 + Ubuntu: PowerShell `wsl -l -v` 에 Ubuntu `VERSION 2` 가 있는지. 없으면 `wsl --install -d Ubuntu`
- [ ] WSL 안에서 `nvidia-smi` → RTX 5090 과 드라이버가 보이는지 (Windows NVIDIA 드라이버가 WSL 에 GPU 를 넘김, **WSL 안에 리눅스 드라이버 설치 금지**)
- [ ] (물어보고) 파이썬 환경: conda 면 `conda create -n lingbot-map2 python=3.11 -y && conda activate lingbot-map2`,
  아니면 `python3 -m venv ~/venv/lingbot && source ~/venv/lingbot/bin/activate` (전역 pip 금지)
- [ ] (물어보고) `pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128` →
  `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"` 가 `True ... 5090`
- [ ] (물어보고) `git clone https://github.com/Robbyant/lingbot-map-v2 ~/lingbot-map-v2 && cd ~/lingbot-map-v2 && pip install -e .`
  (`flashinfer-python` 같이 깔림. 미러에 없으면 `pip install --index-url https://pypi.org/simple flashinfer-python` 먼저)
- [ ] (물어보고) 가중치: `pip install -U huggingface_hub` → `python download_model.py --source hf --output checkpoints/base-streaming`
  (인자는 `--source {hf,modelscope}`, `--output` 둘뿐. 끝에 SHA-256 확인 → "Verified: …" 가 나와야 함). 다운로드 크기·시간 적기
- [ ] `python infer.py -h` 로 옵션 확인 (클론 기준: `--checkpoint --config --images|--image-list --output --device --width --height
  --keyframe-interval --max-frames --depth/--no-depth --compile/--no-compile`)
- [ ] 복도 1 프레임 사본: `mkdir -p ~/lb/corridor1 && cp /mnt/<드라이브>/<프로젝트>/sections/corridor1/frames/f_*.jpg ~/lb/corridor1/`
  (WSL 리눅스 폴더로 복사해야 읽기가 빠름. `done.json` 은 안 넣어도 됨: jpg/png 만 읽음). 이름 `f_<순번 5자리>_<원본 번호>.jpg` 라 자연 순서 = 시간 순서
- [ ] 실행 + 시간: `cd ~/lingbot-map-v2 && /usr/bin/time -v python infer.py --checkpoint checkpoints/base-streaming/model_weights.pt
  --config checkpoints/base-streaming/config.json --images ~/lb/corridor1 --output ~/lb/out_corridor1 --no-depth 2>&1 | tee ~/lb/corridor1.log`
  - 걸린 시간(`Elapsed`), 최대 메모리, GPU 메모리(`nvidia-smi` 다른 창), `manifest.json` `status: complete` 적기
  - `--no-depth`: 깊이를 안 저장 (1,100장 x 512x288 float = 약 650 MB 줄임, 지금 비교·정합에는 안 씀). 깊이도 보려면 빼고 한 번 더
  - `torch.compile`·flashinfer 컴파일 오류(gcc·nvcc 없음 등)면 먼저 `--no-compile` 로. 그래도 nvcc 가 필요하다고 하면 (물어보고) CUDA toolkit
- [ ] 결과를 Windows 프로젝트 **사본**으로: `cp -r ~/lb/out_corridor1 /mnt/<드라이브>/<프로젝트 사본>/lingbot/corridor1`
- [ ] 비교 (Windows, IndoorGS venv, 설치 없음): `python experiments\lingbot\compare_poses.py --lingbot <사본>\lingbot\corridor1 --project <사본> --section corridor1 --out <사본>\lingbot\compare_corridor1`
  - `summary.txt`: COLMAP 대비 위치 차, 순간이동 (LingBot / COLMAP), **재방문 에피폴라 2 px 이하 비율** (LingBot / COLMAP), 동선 잔차, 100장마다 축척 차
  - `trajectories.svg` (matplotlib 없으면) 를 브라우저로 열어 궤적이 겹치는지, 순간이동(빨강) 자리
  - 비교 기준 모델: 재방문 보정한 `sparse_refined/0` (1¼) 이 있으면 그것 (`--colmap` 으로 직접 줘도 됨)
  - 복도 2 도 같은 순서. 결과(판단 줄 포함)를 `3_train/README.md` 표·`experiments/lingbot/README.md` 에 기록
- [ ] (선택, 판단이 "LingBot 이 나아 보임" 일 때) 정합에 써 보기: 프로젝트 사본의 `project.yaml` 에
  `register: {mode: external, external_poses: "lingbot/{section}"}` → 사본의 `sections\corridor1\data` 와 `colmap` 안 결과(`db.db`, `sparse*`, `*.done`, `register.json`)를
  `*_old` 로 옮기고 (`priors.json` 은 둠) `& $IG run <사본> --section corridor1 --until register`
  - 로그: "바깥 자세 lingbot: N/N장", "바깥 자세 -> 동선 맞춤: 축척 …", "바깥 자세 짝 후보 …", "짝 정리 (바깥 자세 회전) …", "재방문 보정 씀 …"
  - 시간 (특징점·매칭 + 삼각측량·BA) 을 기존 2차 정합(2~3시간)과 비교. `register.json` `external`
  - 그 뒤 `--until diagnose` → 순간이동·회전 튐·재방문 경고, 그리고 학습 → 3D 로 소화전·대피도가 한 겹인지

## 1¹⁵⁄₁₆. LingBot 깊이 → 바닥·천장·초기 점, 덮임 지도 (12-05 N2·N3·N4, REVIEW A1·B1·A3·B6·A8·A9·B8) — [RESULTS_depth.md](../experiments/lingbot/RESULTS_depth.md)
합성으로만 확인 (바닥·천장 0.1 cm 안). 실제 깊이 표본이 없어 형식·신뢰도 크기·흰 면 깊이 편향은 아직 모름. 원본은 그대로, **사본**에서. 모두 기본 끔.
- [ ] **A1·B1 (깊이 출력 확보, 각 10분)**: 1⅞ 실행 명령에서 `--no-depth` 만 빼고 새 폴더 `out_corridor{1,2}_depth` 로. 시간·GPU 메모리·폴더 크기(장당 약 1.2 MB 늘어남) 적기.
  `python -c "import numpy as np; z=np.load('<폴더>/000008_000009.npz'); print({k: (z[k].shape, z[k].dtype) for k in z.files}, z['depth_conf'].min(), z['depth_conf'].max())"`
  → `depth (1,288,512,1)`·`depth_conf (1,288,512)` 인지, conf 범위(합성은 1~20 가정) 를 적음. npz 20장 + 그 구간 `colmap\sparse*` 모델을 드라이브에 (클라우드 확인용).
  자세가 `--no-depth` 실행과 같은지 `compare_poses.py` (같아야 함)
- [ ] **B6 (천장 높이 단서, CPU 10분)**: 정합 다시 없이 `python experiments\lingbot\depth_planes.py --project <사본> --section corridor1 --lingbot <out_corridor1_depth> --out <새 폴더>`
  → `summary.txt`: 바닥·천장 z, **천장 높이**, 카메라 높이, 축척 줄("프레임 축척 흩어짐 …%, 깊이/자세 축척 비 …, 묶음 흐름 …%"), SfM 바닥 봉우리(scale_cue)와 비.
  복도 1·2 천장 높이가 이음부 축척 보정 뒤 2% 안에서 같은지, W3 줄자 실측과 3% 안인지. `depth_planes.json` `ceiling.candidates` 에 배관·보 아랫면이 따로 잡혔는지,
  `floor.candidates` 에 바닥 아래 거울상(반사 바닥) 후보가 있는지. 이상하면 `--conf-q 0.7` 로 한 번 더 (한 가지만)
- [ ] **자동 실행으로 켤 때**: 사본 `project.yaml` `register: {mode: external, lingbot_depth: true}` → `--rerun poses` (LingBot 다시, 출력에 `indoorgs_depth.npz`) → register 끝 로그
  "LingBot 깊이 N장 -> 점 …", "깊이 바닥 z …". register 를 다시 안 돌리려면 위 depth_planes.py `--write-project` (colmap\ 에 새 파일만 씀)
- [ ] **A3·A8 판단 (덮임 지도, CPU)**: `python experiments\coverage\new_views.py --project <hall_c12_2500 사본> --section corridor1 --extra-lingbot <out_c1_2500> --match-by-source --out <새 폴더>`
  (`--match-by-source`: 2,499장 추출은 순번이 달라 원본 프레임 번호로 맞춤). 출력 "처음 보임 %, 새 각도 %, 구멍 메움 %". **새로 덮는 면적(처음 보임 + 구멍 메움)이 5% 넘을 때만 A8 (밤 2,499장 정합)**.
  `topdown.png`·`elevation.png` (빨강·주황 = 3장 미만, 검정 = 못 봄) 를 학습 결과 구멍 자리와 비교 (구멍 예상이 맞는지)
- [ ] **A9·B8 (깊이 초기 점, 학습만)**: 위 depth_points 가 있는 사본에 `walls: {depth_seed: true}` 만 바꾸고 `--rerun walls` → 로그 "깊이 초기 점 N개 (면에 맞는 칸 …, 면과 안 맞아 뺀 칸 …)",
  `walls\planes.json` `depth_seed`. 학습 후 PSNR(−0.1 dB 안)·반투명·N1 비침·눈으로 구멍. `walls.seed` 와 둘 다 켜면 면 초기 점이 있는 칸은 깊이 점을 안 넣음
- [ ] 결과 행을 `3_train/README.md` 표에, 깊이 형식이 문서와 다르면 (예: conf 가 0~1, depth 가 거리(z 아님)) 바로 알려 줄 것 (읽기 코드 고쳐야 함)

## 1½. 학습된 특징점·짝짓기 (ALIKED·LightGlue) 비교 (11-30 제안, 12-01 비교 끝)
흰 벽에서 SIFT 짝이 적거나 틀리는 문제를 학습된 특징점으로 줄일 수 있는지. **옵션 이름은 추측 금지 — 아래 `-h` 로 확인**.
- [x] `& $C feature_extractor -h` 에 특징점 종류를 고르는 옵션이 있는지 (ALIKED 등이 값으로 보이는지). 있으면 옵션 이름·값을 그대로 적어 두기
  - 12-01 확인 (COLMAP 4.2.1 bd1fcf6, CUDA): `--FeatureExtraction.type arg (=SIFT)`. `-h` 는 기본값만 보여 주고 값 목록은 없음
    (틀린 값을 주면 "Unknown string value: XXX for enum: FeatureExtractorType" 만 나옴)
  - 값은 COLMAP 실행 파일 안 enum 문자열 + 실제로 넣어 오류 없이 도는 것으로 확인: `SIFT`, `ALIKED_N16ROT`, `ALIKED_N32` (그 밖에 `LOMA_*`)
  - 관련 옵션: `--AlikedExtraction.max_num_features arg (=2048)`, `--AlikedExtraction.min_score arg (=0.2)`, `--AlikedExtraction.n16rot_model_path`/`n32_model_path`
    (기본값이 github.com/colmap/colmap/releases/download/3.13.0/*.onnx — 처음 쓸 때 `~\.cache\colmap` 에 받아 해시 확인 후 씀)
- [x] `& $C sequential_matcher -h`, `spatial_matcher -h` 에 짝짓기 종류(LightGlue 등) 옵션이 있는지. 있으면 이름·값 기록
  - `--FeatureMatching.type arg (=SIFT_BRUTEFORCE)` (두 matcher 같음). 값 (위와 같은 방법): `SIFT_BRUTEFORCE`, `SIFT_LIGHTGLUE`, `ALIKED_BRUTEFORCE`, `ALIKED_LIGHTGLUE` (그 밖에 `LOMA_*`)
  - 관련: `--AlikedMatching.lightglue_min_score arg (=0.1)`, `--AlikedMatching.lightglue_model_path` (aliked-lightglue.onnx), `--SiftMatching.lightglue_model_path` (sift-lightglue.onnx)
  - 시험에 쓴 조합: `extract_args: ["--FeatureExtraction.type", "ALIKED_N16ROT"]`, `match_args: ["--FeatureMatching.type", "ALIKED_LIGHTGLUE"]`
- [x] 둘 다 있으면 복도 1(1,100장, 같은 프레임)으로 비교: SIFT(지금 기본) vs ALIKED+LightGlue. 한 번에 하나만 바꿈 → 12-01 720장으로 함, 결과 `3_train/README.md` "학습된 특징점·짝짓기 비교" (ALIKED 710 vs SIFT 679 등록, 회전 튐 5 vs 14, 점 14만 vs 36만, 순간이동 같음. GPU 는 cuDNN 9 없어 CPU 로)
  - 볼 것: 정합된 장수, 순간이동·접힘 수(`diagnose.json`), 매칭 시간, 정합 시간, 흰 벽 구간 3D 점 수
  - DB 는 특징점 종류가 다르면 섞이면 안 됨 → 새 프로젝트 폴더에서
  - 결과를 `3_train/README.md` 표에 기록
- 돌리는 법 (코드 수정 없이, 11-30 추가): `project.yaml` 의 `register:` 에 확인한 옵션을 그대로 적음
  ```yaml
  register:
    extract_args: ["--<확인한 특징점 옵션>", "<값>"]     # feature_extractor 에 붙음
    match_args:   ["--<확인한 짝짓기 옵션>", "<값>"]     # 모든 *_matcher·matches_importer 에 붙음
  ```
  값을 바꾸면 매칭부터 다시 돎 (예전 db.db 는 옆으로 옮겨 보존). SIFT 기준과 비교하려면 **프로젝트 폴더를 따로** (같은 프레임 복사)

## 2. 진단·학습 입력 (A, C)
- [ ] 정션으로 만든 `data_clean\images` 를 Brush·LichtFeld 가 읽는지: `dir sections\<s>\data_clean` 에 `<JUNCTION> images` 표시, 학습 로그의 사진 수 = 정합 장수 − 뺀 장수
- [ ] `data_clean` 모델이 PINHOLE 이고 사진이 `data_clean\images` 에 있음: `& $C model_analyzer --path sections\<s>\data_clean\sparse\0` → cameras 모델 PINHOLE

## 3. 학습기 (A, C)
- [ ] Brush 0.3.0 `--eval-save-to-disk` 렌더 폴더·이름 = `eval_<iter>\<사진이름>.png` (기대: eval.json 의 psnr 이 null 아님)
  (코드: `trainers/brush.py` `evaluate`)
- [ ] (11-29) Brush 0.3.0 `--help` 에 `--eval-every`, `--eval-save-to-disk` 가 있음 (이제 detect 필수 옵션; 없으면 train 이 "옵션 없음" 으로 멈춤).
  LichtFeld `--help` 에 `--eval` 이 따로 있음 (`--eval-...` 앞부분만 맞으면 없음으로 봄). `& $IG check <proj>` 에 "옵션 없음" 이 안 뜨면 됨
  (코드: `trainers/base.py` `has_option`, `brush.py`·`lichtfeld.py` `required_options`)
- [ ] (11-29) `train: {eval_split: false}` 로 Brush `fast` 한 번: 학습 로그의 학습 사진 수 = data_clean 장수 (8장마다 1장 빠지지 않음), `eval.json` `psnr: null`, `eval_split: false`
- [ ] (11-29) 벽 비침 % (`stats.json` `wall_seethrough`): 300만 개 PLY 에서 걸린 시간(`seconds`)·메모리. 몇 분 넘거나 메모리가 모자라면 알려 줄 것 (PLY 를 통째로 읽음)
- [ ] LichtFeld `metrics.csv` 위치: 출력 폴더 아래 어딘가 (`Get-ChildItem -Recurse -Filter metrics.csv <run>`), 마지막 줄 psnr 이 eval.json 과 같음
- [ ] Brush·LichtFeld 출력 PLY 가 COLMAP 좌표 그대로인지 (특히 LichtFeld `--pose-opt`): SuperSplat 에서 PLY 와 `sparse\0` 점(또는 report 카메라 위치)이 겹침
- [ ] **완료 기준**: 4차 복도 1 영상(`up` 에 복사해서)으로 `& $IG run <proj> --until train` (preset `fast`) 이 끝까지 돌고 `eval.json`·`stats.json` 생김. 10분 넘으면 로그 파일로 백그라운드 실행

## 3½. 진단·도면 기준 변환 (11-29)
- [ ] 복도 1 `diagnose.json`: `rotation_jumps`·`low_observations`·`high_reproj_error` 개수와 `warnings`. 뺀 사진을 몇 장 열어 정말 흐리거나 방향이 틀린지 확인
  (15% 넘어 "빼지 않음" 경고가 뜨면 문턱 `stages/diagnose.py` `LOW_OBS_*`·`REPROJ_*`·`ROT_JUMP_*` 조정 → 알려 줄 것)
- [ ] 줄자 도면 구간의 `walls\planes.json` `plan_align`: `scale`(동선 축척 오차, 1 ± 몇 %), `rot_deg`(1° 안 기대), `dropped`(잘못 잡은 면). merge 뒤 `merged\building.ply` 를
  SuperSplat 에서 열어 벽이 도면(줄자 치수)과 맞는지. 도면이 손대중이면 `walls: {plan_align: false}`

## 3¾. 실제 크기 자동 (11-29, 도면 사진에 실제 길이를 안 넣었을 때)
- [ ] 대피도 사진 불러오기 (네 점만): 초안 방 크기가 대충 맞는지 (예: 강의실 6~9 m). `plan.json` `source.scale.source` 가 `estimated`
- [ ] 동선 화면 카메라 높이: 찍을 때 든 높이(바닥에서 카메라까지, 대략)를 넣기. 기본 1.4 m
- [ ] 정합 뒤 구간 `colmap\register.json` `scale_cue`: `ok: true`, `cam_height_chunks` 값들이 서로 5% 안 (바닥이 실제로 보였는지),
  `n_floor` 수백 개 이상, `room_height`/`cam_height` x 들고 찍은 높이 ≈ 실제 천장 높이(지하 2.4~3 m). 실패(`reason`)면 바닥이 어둡거나 안 찍힌 것 → 알려 줄 것
- [ ] merge 뒤 `merged\layout.json` `scale.message` ("영상으로 크기 맞춤 … ×…") 와 Unity 에서 문 높이(약 2.0~2.1 m)·복도 폭이 플레이어 키에 맞는지.
  10% 넘게 틀리면 `scale_cue` 값과 같이 알려 줄 것
- [ ] (12-04 N5) merge 뒤 `layout.json` `scale.consistency`: 구간별 `ceiling_height`·`corridor_width` 와 `spread_pct`. 보고서에 빨간
  "구간끼리 … % 다름" 이 나오면 값과 같이 알려 줄 것 (merge_v3 는 `--rerun merge` 만 하면 생김, 학습 다시 안 함).
- [ ] **줄자로 쟀으면 (W3)**: 복도 폭·천장 높이·문 높이를 `project.yaml` 에 (원본 프로젝트 말고 사본에서, 예 `merge_v3_tape`):
  ```yaml
  scale:
    known_length:
      - {kind: ceiling_height, value_m: 2.65, section: corridor1}                     # 잰 자리에 가까운 구간
      - {kind: corridor_width, value_m: 2.41, section: corridor1, where: [12.0, 3.5]}  # where = 잰 자리 도면 좌표 (GUI 도면 화면 커서)
      - {kind: door_height, value_m: 2.05, model_m: 1.93, building_factor: 0.95}       # 뷰어에서 building.ply 로 잰 문 높이 + 그때 layout.json scale.factor
  ```
  `--rerun merge` → 로그 "줄자 실측 n개로 크기 맞춤: x…" 와 항목별 "실측 … m, 보정 뒤 … m (±…%)". `layout.json scale.known_length.items` 의
  `resid_pct` (항목끼리 남은 차이) 를 기록. `error` 가 있으면 그 자리 맞춘 면이 없는 것 → `where` 를 옮기거나 `model_m` 으로.
  줄자가 없으면 아무것도 안 적으면 됨 (예전 그대로).

### 평가 사진 고정 (12-04 N5, `train.eval_list`)
- [ ] PSNR 비교 실험만 (`eval_split: true`): 사본 프로젝트에 `train: {eval_split: true, eval_list: auto}` → `--rerun train`.
  로그 "평가 사진 고정 (auto): n장 + 목록 밖 m장 …, 사진 hardlink" 확인 (copy 로 나오면 디스크를 사진만큼 더 씀 → 알려 줄 것).
  `sections\<구간>\data_eval\` 가 생김 (링크 폴더, 지워도 원본 무관). Brush 가 사진을 다 찾는지 로그 "Image not found" 가 없는지.
- [ ] 같은 frames 로 등록 장수가 다른 두 실행의 eval.json `eval_list.stable` 이 (등록 안 된 것 빼고) 같은지. 기준선도 같은 설정으로 다시 재야 비교 가능
  (예전 기록과는 평가 사진이 다름).

## 4. 보강·합치기 (C)
- [ ] layout_v4 로 합친 `merged\building.ply` 가 팀원 `place.py` 결과와 같은지 (SH 회전·unity_fix): 두 PLY 의 점 수가 같고 같은 순서 점의 위치 차이 1mm 이내, SH 계수(f_rest)도 같음, Unity 에 넣었을 때 같은 자리. 다르면 unity_fix(merge 는 적용 안 하고 layout.json notes 에만 적음) 차이인지 먼저 볼 것
- [ ] fill 결과(`fill\holes_backdrop.ply`, 반경 배수 3)를 VR 에서 확인: 바닥·천장 구멍이 메워지고 벽이 뭉개지지 않음
- [ ] (11-30) 복도 1 벽 바탕층 `fill.walls: fitted`(새 기본) vs `"off"`: 같은 학습 PLY 로 fill 만 두 번 (`--rerun fill`, 앞 결과는 `_prev_` 로 남음).
  `fill\fill.json` `wall_backdrop.seethrough_m2`·`added`·`planes_used`, 보고서 벽 비침 %, 그리고 **VR 에서 흰 벽이 비치지 않는지 / 뭉개지거나
  두 겹으로 보이지 않는지**(특히 게시판·문틀 근처). 뭉개지면 `walls\planes.json` `fit[].shift_m` 이 큰 벽(합성: 안쪽 10 cm 오차부터 −2 dB)인지 보고
  `walls: "off"` 로 되돌림. 반투명이 많이 남으면 `wall_min_cover: 0.9` 도 한 번 (`experiments/wall_backdrop/RESULTS.md`)
- [ ] 문 근처 ICP: `merged\layout.json` notes 의 수용 비율과 보정량이 제한(회전 3도·이동 0.3m) 안. 제한에 자주 걸리면 값 조정
- [ ] 300만 × 6구간 합칠 때 메모리: 작업 관리자에서 최대 메모리 (기대: PC 메모리 안에서 끝남. 넘치면 merge 를 나눠 쓰는 방식이 필요 → C 에게)

## 5. GUI (D)
- [ ] Osmo HEVC 10bit 영상이 동선 화면에서 재생되는지 (Chrome·Edge). 안 되면 USAGE.md 문제 해결의 H.264 미리보기 변환 안내(ffmpeg: `F:\Sample\tools\ffmpeg_tool`)가 통하는지

## 5½. 추출 최대 장수 (11-29)
- [ ] 복도 1 새 프로젝트(또는 `indoorgs_c1` 에서 `--rerun extract`, 예전 frames 는 `frames_prev_<시각>` 으로 남음)로 `& $IG run <proj> --until extract`:
  로그 "후보 N장이 최대 1100장보다 많아 M장으로 줄임 … 가장 긴 빈틈 …초" 한 줄, `frames\done.json` `count` <= 1100, `thin.max_gap_s`(기대 1.5 안팎),
  `thin.forced_kept`, `thin.read_seconds`(1번째 읽기)와 전체 추출 시간(두 번 읽음, 예전 한 번 읽기보다 얼마나 느는지). 사진 몇 장 열어 흐린 게 없는지, 도는 곳이 촘촘한지
- [ ] 이어서 `--until register`: 매칭·정합 시간과 등록 장수 (기대: 예전 1,100장처럼 몇 시간 안, 대부분 등록)
- [ ] path.json 고정점에 `point`·`s` 둘 다 넣은 파일로 prior: 멈추지 않고 경고 "point 와 s 가 둘 다 있어 point 를 씀" 이 `colmap\priors_warnings.json` 에

## 5¾. Difix 비침 보정 첫 확인 (12-09, 학습 없음) — `experiments/difix_probe/difix_probe.py`
4차 Colab 때는 옆 각도 번짐만 조금 줄고 빈 곳은 못 채워 접었음 (3_train/README.md "Difix"). 재학습 전에 "비치는 렌더를 Difix 가 막힌 벽으로 고치는가" 만 봄.
- [ ] `Start-Process powershell -WindowStyle Minimized -WorkingDirectory <저장소> -ArgumentList '-ExecutionPolicy Bypass -File experiments\difix_probe\run_difix_probe.ps1'`
  (처음 한 번 `C:\3DGS\venv_difix` + `C:\3DGS\Difix3D` 복제, 약 5~6 GB). progress.txt 첫 줄 "venv check" 에 `True` 와 GPU 이름
- [ ] `experiments\final_v3\difix_probe\sheet_*.png` (참고 사진 씀), `sheet_noref_*.png` (안 씀): 렌더 | 비침(분홍) | Difix | 실제 사진
- [ ] 판정 (눈): 분홍이던 곳이 Difix 칸에서 막힌 벽이 되고, 문·게시판 등 실제 내용이 그대로면 **통과** → 고친 렌더를 가짜 학습 사진으로 넣는 재학습 실험으로.
  비침이 남거나 없는 것을 지어내면 **접음**. 숫자는 `difix_stats*.json` (비침 화소 변화량 ≫ 멀쩡한 화소 변화량이어야 함)
- [ ] 3_train/README.md 표에 한 줄 (학습 없음, 시간, 판정)

## 5⅞. link · joint · qa 첫 실제 실행 (12-12, 코드는 가짜 COLMAP·Brush 테스트만 통과)
- 5차 final_v3 사본 프로젝트에서 `indoorgs run <프로젝트> --rerun link` (merge 는 끝난 상태). 기대: link.json 방 yaw·scale 이 experiments/final_v3/sfmjoint/step2/result.json M_final 과 거의 같음 (room4 −91°).
- 이어서 joint: 기대 joint10c 와 비슷 (held-out 비교는 `joint.holdout_frac: 0.1`).
- 확인할 것: 접점(contacts.json)이 7개 문 근처에 생기는지, broad 재시도가 도는지, Brush 가 init.ply 머리말을 읽는지.

## 실제 영상 첫 시도 기록 (11-28~29, 4차 복도 1, 이 PC 3060 Ti 8GB)
- `indoorgs check`: 처음엔 Brush "20.0", LichtFeld "0.01" 로 보였음 → `--version` 으로 읽게 고침 (d90a3ac). 경로에 한글(`4차`)이 있으면 경고만 나오고 진행은 됨
- 추출: 기본 `min_diff 4` → **3,333장** ("3000장 넘음" 경고), `min_diff 9` → 2,878장. 빈틈 메우기 강제 프레임(200장 안팎) 때문에 잘 안 줄어듦.
  예전 4차 정합은 1,100장 → 장수를 맞추려면 min_diff 만으로는 부족 (최대 장수 옵션이 있으면 좋겠음 → 제안)
  → **11-29 `extract.max_frames` 기본 1100 으로 자동 솎기 구현** (위 5½ 확인)
- 2,878장 두 번 정합: 매칭 단계에서 멈춤 (이 PC 로는 10시간 넘을 것으로 봄). 중간 결과 `F:\Sample\4차\up\indoorgs_c1`
- 시험용 412장: 위 2,878장을 이름 순 7장마다 1장 → `F:\Sample\4차\up\indoorgs_c1_400` (`frames\done.json` 에 subset 표시, 추출은 건너뜀). 정합 전, 사람이 그린 도면·동선 기다리는 중
- path.json 고정점에 `point` 와 `s` 를 둘 다 넣으면 prior 단계에서 "point 와 s 중 하나만" 오류로 멈춤 (GUI 로 그리면 해당 없음)
  → 11-29 고침: point 를 쓰고 경고만
- 도면·동선 자동 초안 (사람이 안 그렸을 때 시험용): 예전 정합 `prev_1\1b`(순간이동 25장 제외) + `tools/layout_v4.json` 변환.
  Unity y 가 아래라 위아래를 뒤집어야 함(카메라 아래 방향으로 확인). 점 밀도 두 줄 = 벽 → 복도 1 박스 폭 2.5 m, 길이 23.6 m, 천장 2.85 m, 카메라 높이 1.49 m.
  스크립트 `indoorgs_c1\floorplan\derive_from_prev1b.py`. 예전 정합에서 나온 동선이라 새 정합과 비교할 때는 같은 출처임에 주의
