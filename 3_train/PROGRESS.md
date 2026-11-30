# 진행 일지 (QUALITY_PLAN 실행, 2026-11-27 밤~)

목표: 지금 영상 데이터로 VR 에서 깨끗하고 빈틈없는 스플랫. 대상 복도 1. 실험 결과 표는 `3_train/README.md`.

## 지금 상태
- [x] 저장소 `pipeline-upgrade` 클론 → `F:\Sample\tools\3DGS_repo` (예전 `F:\Sample\tools\pipeline` 은 git 아님, 그대로 둠)
- [x] 0단계 도구 버전·옵션 확인
- [x] 0단계 diagnose.py (원래 정합 1b, 복도 1 전체) → 아래 "진단 결과"
- [x] 1단계 자세 확인 — 처음엔 LichtFeld 없어 막힘 → 11-27 빌드 후 `--pose-opt` 로 해결 (아래 LichtFeld 실험)
- [x] 2단계 재정합 (sequential + loop, global / incremental) → global 못 씀, **incremental 이 원래보다 나음** (아래 표)
- [x] 3단계 Brush 2560 → 1920 과 PSNR 같음 (해상도는 병목 아님)
- [x] 빈 곳 채우기 (tools/fill, `4_실험\prev_1\1b` 기준) → `4_실험\prev_1\1c\brush_fill\fill_with_backdrop.ply`. PSNR 25.75→25.51, 반투명 86.9→85.0% (바탕층 포함 79.6%). **VR/SuperSplat 에서 천장·빈 곳 눈으로 확인 필요**
- [x] LichtFeld pose-opt / PPISP — 빌드 성공(14:07), L1(pose-opt) +0.28, **L2(+mrnf) 26.51 / 반투명 63% = 지금까지 최고**. L3(노출 보정 PPISP → exposure-correction) 차이 없음. L4(2560) 더 나쁨(-0.11) → 1920 유지. L5(400만) 차이 없음 → 300만 유지. L6(50,000회) 26.70 / 55.7%, **L7(80,000회) 26.79 / 반투명 49.4% = 지금까지 최고**. L8(120,000회)은 재촬영 때문에 중단(중간물 삭제)

- [x] 5차 재촬영 6구간 모두 학습 끝 (복도 1 은 일부 구간 겹침)
- [ ] IndoorGS 로 복도 1·2 비교 — 도면·동선 그리기 대기

## 5차 재촬영 (11-27 밤~) — 영상 `F:\Sample\5차_실험\0_영상\1~6.MP4`, 작업 `F:\Sample\5차_실험\up` (11-30 `4_실험` 으로 이름 바꿈)
- 1·2 복도, 3·4·5·6 방. 재촬영 때 문 열림/닫힘이 달라져 방 구성이 이전과 하나 빠지고 하나 더해졌을 수 있음 (사용자)
- 영상 크기: 1 11.8GB, 2 6.2GB, 3 6.4GB, 4 2.3GB, 5 3.1GB, 6 7.1GB
- `5차_실험\5a` (11-26 생성) 가 이미 있어 그대로 두고, 새 작업 폴더 `up` 사용 (5번이 "이미 추출됨"으로 건너뛰는 것 방지)
- config.ps1 (로컬): Work=`5차_실험\up`, VideoDir=`5차_실험\0_영상`, Sections 1..6, **Mapper incremental** (global 은 복도 1 에서 순간이동 100곳)
- 진행: 추출(pick_best, --min-diff 4 --sharp-ratio 0.8) → 정합(sequential overlap 20 + loop, incremental) 백그라운드 시작 (11-27 밤)
- 계획: 정합 끝난 구간부터 diagnose → 순간이동 사진 제외 → LichtFeld 최고 설정(80k, pose-opt, MRNF) 학습. 이후 추출·정합·학습 방식을 한 가지씩 바꿔 비교
- 추출 결과 (pick_best): 1 12,048 / 2 6,189 / 3 4,138 / 4 1,983 / 5 2,804 / 6 6,805장 (영상이 길어 이전 1,100장보다 훨씬 많음) → 정합 전 1,500장 이하로 솎음 (ThinAbove/ThinTarget 1500, 빠진 것은 Na_skip). 정합 순서 3,4,5,6 먼저 (복도 1·2 는 팀원 PC 후보)
- 11-28 01:06 3번 정합 시작 (4,138 → 1,380장)
- 새 도구 `tools/pink_check.py`: 분홍 배경 비침 검사 (예전 colab/nc_compare.py 와 같은 방식, 로컬 LichtFeld 렌더로)
  - LichtFeld 헤드리스 렌더(`--render-camera-path`)는 배경이 검정 고정 → 원래 색 + **모든 스플랫을 흰색으로 바꾼 PLY** 로 2번 렌더해 알파를 얻고 분홍 합성
  - 학습 카메라 N곳 x 정면/45/70도 → `pink_grid.png`, `pink.txt` (비침 = 알파<0.9 비율, 구멍 = 알파<0.5)
  - 검증: 이전 복도 1 L7 (80k) → 비침 0.0% (4곳 x 3방향 모두 불투명). 스플랫 5%만 남긴 PLY → 비침 93% / 구멍 40% (도구 정상)
  - 한계: 학습 카메라 위치에서만 봄. 벽 뒤가 다른 공간(옆 복도 등)이면 분홍 대신 그 공간이 보여 숫자에 안 잡힘 → 그림으로 같이 확인
- **4번 방 global 정합 (`F:\Sample\5차_실험\up_g`, 3번과 따로)**: 1,983 → 992장, 매칭 24분 + global 43분 = **67분**. **992/992장 등록**, 재투영 0.97px, 3D 점 25만, **순간이동 0곳** (diag_4_global.txt)
  - 복도 1(이전 촬영)에서 global 은 순간이동 100곳이었지만 방은 문제없음 → 방 5·6 도 global 후보 (incremental 은 같은 장수에 4~5시간 예상)
  - 이어서 LichtFeld 80k 학습 자동 시작 (`up_g\4c_lfs`)
- **4번 방 학습 끝 (첫 완성 구간)**: PSNR **34.03** / SSIM 0.947 (정렬 후 36.33, 렌더 어긋남 0.76px), 분홍 비침 0.0%, 115분
  - 반투명(<0.5) 85.1% 로 복도 1(49%)보다 높음: 작은 방에 300만 상한 → 스플랫이 남아 얇게 퍼진 것으로 보임. 다음 실험 후보: 방은 상한 150만
  - 그림에서 보이는 흠: 문 틈 너머(사진에 거의 안 찍힌 곳) 색이 번짐, 바닥 검은 얼룩 몇 군데
  - 드라이브: `3_학습결과\5차_LichtFeld\4.ply`, 정합 `2_정합데이터\5차\4`
- 5·6번 방도 global 로 (`F:\Sample\5차_실험\up_g`) → diagnose → 80k 학습 → 분홍 검사 자동 진행 (11-28 05시~)
- **5·6번 방 완성** (global 정합 → 80k): 5번 33.38 / 반투명 85.4%, 6번 31.57 / 77.5%. 둘 다 분홍 비침 0.0%, 순간이동 0곳. 드라이브 업로드
- **3번 방 정합 비교 (같은 1,380장)**: incremental 9시간 13분 → 1,335장, 0.86px, 순간이동 0 / **global 71분 → 1,342장, 0.84px, 순간이동 1곳** (100점 미만 사진 34장 vs 13장)
  - 품질은 거의 같고 시간은 1/8 → **방은 global 로 확정**. 3번은 global 판으로 학습 중 (`up_g\3c_lfs`)
  - 시행착오: incremental 실행이 3번 뒤 4번을 incremental 로 이어서 시작해 버림(감시 만료로 늦게 발견) → 중단, 미완성 `up\4b` 삭제
- **3번 방 완성** (global 판 → 80k): **34.95** / SSIM 0.950 (정렬 후 36.55), 반투명 85.7%, 분홍 비침 0.0%, 약 2시간. 드라이브 업로드
  - 방 4개(3·4·5·6) 모두 끝: PSNR 31.6~35.0, 비침 0%. 공통 과제는 반투명 78~86% (복도 1은 49%) → 다음 실험: 방 상한 150만
  - 그림 흠: 벽에 짧은 검은 줄무늬 몇 개(실제 얼룩인지 확인 필요), 문 밖 복도 쪽은 흐림
- **3번 방 4K 학습** (해상도만 3840 으로): PSNR 34.58 / SSIM 0.951 (1920: 34.95 / 0.950), 반투명 <0.5 **80.5%** (1920: 85.7%), <0.2 39.7% (49.6%), 비침 0.0%
  - 중간 확인(1k/3k/7k/15k/30k/50k): 25.24 → 30.53 → 32.68 → 33.29 → 33.97 → 34.33 → 34.58. 깨짐 없음. 1k 는 방 밖 복도 벽이 뭉개진 상태였다가 3k 부터 채워짐
  - 시간: 학습 약 4시간 + 4K 평가 1번 20~40분 (평가용 카메라 재맞춤이 느림, JPEG 해독이 CPU). 1920 의 약 4배
  - 결론: 그림 차이는 작고 반투명이 조금 줄어듦. 이 PC 에서는 1920 유지. 4K + 상한 400만↑ 는 12GB(팀원) 후보
- **복도 1·2 (11-30)**: 방처럼 global 로 먼저 → **둘 다 실패**, incremental 로 다시
  - global: 복도 1 66분·복도 2 90분 만에 끝나지만 비슷한 문·게시판이 반복되는 복도에서 장소를 겹침 (학습 평가 그림에 다른 장소가 그려짐).
    튄 곳 검사로 1만 배 먼 사진(복도 1 12장, 복도 2 35장)을 빼고 학습해도 겹침이 남음 → **복도는 global 못 씀** (4차 복도 1 과 같은 결론)
  - incremental (같은 사진, global 때 만든 매칭 db 재사용): 복도 1 10시간 14분·복도 2 약 11시간 (둘을 동시에 돌려 CPU 나눔. 1,000장 넘으면 번들 조정 한 번에 1~3시간)
  - 복도 2: 튄 곳 0, **27.75 / 0.912, 반투명 49.8%**, 비침 0% → 5차 복도 결과로 씀
  - 복도 1: 1,315장, 튄 곳 23, **23.88 / 0.873, 반투명 53.3%**, 비침 0%. 영상 7:45~10:00 (프레임 27,844~35,716) 은 incremental 로도 문·게시판이 겹침
    → 같은 모양 문이 반복되는 곳은 정합 방식으로는 못 막음. IndoorGS (도면·동선으로 먼 가짜 짝 지우기) 시험 대상 1순위
  - 드라이브: `2_정합데이터\5차\1·2`, `3_학습결과\5차_LichtFeld\1·2.ply`
- **폴더 정리 (11-30)**: 5차 를 4차 와 같은 구조로 — `5차_실험\0_영상`, `1_프레임\Na`(pick_best 전체), `2_정합데이터\Nb`(최종 정합 + 정합에_쓴_프레임.txt), `3_학습결과\Nc`(최종 PLY), `4_실험`(안 쓴 실험 *_skip, IndoorGS_복도1_2 — 예전 이름 up, 11-30 매칭 DB 지움), `기록`(로그·진단).
  예전 `up_g`·`up_g4`·`up_i` 는 없어짐. 지운 것: 평가 비교 그림 20GB, project.licht 12GB, 중복 프레임 39GB, 실패 정합의 undistort 사진 7GB, 11-26 시험본 10GB
- **실험 폴더 이름 (11-30)**: `up` → `4_실험` (4차·5차 둘 다, 안에 `설명.txt`). config.ps1 `$Work` = `5차_실험\4_실험`. 위 기록의 `up\…`·`up_g\…` 는 당시 경로
  - 용량 정리 15GB (F: 여유 79 → 94GB): 실패 정합 `*_skip` 의 매칭 DB 5개 8.4GB(최종 폴더에 같은 것 있음), project.licht 1GB, `tools\lfs\vcpkg\downloads` 6GB(빌드 다운로드 캐시). 목록 `5차_실험\기록\reorganize_log.txt`
  - 안 지운 것: LichtFeld `build`(실행 파일), 최종 `2_정합데이터\3b~6b` 의 `db_global.db`(약 6GB, 최종 폴더라 보존)
  - 남은 일: `5차_실험` → `5차` 이름 바꾸기 (폴더 잠김 "접근 거부", 재부팅 후 다시)
- **5차 결과 요약**: 방 3·4·5·6 = global, 복도 1·2 = incremental. 6구간 모두 80k 학습·드라이브 업로드 끝. 남은 문제는 복도 1 의 7:45~10:00 겹침 하나
- **다른 PC**: 학교 실습실 PC 는 GTX 1060 이라 안 씀. 팀원 PC(5070 12GB)에 IndoorGS 시험 부탁 (복도 1 부터 추천)

## IndoorGS (도면·동선으로 가짜 짝 지우기) — 브랜치 `indoorgs`, 작업트리 `F:\Sample\tools\3DGS_indoorgs`
- 11-29 옵션 확인: `sequential_matcher`/`spatial_matcher`/`pose_prior_mapper` (COLMAP 4.2.1), Brush `--start-iter` 등 모두 이름 맞음. 버전 읽기 고침 (d90a3ac), 첫 시도 기록 `indoorgs/docs/PC_CHECKLIST.md` (0daa73a)
- 4차 복도 1 시험: 추출 3,333장/2,878장은 이 PC 로 매칭이 너무 오래 걸려 멈춤 → 412장 시험본 `4차\4_실험\IndoorGS_복도1_412장` (정합 전)
- 5차 복도 1·2 프로젝트 `5차_실험\4_실험\IndoorGS_복도1_2`: 일반 방식과 같은 솎은 프레임(1,339장 / 1,238장)을 넣어 둠, 학습기 LichtFeld (80k, pose-opt, MRNF)
- **대기**: 사용자가 GUI(`indoorgs\windows\IndoorGS.bat <프로젝트 폴더>`)로 도면·동선을 그린 뒤 실행
- 비교 항목 (일반 방식 대비): 걸린 시간, 등록 사진 수, 튄 곳 수, diagnose 에서 빠진 사진 수, 축척 경고, PSNR, 반투명, 복도 1 겹침 구간이 사라지는지
- 그 뒤 412장 시험본으로 Brush 기준선(1920, 300만, SH2, 30k) + finetune

## 정리 (11-27 저녁) — 재촬영 전 결론
**복도 1 최고 설정 (LichtFeld v0.5.4.3)**: 1920, 300만, SH2, MRNF, `--pose-opt`, exposure-correction(기본), 학습 80,000회
```powershell
.\3_train\lfs_eval.ps1 -Data "<Nb>\data" -Out "<Nc_lfs>" -Iter 80000 -NoPpisp -Extra @("--pose-opt","--strategy=mrnf")
```
- 결과: Brush 기준선 25.75 / 반투명 86.9% → **26.79 / 49.4%** (같은 평가 133장). 91분 (3060 Ti)
- 효과 있었던 것: `--pose-opt` +0.28, MRNF +0.60 (반투명 96→63%), 학습 횟수 30k→80k +0.27 (반투명 61→49%)
- 효과 없었던 것: 2560 해상도(-0.11, Brush·LichtFeld 둘 다), 상한 400만(+0.02, 반투명 늘어남), PPISP vs exposure-correction(같음), incremental 재정합(Brush 기준 더 나쁨), 전체 backdrop(흐려짐)
- 바닥 구멍: `tools/fill/fill_section.py` → `merge_holes.py <out> <학습.ply> <backdrop.ply> 1.0 3` (벽 바탕층 제외, 바닥·천장 구멍만). 결과 `4_실험\prev_1\1c\L7_fill\holes_backdrop_80k.ply` — VR 확인 필요
- 남은 후보: 120,000회(반투명이 계속 주는지), 다른 구간에 같은 설정

**재촬영본 돌리는 순서** (새 영상은 `$Work` 또는 `$VideoDir` 에, 기존 `4차` 폴더는 건드리지 않음)
1. `.\1_extract\extract_all.ps1` → `Na`
2. `.\2_register\register_all.ps1` → `Nb` (원래 정합 방식. 순간이동 사진은 `tools/diagnose.py` 로 확인 후 빼기)
3. 위 `lfs_eval.ps1` (80,000회, 약 1.5시간/구간) → `Nc_lfs`
4. 필요하면 fill_section + merge_holes 로 바닥 구멍

**촬영 때 참고 (복도 1 진단에서 나온 문제)**: 순간이동(자세가 튀는 사진) 25장, 평가 렌더 어긋남 중앙 2px, 바닥 구멍
→ 천천히 걷고 빠른 회전 피하기, 모퉁이에서 겹치게 여러 번, 바닥이 화면에 충분히 들어오게

## 폴더 정리 (11-27 저녁) — 이전 촬영본은 `4_실험\prev_1` 로, 재촬영본은 `up\1a, 1b, 1c_*` 로
| 예전 이름 (`up\` 아래) | 지금 (`4_실험\prev_1\` 아래) | 내용 |
|---|---|---|
| 1a | 1a | 프레임 1100장 |
| 1b_origskip | **1b** | 원래 정합(4차 1b) − 순간이동 25장. 지금까지 쓴 정합. data_fill = 바닥 메우기 sparse |
| 1b (11-27 새벽에 1b_global_skip 으로 바꿈) | 1b_global_skip | global 재정합, 못 씀 |
| inc\1b | 1b_inc_skip | incremental 재정합 (Brush 기준 더 나쁨) |
| 1c_brush_orig / 1c_brush_origskip / _2560 / inc\1c_brush / 1c_fill_origskip | 1c\brush_orig / **brush (기준선)** / brush_2560 / brush_inc / brush_fill | Brush 결과 |
| 1c_lfs_origskip … 1c_lfs_poseopt_mrnf_expcorr_80k | 1c\L0_lfs_mcmc, L1_poseopt, L2_mrnf, L3_expcorr, L4_2560, L5_cap4m, L6_50k, **L7_80k (최고)** | LichtFeld 실험 L0~L7 |
| 1c_lfs_poseopt_mrnf_expcorr_fill | 1c\L7_fill | backdrop.ply + holes_backdrop_50k/80k.ply (L6/L7 + 바닥 구멍만) |
| diag, logs | diag, logs | 진단·실행 로그 |
- README 표와 이 문서의 결과 경로는 새 위치로 바꿈 (위 "지금 상태" 이전 기록의 `up\1b` 는 당시 이름 그대로 둠)
- 지움: `1b\data_fill_lfs` (data_fill 과 같은 내용, 해시 확인), 빈 `inc` 폴더, 중간 평가 렌더 eval_step_7000/30000 (4.8GB), 중단한 L8

## 도구 확인 (2026-11-27)
| 도구 | 버전 | train_all / register_all 옵션 대조 |
|---|---|---|
| COLMAP | 4.2.1 (bd1fcf6, CUDA) | ImageReader.single_camera·camera_model, SequentialMatching.overlap·loop_detection, view_graph_calibrator, global_mapper 모두 있음. FeatureExtraction.type(ALIKED) 옵션도 있음(GPU용 DLL 없을 수 있음) |
| Brush | 0.3.0 | --total-steps, --max-splats, --sh-degree, --max-resolution, --export-every, --export-path 맞음. --eval-split-every / --eval-every 로 PSNR 평가 가능. **자세 최적화 옵션 없음** |
| LichtFeld | **없음** | `F:\Sample\tools\lfs` 에 build_log.txt 만. 11-26 빌드 시도에서 Strawberry Perl, CUDA 12.8, VS2022 C++ 없음으로 중단 (VS 는 2026 Community 만 있음) |
| Python | 3.12.7, OpenCV 5.0.0, numpy 2.5.4 | |
- COLMAP 은 한글 경로(F:\Sample\4차\up)에서 정상 동작 확인 (3장 feature_extractor 시험)
- GitHub 인증 정보가 이 PC 에 저장돼 있지 않아 push 는 자고 있는 동안 못 함 → 로컬 커밋만 쌓고 나중에 push

## 진단 결과 (복도 1, 원래 정합 4차 1b, 전체 1084장) — `F:\Sample\4차\4_실험\prev_1\diag\diag_1_orig.txt`
- 영상: HEVC 10bit 4K 23.976fps 64Mbps, **bt709 SDR (HLG/로그 아님)**, 대비 150 정상. 표본 간 밝기 53~187 → 자동 노출 흔들림 있음 (노출 보정 필요, Brush 엔 없음)
- 실효 해상도 가로 약 **2,688px** → 학습 2560 이 적정 (계획과 같음)
- 프레임(1a 1100장): 960px 에서만 선명한 프레임 0% → 추출(pick_best)은 문제 아님
- 정합: PINHOLE(왜곡 편 뒤), 1084/1100 장 등록, 점 64.5만, **재투영 오차 1.05px (>1px 경고)**, 사진당 점 100개 미만 18장
- 촬영: 높이 표준편차가 길이의 0.8% (거의 한 높이), 벽 정면 52%·천장 19%·바닥 27% → 커버리지는 괜찮음
- **순간이동: 중앙 속도 5배 넘게 튄 곳 17곳** (클라우드 표본의 7곳보다 많음). 최대 229배(f_01729→f_01731), 회전 169도(f_00005→f_00007).
  몰려 있는 구간: f_00679~00707, f_00741~00817, f_01729~01733, f_01885~01889
  → 상위 15곳에 걸린 사진 25장을 뺀 모델 `4_실험\prev_1\1b\data` 생성 (COLMAP image_deleter, 1059장, 사진은 원본 연결)

## 재정합 결과 (같은 프레임 1100장, sequential overlap 20 + loop detection, 매칭 25분)
| 정합 | 등록 | 3D 점 | 재투영 오차 평균/중앙 | 점 100개 미만 사진 | 순간이동(5배↑) | 시간 | 판정 |
|---|---|---|---|---|---|---|---|
| 원래 4차 1b (exhaustive?, incremental) | 1084 | 64.5만 | 1.05 / 1.02 | 18 | 17 | - | 기준 |
| global (GLOMAP) `4_실험\prev_1\1b_global_skip` | 1082 | 48.8만 | 1.04 / 0.92 | 65 | **100** | 46분 | **못 씀**: f_00437~00453 9장이 수천 단위 밖으로 튐(궤적 길이 15→3197), 복도 중간 f_00745~00825 도 크게 튐 |
| incremental `4_실험\prev_1\1b_inc_skip` | 1072 | 54.3만 | **0.96 / 0.92** | 31 | **12** | 281분 | **원래보다 나음** (재투영 1px 미만, 순간이동 17→12). 남은 12곳 중 상당수는 22~45 프레임 간격(사이 프레임 미등록)이라 일부는 실제 이동일 수 있음. Brush 평가 진행 중 `4_실험\prev_1\1c\brush_inc` |

## Brush 비교 (기준선 설정, 평가 8장마다 1장)
- 원래 정합: PSNR 25.50 / SSIM 0.872. **PSNR 최하위 사진이 순간이동 목록과 겹침** (f_00743 9.2, f_01887 13.2, f_00779 14.5, f_00815 16.3)
- 순간이동 25장 제외: 25.75 / 0.874 (+0.25). 평가 사진 구성이 바뀌어(공통 1장) 정확한 비교는 아님.
  최하위 f_00751 9.3 → 뺀 사진 주변에 아직 잘못 놓인 사진이 남아 있음 (진단은 상위 15곳만 출력)
- 2560 (순간이동 제외 모델): 2560 평가 25.66 / 0.873, **1920 으로 줄여 평가하면 25.76 / 0.874 → 1920 과 같음**. 바늘형(>10배) 16.3→13.2%, 반투명 86.9→85.4%, 시간 36→54분.
  → 해상도는 병목 아님. VR 에서 가까이 볼 때 차이가 있는지는 눈으로 확인 필요 (SuperSplat 에서 같은 위치 비교)
- incremental 재정합: 25.07 / 0.862. **공통 평가 사진 32장 기준 원래 25.76 → 25.07 (나빠짐)**, 반투명 89.0%.
  COLMAP 수치(재투영·순간이동)가 좋아져도 학습 결과는 안 좋아짐 → 3D 점이 적고(54만 vs 64.5만) 매칭이 sequential 이라 사진 간 연결이 약한 탓으로 추정.
  → **원래 정합 + 순간이동 25장 제외(`4_실험\prev_1\1b`)를 기준 정합으로 확정**
- 빈 곳 채우기 (순간이동 제외판 + tools/fill): 같은 평가 133장 25.75 → 25.51 / SSIM 0.874 → 0.871.
  반투명 86.9 → 85.0%, 바늘형(>10배) 16.3 → 13.6%, 바탕층 합친 PLY 는 반투명 79.6%.
  PSNR 은 학습 사진 시점만 재므로 "빈 곳"(사진에 안 찍힌 천장 등) 개선은 안 잡힘 → 약간의 하락은 보강 점이 학습을 조금 방해한 정도로 보임. 판단은 눈으로.
  `fill_section.py` 가 한글 경로 사진을 못 읽던 버그(cv2.imread) 고침.
- 해석: 순간이동 사진은 실제로 잘못 놓였지만 전체 PSNR 에 주는 영향은 작음 → 복도 PSNR 25 의 주원인은 다른 곳(전반적 자세 정밀도 1px, 노출 흔들림, 흰 벽) 일 가능성. LichtFeld pose-opt + PPISP 로 확인 예정

## 시행착오
- LichtFeld `--pose-opt` 비교(1단계)는 설치(VS2022 C++ 워크로드, CUDA 12.8, Strawberry Perl)가 필요해 보류. 규칙상 설치는 먼저 물어봄.
  대안 gsplat `--pose_opt` 도 torch+gsplat 설치가 필요해 보류.
  - 2026-11-27: 사용자가 Strawberry Perl, CUDA 12.8, VS2022 C++ 설치 중 → 끝나면 확인 후 LICHTFELD_SETUP.md 대로 v0.5.4.3 빌드, pose-opt 비교 진행
  - 03:50 설치 확인됨 (VS2022 Community + 영어 팩, CUDA 12.8, Strawberry Perl, CMake 3.31.6/Ninja 는 VS 포함).
    `F:\Sample\tools\lfs\{vcpkg, LichtFeld-Studio(v0.5.4.3)}` 클론, 소스 argument_parser.cpp 에 `--pose-opt` 있음 확인.
    빌드 스크립트 `F:\Sample\tools\lfs\build_lfs.bat` (CUDA arch 86 = 3060 Ti 전용. 5070 PC 에서 쓰려면 "86;120" 으로 다시 빌드), 로그 `build_log2.txt`. vcpkg 가 의존성을 받아 빌드하느라 오래 걸림
  - 06:00 **빌드 실패**: vcpkg 의존성 libplacebo(LichtFeld 오버레이 포트)가 Windows 에서 clang-cl 을 요구
    ("Install the 'C++ Clang Compiler for Windows' individual component"). 이 PC 에 clang-cl 없음 → **VS2022 Installer > 개별 구성 요소 > "Windows용 C++ Clang 컴파일러" 설치 필요 (사용자 확인 대기)**.
    다른 의존성(ffmpeg, python3 등)은 빌드됨. C: 의 vcpkg 바이너리 캐시 저장이 "다른 드라이브로 옮길 수 없음"으로 실패 → build_lfs.bat 에 VCPKG_DEFAULT_BINARY_CACHE=F:\Sample\tools\lfs\vcpkg_cache 추가
  → 그동안 "자세가 원인인지"를 **재정합 전후 / 순간이동 사진 제외 전후 Brush PSNR** 로 간접 확인

## 오늘 밤 계획 (GPU 작업은 하나씩)
1. diagnose.py 로 원래 1b 의 순간이동 전체 목록 (CPU)
2. 같은 프레임(4차 1a 1100장 사본 → up\prev_1\1a)으로 재정합: sequential(overlap 20, loop) + global → up\1b
3. 같은 매칭 DB 로 incremental → 비교용 폴더. 재투영 오차·등록률·순간이동 수 비교
4. Brush 기준선 설정(1920/300만/SH2/30,000, 평가 8장마다 1장)으로 원래 1b vs 새 정합 PSNR 비교
5. 나은 정합으로 2560 학습 (8GB 에서 메모리 부족이면 상한 낮춤) → tools/fill 바탕층·시작점 보강

## 아침 정리 (11-27 09:10)
- 지금 가장 나은 결과: **`F:\Sample\4차\4_실험\prev_1\1c\brush_fill\fill_with_backdrop.ply`** (원래 정합 − 순간이동 25장, Brush 기준선, 바탕층 포함). PSNR 만 보면 `4_실험\prev_1\1c\brush\export_30000.ply` (25.75) 가 최고
- 정합을 새로 하는 것(global/incremental)은 효과 없음 → 원래 정합 유지
- 해상도 2560 은 효과 없음 (시간만 1.5배)
- 남은 핵심: 자세 미세 보정 + 노출 보정 (LichtFeld `--pose-opt`, `--ppisp`). **VS2022 Installer > 개별 구성 요소 > "Windows용 C++ Clang 컴파일러" 설치** 후 `F:\Sample\tools\lfs\build_lfs.bat` 다시 실행

## 사용자 확인 (11-27 오전) → 바탕층 "뚫린 곳만"
- 사용자 의견: `1c_brush_origskip` 은 괜찮지만 바닥 등 일부 뚫림, `fill_with_backdrop` 은 살짝 뭉개져 보임
- 원인 분석 (바탕층 점 ↔ 학습 스플랫(불투명도>0.3) 최근접 거리): 바닥은 92% 가 5cm 안에 학습 스플랫 있음(덮임), 천장은 94% 가 비어 있음,
  **벽 바탕층은 80% 가 실제 벽과 5cm 넘게 어긋남** → 반투명 벽 스플랫 뒤로 흐린 바탕층(1/4 크기 사진 6장 중간값 색)이 비쳐 뭉개짐
- 새 도구 `tools/fill/merge_holes.py`: 벽 바탕층은 빼고, 바닥·천장 바탕층 중 학습 스플랫이 덮지 않은 곳(반경 4.5cm 안 불투명도 합 < 1)만 합침
  - `4_실험\prev_1\1c\brush\holes_backdrop.ply` : 기준선(순간이동 제외) + 바탕층 3.8만 개 ← **추천 확인 대상**
  - `4_실험\prev_1\1c\brush_fill\fill_holes.ply` : 빈 곳 채우기 학습 + 바탕층 0.9만 개

## 폴더 정리 (11-27 12:00)
- `up\1b` (global 정합, 못 씀) → `4_실험\prev_1\1b_global_skip` 로 이름 변경 (삭제 안 함, `1b` 이름은 새 파이프라인 실행용으로 비워 둠)
- `up\*.log`, `run_fill_origskip.ps1` → `4_실험\prev_1\logs\` 로 모음
- `F:\Sample\tools\lfs` 의 실패한 빌드 로그(build_log, build_log2, vs2026/경로 오류 시도) 삭제. 내용은 위 시행착오에 요약돼 있음
- LichtFeld 빌드 시행착오 추가: ① build_lfs.bat 의 한글 주석을 cmd 가 CP949 로 잘못 읽어 vcvars64 줄이 실행 안 됨 → bat 은 ASCII 만
  ② vcpkg 가 VS2026(18, MSVC 14.52) 컴파일러를 고름 → `F:\Sample\tools\lfs\triplets\x64-windows.cmake` 에 `VCPKG_VISUAL_STUDIO_PATH`(VS2022, 백슬래시 두 번) + `VCPKG_PLATFORM_TOOLSET v143`, cmake 에 `-DVCPKG_OVERLAY_TRIPLETS` → MSVC 14.44 로 빌드 진행 중

## LichtFeld 실험 (11-27 오후)
- 빌드 성공 14:07 (VS2022 고정, clang-cl). 마지막 걸림: uv 다운로드 후 `.part` → `.zip` 이름 바꾸기 실패(백신 검사 잠금 추정) → 체크섬 확인 후 직접 바꿈
- 빌드 중간물 vcpkg\buildtrees(16GB)·packages(4.3GB) 삭제 (바이너리 캐시 vcpkg_cache 에 남음)
- 새 스크립트 `3_train/lfs_eval.ps1` (학습+평가+통계), `tools/compare_eval.py` (같은 사진끼리 PSNR 비교, Brush/LichtFeld 둘 다)
- v0.5.4.3 기본값 주의: `--exposure-correction`(사진별 노출·WB + 국소 격자), 보정 왜곡(calibration correction, 1px 어긋남 흡수) 이 **기본으로 켜져 있음**
- L0 (pose-opt 없음): 25.62 / 0.863, 같은 133장에서 Brush 25.75 와 거의 같음. 23분 (Brush 36분보다 빠름)
  - **정렬 후 PSNR 27.14**: 렌더를 사진에 맞춰 옮기면 +1.5 → 평가 사진 렌더가 중앙 2.0px(최대 53.8px) 어긋나 있음 = **자세 오차가 실제로 있음**
  - 반투명 96.2% (Brush 86.9%) → VR 비침에는 더 나쁨. MCMC 특성으로 보임
- L1 (`--pose-opt`): **25.90 / 0.869**, 같은 133장 L0 대비 +0.28 (74% 사진 개선), 평가 렌더 어긋남 중앙 2.0 → 1.4px. 45분 (2배 느림)
  - **자세 보정이 효과 있음 = 복도 PSNR 의 원인 중 하나가 자세 오차였음** (QUALITY_PLAN 1단계 결론)
  - 평가 사진(8장마다 1장)은 학습에서 빠져 자세가 보정되지 않으므로 실제 개선은 더 클 수 있음
  - 반투명 96.4% 그대로 → 다음: L2 = L1 + `--strategy=mrnf` (v0.5.4.3 기본 전략, MCMC 대신)
- L2 (L1 + `--strategy=mrnf`): **26.51 / 0.879**, L1 대비 +0.60 (84% 사진 개선). **반투명 96.4 → 63.3%, 바늘형(>10배) 17.3 → 1.3%**. 37분
  - MRNF 는 v0.5.4.3 기본 `--exposure-correction` 이 켜지는데 `--ppisp` 와 같이 못 씀 (첫 시도 즉시 실패) → 한 가지만 바꾸려고 `--no-exposure-correction` 추가
  - **지금까지 최고 결과**: `F:\Sample\4차\4_실험\prev_1\1c\L2_mrnf\splat_30000.ply` → VR/SuperSplat 확인 대상
  - 다음: L3 = L2 에서 PPISP → `--exposure-correction`(사진별 노출·WB + 국소 격자, v0.5.4.3 기본) 으로 바꿈. `lfs_eval.ps1 -NoPpisp`
- L3 (L2 에서 PPISP → `--exposure-correction`): 26.52 / 0.879, L2 와 같음 (+0.02). 반투명 63.3 → 60.9%. 42분
  - 노출 보정 방식은 결과에 거의 영향 없음 → 앞으로 v0.5.4.3 기본값인 exposure-correction 을 기준으로 씀 (`lfs_eval.ps1 -NoPpisp -Extra --pose-opt,--strategy=mrnf`)
  - 참고: lfs_eval.ps1 은 `--strategy=mcmc` 를 먼저 넣고 Extra 의 `--strategy=mrnf` 가 뒤에서 덮어씀 (결과 통계로 MRNF 적용 확인: 바늘형 1.3%)
  - 다음: L4 = L3 + 해상도 2560 (Brush 에서는 효과 없었지만 자세 보정이 생겨 다를 수 있음)
- L4 (L3 + 해상도 2560): 26.41 / 0.875, L3 대비 -0.11 (19% 사진만 개선). 반투명 58.1%
  - Brush 때와 같은 결론: 300만 상한에서는 2560 이 이득 없음 → **1920 유지**
- L5 (L3 + 상한 400만): 26.54 / 0.881, L3 대비 +0.02 (차이 없음). 반투명 60.9 → 66.2% 로 오히려 늘어남. 48분
  - 스플랫 수를 늘려도 이득 없음, VR 렌더 부담만 커짐 → **300만 유지**
  - 다음: L6 = L3 + 학습 30,000 → 50,000회. 동시에 CPU 로 L3 PLY 에 바닥 구멍만 메우는 backdrop(merge_holes) 적용
- L3 + 바닥·천장 구멍만 backdrop (CPU, 학습 없음): `F:\Sample\4차\4_실험\prev_1\1c\L7_fill\holes_backdrop.ply` (+35,750, 반경 배수 3)
  - backdrop 은 `fill_section.py` 로 같은 정합에서 새로 만듦 (`1b_origskip\data_fill_lfs`, 31초). 벽 바탕층 13만 개는 제외
  - 시행착오: Brush PLY 는 x,y,z 가 **맨 뒤**(f_dc, f_rest, opacity, rot, scale, xyz), LichtFeld PLY 는 **맨 앞**(xyz, nx..nz, ...) →
    앞 3열을 좌표로 읽어 "좌표계가 다르다"고 잘못 판단했음. 속성 이름으로 읽으면 Brush·LichtFeld·COLMAP 모두 같은 좌표계 (최근접 0.002)
    merge_holes.py / merge_ply 의 read 는 이름으로 읽으므로 LichtFeld PLY 에도 그대로 쓸 수 있음
- L6 (L3 + 학습 50,000회): **26.70 / 0.882**, L3 대비 +0.17 (69% 사진 개선). 반투명 60.9 → **55.7%**. 70분
  - **지금까지 최고**: `F:\Sample\4차\4_실험\prev_1\1c\L6_50k\splat_50000.ply`
  - 다음: L7 = 학습 80,000회 (더 늘려도 오르는지 확인)
- L7 (학습 80,000회): **26.79 / 0.885**, L6 대비 +0.09 (57% 사진 개선). 반투명 55.7 → **49.4%**. 91분
  - 학습 횟수: 30k 26.52/60.9% → 50k 26.70/55.7% → 80k 26.79/49.4%. PSNR 증가는 줄지만 **반투명은 계속 줄어듦** (VR 비침에 중요)
  - **지금까지 최고**: `F:\Sample\4차\4_실험\prev_1\1c\L7_80k\splat_80000.ply`
  - 다음: L8 = 학습 120,000회 (반투명이 더 줄어드는지). 11-27 부터 기록 push 는 pipeline-upgrade 와 main 둘 다 (잔디 반영)
