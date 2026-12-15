# 실습실 RTX 5090 PC 검증 (2026-12-16)

기준 커밋: indoorgs `9b46140` (INDOORGS_VRAM_GB 포함). 오류는 고치지 않고 그대로 기록함.

| # | 항목 | 결과 |
|---|---|---|
| 1 | 새로 설치 (clone → install.bat) | 통과 (문서와 다른 점 4개) |
| 2 | GPU 예산 표시 | 새 프로젝트 통과 / final_v3 는 이름 표시가 다름 |
| 3 | 실행 전 예상 vs 실제 | 비교함 (장수 추정이 24% 적음, 정합 시간은 작은 데이터에서 크게 과대) |
| 4 | 도구 버전 고정 | 통과 → [TOOLS_PIN.md](TOOLS_PIN.md) |
| 5 | 샘플 2구간 데모 | 실패: 구간 학습까지 17분 41초, merge 에서 멈춤 (도면 없으면 배치 없음) |
| 6 | 다른 건물 | 건너뜀: 영상 없음 (드라이브 3·4·5차 모두 학생회관 지하) |
| 7 | 작은 GPU 예산 흉내 | 8gb/12gb 예산·joint 실행 통과, VRAM 은 아래 표 |

## 1. 새로 설치

`C:\3DGS\fresh_test` 에 `git clone -b indoorgs` (659 MB) → `windows\install.bat` (48초).
- `indoorgs\.venv` 생김. `.venv\Scripts\indoorgs.exe --version` → `indoorgs 0.1.0`
- `indoorgs init` → `indoorgs check` : COLMAP 4.2.1 ok, Brush 0.3.0 ok, 영상 ok, GPU 32 GB, 종료 코드 0

문서와 다르거나 막히는 곳:
1. QUICKSTART 2절 Windows 경로(install.bat)로 설치하면 터미널에서 `indoorgs` 가 바로 안 됨. 3~5절의 `indoorgs init/check/run`
   은 `.venv\Scripts\activate` 나 `.venv\Scripts\indoorgs.exe` 가 필요한데 문서에 없음 (터미널 설치 방법에만 activate 있음).
2. 4절 "모든 줄이 ok" → 도면이 없으면 `space (plan.json): missing (space features off)` 가 나옴 (오류 아님, 종료 코드 0).
3. 도면이 없으면 5절 run 이 merge 에서 실패함 (아래 5). QUICKSTART 에는 도면이나 "어느 방인지" 지정이 필요하다는 말이 없음.
4. `init` 이 이 PC 의 LichtFeld·LingBot 경로까지 project.yaml 에 적음 (문서 예시에는 colmap/brush 만).
- 그 밖: 설치 중 setuptools `BuildBackendWarning` (`project.license` TOML 표 형식, 라이선스 분류자 사용 중단 예정) 3번 출력.
  설치는 성공. install.bat 끝의 `pause` 때문에 창이 기다림 (의도된 동작).
- `indoorgs run ... > run.log` 처럼 파일로 돌리면 run 자체 출력이 끝날 때까지 안 써짐 (버퍼). 단계 로그(`logs/`)는 바로 써짐.

## 2. GPU 예산 (`indoorgs check` GPU 줄)

| 프로젝트 | 출력 | 기대 | 판정 |
|---|---|---|---|
| 새 프로젝트 (`gpu_profile: auto`) | `32 GB (nvidia-smi), profile auto -> 32gb: section cap 4,000,000, joint budget 15,000,000` | 32gb / 4M / 15M | 통과 |
| `C:\3DGS\final_v3` (`gpu_profile: 12gb`) | `32 GB (nvidia-smi), profile 12gb -> 12gb: section cap 4,000,000, joint budget 15,000,000` | 32gb / 4M / 15M | 숫자는 같음, 이름은 `12gb` |
| vram_test + `INDOORGS_VRAM_GB=8` | `8 GB (nvidia-smi), profile 12gb -> 12gb: section cap 4,000,000, joint budget 3,000,000` | 8gb / joint 3M | joint 숫자 같음. 이름 `12gb`, 구간 상한 4M (8gb 는 3M) |
| vram_test + `INDOORGS_VRAM_GB=12` | `12 GB (nvidia-smi), profile 12gb -> 12gb: section cap 4,000,000, joint budget 5,000,000` | 12gb / joint 5M | 통과 |

- 이름과 구간 상한은 project.yaml 의 `gpu_profile` 을 따르고, joint 예산만 찾은 GPU 를 따름 (`gpu.joint_budget`).
  그래서 yaml 에 `12gb` 가 적힌 final_v3 는 5090 에서도 `12gb` 로 보이고, 8 GB 흉내에서도 구간 상한이 4M 으로 보임.
- 8 GB 흉내 joint 로그는 `joint: GPU profile 8gb -> splat budget 3,000,000` 으로 맞게 나옴.

## 3. 실행 전 예상 vs 실제 (final_v3, 숫자만 비교)

예상: `preflight.estimate` 에 final_v3 전 단계를 넣어 계산 (안 돌림). 실제: 같은 데이터의 파이프라인 실행
`C:\3DGS\final_v3_pipe` 로그·폴더 크기와 TECH_REPORT 4-4 측정값.

**장수**: final_v3 에는 `sections/*/frames` 가 없어서 (사진을 `import_model` 로 가져옴) 예상은 구간마다 영상/상한 1,100장 =
5,500장으로 셈. 실제는 7,240장 (복도 2,149 / room3 1,342 / room4 992 / room5 1,399 / room6 1,358). 아래 "7,240장 환산" 은
같은 비율을 실제 장수에 곱한 값.

| 단계 | 예상 (출력, 5,500장) | 7,240장 환산 | 실제 시간 | 실제 용량 | 비고 |
|---|---|---|---|---|---|
| extract | - (final_v3 는 추출 안 함) | 0.7 h / 21.7 GB | - | 사진 약 0.2 GB/1,000장 (room4 992장 203 MB) | 용량 15배쯤 과대 |
| register | 19.2 h / 11.0 GB | 25.3 h / 14.5 GB | 구간당 3~4 h (약 1,000장, TECH_REPORT) | (가져온 정합, 따로 못 잼) | 시간은 맞는 편 |
| walls | 0.1 h / 0.2 GB | - | - | - | 복도만 |
| train | 1.9 h / 8.2 GB | 2.5 h / 10.9 GB | 구간당 17~23분 → 약 1.7 h | 8.1 GB (2.6+1.4+1.3+1.4+1.4) | 시간·용량 조금 과대 |
| fill | 0.3 h / 2.8 GB | 0.4 h / 3.6 GB | - | 4.8 GB (구간당 약 0.95 GB) | 용량 과소 |
| merge | 0.1 h / 3.3 GB | 0.1 h / 4.3 GB | 1~2분 | 1.9 GB | 용량 과대 |
| link | 6.1 h / 24.8 GB | 8.0 h / 32.6 GB | 8시간 1분 (09:44:57 → 17:46:04) | 29 GB (db.db 6.8 GB 포함) | 잘 맞음 |
| joint | 0.4 h / 6.6 GB | 0.5 h / 8.7 GB | 25분 (02:56→03:21, 20:16→20:41 두 번) | 7.6 GB (init 2.1 + sparse 1.1 + train 2.2 + building 2.2; 사진은 하드링크) | 잘 맞음 |
| 합계 | **28.1 h / 57 GB** | 37 h / 75 GB | | | |

작은 데이터 (5 의 데모, 536장): 예상 **3.1 h / 9 GB** → 실제 merge 직전까지 **17분 41초 / 1.5 GB**.
정합 예상 2.1 h → 실제 15분 (236장 6분 37초, 300장 8분 35초). 1,000장 기준 비율이라 짧은 영상에서는 7~8배 과대.

## 4. 도구 버전 고정

[TOOLS_PIN.md](TOOLS_PIN.md). 공식 릴리스 zip 을 다시 받아 SHA256 계산 → GitHub 가 보여 주는 digest 와 같음.
이 PC 의 `C:\tools\colmap\bin\colmap.exe`, `C:\tools\brush\brush_app.exe` 도 zip 안 파일과 해시가 같음.

## 5. 샘플 데이터 + 20분 데모

- 영상: 5차 `1.MP4` (복도·계단 입구) 0~45초, `4.MP4` (복도 → room4) 0~45초. OpenCV 로 1920x1080, 29.97 fps (2장에 1장)
  사본을 `C:\3DGS\sample_demo\videos` 에 만듦 (원본은 읽기만). ffmpeg 가 PATH 에 없어 OpenCV 사용.
- 설정: `extract.max_frames: 300`, `train.preset: fast` (Brush 5,000회, 100만 상한), `joint.iters: 5000`. 도면 없음.
- 실행: `fresh_test` 설치본으로 `indoorgs run C:/3DGS/sample_demo/proj`

| 단계 | corridor | room |
|---|---|---|
| extract | 7초, 236장 | 6초, 300장 |
| register | 6분 37초, 214/236 등록 | 8분 35초, 300/300 등록 |
| diagnose | 0초 | 2초 (3장 뺌) |
| train (brush fast) | 54초, 241,459개 (반투명 91.7%) | 52초, 347,191개 (94.4%) |
| cleanup | 2초 → 199,619개 | 2초 → 296,596개 |
| fill | 1초 (+2,452) | 1초 (+6,106) |
| finetune | 10초 → 202,071개, 30.7 MB | 11초 → 302,702개, 46.0 MB |
| merge | **실패** | |

- merge 오류 (그대로): `sections without placement ['corridor', 'room']: need plan registration (plan.json + pose_prior_mapper),
  per-section matrix_4x4 in merged/layout.json, or a captured room picked in the GUI ("Which room is this video?")`
  → link, joint 도 `no merged/layout.json` 로 실패, qa 실패, report 만 만들어짐. 종료 코드 1.
- 최종 `joint/building.ply` 없음. 구간 결과 (`sections/*/train/brush_fast/finetune/splat_ft.ply`) 만 있음.
- 걸린 시간: 시작 → merge 실패까지 **17분 41초** (정합이 15분). 프로젝트 폴더 1.5 GB.
- 샘플 zip (`indoorgs_sample.zip` = 영상 2개 + project.yaml): **110 MB** (110,375,947 B). 로컬 `C:\3DGS\sample_demo` 에만 있음.
- 스크린샷: room 구간 결과 (SuperSplat, 5,000회라 흐림) `C:\3DGS\sample_demo\demo_room_supersplat.jpg`
- 20분 목표: 구간 학습까지는 20분 안. 끝까지 가려면 도면(plan.json) 이나 GUI 의 "어느 방인지" 지정이 필요하고,
  두 영상이 같은 문을 지나야 link 가 이어짐 (이번 두 조각은 서로 안 만남).

## 6. 다른 건물

영상 없음. 건너뜀.

## 7. 작은 GPU 예산 흉내 (RTX 5090)

`C:\3DGS\final_v3` → `C:\3DGS\vram_test` (project.yaml·merged·floorplan 은 복사, 구간 폴더 안 정션은 같은 대상으로 다시 만듦).
final_v3 에는 link 결과가 없어서 사본에만 `link: {enabled: false}` 를 넣어 joint 가 merge 배치로 돌게 함.
`merged/parts` 가 없어 joint 는 구간 `fill/holes_backdrop.ply` 를 merge 경계로 잘라 시작 (13,305,163개).
VRAM 은 `nvidia-smi --query-gpu=memory.used --format=csv -l 5` (GPU 전체 사용량; 실행 전 다른 프로그램이 이미 3,818 MiB 사용).

| 예산 | check | 시작 → 상한 | 결과 스플랫 | 반투명 | PSNR | 시간 | 최대 VRAM (전체) | 실행 전 대비 증가 | 판정 |
|---|---|---|---|---|---|---|---|---|---|
| 8 GB | `8 GB ... joint budget 3,000,000` | 13.3M → 3,000,000 (덜 불투명한 10.3M 버림) | 3,000,000 (NaN 0) | 29.4% | - (holdout 꺼짐) | 10분 4초 | 9,507 MiB (9.3 GiB) | +5,689 MiB | 넘음(5090 기준), Brush 몫만은 8 GB 아래 |
| 12 GB | `12 GB ... joint budget 5,000,000` | 13.3M → 5,000,000 (8.3M 버림) | 5,000,000 (NaN 0) | 45.8% | - (holdout 꺼짐) | 11분 44초 | 11,496 MiB (11.2 GiB) | +7,689 MiB | 12 GB 아래 (통과) |

결과: `C:\3DGS\vram_test\joint_vram8`, `joint_vram12` (`building.ply`), 로그 `run_8.log` `run_12.log` `vram_8.log` `vram_12.log`.
