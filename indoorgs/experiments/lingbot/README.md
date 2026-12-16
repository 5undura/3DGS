# LingBot-Map 2.0 자세 시험 (12-02, 실험용)

COLMAP incremental 정합 대신(또는 같이) **LingBot-Map 2.0** (Robbyant) 영상 자세를 쓸 수 있는지 본다.
목표: 복도 1·2 에서 LingBot 자세가 COLMAP 보다 나은지 (순간이동·재방문 이중상·축척 흐름).

- 코드: github.com/Robbyant/lingbot-map-v2, 가중치 HF `robbyant/lingbot-map-v2-base-streaming`
- **라이선스 CC BY-NC 4.0 (비상업)**: 코드·가중치 모두. 연구·시험용으로만 쓰고 결과물(PLY)을 상업적으로 쓰지 말 것.
  저장소에는 LingBot 코드·가중치를 넣지 않음 (출력 npz 를 읽는 코드만).
- 요구: CUDA GPU (BF16), torch ≥ 2.8, `flashinfer-python` (Linux 전용) → Windows 실습실 PC 는 **WSL2 Ubuntu** 에서. 설치 순서는
  [`docs/PC_CHECKLIST.md`](../../docs/PC_CHECKLIST.md) 1⅞.
- 공개 가중치는 **루프 보정(GCR) 없는 온라인 모델**: 다시 지나간 곳에서 드리프트가 남을 수 있음 → 그래서 비교 도구로 먼저 확인.

## 출력 형식 (클론한 저장소 코드로 확인, 실행은 안 함)
`python infer.py --checkpoint <..>/model_weights.pt --config <..>/config.json --images <폴더> --output <새 폴더>`

| 파일 | 내용 |
|---|---|
| `manifest.json` | `status` (`running`/`failed`/`complete`), `image_paths` (파일 이름 자연 순서), `input_wh` (처리 크기, 기본 512x288), `pose_convention: C2W`, `scene_scale: arbitrary`, `completed_outputs` |
| `<시작:06d>_<끝:06d>.npz` | `poses_c2w` [N,4,4], `intrinsics` [N,3,3] (처리 크기 기준, 주점 가운데), `raw_indices`, `depth`, `depth_conf` |

- 카메라 축 OpenCV (x 오른쪽, y 아래, z 앞) = COLMAP 과 같음. 축척·원점은 제멋대로.
- 사진은 덮기 크기 바꿈 + 가운데 자르기 (`cover_resize`). 4K 16:9 → 512x288 은 자르기 없음. 읽을 때 원래 크기로 되돌림.
- 우리 프레임 이름 `f_<순번 5자리>_<원본 번호 6자리>.jpg` (`stages/extract.py`) 은 자연 순서 = 순번 순서 → 시간 순서 그대로.
- 첫 묶음 8장(scale_frames), 그 뒤 1장씩 npz. 기억 프레임은 `ceil(N/320)` 장마다 (1,100장이면 4장마다, 281장 < max_frames 1024).

읽기: `src/indoorgs/colmap/external_poses.py` (`read_external`: LingBot 폴더 또는 일반 `poses.json`).

## 1. 비교 (`compare_poses.py`)
```
python experiments\lingbot\compare_poses.py --lingbot <LingBot 출력> --project <프로젝트 사본> --section corridor1 --out <새 폴더>
```
- COLMAP 모델은 `--colmap` 으로 주거나, 없으면 프로젝트 `register.json` 의 `model` (예: `sparse_refined/0`)
- 재방문 에피폴라는 프로젝트의 `colmap\db.db` (또는 `--db`) 먼 짝(번호 차 30 넘게, inlier 30 이상)의 일치점으로 잼 = 출처와 무관한 기준
- 출력: `compare.json`, `summary.txt` (한국어 요약 + 대략 판단), `trajectories.png` (matplotlib 없으면 `.svg`)

| 항목 | 뜻 |
|---|---|
| 맞춘 뒤 위치·회전 차 | LingBot → COLMAP 닮음 변환(회전은 카메라 방향 평균, 축척·이동은 중심, 먼 것 빼며 반복) 뒤 사진마다 차 |
| 순간이동 / 회전 튐 | 이웃 사진 이동이 중앙 걸음 x 6 넘음 / 회전이 장당 25° 넘음 (번호 간격으로 나눔) |
| 재방문 상대 자세 차 | 시간은 멀고 자리는 가까운 짝에서 두 출처의 상대 이동·회전 차 (어느 쪽이 틀렸는지는 안 알려 줌) |
| 재방문 에피폴라 | DB 먼 짝 일치점의 에피폴라 오차 (두 출처 공통 짝). 2 px 이하 비율이 높을수록 재방문이 맞음 |
| 동선 맞춤 | 짐벌 수평 + 요·축척·이동을 동선에 (register 와 같은 식). 대충 그린 동선이면 0.5~0.8 m 는 정상 |
| 축척 흐름 | 100장마다 동선 거리 / 출처 거리. COLMAP 보다 크게 흔들리면 LingBot 드리프트 |

판단 규칙 (`verdict`): 재방문 에피폴라(2점) > 순간이동·회전 튐(1점) > 축척 흐름(1점). 점수만 믿지 말고 3D 로 이중상 자리를 볼 것.

## 2. 정합에 쓰기 (`register.mode: external`, 실험용)
```yaml
register:
  mode: external
  external_poses: lingbot/{section}     # 프로젝트 폴더 기준, {section} = 구간 이름. 없으면 sections/<구간>/external
  # external_finish: ba                 # ba(기본) | prior_mapper(동선 제약 BA, 동선 있을 때만) | none
  # external_scale: null                # 동선이 없을 때 LingBot 1 단위 = 몇 m
```
흐름 (`stages/register.py` `_map_external`): 바깥 자세 읽기(특징점 전에 먼저, 사진의 50% 미만이면 실패) → 특징점 + sequential
→ 바깥 자세를 동선에 맞춤(동선 없으면 수평만) → 그 위치·방향으로 짝 후보(`anchored_max_dist_m` 등 anchored 설정 그대로) → `matches_importer`
→ `db_external.db` 사본에서 바깥 자세 회전과 10° 넘게 다른 짝 삭제 → 초기 모델(`colmap\external\init`, 초점은 LingBot)
→ `point_triangulator`(자세 고정) → `bundle_adjuster` ↔ `point_triangulator` → 나머지 등록 → 동선 맞춤 → 바닥 → **재방문 보정** → undistort.
COLMAP 명령·옵션은 anchored·재방문 보정에서 이미 쓰는 것만. 기본값(`two_pass`)은 그대로.

## 3. 실습실 RTX 5090 결과 (12-03, Windows 에서 바로)

WSL2 는 설치 뒤 재부팅이 필요한데 원격이라 못 함 → **Windows 에서 직접** 돌림.
`flashinfer` 는 `layers/flashinfer_cache.py` 의 `BatchPrefillWithPagedKVCacheWrapper` (질의 1묶음, causal 아님, RoPE 없음) 하나만 씀 →
같은 계산을 페이지 모아 붙이기 + `F.scaled_dot_product_attention` 으로 하는 대체 모듈 [`flashinfer_shim/`](../../src/indoorgs/_vendor/flashinfer_shim/flashinfer/__init__.py) 을
`PYTHONPATH` 앞에 둠. LingBot 원본 코드는 안 고침.

```powershell
py -3.12 -m venv C:\3DGS\lingbot\.venv      # 전역 pip 아님
.venv\Scripts\python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install numpy Pillow opencv-python einops "huggingface_hub>=0.25" "safetensors>=0.4.3"
.venv\Scripts\python -m pip install --no-deps -e <클론>               # flashinfer 빼고
.venv\Scripts\python download_model.py --source hf --output C:\3DGS\lingbot\checkpoints\base-streaming   # model_weights.pt 4.4 GB
$env:PYTHONPATH = "<저장소>\indoorgs\src\indoorgs\_vendor\flashinfer_shim"
.venv\Scripts\python infer.py --checkpoint ...\model_weights.pt --config ...\config.json --images <frames> --output <새 폴더> --no-depth --no-compile
```

| | 복도 1 (1,100장) | 복도 2 (1,100장) |
|---|---|---|
| 시간 (LichtFeld 학습과 동시) | **4.8분** (COLMAP 정합 3시간 7분) | **3.7분** (COLMAP 3시간 59분) |
| GPU 메모리 (학습 포함 전체) | 약 22 GB | - |
| `manifest.json` | complete, 1100/1100 | complete, 1100/1100 |
| COLMAP 과 맞춘 뒤 위치 차 중앙 / 90% | 0.12 / 0.27 m | 0.07 / **1.89 m** (#162~166 부근 3 m) |
| 회전 차 중앙 / 90% | 1.1° / 2.2° | 1.2° / **89°** |
| 순간이동 / 회전 튐 (LingBot vs COLMAP) | 1·153 vs 3·134 | 5·85 vs 7·78 |
| 재방문 에피폴라 중앙, 2 px 이하 (LingBot vs COLMAP) | 41.5 px, 1% vs 1.16 px, 69% | 19.2 px, 2% vs 1.07 px, 75% |
| 동선 잔차 중앙 (LingBot vs COLMAP) | 0.73 vs 0.71 m | 0.67 vs 0.84 m |
| 도구 판단 | COLMAP 이 나아 보임 | COLMAP 이 나아 보임 |

- 큰 그림(경로 모양·동선)은 COLMAP 과 비슷하고 **40배 빠름**. 재방문 정밀도는 COLMAP 보다 크게 떨어짐 (512x288 처리 + 루프 보정 없는 공개 가중치).
  에피폴라는 4K 기준 px 라 LingBot 처리 크기로는 약 1/7.5.
- 복도 2 는 일부 구간(약 10%)이 COLMAP 과 90° 가까이 다름 → 어느 쪽이 틀렸는지는 3D 로 확인 필요.
- 결론: 최종 자세로는 안 씀. **`register.mode: external` 초기값**(짝 후보 + 자세 고정 삼각측량 → BA → 재방문 보정)으로 정합 시간을 줄이는 시험은 가치 있음 (다음).
- 결과 위치: `C:\3DGS\lingbot\out_corridor{1,2}`, 비교 `C:\3DGS\lingbot\compare_corridor{1,2}` (`summary.txt`, `trajectories.svg`)

## 4. `register.mode: external` 복도 1 결과 (12-04, 두 번째 RTX 5090, [EXP_EXTERNAL_C1](../../docs/EXP_EXTERNAL_C1.md))

실습실 PC 의 복도 1 프로젝트 사본(`ext_c1_small.zip`, 드라이브 `2_정합데이터/5차_LingBot/1_external입력_small/` 에 풀어 둠)에서 프레임만 다시 뽑고(받은 `done.json` 과 1100장·설정 같음) LingBot → external 정합 → LichtFeld.
Windows 에서 venv 는 Python 3.11 (3.12 없음, 문제 없음). 학교망 SSL 은 pip `--use-feature=truststore`, HF 내려받기는 `truststore.inject_into_ssl()` 로.
받은 zip 에 2차 정합 결과가 있어 `--rerun register` 로 돌림 (2차 결과는 `data_prev_*`, `received_colmap2` 로 보존).

| | external (이번) | COLMAP 2차 (실습실 PC) |
|---|---|---|
| LingBot | 2.9분 (단독), 1100/1100 | - |
| 정합 + 진단 | **40분** (특징점·매칭 포함, 본 정합 13분 + 재방문 보정·앞뒤 프레임 재정합 27분) | 3시간 7분 |
| 등록 | **1042** / 1100 (앞뒤 프레임으로 6장 되살림) | 1017 / 1100 |
| 진단 순간이동 / 회전 튐 | 0 / 0 (방 밖 59장 경고만) | 통과 (985장 학습) |
| 재방문 에피폴라 (보정 전 → 뒤) | 1.28 → **0.89 px**, 10 px 넘는 짝 0% | 1.15 → 0.93 px |
| 동선 잔차 중앙 | 0.70 m | 0.71 m |
| LingBot 과 위치 차 중앙 / 90% / 최대 | 0.11 / 0.27 / **1.55 m** | 0.12 / 0.27 / 0.69 m |
| 두 정합 결과끼리 (공통 998장, 닮음 맞춤) | 위치 중앙 **0.6 cm** / 90% 1.1 cm, 회전 중앙 0.07° | |
| 학습 (LichtFeld `default`, 300만, eval_split) | 26분, 반투명 46.6%, PSNR 26.96 / 0.917 (평가 131장) | 26분, 46.2%, 26.79 / 0.915 (12-03 1차 정합, 평가 124장) |

- **빠르고 거의 같은 결과.** 정합 시간 약 1/4.7, 등록은 25장 더 많고, 재방문·동선 지표는 2차와 같은 수준.
- **문제: #612~618 5장이 1.3~1.5 m, 38~47° 틀림.** LingBot 과 2차는 이 구간에서 서로 맞으므로 external 쪽 오류.
  진단(순간이동·회전 튐)은 못 잡았고 `compare_poses.py` 는 611→612, 618→620 을 순간이동으로 표시.
  평가 사진 #612 가 17.3 dB (다음 나쁜 사진 20.9), 렌더에서 게시판이 다른 시점에 번진 덩어리(이중상)로 남음.
  원인 추정(확인 안 함): LingBot 회전 튐 153곳 중 하나가 이 자리라 초기 자세가 틀렸고, 자세 고정 삼각측량·BA 가 못 되돌림.
- ~~다음: 이 5장을 진단이 잡게, 또는 바깥 자세 회전 튐 자리는 초기값을 이웃 보간으로~~ → **12-04 고침 (5절)**. 그 뒤 복도 2 와 2,500장 큰 실행에 적용.
- 결과: `C:\3DGS\ext_c1` (정합 `sections\corridor1\colmap`, 학습 `train\lichtfeld_default`, 비교 `compare\{external,colmap2}\summary.txt`, 로그 `*.log`)

## 5. 고침: 바깥 자세 고치기 + 진단 "갔다 온 구간" (12-04, 합성만, [RESULTS_fix](RESULTS_fix.md))

- **12-04 2차로 바뀜 (9절)**: 실제 복도 1(6절)·복도 2(8절) 에서 나빠져 `external_clean`·`external_clean_db` 기본 끔, 회전만 튄 구간은 안 고치고
  진단도 안 뺌, 긴 구간은 DB 강한 증거일 때만. 아래는 1차 기록.
- `register.external_clean` (기본 켬, `colmap/excursion.py`): 바깥 자세에서 들어가고 나오는 튐이 서로 되돌리는 구간(이웃 걸음이 둘레 중앙 걸음 x 6 또는
  max(20°, 둘레 회전 속도 x 5))을 찾아 12장 이하는 앞뒤로 보간, 더 긴 것(복도 2 의 90° 구간)은 uncertain = 초기 모델에서 빼고 BA 전에 image_registrator 로 붙임.
  `external_clean_db` (기본 켬): db.db 앞뒤 짝 일치점 상대 회전과 10° 넘게 다른 걸음도 튐으로. register.json `external.cleaned`·`uncertain`·`db_check`.
- 진단·앞뒤 프레임 재정합: 같은 기준의 "갔다 온 구간" (diagnose.json `excursions`, `excluded_by.excursions`). 재정합이 먼저 다시 붙이고 못 고친 것만 진단이 뺌.
  모든 정합 방식에서 돎. 정답 있는 합성 모델 610개에서 맞는 사진을 건 것 7장.
- 합성: 5장 1.4 m·40° + 10% 90° 를 넣은 바깥 자세로 예전 최종 틀림 81장·최대 9 m → 새 0장·최대 2 cm.
- **PC 에서 확인할 것** (RESULTS_fix 끝): 복도 1 다시 정합 (매칭 그대로, 약 30분) → 로그 "바깥 자세 고치기" 에 #612 근처가 있는지, 보간 구간 수,
  `compare_poses.py` 로 2차와 #612~618 차 (cm·1° 목표), #612 평가 PSNR. 복도 2 는 90° 구간이 `external.uncertain` 으로 잡히고 붙는지.

## 6. 5절 고침으로 복도 1 다시 정합 (12-04, 두 번째 RTX 5090, `C:\3DGS\ext_c1_v2` = ext_c1 사본, `--rerun register`)

매칭은 다시 안 함, 정합+진단 35분. **4절보다 나빠짐 → 학습 안 함.**

| | 4절 (고치기 전) | 6절 (external_clean) |
|---|---|---|
| 등록 → 진단 뒤 | 1042 → 1042 | **910** → 908 (2장 뺌) |
| 바깥 자세 고치기 | - | 짧은 구간 6곳 보간(30장: #515~526, #667~669, #713~720, #743~747, #828~832), **긴 구간 #252~406 155장 uncertain** (58°) |
| uncertain 다시 붙음 | - | 초기 모델에 38장 → 최종에 #300~401 대부분 없음 |
| 재방문 (보정 뒤) | 0.89 px | 0.91 px |
| COLMAP 2차와 위치·회전 차 중앙 (공통) | 0.6 cm / 0.07° | **11.4 cm / 1.13°** (맞춤 회전 1.7°, 축척 0.989) |
| #612~614 | 1.3 m / 38° | **1.75 m / 61°** (그대로 틀림) |
| #615~618 | 1.4~1.5 m / 45° | 등록 안 됨 |
| 진단 | 순간이동 0 | 순간이동 1, 긴 "갔다 온 구간" 경고 #675~746 (72장) |

- **#612 자리는 고치기에 안 걸림**: 이 오류는 LingBot 초기값의 튐이 아니라 external 정합 중에 생긴 것으로 보임 (4절에서 LingBot·2차는 서로 맞았음).
- **#252~406 은 오탐**: 4절에서 이 구간은 2차와 cm 안으로 맞았는데, 58° 튐 구간으로 잡혀 빼고 다시 붙이다 100장 가까이 잃음.
  `external_clean_db`(db 앞뒤 짝 회전과 10° 넘게 다른 걸음, 2,582 짝 중 220 bad)가 짝을 만든 것으로 추정 (확인 안 함).
- 다음 후보: 긴 구간 판정에 회전 되돌림만이 아니라 LingBot·DB 둘 다 튐일 때만 / uncertain 을 빼기 전에 원래 자세로 붙여 보고 비교.
  #612 는 external 정합 단계(자세 고정 삼각측량·BA) 쪽을 봐야 함.
- 결과: `C:\3DGS\ext_c1_v2` (로그 `register_v2.log`, 2차와 비교 `diff_v2.txt`)

## 7. 자동 실행 (12-04, `poses` 단계)

3절처럼 venv·클론·가중치를 만들어 두고 project.yaml 에 경로만 적으면 IndoorGS 가 직접 돌림 (`src/indoorgs/lingbot.py`, `stages/poses.py`):
```yaml
tools:
  lingbot_python: C:/3DGS/lingbot/.venv/Scripts/python.exe
  lingbot_repo: C:/3DGS/lingbot/lingbot-map-v2
  lingbot_checkpoint: C:/3DGS/lingbot/checkpoints/base-streaming   # model_weights.pt + config.json (다르면 lingbot_config)
register: {mode: external}        # external_poses 는 비움 (적으면 그 결과를 쓰고 자동 실행 안 함)
```
- `indoorgs init` 이 `C:\3DGS\lingbot`·`~/lingbot`·`--search` 폴더 아래 lingbot* 에서 `.venv`·`infer.py` 클론·`checkpoints/*/model_weights.pt` 를 찾아 채움.
  `indoorgs check`: python, torch+CUDA·GPU (작은 점검 스크립트), 가중치 크기, flashinfer(진짜 또는 대체 모듈). GUI 후처리 설정 "빠른 정합 (LingBot, 비상업용)" 이 같은 점검을 보여 주고 `register.mode` 를 바꿈.
- 명령은 3절과 같음: `--no-depth`, Windows 는 `--no-compile`(`register.lingbot_compile`), PYTHONPATH 앞에 `flashinfer_shim` (Windows 또는 진짜 flashinfer 가 안 읽힐 때). cwd = 클론.
  추론은 내려받기를 안 함 → truststore 는 설치·`download_model.py` 때만.
- 출력 `sections/<s>/external/lingbot` (새 폴더, 다시 돌리면 `lingbot_prev_<시각>`), 끝나면 입력 순서 = 사진 이름 순서 확인 + `indoorgs_poses.json` (사진 지문·설정).
  register 는 `external_poses` 가 없으면 이 폴더를 읽음 (예전 자리 `sections/<s>/external/manifest.json` 이 있으면 그것).
- 기본값은 그대로 `two_pass` (라이선스·검증 남음). 실제 PC 에서 자동 실행은 아직 안 돌려 봄 (가짜 LingBot 스크립트로만 시험).

## 8. 복도 2 `register.mode: external` (12-04, 실습실 RTX 5090, `C:\3DGS\ext_c2`)

**무엇을**: `hall_c12_run2`(COLMAP 2차) 를 통째로 `C:\3DGS\ext_c2` 로 복사(원본 그대로) → 같은 프레임 1100장으로 LingBot 다시
(`C:\3DGS\lingbot\out_corridor2_ext`, 3절 명령, 1100/1100, 약 10분: 복사와 동시라 느림) → project.yaml 에
`register: {..., mode: external, external_poses: C:/3DGS/lingbot/out_corridor2_ext}`, `train: {trainer: lichtfeld, preset: default, eval_split: true}`
→ `indoorgs run C:\3DGS\ext_c2 --section corridor2 --rerun register --until diagnose`.
코드는 **`f0cf8b8`** (5절 `external_clean`·`external_clean_db` 켬, 그 뒤 `e70521a`·`681b7a0` 고침 전). `--rerun` 이라 특징점·매칭부터 새로 (2차 결과는 `*_prev_20261204_163336`).
**학습은 안 함.**

| | external (이번) | COLMAP 2차 (`hall_c12_run2`) |
|---|---|---|
| 정합 + 진단 | **67분**: 특징점·매칭 4분, 고치기·짝 후보·짝 정리·자세 고정 삼각측량·BA 17분, 재방문 보정 5단계 37분, 앞뒤 프레임 재정합 8분 | 3시간 59분 |
| 바깥 자세 고치기 | 짧은 구간 22곳 보간 132장, **uncertain 0장**, DB 앞뒤 짝 2,809 중 100짝 10° 넘게 다름 (bad_steps 4) | - |
| 짝 | 후보 21,985 → 정리 24,527 중 3,822 삭제 (회전) | - |
| 자세 고정 삼각측량 | 점 14만, 관측 30 미만 211장 뺌 → BA 전 붙이기 889 → 984장 | - |
| 재방문 보정 (같은 곳 짝 13,464) | 1.39 → **0.96 px**, 10 px 넘는 짝 1.8% → 0.04% | - |
| 앞뒤 프레임 재정합 | 대상 59장 (안 붙은 17 + 앞뒤와 안 맞는 튐 42), 10장 되살림, 33장 뺌 → 1083 → **1051** | 1054 |
| 진단 | 46장 뺌 (갔다 온 구간 7곳 40, 순간이동 4, 회전 튐 4) → **1005장**. 재투영 1.06 px. 재방문 통과 (짝 8,071, 0.97 px, 묶음 없음). 경고: 동선에서 먼 18장(#43~47, #969~973, #1073~1080), 긴 갔다 온 구간 #472~514 (빼지 않음) | 1054 → 1051 (순간이동 2, 관측 부족 1) |
| 동선 잔차 중앙 | 0.69 m | 1.00 m |
| `compare_poses` LingBot 과 위치 차 중앙 / 90% / 최대 | 0.05 / 0.12 / 1.64 m | 0.07 / 2.36 / 3.31 m |
| `compare_poses` 재방문 에피폴라 중앙, 2 px 이하 | 0.99 px, 86% | 1.04 px, 79% (90% 673 px) |

**확인 1. "LingBot 이 90° 다르게 낸 구간" → uncertain 0장. 그런데 틀린 쪽은 COLMAP 2차였음.**
- 2차는 **#1~262 (+#270~273)** 가 나머지에 비해 수직축 둘레로 88° 돌아가 붙어 있음 (블록 안은 멀쩡: 블록 안끼리 짝 1.1 px).
  순간이동은 그 경계(#262→264, #267→270, #273→276)에. 3절의 "#162~166 부근 3 m" 도 같은 자리 (3절은 다른 COLMAP 모델과 비교).
- 근거: 원본 db.db 의 먼 짝 중 블록 경계를 넘는 짝(한쪽 #1~262, 다른 쪽 #264 이후) 약 2,400개 에피폴라 중앙: **2차 957 px**, LingBot 17.7 px (LingBot 평소 수준), external **2.1 px**.
- LingBot 은 이 자리에서 매끄러워 "갔다 온 구간"이 없음 → uncertain 0장이 맞음. external 은 LingBot 방향대로 붙임 (LingBot 과 최대 0.14 m·1.7°).
- 2차 진단은 이 짝들을 "닮은 다른 곳"으로 분류해 못 잡음 → **2차 학습(`lichtfeld_default_2`)에는 이 블록이 돌아간 채 들어갔음**.

**확인 2. #650~699 ↔ #750~799 55 cm 묶음 → external 진단에서 없어짐.** 이 20짝은 2차·LingBot·external 모두 410 px 로 똑같이 안 맞음
→ 자세 문제가 아니라 닮은 곳의 잘못된 일치로 봄. external 진단은 "닮은 다른 곳"(796짝)으로 뺌.

**확인 3. 새 문제: 보간이 진짜 고개 돌림을 틀리게 만듦.** #276 이후에서 external 이 LingBot·2차 **둘 다와** 25~46° 다른 짧은 구간 12곳 67장
(#582~586, 619~626, 660~667, 697~700, 708~711, 729~733, 806~809, 816~821, 897~900, 918~925, 966~973, 1000~1004).
- 12곳 모두 `external_clean` 이 보간한 22구간 안 (회전만 30~50° 들어갔다 나옴). 그 자리에서 LingBot 과 2차는 5° 안으로 맞음 = 실제 빠른 고개 돌림.
  보간한 틀린 초기 회전이 자세 고정 삼각측량·BA 에서 안 돌아옴 (구간마다 차이가 거의 일정: 25.1°, 30.1°, 35.4°, 36.6°, 38.9°).
- DB 앞뒤 짝 검사는 LingBot 걸음과 10° 넘게 다른 곳이 4곳뿐 = DB 는 이 회전이 맞다고 함. 그런데 보간 판정에 반영 안 됨.
- 진단은 40장만 뺌 → **틀린 47장이 학습 데이터(1005장)에 남음** (#582~586, 619~626, 660~667, 697~700, 708~711, 806~809, 816~821, 966~973). 그래서 학습 안 함.
- 고칠 방향: 회전만 튄 구간은 DB 앞뒤 짝 상대 회전이 LingBot 과 맞으면 보간하지 않음 (`e70521a`·`681b7a0` 의 고침과 겹치는지 확인 필요).

결과: `C:\3DGS\ext_c2` (정합 `sections\corridor2\colmap\sparse_recovered\0`, 진단 `diagnose.json`, 로그 `register_ext.log`·`logs\corridor2_register.log`),
비교 `ext_c2\compare\{external,colmap2}\summary.txt`, 모델끼리 비교 `model_vs.py`·`ext_vs_colmap2.json`, 블록별 에피폴라 `cross_epi.py`·`block_epi.py`.

## 9. 2차 고침 + 다음 PC 확인 (12-04, 합성만, [RESULTS_fix 2차](RESULTS_fix.md#2차-고침-12-04-실제-복도-12-결과를-보고))

**바뀐 기본값**
- `external_clean: false` (복도 2 보간 오탐 67장, 복도 1 긴 구간 오탐), `external_clean_db: false` (6절 #252~406 오탐의 유력 원인).
- 켜면(`external_clean: true`): **회전만 튄 짧은 구간은 안 고침** (빠른 고개 돌림), 위치가 튄 구간은 db.db 앞뒤 짝 일치점이 틀림을 확인할 때만 보간
  (DB 가 "맞음"이거나 판정 못 하면 그대로). 긴 구간은 `external_clean_long: db` — 두 경계 모두 DB 강한 증거일 때만 uncertain, 아니면 경고만.
- 진단·앞뒤 프레임 재정합: **회전만 갔다 온 짧은 구간은 빼지 않고 경고만** (위치가 튄 구간은 그대로 뺌).
- 새 `external_guard: true` (`excursion.drift_guard`): 처음 바깥 자세를 닮음 변환으로 모델에 맞추고, 사진마다 차이를 둘레(앞뒤 10장) 차이와 비교 →
  0.5 m·15° 넘게 (붙은 이웃은 0.2 m·6°) 벗어난 사진 = "LingBot 은 맞는데 external 최종만 다름" → 앞뒤 프레임 재정합 대상
  (예측 = 앞뒤 정상 사진, 없으면 바깥 자세 + 둘레 차이). 못 붙이면 뺌. 걸린 사진 10% 넘으면 경고만. 긴 덩어리째 흐른 것(1 m 넘게, 둘레째)은 경고만.
  register.json `external.guard_finish` (마무리 직후 기록), `recover.guard` (재방문 보정 뒤, 실제로 씀).

**#612 원인 추정** (실제로는 확인 안 함): 자세 고정 삼각측량 뒤 관측 30 미만 사진은 빼고(복도 2: 211장), 마지막 `image_registrator` 가
바깥 자세 없이 다시 붙임 + `db_external.db` 짝 정리는 회전만 봄 → 무늬 적은 #612~618 이 빠졌다가 닮은 곳 짝으로 옆에 붙었을 가능성.
합성에서 같은 일이 재현됨 (seed 1: 관측 부족으로 빠진 #107~108 이 다시 붙으며 둘레보다 0.7 m 벗어나고, 그 뒤 #108~#201 덩어리가 0.5~2.8 m 흐른 실행도 있음).
PC 로그 "마무리 뒤 바깥 자세와 크게 다른 사진 ... 그중 N장은 관측 부족으로 빠졌다가 ..." 로 확인.

**다음 PC 확인** (복도 1, 두 번째 RTX 5090)
1. `C:\3DGS\ext_c1` 을 **새 사본 `C:\3DGS\ext_c1_v3`** 로 복사 (ext_c1·ext_c1_v2 그대로). 저장소 받기 (project.yaml 에 `external_clean` 을 적었으면 지울 것 = 기본 끔).
2. `indoorgs run C:\3DGS\ext_c1_v3 --section corridor1 --rerun register --until diagnose > register_v3.log` (특징점·매칭부터 다시면 약 40분).
3. 로그: "마무리 뒤 바깥 자세와 크게 다른 사진" (#612 근처? 관측 부족 몇 장?), "바깥 자세와 비교: ... 앞뒤 프레임 재정합 대상", "앞뒤 프레임 재정합 씀",
   "전체적으로 1 m 넘게 다른 사진" 경고, 진단 "회전만 갔다 온 짧은 구간" 경고 수.
4. `compare_poses.py --colmap <ext_c1_v3 모델>` 로 COLMAP 2차와 → `diff_v3.txt`. **기대: 등록 ≈ 1042, #612~618 이 2차와 cm·1° 안,
   공통 사진 위치 차 중앙 ≈ 0.6 cm (4절 수준)**. register.json `external.guard_finish`·`recover.guard` 를 같이 보냄.
5. 좋으면 LichtFeld `default` 학습 → #612 평가 PSNR (17.3 dB → 다른 사진 수준). #612 가 그대로면 `recover.guard.where` 에 있는지부터.
6. 복도 2 (`ext_c2` → 새 사본 `ext_c2_v3`, 같은 명령): 고개 돌림 12곳 67장이 LingBot·2차와 5° 안으로 돌아오는지, 진단 뒤 장수.

**12-04 3차 고침 (PC 다시 돌리기 전에 반영됨, [RESULTS_fix 3차](RESULTS_fix.md#3차-고침-마무리-등록을-예측-근처에서만-12-04-합성만))**
- 새 `register.finish_guard: true` (기본): 관측 부족으로 뺀 사진을 다시 붙일 때 예측(처음 LingBot 자세를 지금 모델에 맞춘 것, 없으면 앞뒤 보간)
  근처 짝만 남긴 `external/db_pre.db`·`db_final.db` 로 붙이고, 예측에서 0.3 m·10°(+앞뒤 회전 절반) 넘게 벗어나면 빼서 재정합·진단으로.
  BA 전에도 먼저 붙여 빈틈을 메우고, BA 한 번마다 처음 자세와 덩어리째 1 m 넘게 달라지면 그 BA 를 안 씀. `external_guard` 는 그대로.
- 합성 seed 1 (#107~108 0.7 m, #108~#201 0.5~2.8 m 흐름) → 3번 다 마무리 뒤 틀림 0, 최종 276장·최대 1~2 cm. 깨끗한 경우 등록 수 그대로.
- 위 1~6 은 같은 절차. 로그에서 더 볼 것: "바깥 자세 정합 BA 전 먼저 붙이기 (예측 근처만): 대상 N장 -> 받음 a, 뺌 r (… #..)",
  "  뺌 f_…: 예측과 x m·y°" (**#612~618 이 여기서 빠지는지**), "마지막 등록 (예측 근처만)", "경고: BA k번째 뒤 … 이 BA 결과는 안 씀".
  register.json `external.final_register` (`pre`·`final`·`ba_check`) 를 같이 보냄. 기대: #612~618 은 맞게 붙거나 빠짐 (틀린 채 남지 않음),
  등록 ≈ 1042 (빠진 사진은 앞뒤 프레임 재정합이 일부 되살림).
- **ext_c1_v3·ext_c2_v3 를 이미 예전 코드로 돌렸거나 돌리는 중이면** (매칭은 그대로, 정합만 초기 모델부터): 끝날 때까지 두고(돌리는 중이면 멈춰도 됨)
  결과를 남기려면 그 폴더를 통째로 새 사본(`ext_c1_v3b`)으로 복사한 뒤 새 사본에서 저장소 받고
  `Rename-Item sections\corridor1\data data_old` (diagnose 결과는 `--rerun diagnose` 가 `*_prev_<시각>` 으로 옮김) →
  `indoorgs run C:\3DGS\ext_c1_v3b --section corridor1 --rerun diagnose --until diagnose > register_v3b.log`.
  register 는 data 가 없어 다시 돌고, `external_settings` 에 `finish_guard` 가 새로 들어가 "바깥 자세 정합 설정이 바뀜 -> 초기 모델부터 다시
  (매칭은 그대로)" 가 나와야 함 (약 30분). 예전 `external`·`db_external.db`·`sparse` 등은 `*_prev_<시각>` 으로 옮겨짐 (삭제 안 함).
  `--rerun register` 는 특징점·매칭부터 다시라 쓰지 않음. 복도 2 도 같게 (`corridor2`).

## 10. 9절 확인 1~5: 복도 1 (12-04, 두 번째 RTX 5090, `C:\3DGS\ext_c1_v3` = ext_c1 사본)

이 실행은 **2차 고침 코드** (08fc412, 9절 끝 3차 `finish_guard` 전). 3차로 다시 돌린 결과는 아직 없음.
project.yaml 에 `external_clean` 없음 (기본 끔 그대로). `--rerun register --until diagnose` 가 특징점·매칭부터 다시 → 정합+진단 49분.
**기대대로 됨: #612~618 이 2차와 cm·1° 안 → 학습까지 함.**

| | 4절 (첫 external) | 6절 (external_clean) | **10절 (2차 고침)** |
|---|---|---|---|
| 등록 → 진단 뒤 | 1042 → 1042 | 910 → 908 | **1053 → 1053** |
| 재방문 (보정 뒤) | 0.89 px | 0.91 px | 0.90 px (진단 0.96) |
| 2차와 위치·회전 차 중앙 (공통) | 0.6 cm / 0.07° (998장) | 11.4 cm / 1.13° | **0.8 cm / 0.08°** (1008장, 최대 2.7 cm / 0.64°, 맞춤 회전 0.21°) |
| #612~614 | 1.3 m / 38° | 1.75 m / 61° | **1.2~1.3 cm / 0.09~0.14°** |
| #615 | 틀림 | 없음 | 등록 안 됨 (2차에는 있음) |
| #616~618 | 1.4~1.5 m / 45° | 없음 | **1.0~1.2 cm / 0.12~0.16°** |
| LichtFeld default | 26.96 dB, 반투명 46.6%, #612 평가 17.25 dB | - | **26.80 dB**, 반투명 46.6%, 정렬 후 28.04, 벽 비침 0.0% |

- 로그 (3번 항목):
  - "마무리 뒤 바깥 자세와 크게 다른 사진 19장 (#405~#407, #575, #580, #617, #628~#631, #634~#637 외 2곳) … **그중 19장은 관측 부족으로 빠졌다가 마지막 image_registrator 가 바깥 자세 없이 다시 붙인 사진**" → 9절 #612 원인 추정과 맞음.
    `guard_finish`: 1042장 검사, 둘레 차이 중앙 5.3 cm / 0.79°, 최대 0.85 m / 43° (#629).
  - 재방문 보정(5회, 1.28 → 0.90 px) 뒤 `recover.guard`: **0장** (최대 0.27 m / 5.2°) → 가드로 앞뒤 재정합할 사진 없음. 즉 19장은 재방문 보정이 바로잡음.
  - "앞뒤 프레임 재정합": 정합 안 된 58장 대상, 1/2 에서 COLMAP 26장 붙임 → 11장 받음 (예측 회전과 다름 11, 위치 멂 3, 재투영 1 뺌) → 1042 → 1053.
  - "전체적으로 1 m 넘게 다른 사진" 경고 없음. 진단 "회전만 갔다 온 짧은 구간" **1곳** (#718~720, 28.4°, 빼지 않음). 순간이동·튐·갔다 온 구간 0, 방 밖 59 (#4~73, 경고만).
- 2차 와 다른 장: 이번만 45장 (#4~33, #70~72, #402·405·406, #838~847, #865), 2차만 12장 (#43~45, #51·52, #540~543, #585, #606, #615).
- 학습: 평가 = 8장마다라 사진 수(1053)가 바뀌어 평가 사진도 바뀜 → **#612 는 이번엔 학습 사진** (직접 PSNR 없음). 이웃 평가 #611 24.95, #620 26.82 dB (중앙 26.72).
  4절 평균 26.96 에서 #612(17.25) 빼면 27.03 → 이번 26.80 은 0.2 dB 낮음 (평가 사진이 달라 직접 비교 아님). 가장 낮은 평가 #676 19.6 dB (4절 최저 #612 17.25, 그다음 #042 20.9) — 3D 로 확인 안 함.
  학습 25분 (PC 가 19:14 Windows 업데이트로 재부팅돼 한 번 다시 돌림, 멈춘 `lichtfeld_default_2` 는 그대로 둠).
- 결과: `C:\3DGS\ext_c1_v3` (로그 `register_v3.log`·`train_v3b.log`, 2차와 비교 `diff_v3.txt`, 학습 `sections\corridor1\train\lichtfeld_default_3`)

## 11. 9절 확인 6: 복도 2 (12-04, 실습실 RTX 5090, `C:\3DGS\ext_c2_v3` = ext_c2 사본)

10절과 같은 **2차 고침 코드** (`08fc412`, 3차 `finish_guard` 전). project.yaml 은 8절 그대로 (`external_clean` 줄 없음 = 기본 끔,
`external_poses: C:/3DGS/lingbot/out_corridor2_ext`, `eval_split: true`). `indoorgs run C:\3DGS\ext_c2_v3 --section corridor2 --rerun register --until diagnose`.
19:07 Windows 업데이트 재부팅으로 재방문 보정 4/5 에서 끊김 → 본 정합(`mapper.done`, 18:32)은 남아 있어 `--rerun` 없이 이어서 (재방문 보정부터 다시).
복사해 온 예전 diagnose·walls 결과 때문에 진단이 "이미 끝남"으로 건너뛰어져 `--rerun diagnose`, 학습은 `--rerun walls --until train`.
**기대대로 됨 → 학습까지 함.**

| | 8절 (5절 `external_clean`) | **11절 (2차 고침)** |
|---|---|---|
| 정합 + 진단 | 67분 | 약 78분 (끊기기 전 매칭·본 정합 20분 + 이어서 58분, 재방문 보정 5회 48분) |
| 바깥 자세 고치기 | 보간 22곳 132장 | 안 함 (기본 끔) |
| 짝 정리 / 자세 고정 삼각측량 | 24,527 중 3,822 삭제 / 관측 부족 211장 | 24,666 중 4,412 삭제 / 관측 부족 171장 |
| 마무리 뒤 가드 `guard_finish` | - | 1090장 검사, **0장**, 둘레 차이 중앙 2.9 cm / 0.51°, 최대 0.24 m / 10.7° (#773) |
| 재방문 보정 (같은 곳 짝 15,476) | 1.39 → 0.96 px | 1.23 → **0.95 px**, 카메라 이동 최대 0.23 (8절 1.18) |
| 재방문 보정 뒤 가드 `recover.guard` | - | **0장** (최대 0.20 m / 3.8°) |
| 앞뒤 프레임 재정합 | 대상 59, 10장 되살림·33장 뺌 | 대상 10 (안 붙은 사진만, 튐 2장은 앞뒤와 맞음), 8장 되살림 |
| 등록 → 진단 뒤 | 1051 → 1005 | **1098 → 1096** (회전 튐 1 등 2장) |
| 진단 경고 (빼지 않음) | - | 회전만 갔다 온 짧은 구간 21곳 (#186~197 22°, #208~214 38°, #423~426, #434~437 …), 동선에서 먼 13장 (#43~47, #1073~1080), 긴 갔다 온 구간 #472~514 |
| 진단 재방문 | 짝 8,071, 0.97 px | 짝 8,911, 0.97 px, 묶음 없음 (닮은 다른 곳 364) |
| 고개 돌림 12곳 67장: COLMAP 2차와 | 25~46° 틀림 | **최대 6 mm / 0.18°** |
| 같은 67장: LingBot 과 | 25~46° | **최대 3.9°** (#582~586), 나머지 2° 안 |
| #276 이후 2차와 | 최대 1.6 m / 46° | 최대 5 cm / 2.4°, 위치 차 중앙 0.4 cm / 0.09° |
| #1~262 ↔ 나머지 짝 에피폴라 (원본 db) | 2.1 px | 1.26 px (2차 957 px: 2차가 88° 틀림, 8절) |

- 학습 (LichtFeld 0.5.4.3 `default`: MRNF, pose-opt, 80,000, 300만, 1920, SH2, `data_seed` = 벽 면 초기 점 1.3만 추가, 8장마다 1장 평가):
  **27.47 dB / SSIM 0.913 / LPIPS 0.172**, 정렬 후 29.20, 반투명 **48.5%**, 바늘형(>10배) 1.4%, 벽 비침 학습 시점·새 시점 0.0%, 36분.
  평가 137장 중 20 dB 미만 0장 (최저 #161 21.9, #193 22.0, #577 23.2). 12-03 1차 학습(25.92 dB, 평가 125장, 다른 정합)과 공통 평가 36장: 26.64 → 27.48 (69% 개선).
  같은 PC 에서 다른 GPU 작업(gemx_batch)이 같이 돌았음.
- 결과: `C:\3DGS\ext_c2_v3` (로그 `register_v3.log` → `register_v3_resume.log`, `diagnose_v3.log`, `train_v3.log`, 학습 `sections\corridor2\train\lichtfeld_default_3`),
  비교 스크립트는 `C:\3DGS\ext_c2\compare` (`model_vs.py`, `cross_epi.py`), 2차와 사진별 차 `C:\3DGS\ext_c2_v3_vs_colmap2.json`.

## 12. 3차 고침(`finish_guard`)으로 복도 1 (12-04, 두 번째 RTX 5090, `C:\3DGS\ext_c1_v3b` = ext_c1_v3 사본)

9절 끝 절차대로: ext_c1_v3 통째로 복사 → `data` → `data_old` → `indoorgs run C:\3DGS\ext_c1_v3b --section corridor1 --rerun diagnose --until diagnose`.
로그 첫 줄 "바깥 자세 정합 설정이 바뀜 -> 초기 모델부터 다시 (매칭은 그대로)" 확인. 예전 정합 결과는 `*_failed_20261204_205329` 로 옮겨짐 (삭제 안 함).
정합+진단 **54분** (20:53~21:47). **10절보다 더 좋아짐: #615 까지 #612~618 7장 모두 2차와 1.4 cm·0.53° 안, 등록 1071.** 학습까지 함 (아래).

| | 10절 (2차 고침) | **12절 (3차 `finish_guard`)** |
|---|---|---|
| BA 전 먼저 붙이기 (예측 근처만) | - | 대상 357 → 받음 166, **뺌 38** (예측과 0.7~2.2 m·18~54°: #437·#444·#642·#987·#1000 …), 못 붙음 153 → 743 → 909장 |
| BA 덩어리 흐름 검사 `ba_check` | - | 2번 다 1 m 넘게 흐름 0 → 둘 다 씀 ("이 BA 결과는 안 씀" 없음) |
| 마지막 등록 (예측 근처만) | (바깥 자세 없이 붙임) | 대상 193 → 받음 154, **뺌 5** (#405 0.31 m·12°, #634·#635·#637 0.7~0.8 m·29~32°, #913 0.30 m·14°), 못 붙음 34 |
| 마무리 뒤 가드 `guard_finish` | 1042장 중 **19장** (#405~407, #575, #580, #617, #628~637 …, 최대 0.85 m / 43°) | 1061장 중 **0장** (최대 0.31 m / 11.0°) |
| 재방문 보정 | 1.28 → 0.90 px | 1.51 → **0.88 px** (카메라 이동 최대 0.31, 10절 0.88) |
| 재방문 보정 뒤 가드 `recover.guard` | 0장 | 0장 (최대 0.27 m / 4.7°) |
| 앞뒤 프레임 재정합 | 대상 58 → 11장 되살림 | 대상 39 → 10장 되살림 (#634~637 은 여기서 다시 붙음) |
| 등록 → 진단 뒤 | 1053 → 1053 | **1071 → 1071** |
| 2차와 위치·회전 차 중앙 (공통) | 0.8 cm / 0.08° (1008장, 최대 2.7 cm / 0.64°) | **0.7 cm / 0.07°** (1018장, 최대 2.7 cm / 0.86°) |
| #612~614 / #615 / #616~618 | 1.2~1.3 cm·0.1° / **없음** / 1.0~1.2 cm·0.15° | 1.3~1.4 cm·0.45~0.50° / **1.4 cm·0.52°** / 1.3 cm·0.52° |
| 2차와 다른 장 | 이번만 45, 2차만 12 | 이번만 53 (#4~36, #70~72, #405·406, #838~852, #862, #865), **2차만 2** (#51·52) |
| 10절과 서로 (공통 1052장) | - | 위치 차 중앙 0.1 cm / 0.02°, 최대 2.4 cm / 0.65° |

- 진단 경고 (빼지 않음): 방 밖 65장 (#4~73, 10절 59), 회전만 갔다 온 짧은 구간 1곳 (#718~720, 28.3°, 10절과 같음),
  **새로 "갔다가 돌아오는 긴 구간" #252~406 (152장)** — 6절에서 `external_clean` 이 오탐한 바로 그 구간. 이번엔 빼지 않았고, 이 구간도 2차와 공통 사진 전체 최대 2.7 cm 안이라 **오탐 경고**.
  진단 재방문 짝 8,542, 0.97 px. 순간이동·튐·갔다 온 구간 0, 0장 뺌.
- #612~618 회전 차가 0.1° → 0.5° 로 늘었지만 1° 안. 마지막 등록에서 뺀 #634~637 은 10절 가드가 잡은 바로 그 사진들 → 앞뒤 프레임 재정합으로 2차와 1.1 cm·0.1° 안에 다시 붙음.
- 학습 (LichtFeld 0.5.4.3 `default`, `--rerun walls --until merge`, `data_seed` = 벽 면 초기 점 1.8만 추가, 8장마다 1장 평가):
  **27.01 dB / SSIM 0.915 / LPIPS 0.180**, 정렬 후 28.25, 반투명 **46.9%**, 바늘형 1.8%, 벽 비침 학습 시점 0.0% / 새 시점 벽 0.02%, 학습 28분 (+fill 6분).
  평가 134장 중 **20 dB 미만 0장** (최저 #285 22.8, #416 23.1; 4절은 #612 17.25, 10절은 #676 19.6). #612 는 이번에도 학습 사진 (평가 #608 27.39, #616 27.01 dB).
  4절(26.96)·10절(26.80)보다 높지만 평가 사진이 서로 달라 직접 비교 아님 (4절과 공통 평가 8장: 28.93 → 28.99).
- 결과: `C:\3DGS\ext_c1_v3b` (로그 `register_v3b.log`·`train_v3b.log`, 2차와 비교 `diff_v3b.txt`, 10절과 비교 `diff_v3b_vs_v3.txt`, 모델 `sections\corridor1\colmap\sparse_recovered\0`, 학습 `sections\corridor1\train\lichtfeld_default_4`)

## 13. 깊이 (12-05, 합성만, [RESULTS_depth](RESULTS_depth.md))
- 깊이 형식 (클론 `lingbot_map2/utils/cli.py`·`vis/glb_export.py` 로 확인): npz 마다 `depth` [g,h,w,1]·`depth_conf` [g,h,w] (처리 크기 512x288), z 깊이(광학축, `K^-1 [u,v,1] x depth`),
  축척 = 그 실행 자세 이동과 같은 제멋대로 단위. conf = DPT `expp1` = 1 + exp(x) (절대 크기 모름 → 프레임 안 분위수로 자름). `--depth` 는 BooleanOptionalAction 기본 켬 → `--no-depth` 만 빼면 됨.
  LingBot 쪽에 깊이 간격 옵션은 없음 → 우리가 끝난 뒤 k 장마다 float16 으로 간추림.
- `register.lingbot_depth`, `walls.depth_seed` (둘 다 기본 끔), 덮임 지도 `experiments/coverage/new_views.py`, 이미 정합한 구간 `depth_planes.py`. 켜는 법·PC 순서는 PC_CHECKLIST 1¹⁵⁄₁₆.

## 남은 것
- ~~`register.mode: external` 로 복도 1 정합~~ (4절). 5절 고침은 실제 복도 1 에서 나빠짐(6절), 복도 2 에서는 보간 오탐 67장(8절) → 2차 고침(9절) 은 복도 1(10절: 1053장, #612~618 2차와 cm 안)·복도 2(11절: 1096장, 고개 돌림 67장 2차와 6 mm·0.18° 안, 27.47 dB) 모두 됨. 3차 `finish_guard` 는 복도 1 에서 됨(12절: 1071장, #612~618 7장 모두 2차와 1.4 cm·0.53° 안, LichtFeld 27.01 dB, 20 dB 미만 0장). 남은 건 3차로 복도 2, 그다음 큰 실행
- ~~긴 덩어리째 흐름(합성 seed 1, #108~#201)~~ → 3차 `finish_guard` (원인은 관측 부족 빈틈 + 두 번째 BA, 9절 끝). 복도 1 에서는 BA 흐름 0 (12절), 복도 2 확인 남음
- 진단 "갔다가 돌아오는 긴 구간" 경고가 복도 1 #252~406 에서 오탐 (12절, 2차와 cm 안). 빼지는 않지만 경고 기준을 볼지
- 복도 2 COLMAP 2차의 #1~262 88° 오류(8절): 2차 학습 결과를 쓸 때 주의. 진단이 "닮은 다른 곳"으로 넘기지 않게 할지
- LingBot 초점(내부 파라미터)이 맞는지: 정합 뒤 `bundle_adjuster` 가 초점을 고치는지 (기본 옵션) 확인
- ~~LingBot depth 로 바닥 높이~~ → 12-05 `register.lingbot_depth` 로 바닥·천장·카메라 높이를 기록 (13절, 합성만). merge 축척에 쓰는 것은 실제 깊이 확인 뒤
