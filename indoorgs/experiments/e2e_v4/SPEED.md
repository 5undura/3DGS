# 정합 빠르게: 1차 솎아 정합(pass1_stride) + 2차 global (2026-11-28)

합성 복도 v4 (261장), `run_e2e.py` 로 실제 register 단계 코드 그대로, COLMAP 대신 `colmap_shim.py` (pycolmap 4.2.1, CPU 4스레드).
데이터: `/tmp/claude-0/-home-user-3DGS/5698f89c-b779-591a-9900-84c73f83daf3/scratchpad/e2e_speed/` (지워질 수 있음).
"틀림" = 정답에 Sim3 로 맞춘 뒤 1 m 넘게 떨어진 사진 (`eval_e2e.py` sim3_bad1). 순간이동 = `diagnose.find_teleports`.

## 11-29 추가 결론 (4~7절)

4. **2차는 기본 그대로 `pose_prior_mapper`** (`register.pass2_priors: true`). 일반 `mapper`(+ 수평·제약 맞춤, `pass2_priors: false`)는 옵션으로 넣음.
   같은 `db_verified.db` 에서 seed 3개씩: v4 보통 밀도 DB 3개 → 일반 mapper 8/9·pose_prior 7/9 맞음, 2차 2.6~3배 빠름.
   하지만 **3배 촘촘(781장) → 일반 mapper 1/3, pose_prior 3/3** (접힌 일반 mapper 는 오히려 느림: 960~2,021 s vs pose_prior 1,316~1,820 s).
   실제 영상(1,380장)은 촘촘한 쪽이라 기본은 바꾸지 않음. (승인 요청은 "false 기본" 이었으나 촘촘 결과로 true 로 둠 — 지운 결정 필요)
5. **접힘 검사 + 다른 seed 로 다시** (`fold_retries: 2`, `colmap/fold.py`). 2차 결과 43개 (sweep 36 + register 첫 시도 7)에서 도면 기준으로 틀린 15개를 모두 잡고,
   맞은 28개 중 1개만 잡음 (global 4장 틀림·순간이동 6 → 다시 해도 손해 아님). 문턱: 1 m 넘는 비율 > 20% (맞음 7.0~7.3%), 잔차 > 1 m,
   순간이동 >= 5 (맞음 0, 1 m 비율이 14~15% 인 접힘 3개는 순간이동 15 로만 잡힘), 1차 기준 자세와 회전 30° 넘는 비율 > 20% (촘촘 seed 1: 51%).
6. **후보 짝 거리 띠(`candidates: strata`)는 옵션, 기본은 spatial 그대로**. 1차까지 같게 맞춘 비교 3쌍(seed 3개씩)에서 접힘 수가 spatial 과 같음
   (v4 n_def 1/3 vs 1/3, 1차 나쁜 n_strata 3/3 vs 3/3, 촘촘 2/3 vs 2/3), 매칭은 빠름 (v4 156~183 → 52 s, 촘촘 728 → 563 s).
   촘촘한 영상에서 "가까운 300장" 이 먼 짝을 빠뜨려 접힌다는 가설은 **이 합성 데이터에서는 확인 안 됨** (strata 가 9 m 넘는 짝 7,250개를 넣어도 같은 seed 에서 접힘).
   속도만 이득이라 실제 영상에서 확인 뒤(TODO(PC)) 기본으로 바꿀지 정할 것.
7. 새 기본 흐름 (stride 3 + pose_prior_mapper + 접힘 검사, 안 접힘) v4 정합 **449 s** (run_all 전체; 11-28 기본 482 s, 예전 713 s).
   `pass2_priors: false` 면 382 s. 1,380장 추정은 7절 (측정 아님).

## 결론

1. **`pass1_stride: 3` 을 기본으로** (예전 1). 1차 147 s → 26 s, 전체 713 s → 482 s. 품질은 같거나 더 좋음:
   2차 incremental 을 seed 0·1·2 로 돌리면 stride 3·5 는 6번 모두 255장·틀림 0·순간이동 0, **stride 1 은 3번 중 2번 접힘** (71·97장 틀림, 순간이동 10).
   stride 5 도 같았지만 기준 자세가 157/261 (60%) 로 "절반 미만이면 검증 안 함" 문턱에 가까워 3 을 고름.
2. **`pass2_mapper: global` 은 기본으로 안 씀 (실험용, 위험)**. 2차 200~350 s → 55~65 s 로 빠르고 261장 모두 등록하지만,
   seed 9번 중 틀림 0 은 3번. 2~4장 틀림·순간이동 4~6 이 흔하고(diagnose 가 빼 줌), s3 seed 1 은 121장 틀림으로 크게 접힘.
   s3 seed 2 는 모델 안은 맞는데(틀림 3) 제약에 맞추기가 어긋나 도면 기준 243장이 1 m 넘게 틀림.
3. RESULTS.md 의 "두 번 정합 255/0/0" 은 **재현 안 됨**: 같은 코드를 다시 돌리면 매칭이 조금 달라져(짝 15165 → 15177) 2차 incremental 이 접힘.
   남은 가짜 짝(95개)이 원인으로 보임. stride 3·5 는 기준 자세가 없는 짝을 더 많이 지워(기준 없음 삭제 936 → 3574·6202) 남은 가짜 짝이 79·76.

## 1. 끝까지 (seed 0, 한 번씩)

| 실행 | 등록 | 틀림 >1 m | 순간이동 | 남은 가짜 짝 / 짝 | 1차 모델 | 기준 자세 (보간) | 특징 | seq | 1차 | spatial | 검증 | 2차 | undistort | 전체 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1 incremental (예전 기본) | 255 | **71** | **10** | 95 / 8670 | [142, 133] | 248 (0) | 30 | 20 | 147 | 168 | 38 | 304 | 3 | 713 |
| s3 incremental | 255 | 0 | 0 | 79 / 7266 | [43, 41] /88 | 212 (139) | 28 | 18 | 26 | 148 | 30 | 226 | 3 | 482 |
| s5 incremental | 255 | 0 | 0 | 76 / 5945 | [22, 20] /53 | 157 (125) | 29 | 18 | 8 | 146 | 27 | 181 | 3 | 415 |
| s1 global | 261 | 0 | 0 | 95 | 같음 | 같음 | | | | | | 29+30 | 3 | 약 470* |
| s3 global | 261 | 2 (diagnose 뒤 0) | 4 | 79 | | | | | | | | 23+33 | 3 | 약 315* |
| s5 global | 261 | 3 (diagnose 뒤 0) | 4 | 76 | | | | | | | | 20+40 | 4 | 약 280* |

- 시간은 초. global 2차 = view_graph_calibrator + global_mapper. *global 전체 = 같은 실행의 incremental 전체에서 2차만 바꾼 값
  (global 실행은 incremental 실행 폴더를 복사해 `pass2_mapper` 만 바꿔 2차부터 다시 돈 것 — register 의 "2차 정합 방식이 바뀜" 경로 확인).
- 이전 RESULTS.md pv (같은 설정 s1, 다른 실행): 255장·틀림 0, 2차 221 s.
- global 은 6면 벽 모두 맞춤 (incremental 정상 실행은 끝 벽 포함 6면, s1 접힌 실행은 5면).

## 2. 2차만 seed 바꿔서 (같은 db_verified.db, `pass2_sweep.py`)

틀림 >1 m / 순간이동 (등록 incremental 255, global 261). seed 0 은 1절.

| 1차 | 2차 | seed 0 | seed 1 | seed 2 | 2차 시간 (s) |
|---|---|---|---|---|---|
| stride 1 | incremental | **71 / 10** | 0 / 0 | **97 / 10** | 218~350 |
| stride 3 | incremental | 0 / 0 | 0 / 0 | 0 / 0 | 201~226 |
| stride 5 | incremental | 0 / 0 | 0 / 0 | 0 / 0 | 158~181 |
| stride 1 | global | 0 / 0 | 0 / 0 | 4 / 6 | 57~59 |
| stride 3 | global | 2 / 4 | **121 / 5** | 3 / 5 (도면 기준 243) | 56~63 |
| stride 5 | global | 3 / 4 | 2 / 4 | 0 / 0 | 54~60 |

## 3. 실제 데이터 시간 (추정, 측정 아님)

방 하나 1,380장, 사용자 PC 한 번 정합 약 9 h. v4 의 예전 한 번 정합 mapper(576 s)를 9 h 로 놓고 단계 비율로만 환산 (매칭·GPU 차이 무시):

| 설정 | 1차 | 2차 | 정합 합 (추정) |
|---|---|---|---|
| stride 1 + incremental (예전) | 0.26 → 2.3 h | 0.38~0.53 → 3.5~4.8 h | 약 6~7 h |
| **stride 3 + incremental (새 기본)** | 0.045 → 0.4 h | 0.35~0.39 → 3.2~3.5 h | **약 3.6~3.9 h** |
| stride 3 + global (실험용) | 0.4 h | 0.10 → 0.9 h | 약 1.3 h |

- incremental 은 장수에 초선형 (여기서 사진 1/3 → 1차 1/5.7) 이라 1,380장에서는 1차 절감이 더 클 수 있음. spatial 매칭(여기 150 s, CPU)은 별도.

## 4. 2차 일반 mapper vs pose_prior_mapper + 접힘 검사 (11-29)

같은 `db_verified.db` 로 2차만 seed 0·1·2 (`pass2_sweep.py plain|incremental`). 틀림 >1 m / 순간이동, 2차 시간(s).
s1·s3 = 11-28 실행(1·2절, stride 1·3), n_def = 11-29 실행(stride 3, `pass2_priors: false`), 촘촘 = 5절. 데이터 `.../scratchpad/review/`, `.../scratchpad/dense/runs/`.

| DB | 2차 | seed 0 | seed 1 | seed 2 | 2차 시간 |
|---|---|---|---|---|---|
| s1 | 일반 mapper | 0 / 0 | 0 / 0 | 0 / 0 | 70~72 |
| s1 | pose_prior_mapper | **71 / 10** | 0 / 0 | **97 / 10** | 218~350 |
| s3 | 일반 mapper | 0 / 0 | 0 / 0 | 0 / 0 | 67~86 |
| s3 | pose_prior_mapper | 0 / 0 | 0 / 0 | 0 / 0 | 201~226 |
| n_def | 일반 mapper | 0 / 0 | **62 / 2** | 0 / 0 | 76~184 |
| n_def | pose_prior_mapper | 0 / 0 | 0 / 0 | 0 / 0 | 233~254 |
| 촘촘 d_spatial (5절) | 일반 mapper | 0 / 0 | **357 / 1** | **354 / 9** | 504~2,021 |
| 촘촘 d_spatial (5절) | pose_prior_mapper | 0 / 0 | 0 / 0 | 0 / 0 | 1,316~1,820 |

- 일반 mapper 결과는 좌표가 제멋대로 (수평 70~118° 돌아감)라 수평 맞추기(gimbal_level) + 제약 맞춤 뒤 도면 좌표. 맞은 실행은 pose_prior_mapper 와 같은 값
  (도면 오차 중앙 0.31 m, 위 기울기 0.13°, 제약에서 1 m 넘는 사진 18 = 동선 오차, 진짜 틀림 0).
- 접힘 검사 (`colmap/fold.py`, 문턱 = config 기본) 를 이번 2차 결과 전부에 돌린 값:

| 결과 | 정답 틀림 | 1 m 넘는 비율 | 잔차 중앙 m | 순간이동 | 회전 30°↑ 비율 | 판정 |
|---|---|---|---|---|---|---|
| 맞은 실행 28개 (v4 23, 촘촘 5; global 2~4장 틀림 포함) | 0~4 | 7.0~10% | 0.27~0.29 | 0~6 | 0~3% | 안 접힘 27/28 (global 1개 잡음: 순간이동 6) |
| n_def 일반 seed 1 | 62 | **27%** | 0.33 | 2 | 1% | 접힘 |
| s1 pose_prior seed 2 (11-28) | 97 | **38%** | 0.47 | **10** | 1% | 접힘 |
| n_strata 시도 1·2·3 (= seed 0·1·2, 6절) | 19·20·45 | 14·15·**62%** | 0.31·0.45·1.26 | **14·15·15** | 5·5·14% | 접힘 (3/3) |
| n_strataF 일반 seed 1 (6절) | 58 | **29%** | 0.32 | 1 | 1% | 접힘 |
| n_spatialF 일반 seed 0·1·2 (6절) | 79·72·75 | **91·87·90%** | 5.2·3.7·4.8 | **15·15·15** | **100·24·100%** | 접힘 (3/3) |
| 촘촘 spatial 일반 seed 1·2 | 357·354 | **49·72%** | 0.94·2.06 | 1·**9** | **51·27%** | 접힘 (2/2) |
| s3 global seed 1·2 (11-28, 맞춤 실패) | 121·3 (도면 242·243) | **92·91%** | 5.5 | **5·5** | **100%** | 접힘 (2/2) |
| 촘촘 strata 일반 seed 1·2 | 57·350 | 14·**58%** | 0.42·1.19 | **15·15** | 9·2% | 접힘 (2/2) |

  굵게 = 문턱 넘은 항목. 1 m 넘는 비율만으로는 3개를 놓침 (14~15%) → 순간이동이 꼭 필요. 실제 영상에서는 맞은 실행 값이 다를 수 있음 (TODO(PC)).
- register 끝까지 (seed 0, 접힘 아님 → 2차 1번):
  - **n_ppm = 새 기본** (pose_prior_mapper): 특징 31 · 앞뒤 19 · 1차 25 · spatial 156 · 검증 30 · **2차 183** · 접힘 검사 <1 · undistort 3 = **449 s**
  - n_def (`pass2_priors: false`): 33 · 19 · 28 · 183 · 39 · **2차 76** · <1 · 3 = **382 s**
  - (11-28 stride 3 기본: 28·18·26·148·30·226·3 = 482 s. spatial 은 실행마다 148~183 s 흔들림)
- 다시 하기가 실제로 돈 실행: n_strata (2차 3번 197·269·192 s, 모두 접힘 → 잔차 가장 작은 1번째 시도, register.json `pass2_attempts`). 2차 시간이 최대 3배.

## 5. 촘촘한 복도: 후보 짝 "가까운 300장" vs 거리 띠 (11-29)

v4 를 3배 촘촘하게 다시 그림 (`render_v4.py <out> 2` = 원본 2프레임마다, 781장, 같은 장면·동선). 실제 영상 1,380장 / 방 처럼 사진이 촘촘하면
`spatial_matcher` 의 가까운 300장(4.2.1 `SpatialPairGenerator` = faiss kNN, `max_distance` 넘으면 끊음)이 12 m 까지 못 가는지 확인.
strata 실행은 spatial 실행을 복사해 후보 짝만 지우고(`fork_candidates.py`) 다시 → 특징·앞뒤 짝·1차가 같음. strata 설정 = 기본 (3 m 안 모두, 3~12 m 3 m 띠마다 6장에 1장).

| | spatial (가까운 300) | strata (거리 띠) |
|---|---|---|
| 후보 짝 목록 | 사진마다 300장 = 113,310 쌍, 최대 8.5 m, 6 m 넘는 짝 7,960, 9 m 넘는 짝 0 | 87,701 쌍 (3 m 안 60,247 + 띠 11,084·9,120·7,250), 6 m 넘는 짝 16,370, 9 m 넘는 짝 7,250 |
| 매칭 시간 | **728 s** | **563 s** (matches_importer) |
| 기하 검증된 짝 (가짜) | 72,498 (15,220) | 61,183 (15,440) |
| 짝 검증 뒤 (가짜) | 34,755 (51) | 28,441 (90) |
| 2차 일반 mapper seed 0 | 773장, 틀림 0, 순간이동 0, 504 s | 771장, 틀림 0, 순간이동 0, 505 s |
| seed 1 | **357 / 1**, 2,021 s | **57 / 15**, 1,280 s |
| seed 2 | **354 / 9**, 960 s | **350 / 15**, 1,759 s |
| 2차 pose_prior_mapper seed 0·1·2 (spatial DB) | **773·771·771장, 틀림 0·0·0, 순간이동 0**, 1,445·1,316·1,820 s | (안 함) |

- 다른 단계 (spatial 실행): 특징 94 · 앞뒤 61 · 1차 268 (261장) · 검증 99 · undistort 10 s, 합 1,766 s. 사진 3배에 1차 9.6배, 2차 6.6배, 후보 매칭 4~5배.
- 결론: 이 장면에서는 먼 짝 부족이 접힘 원인이 아님 (strata 가 9 m 넘는 짝 7,250개를 넣어도 같은 seed 에서 접힘). 접힘은 2차 일반 mapper 의 seed 따라 나고
  (접힘 검사가 4개 모두 잡음), **pose_prior_mapper 는 seed 3개 모두 맞음** → 2차 기본은 pose_prior_mapper 유지. strata 는 같은 품질에 매칭 23% 빠름.

## 6. 보통 밀도 v4: 후보 짝 거리 띠 (11-29)

| 실행 | 1차 기준 자세 | 후보 짝 목록 | 매칭 s | 검증 뒤 짝 (가짜) | 2차 일반 seed 0 / 1 / 2 (틀림/순간이동) |
|---|---|---|---|---|---|
| n_def (spatial) | 239 | 300장 = 12 m 안 전부 21,692 | 183 | 8,465 (82) | 0/0 · **62/2** · 0/0 |
| n_strataF (n_def 복사, strata) | 239 (같음) | 6,940 | 52 | 4,781 (12) | 0/0 · **58/1** · 0/0 |
| n_strata (따로 실행, strata) | 187 (1차가 다르게 나옴) | 6,940 | 54 | 3,900 (10) | **19/14** · **20/15** · **45/15** |
| n_spatialF (n_strata 복사, spatial) | 187 (같음) | 21,692 | 156 | 5,877 (53) | **79/15** · **72/15** · **75/15** |

- 같은 장면·seed 인데 1차(pose_prior_mapper, 88장)가 실행마다 달라짐 (pycolmap 다중 스레드). 기준 자세 187 인 1차에서 strata 가 3번 모두 접힘.
  같은 1차로 spatial 도 3번 모두 접힘 (n_spatialF) → n_strata 접힘은 후보 방식이 아니라 1차(기준 자세 187장) 탓으로 보임. 이 두 DB 는 pose_prior_mapper 로는 안 돌려 봄.

## 7. 실제 데이터 시간 (추정, 측정 아님)

3절과 같은 방법: v4 예전 한 번 정합 mapper 576 s = 사용자 PC 1,380장 약 9 h 로 놓고 단계 비율만 환산 (매칭·GPU·장면 차이 무시).

| 설정 | 1차 | 2차 | 정합 합 (추정) |
|---|---|---|---|
| 11-28 기본 (stride 3 + pose_prior_mapper) | 0.4 h | 3.2~3.5 h | 약 3.6~3.9 h |
| **11-29 기본 (같음 + 접힘 검사)**, 안 접힘 (n_ppm·n_def sweep: 2차 183~254 s) | 0.4 h | 0.32~0.44 → **2.9~4.0 h** | **약 3.3~4.4 h** |
| 같음, 접혀서 2번 다시 (최악) | 0.4 h | x3 → 8.6~12 h | 약 9~12 h |
| `pass2_priors: false`, 안 접힘 (2차 67~184 s) | 0.4 h | 0.12~0.32 → 1.0~2.9 h | 약 1.4~3.3 h (촘촘하면 자주 접혀 x2~3) |

- 5절 촘촘 실험처럼 사진이 늘면 2차가 초선형으로 늘어 (사진 3배 → 일반 mapper 6.6배, pose_prior 5.7~7.8배) 실제는 이 비율 추정보다 길 수 있음.
  후보 매칭(spatial)은 별도 (CPU shim 156~183 s, 촘촘 728 s; strata 52 s, 563 s).

## 실행 방법

```
python run_e2e.py $V $W/s3 --venv $PY --pass1-stride 3                       # 약 8분
cp -a $W/s3 $W/s3g && mv $W/s3g/sections/v4/data $W/s3g/sections/v4/data_inc
python run_e2e.py $V $W/s3g --venv $PY --pass1-stride 3 --pass2-mapper global --until register
python run_e2e.py $V $W/s3g --venv $PY --pass1-stride 3 --pass2-mapper global --rerun diagnose
python eval_e2e.py $V $W/s3 $W/s3g
$PY/bin/python pass2_sweep.py $V $W/s3 incremental 1 $W/sweep/s3_inc_1   # 2차만 seed 바꿔서
# 11-29 (4~6절)
python run_e2e.py $V $W/n_def --venv $PY --pass1-stride 3 --until register                    # 새 기본, 약 6분
$PY/bin/python pass2_sweep.py $V $W/n_def plain 1 $W/sweep/n_def_plain_1                         # 2차 일반 mapper
$PY/bin/python ../prior_matching/render_v4.py $D 2                                                # 촘촘 781장 (CPU 4개 약 1 h)
python run_e2e.py $D $W/d_spatial --venv $PY --pass1-stride 3 --until register --register '{"fold_retries": 0}'
python fork_candidates.py $W/d_spatial $W/d_strataF                                               # 1차까지 같게, 후보 짝만 지움
python run_e2e.py $D $W/d_strataF --venv $PY --pass1-stride 3 --until register --register '{"candidates": "strata", "fold_retries": 0}'
```
