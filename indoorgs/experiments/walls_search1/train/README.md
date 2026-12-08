# walls.search 1.0 으로 학습부터 다시 (2026-12-08, 코드 2dfadb3)

infill v3 (`joint_c12_infill`) 에서 **walls.search 0.30 → 1.0 하나만** 바꿨어요.

- walls 는 `../README.md` 에서 이미 1.0 으로 돌린 결과를 그대로 썼어요.
  - 맞춘 면 7개, 벽 초기 점 38,021개 (v3 는 15,069개).
- 프로젝트: `C:\3DGS\joint_c12_search1`
  - 하드 링크였던 이전 결과는 지우지 않고 옮겼어요: `train_infill_link_skip`, `data_eval_infill_link_skip`, `fill_infill_link_skip`, `merged_infill_link_skip`.
- 실행: `indoorgs run C:\3DGS\joint_c12_search1 --rerun train --until merge` (17:22–19:47, `logs/run_search1_train.log`). exit 0.
- `pytest -q tests/test_z_plan_trust.py`: 1 passed.

## 시작 확인
- `training on data_seed (with wall plane seed points)`: data_seed 에서 학습했어요.
- `Noise infill: 59247 Gaussians`: v3 와 같아요.
- `plan weak (image): wall search +-1 m` 줄은 없어요.
  이 줄은 walls 단계가 찍는데, 이번에는 walls 를 다시 돌리지 않았어요 (--rerun train).
  walls 를 1.0 으로 돌린 것은 새 코드 이전이라 그때 로그에도 없어요.
- **학습 시간 주의:** 같은 시간에 다른 사람의 작업 두 개(`C:\3DMoCap\...\gemx_batch.py`, 13:43·13:46 시작)가 CPU 100% 를 쓰고 있었어요.
  GPU 사용률은 27% 였어요. 그래서 학습 2시간 3분, fill 14.6분, pixel_holes 41분은 v3 와 비교할 수 없어요.

## fill 바탕층 (`logs/corridor12_fill.log`)

| | infill v3 | search1 |
|---|---|---|
| 바탕층 면 | 3개 (corr1_1:w3, corr1_1:floor, corr1_2:floor) | **7개** (corr1_1:w0, w3, corr1_2:w0, w2, corr1_1:floor, corr1_1:ceiling, corr1_2:floor) |
| 본 면적 / 비침 면적 | 101.61 m² / 0.00 m² | 266.37 m² / 0.00 m² |
| 원판 | 0 | 0 |
| 구멍 메움 (바닥 / 천장 / 벽) | 80,636 (14,853 / 65,783 / 0) | 80,458 (14,695 / 65,763 / 0) |

- v3 의 메움 개수는 로그 값(80,636)이에요. 요청에 적힌 81,712 와 달라요.
- 원판은 둘 다 0 이에요. 맞춘 면이 3개에서 7개로 늘어도 "비침 0 m²" 라서 원판을 깔 자리가 없었어요.
- 구멍 메움은 도면(plan.json) 바닥·천장 기준이라 거의 같아요.

## 지표

| | infill v3 | search1 |
|---|---|---|
| pixel_holes 분홍 −60 / −20 / +20 / 전체 | 0.00 / 0.01 / 0.03 / 0.01% | 0.00 / 0.01 / 0.01 / **0.00%** |
| pixel_holes 비침 / 최악 분홍 / 눈앞 가림 | 0.13% / 1.76% / 32.24% | **0.09% / 0.36%** / 30.84% |
| SuperSplat 분홍 10시점 | 모두 0% | 모두 0% (`sheet_v3_vs_search1.png`) |
| green-infill see_through / 초록 PSNR | 0.26% / 26.818 | 0.24% / 26.906 |
| VR 시점 비침 벽 / 바닥 (덮임 < 0.9) | 0.64% / 0.06% (0.64 / 0.16) | **0.04%** / 0.14% (0.36 / 0.22) |
| 반투명 비율 | 42.9% | 42.7% |
| 스플랫 수 (building) | 6,080,636 | 6,080,458 |
| PSNR (160,000) | 26.863 | **26.947** |
| 학습 시간 | 62.9분 | 123.2분 (다른 작업과 겹침, 비교 불가) |

- VR 시점 비침은 각 실행에서 **맞춘 면**을 기준으로 재요. v3 는 3면, search1 은 7면이라 기준이 달라요.
- SuperSplat 10시점은 v3 와 같은 J2 building 행렬로 찍었어요. merge 행렬이 실행마다 조금 달라서(search1 은 J2 와 거의 같고, v3 와는 약 0.9°, 20 cm 차이) 시점이 조금 어긋나 보여요.
  눈으로 보면 비슷해요.
- pixel_holes 는 v3 와 같은 `layout_v6_x_J2merge.json` 을 썼어요.

## wall_local (`wall_local_v3_search1.json`, `logs/wall_local_console.log`)

| 벽 | offset v3 → search1 (cm) | thick90 (cm) | in2 | behind |
|---|---|---|---|---|
| corr1_1:w0 | 60.5 → 59.9 | 8.1 → 9.0 | 0.73 → **0.55** | 0.02 → 0.08 |
| corr1_1:w1 | 58.2 → 55.0 | 12.7 → 12.6 | 0.15 → 0.14 | 0.09 → 0.13 |
| corr1_1:w2 | 46.0 → 45.9 | 9.4 → 9.2 | 0.42 → 0.45 | 0.10 → 0.09 |
| corr1_1:w3 | 39.9 → 47.1 | 11.6 → 15.3 | 0.12 → 0.12 | 0.15 → 0.12 |
| corr1_2:w0 | 56.1 → 56.2 | 7.2 → 8.2 | 0.54 → 0.58 | 0.03 → 0.04 |
| corr1_2:w2 | −22.4 → 4.8 (칸 1 → 2) | 13.0 → 13.0 | 0.19 → 0.25 | 0.04 → 0.11 |

- 벽 초기 점을 진짜 벽 자리에 심어도 **벽은 얇아지지 않았어요.**
- corr1_1:w0 은 ±2 cm 안 비율이 0.73 에서 0.55 로 줄고, 벽 뒤 비율이 0.02 에서 0.08 로 늘었어요.
  초기 점을 심은 평면(+58 cm)과 실제 국소 벽(약 +60 cm)이 2 cm 어긋나서 층이 두 겹이 됐을 수 있어요. 확인은 하지 않았어요.

## 천장 확인 (`ceiling_v3_vs_search1.png`)

- 맞춘 천장(corr1_1:ceiling)은 z 1.92 (w0 쪽)에서 1.76 (w2 쪽)까지, 3.0° 기울어 있어요.
- 복도 가운데(x 6–22, y 12.6–14.6)의 불투명 스플랫 높이 분포를 보면 1.80–1.95 에 촘촘한 층이 있고, 2.0 위로는 거의 없어요.
  v3 와 search1 이 같아요.
- 실제 촬영 카메라 4곳(위를 보는 사진: 00557, 00703, 00975, 00902)에서 찍으면 평평한 흰 천장이 보이고, 배관과 보는 그 밑에 매달려 있어요.
  → **맞춘 면은 배관 층이 아니라 진짜 천장이에요.**
- 2.7 m 와 차이 나는 이유는 모델 좌표의 높이 단위 때문이에요. 카메라 높이 중앙값이 1.00 (5–95%: 0.77–1.21) 이에요.
- 3° 기울기는 w2 쪽 보·턱 때문일 가능성이 있어요 (00703 사진의 벽 쪽 턱).
- 카메라 경로 밖(z 1.0–1.5 에서 위를 본 시점)은 둘 다 부유물만 보여서 표에서 뺐어요.

## 파일
- `logs/`: run, train (indoorgs), train_log (LichtFeld), fill, merge, pixel_holes, wall_local 콘솔
- `green_infill_step_*.json`, `training_config.json`, `pixel_holes_building.json`, `wall_local_v3_search1.json`
- `sheet_v3_vs_search1.png` (분홍 10시점, 왼쪽 v3 / 오른쪽 search1), `ceiling_v3_vs_search1.png`
- `captures/`: `S_*` (search1 10시점), `CE_V3_*`·`CE_S1_*` (천장). 해상도는 절반으로 줄였어요.
