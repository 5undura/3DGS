# J2 noise-infill v3 (2026-12-08, 코드 662aef3)

바꾼 것 하나 (J2 A 대비): LichtFeld `--noise-infill-mesh=C:/3DGS/infill/c12_infill_v3.obj` (점수용 `--eval-green-infill` 같이).

## 1. 테스트·메시
- `pytest tests/test_z_infill_mesh.py`: 4 passed.
- 메시 v3 (lingbot venv, 기본 thick 1.5, vent auto): 종료 코드 0 (`make_infill_v3.log`, `c12_infill_v3.json`·`.png`).
  - `lichtfeld_estimate`: cell 0.1709, **noise_cells 57,426**, inside_cells 151,916, enclosed_free 0.44 m³, **noise_outside_solid_cells 0**.
  - 가린 작은 불투명 스플랫 563 / 3,228,451 (0.017%). 환기구 (14.03, 13.59). 삼각형 371,544.
  - png: 분홍 껍질이 두 복도를 빙 둘러쌈, 끊긴 곳 없음. 자홍(가린 스플랫)은 점 몇 개.

## 2. 학습 (`C:\3DGS\joint_c12_infill`, v2 결과는 `train_v2_skip`·`data_eval_v2_skip`)
- `indoorgs run . --until merge` (train → fill → merge), 01:50~03:01, `logs/run_infill_v3.log`.
- 시작 로그: `Loaded mesh: 185747 vertices, 371544 faces`, collision grid 203 x 70 x 38 at 0.1709,
  **`Noise infill: 59247 Gaussians`** (v2 는 3개), `Frozen training mask: 59247 / 1583284`.
- 30% 지점(48,000)에는 평가 이미지가 안 나옴 (7,000 / 30,000 / 160,000 에서만). 160,000 평가 이미지 (`eval160k_A_v3_green.png`,
  위에서부터 A / v3 / v3 초록): 노이즈 색으로 덮인 곳 없음, 초록은 계단 바닥에 아주 조금.

## 3. J2 A 와 비교

| | J2 A | infill v3 |
|---|---|---|
| pixel_holes 분홍 −60 / −20 / +20 / 전체 | 0.61 / 0.82 / 1.69 / 1.04% | **0.00 / 0.01 / 0.03 / 0.01%** |
| pixel_holes 비침 / 최악 분홍 | 2.32% / 35.05% | **0.13% / 1.76%** |
| SuperSplat 분홍 10시점 (V1~V7, W1, W2, F1) | 모두 0% | 모두 0% |
| green-infill (160,000) | - | see_through 0.26%, 초록 PSNR 26.818 (보통 26.863) |
| VR 시점 비침 (면 ±5 cm) 벽 / 바닥 | 0.32% / 0.33% | 0.64% / 0.06% |
| 반투명 비율 | 45.3% | 42.9% |
| 스플랫 수 (building) | 6,081,712 | 6,080,636 |
| PSNR (160,000) | 26.919 | 26.863 |
| 학습 시간 | 71.5분 | 62.9분 |

- SuperSplat 10시점 (`captures/sheet_A_vs_v3.png`, 왼쪽 A 오른쪽 v3): 둘 다 분홍 없음. 천장 번짐은 v3 가 비슷하거나 조금 덜함.
- 결론: 벽 뒤로 배경이 보이는 구멍(pixel_holes 분홍)은 거의 0 이 됨. PSNR 은 0.06 낮음.
