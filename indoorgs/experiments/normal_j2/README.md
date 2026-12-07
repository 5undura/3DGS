# J2 법선 손실 (2026-12-08, 코드 8e0bef1)

바꾼 것 하나 (infill v3 = `joint_c12_infill` 대비): LichtFeld `--use-normal-loss`.
다른 normal 옵션은 기본값 (weight 0.005, consistency 0.001, flatten 0, 시작 8%, 끝 100%, space auto).
`--noise-infill-mesh=c12_infill_v3.obj`, `--eval-green-infill` 은 그대로.

## 준비·실행
- `preprocess_help.txt`: `LichtFeld-Studio.exe preprocess --help` (MoGe-2 로 깊이·법선 지도 만들기).
- 프로젝트 `C:\3DGS\joint_c12_normal`: `joint_c12_infill` 하드 링크 사본 (train·fill·merged·data_eval·*_skip 뺌,
  `data_clean\images`·`data_seed\images` 정션 새로 만듦, project.yaml 은 실제 복사 후 수정).
- `indoorgs run . --until merge`, 04:12~05:32 (`logs/run_normal.log`).

## 시작 로그 (`logs/train_log.log`)
- `Noise infill: 59247 Gaussians` 그대로.
- 법선 지도 자동 생성: MoGe-2 ViT-B 가중치를 `C:\Users\CAU\.lichtfeld\onnx\moge-2-vitb-normal.lfw` 로 자동 다운로드
  (SHA-256 확인). pip·프로그램 설치는 필요 없었음. CUDA (RTX 5090) 로 2,149장 **176.9초**.
  저장: `C:\3DGS\joint_c12_normal\sections\corridor12\data_eval\normals\` (png, 2.1 GB).
- `Normal loss enabled (weight=0.005, space=auto)`, 학습 카메라 1880/1880 에 법선 지도, camera-space OpenCV 로 판정.

## 벽 퍼짐 (오프라인, fill 의 `refit_from_splats` band 0.5, 결과 안 씀)
`wall_spread_v3.json`·`wall_spread_normal.json`. 칸: 스플랫 수, 봉우리 위치 (도면 벽에서), 봉우리 비중, 덮은 칸.
corr1_1:w3 은 fill 이 이미 맞춘 면이라 j2_refit 의 7개에는 없지만 참고로 넣음.

| 벽 | infill v3 | normal |
|---|---|---|
| corr1_1:w0 | 534,303 개, -48.2 cm, 11.5%, 40.2% | 525,417 개, -48.2 cm, 11.3%, 39.8% |
| corr1_1:w1 | 22,261 개, +13.2 cm, 15.7%, 24.5% | 18,407 개, +13.2 cm, 15.2%, 23.1% |
| corr1_1:w2 | 195,161 개, -47.1 cm, 17.1%, 12.4% | 188,016 개, -47.2 cm, 17.0%, 15.7% |
| corr1_2:w0 | 46,363 개, -48.3 cm, 29.4%, 31.4% | 48,826 개, -48.3 cm, 28.2%, 29.5% |
| corr1_2:w1 | 20 개 (500 미만) | 81 개 (500 미만) |
| corr1_2:w2 | 2,181 개, +1.1 cm, 24.0%, 13.2% | 2,160 개, -0.8 cm, 23.7%, 12.3% |
| corr1_2:w3 | 19 개 (500 미만) | 36 개 (500 미만) |
| (corr1_1:w3) | 108,732 개, -25.4 cm, 14.2%, 51.0% | 96,260 개, -25.5 cm, 14.9%, 52.4% |

`wall_depth_hist_v3_vs_normal.png` (corr1_1:w0, corr1_2:w0, ±0.5 m 띠, 불투명도 가중 비율): 두 분포가 거의 겹침.
봉우리는 띠 끝 (−0.5 m 쪽) 에 몰려 있고 나머지는 띠 전체에 고르게 퍼져 있음 → 법선 손실로 얇아지지 않음.

## 다른 지표

| | infill v3 | normal |
|---|---|---|
| pixel_holes 분홍 −60 / −20 / +20 / 전체 | 0.00 / 0.01 / 0.03 / 0.01% | 0.00 / 0.05 / 0.17 / 0.07% |
| pixel_holes 비침 / 최악 분홍 | 0.13% / 1.76% | 0.17% / 13.04% |
| SuperSplat 분홍 10시점 | 모두 0% | 모두 0% (`sheet_v3_vs_normal.png`, 눈으로도 거의 같음) |
| green-infill see_through / 초록 PSNR | 0.26% / 26.818 | 0.18% / 26.849 |
| VR 시점 비침 벽 / 바닥 | 0.64% / 0.06% | 1.6% / 0.0% (덮임 < 0.9: 벽 3.69%) |
| 반투명 비율 | 42.9% | 42.2% |
| 스플랫 수 (building) | 6,080,636 | 6,080,836 |
| PSNR (160,000) | 26.863 | 26.890 |
| 학습 시간 | 62.9분 | 72.8분 (+ 법선 지도 2.9분) |

결론: 기본값 법선 손실은 벽 두께를 줄이지 못함 (봉우리 비중·덮은 칸 차이 ±2%p 안). PSNR +0.03, 대신 VR 벽 비침과 pixel_holes 는 조금 나빠짐.
