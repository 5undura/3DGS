# 리서치 12-17: 도면 없는 정합·가짜 루프·흰 벽 비침 (클라우드, 웹 조사)

출처는 각 저장소 LICENSE·README와 COLMAP CHANGELOG(12-17 확인)입니다. 정확도 수치는 논문에 나온 값이며, 직접 돌려 보지는 않았습니다.
pycolmap 4.2.1 로 옵션이 있는지 확인한 것: `SequentialPairingOptions.loop_detection_min_index_distance`,
`TwoViewGeometryOptions.use_degensac`, `GlobalPipelineOptions.multiple_models`·`min_model_size`.
CLI 철자(`--SequentialMatching.…` 등)는 PC 에서 `colmap … --help` 로 확인해야 합니다(추측 금지).

## 가짜 루프 짝 거르기
| 도구 | 라이선스 | 쓰는 법 | 판단 |
|---|---|---|---|
| COLMAP 4.2 내장: `loop_detection_min_index_distance`, `use_degensac`, global mapper `multiple_models` | BSD | 옵션 | 먼저 시험할 것(한 번에 하나씩) |
| XDG (github.com/xtcpete/xdg) | Apache 2.0 (코드·가중치) | 검증된 짝이 있는 database.db → 걸러진 사본 | 가장 맞음. 루프 후보 짝에만. 야외 학습이라 복도에서 문턱 확인 필요 |
| Doppelgangers (원본) | MIT | 짝 분류 | 약함, 허용적 대안 |
| Doppelgangers++ | CC BY-NC-SA | | 연구 비교만 |

## 조각 잇기·영상 정합
- GLOMAP = COLMAP 4.x `global_mapper` (BSD): 4.2 부터 끊긴 성분을 따로 모델로 냄.
- VGGT-Long (VGGT 라이선스, 상업 가능 가중치는 VGGT-1B-Commercial 신청): 긴 영상 조각 정렬·루프. 우리 조각 잇기와 가장 비슷.
- MapAnything (`facebook/map-anything-apache` 모델, Apache): 조각 사이 미터 스케일 맞추기 후보.
- DROID-SLAM (BSD-3, VRAM 8-11 GB): 연속성 검사용 궤적.
- MASt3R 계열 (CC BY-NC-SA): 기본 흐름에 넣지 않음.
- hloc 의 SuperPoint/SuperGlue 가중치는 비상업 → COLMAP 4 내장 ALIKED+LightGlue.

## 흰 벽 비침·떠다니는 점
- DN-Splatter (Apache 2.0, gsplat): 깊이·법선 사전 손실. MuSHRoom Chamfer 5.77 cm (3DGS 11.92).
- 단안 깊이/법선: Depth Anything 3 Base/Small·Metric-Large (Apache; Giant/Large 는 CC BY-NC), DAv2-Small (Apache).
- PlanarGS (코드 MIT, 사전은 DUSt3R CC BY-NC-SA): 평면 손실 아이디어만 빌릴 것.
- PGSR, 2DGS: 비상업.

## 실험 제안 (FABLE_QUEUE P24)
1. `use_degensac` 켜기 (흰 벽 평면 짝) — 4차 한 구간, 다른 것 그대로.
2. 루프 검출 `loop_detection_min_index_distance` (가까운 프레임 제외) — 기본 two_pass 와 비교.
3. XDG 로 루프 짝 거르기 (P14-1 의 가짜 루프 문제) — 합성 v4 복도 + 실제 구간, 문턱 0.8 부터.

## 클라우드 확인 (12-17, 합성 v4 복도)
- `use_degensac`: 도움 안 됨 (seed 0 같음, seed 1 더 나쁨).
- global mapper (4.2, multiple_models): 가짜 루프 짝이 있는 db 에서 2 seed 모두 접힘(122·125/261 장 1 m 넘게).
- 남은 후보: XDG 짝 거르기 (PC, 패키지 설치 필요).
