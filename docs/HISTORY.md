# 변천사 — 같은 시점에서 본 학기 결과 18개

그림은 전부 PLY 를 SuperSplat 에 실제로 불러와 찍은 화면 (도면·점 그림 아님).

3차 촬영(10월)부터 파이프라인 최종(pipe3, 12-14)까지 주요 결과 PLY 18개를 **한 좌표계에 맞춰 놓고 똑같은 카메라 네 곳**에서 SuperSplat 으로 찍은 비교.
전부가 아니라 방향이 바뀐 지점만 골랐음.

| 그림 | 시점 |
|---|---|
| [`history_obl.jpg`](history/history_obl.jpg) | 건물 전체를 남쪽 위에서 비스듬히 (천장 뺌) |
| [`history_top.jpg`](history/history_top.jpg) | 건물 전체를 위에서 내려다봄 (천장 뺌) |
| [`history_corr_w.jpg`](history/history_corr_w.jpg) | 서쪽 복도, 눈높이에서 서쪽 끝을 봄 |
| [`history_corr_e.jpg`](history/history_corr_e.jpg) | 동쪽 복도, 눈높이에서 동쪽 끝을 봄 |

## 건물 전체 (비스듬히)
![obl](history/history_obl.jpg)

## 건물 전체 (위에서)
![top](history/history_top.jpg)

## 서쪽 복도 (눈높이)
![corr_w](history/history_corr_w.jpg)

## 동쪽 복도 (눈높이)
![corr_e](history/history_corr_e.jpg)

## 고른 결과
| # | 날짜 | 결과 | 바뀐 점 | 드라이브 파일 (`3DGS/3_학습결과/…`) |
|---|---|---|---|---|
| 01 | 10-18 | 3차 Brush 기본 | 첫 건물 촬영, 구간별 COLMAP + Brush, 복도 1·2 | `3차_Brush/1·2_Brush_기본.ply` |
| 02 | 11-27 | 4차 Brush 기준선 | 4차 촬영, 반투명 87% | `4차_Brush/1·2_Brush_기본.ply` |
| 03 | 11-27 | 4차 LichtFeld 80k | 학습기를 LichtFeld 로, 반투명 49% (복도 1만) | `4차_LichtFeld/1_LichtFeld_default.ply` |
| 04 | 12-03 | IndoorGS 실행1 | 5차 촬영 + 도면·동선 넣은 첫 자동 실행 | `5차_IndoorGS_실행1/합침_LichtFeld_default.ply` |
| 05 | 12-03 | IndoorGS 실행2 | 재방문 보정 자동 시작 | `5차_IndoorGS_실행2/합침_LichtFeld_default.ply` |
| 06 | 12-05 | merge_v6 | LingBot 초기값 정합 + 배경막 보호 합치기 | `5차_merge_v6/합침_LichtFeld_default.ply` |
| 07 | 12-06 | J1 | 복도 1·2 같이 학습 | `5차_같이학습_J1/12_LichtFeld_default_J1.ply` |
| 08 | 12-06 | J2 | 같이 학습 + 빈 곳 채우기, 이후 복도의 바탕 | `5차_같이학습_J2/합침_building.ply` |
| 09 | 12-07 | final_v2 | 방 4개 첫 합침 (배치 틀림) | `5차_최종_v2/` |
| 10 | 12-09 | merge21 | 방 배치 증거값 + 벽 경계로 자르기 | `5차_최종_v3/merge21/` |
| 11 | 12-09 | merge31 | 방 벽 띠 안쪽으로 | `5차_최종_v3/merge31/` |
| 12 | 12-09 | joint1 | 건물 전체 재학습 | `5차_최종_v3/joint1/` |
| 13 | 12-10 | merge34 | 방 벽 뒤판 | `5차_최종_v3/merge34/` |
| 14 | 12-10 | merge41 (채택) | 문간 벽 판 지우기, 방별 문 폭 | `5차_최종_v3/merge41/` |
| 15 | 12-11 | joint7 | 처음부터 재학습, 늘리기·지우기 켬 | `5차_최종_v3/joint7/` |
| 16 | 12-12 | merge51 | joint9 바탕 + 이식 상자 + 가지치기 | `5차_최종_v3/merge51/` |
| 17 | 12-12 | joint10c | SfM 연결 배치 + 전체 사진 학습 (29.19 dB) | `5차_최종_v3/joint10c/` |
| 18 | 12-14 | pipe3 | 파이프라인(link·joint·qa)만으로 자동 | `5차_최종_v3/pipe3/` |

## 보는 법
- 03(LichtFeld 4차)은 복도 1 구간만 학습한 결과라 동쪽 복도 시점은 흐림.
- 04·05(실행1·2)의 동쪽 복도 시점이 뭉개진 건 그 결과 자체의 문제 (복도 2 이음부 정합 실패). 서쪽 복도에 맞춰 놓았음.
- 09(final_v2)까지는 방이 엉뚱한 자리에 들어가 있음. 10(merge21)부터 방 4개가 제자리.
- 위에서 본 두 그림은 천장(z>1.65)과 아주 큰 가우시안(log scale>0.6)을 뺀 사본으로 찍음. 눈높이 두 그림은 원본 그대로.

## 만든 방법
- 기준 좌표: final_v3 건물 좌표 (z 위, 바닥 0, 천장 ≈1.8).
- 5차 결과(04~09): 각 결과 `layout.json` 의 복도 행렬 사슬로 옮김 (겹쳐 보기로 확인).
- 3·4차 결과(01~03): COLMAP 좌표라 위 방향·크기가 다름. 바닥/천장 높이로 위 방향·배율을 잡고, 위에서 본 벽 점을 merge41 과 2D 로 맞춤 (inlier 86~99%).
- 카메라: `top` 높이 108·fov 20, `obl` 남쪽 아래(−6)·높이 52·fov 30, `corr_w` (20.6, 12.45, 1.35) → 서쪽, `corr_e` (19.9, 14.8, 1.35) → 동쪽, fov 85.
