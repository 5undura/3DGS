# 3DGS 폴더 안내

중앙대 학생회관 지하(흰 벽, 어두운 복도·방)를 찍어 3DGS 스플랫(PLY)으로 만든 자료.
코드·실험 기록은 GitHub `5undura/3DGS` (브랜치 `indoorgs`) 의 `README.md`, `3_train/README.md` (실험마다 날짜·바꾼 것·결과).
2026-12-05 정리 (전후 표: 저장소 `docs/drive_plan.md`).

## 이름 규칙
- 폴더: `<차수>_<내용>`. 이름순으로 3차 → 4차 → 5차가 됨. 차수가 클수록 나중 촬영.
- 파일: `<구간>_<학습기>_<설정>.ply`. 예: `1_Brush_기본.ply`, `2_LichtFeld_default_v3b.ply`, `합침_LichtFeld_default_v3.ply`.
  - 학습기 = Brush / LichtFeld.
  - 설정 = 기본·default(기준선), E설정, fill(빈 곳 채움), fill_부유물제거, 4K, 600만, v1→v2→v3→v3b(정합 판, 뒤가 나중) 등.
- log·json 같은 글자 기록은 GitHub `5undura/3DGS` 의 `records/drive/` (같은 경로). `3_학습결과` 에는 결과 PLY 와 그림만.
- zip 은 풀어서 그 자리에 둠. 원본 zip 은 `_zip/`. 예외: 촬영영상·게임빌드·사진 묶음 zip 은 풀지 않고 zip 그대로.

## 구간 번호
4·5차는 1~6, 3차는 1~7. 배치는 저장소 `tools/layout_v4.json`. `합침` = 여러 구간을 건물 좌표로 합친 PLY.

| 번호 | 곳 |
|---|---|
| 1 | 서쪽 복도 |
| 2 | 중앙 홀 + 동쪽 복도 |
| 3 | 33B102-103 나무 바닥 방 |
| 4 | 33B101 사다리 방 |
| 5 | 33B117 초록 히터 방 |
| 6 | 33B115 싱크대 방 |

## 폴더
| 폴더 | 내용 |
|---|---|
| `1_촬영영상/3차·4차·5차` | 촬영 원본 |
| `2_정합데이터/4차_COLMAP`, `5차_COLMAP` | 구간 폴더 1~6 = `images` + `sparse` (학습 입력) |
| `2_정합데이터/5차_LingBot` | LingBot 자세 → external 정합. `1_v1`~`1_v3b` 정합 판, 깊이 출력, `깊이_천장높이`, 외부 입력 사본 |
| `2_정합데이터/5차_사진절반_510장` | 사진 절반 실험 정합 (`1_사진절반_정합.zip`, 풀지 않음) |
| `2_정합데이터/5차_재방문보정_10_4` | 복도 1 정합만 다시 한 실험 |
| `3_학습결과/3차_Brush`, `4차_Brush`, `4차_LichtFeld`, `4차_colab_2DGS_Difix`, `5차_LichtFeld` | 차수·학습기별 PLY |
| `3_학습결과/5차_IndoorGS_실행1`, `실행2` | IndoorGS 파이프라인 (RTX 5090) 복도 1·2 와 합침 |
| `3_학습결과/5차_LingBot` | LingBot 정합으로 학습 (복도 1 v1~v3b, 복도 2 v3·v3b, 합침 v3). 5차 중 가장 나중 |
| `3_학습결과/5차_배경_random`, `5차_opacity_decay_0`, `5차_사진절반_510장` | 복도 1 에서 한 가지만 바꾼 학습 실험 |
| `3_학습결과/5차_깊이초기점_깊이손실` | 복도 1 v3b + 깊이 초기 점 + LichtFeld 깊이 손실 (d12). 비교 그림 포함 |
| `4_빌드` | Unity VR 빌드, RTX 50 시리즈용 LichtFeld |
| `_zip` | 푼 zip 원본 |

## 지운 것
`3_학습결과/4차_Brush_fill_clean` (6개): `4차_Brush_fill/floater_removed` 와 MD5 가 같은 중복이라 휴지통으로 보냄 (30일 안 복구 가능). 같은 파일은 `4차_Brush/N_Brush_fill_부유물제거.ply`.
12-05 정리 2차 (휴지통): `2_정합데이터/4차_COLMAP/6/colab사본` (`6` 과 475개 같음), 학습 폴더의 `eval_step_*` 렌더·`cameras_refined`·`project.licht`·글자 파일, `5차_LingBot` 의 `splat_80000.ply` (최종 PLY 와 MD5 같음), colab 중간 체크포인트·중간 단계 새 시점 렌더·gs2d 중간 PLY. 약 26.5 GB.
