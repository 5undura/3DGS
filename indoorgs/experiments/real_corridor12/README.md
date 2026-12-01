# 복도 1·2 보정 스크립트 (실제 영상, RTX 5070, 2026-12-01)

[결과 보고서](../../docs/RESULT_5070_CORRIDOR12.md) 3-4 ~ 3-6 에서 쓴 보정·합치기.
파이프라인 기능이 아니라 **이번 촬영에 맞춰 만든 임시 스크립트**를 정리한 것.

## 순서

저장소 루트에서, `indoorgs` 가 설치된 파이썬으로 실행 (`PYTHONUTF8=1` 권장).

| # | 명령 | 하는 일 | 만드는 것 | 시간 |
|---|---|---|---|---|
| 1 | `1_refine_poses.py select` | 다시 방문한 사진 연결을 다시 고름 | `corridor_c1_refine\...\colmap\refine\db_refine.db` | 1분 안 |
| 1 | `1_refine_poses.py iterate 80 40 20 10 4 4` | 삼각측량 + bundle adjustment 6번 | `refine\it1_ba` … `it6_ba` | 약 25분 |
| 1 | `1_refine_poses.py finalize` | 원래 좌표에 맞추고 휨 확인 | `refine\final` | 1분 안 |
| 2 | `2_setup_retrain.py` | 재학습용 프로젝트 채우기 | `corridor_c1_refine` | 몇 분 |
| - | `indoorgs run <corridor_c1_refine> --section corridor1 --until fill` | 재학습(LichtFeld)과 후처리 | `train\lichtfeld_default\splat.ply` | 약 55분 |
| 3 | `3_merge_two_projects.py` | 파이프라인 merge 로 구간 변환·크기 구하기 | `corridor_merge2\merged`, `upload` | 몇 분 |
| 4 | `4_align_corridor1.py` | 복도 1 회전·바닥·이음부 보정 변환 구하기 | `corridor_merge2\upload_final\align_c1.json` | 1분 안 |
| 5 | `5_partition_merge.py` | **최종 합치기** (원본 splat.ply, 가까운 쪽만) | `corridor_merge2\upload_raw2` | 1분 안 |

확인: `render_views.py <ply> views_example.json out.png` — LichtFeld 로 지정한 시점을 렌더.

## 입력
- `corridor_fold1_check`: 복도 1 의 첫 2차 정합 결과 (접힘 판정을 받은 모델을 따로 학습한 프로젝트)
- `corridor_test`: 원래 프로젝트 (복도 1 의 매칭 DB `db.db`, 복도 2 전체). 복도 2 는 `--until fill` 까지 끝난 상태

경로는 [paths.py](paths.py) — 기본은 `%USERPROFILE%\IndoorGS_projects`, `C:\tools\...`.
환경 변수 `INDOORGS_PROJECTS`, `COLMAP_EXE`, `LICHTFELD_EXE` 로 바꿈.

## 주의
- 모든 스크립트는 원본을 읽기만 하고, 결과 폴더가 이미 있으면 멈춤.
- 문턱과 좌표는 **이 건물·이 촬영 전용**: 어긋남 0.6 m, 회전 4.9도, 벽을 찾는 창, 걸어 다닌 공간 상자.
  다른 장소에서는 위에서 본 그림으로 다시 재야 함.
- 3·4 가 만드는 PLY(`upload`, `upload_final`)는 정리·자르기 때문에 벽이 상함. 최종은 5 의 결과만.
- `2_setup_retrain.py` 는 Windows 정션을 씀.

## 확인한 범위
정리한 스크립트로 다시 실행해 처음 결과와 비교한 것 (모두 바이트까지 같음):
1 의 `select`(고른 짝 목록)·`finalize`(모델), 3(merged·upload PLY), 4(upload_final PLY), 5(최종 PLY 3개).
`render_views.py` 는 최종 PLY 로 동작 확인. `iterate`(25분)와 2, 재학습은 다시 돌리지 않음.
