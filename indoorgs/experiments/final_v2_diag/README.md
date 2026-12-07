# final_v2 자동 합치기 실패 진단 (2026-12-07)

있는 결과만 모음 (다시 안 돌림). 원본: `C:\3DGS\final_v2` (merge 마지막 실행 12-07 05:02~05:16).
PLY·사진 원본은 뺐고 json·log·png 만 넣음.

## 결론

- **오류로 멈춘 것 없음.** merge 는 끝까지 감 (5개 구간 16,548,836개).
- **이음부 사진 맞춤 4방 모두 실패.** 그래서 방 4개 모두 `room_hint`(찍은 방 상자에 대충 놓기)만으로 놓여 있음.
- room_hint 는 4방 모두 `ambiguous: true`: 180° 반대 후보가 점수가 똑같아 방향을 못 고름 (문 정보 `door_bonus` 0, 도면에 방 문이 없음).

| 방 (찍은 방) | 이음부 맞춤 실패 이유 | 위에서 본 배치 (topdown_cameras.png) | 판정 |
|---|---|---|---|
| room3 (room8) | corridor12: A 에 붙은 B 사진 1장 (최소 6). 주 카메라 필터가 A 19장 뺌 | 카메라 76% 방 안, 시작·끝(S/E)이 복도 안 | 대체로 맞는 자리. 다만 S·E 가 3.7 m 떨어짐 (같은 문이면 0 이어야 함): 위치·회전이 조금 어긋났거나 축척이 틀림 |
| room4 (room11) | corridor12: 붙은 사진 0장 / room3: 이음부 사진 부족 (A 4, B 3) | S/E 가 남쪽 room20 안 (복도 아님) | **방향 틀림** (문이 복도 반대쪽을 봄. 180° 또는 90° 후보일 가능성) |
| room5 (room2) | corridor12: 붙은 사진 0장 / room3: 부족 (A 2, B 2) | S/E 가 room2 서쪽 벽 밖 (복도 아님) | **방향 틀림** (90° 틀린 듯) |
| room6 (room3+room4) | room5: 붙은 사진 0장 / corridor12: 9장 붙었지만 거부 (잔차 5.53 cm > 5, 퍼짐 0.48 m < 0.5, 시작 배치와 3.33 m 차이 > 3) | S 는 corr1_2 안 (맞음), E 는 room3 안 | 대체로 맞는 자리. E 는 다른 문(양문)으로 나간 것이면 정상일 수 있음 |

크기: 축척은 4방 모두 "카메라 높이 = 1.4 m" 가정에서 나옴 (`scale_from`). 실제 크기 단서는 없음
(merge 경고: "영상에서 크기 단서를 못 찾음"). 그래서 "크기 다름"은 확인 못 함. room3 의 S·E 3.7 m 차이는 축척 오차일 가능성도 있음.

## 이음부 맞춤이 안 되는 원인 (따로 해 본 실험 포함)

1. 복도 문들이 비슷하게 생겨 방 사진이 엉뚱한 문에 붙음 (room3 ends 실험: 21장 붙었지만 회전이 서로 140° 넘게 어긋남).
2. 방 모델 자체가 휨: room3 시작·끝 프레임이 복도 기준 약 4.5° 다름.
3. 기본 merge 는 A(복도) 사진을 "주 카메라"만 써서 c1_ 카메라 사진이 빠짐 (room3 A 19장 빠짐). room8 은 corr1_1 쪽이라 c1 사진이 필요함.
4. 첫 실행(04:47)은 "DB 에 없는 사진 (특징점 뽑기 실패)" 로 끝남 (두 카메라 섞인 사진). 두 번째 실행은 주 카메라 필터로 이건 피했지만 사진이 모자람.

room3 ends 실험 기록: `logs/ends_room3_experiment.log`, `seam_work/room3__corridor12_ends/` (seam_register.py 고친 코드, 아직 커밋 안 함).

## 파일

- `layout_rooms.json`: merged/layout.json 의 room3~6 `source`, `room_hint` (yaw_deg, fit, scale, ambiguous, candidates ...), `seam_image_align` 전체, `manual`, `matrix_4x4`.
  - `manual` 은 4방 모두 없음 (null). `room_hint` 에 `reason` 칸은 없음 (null).
  - `seam_image_align` 은 사진이 6장 미만이라 맞춤 전에 멈춰서 `inliers`·`resid_cm`·`vs_start` 칸이 없음. room6→corridor12 만 맞춤까지 가서 `seam_work/room6__corridor12/result.json` 에 값이 있음 (inliers 9, spread 0.48 m, scale 0.688).
- `logs/project_merge.log`: merge 로그 전체 (두 번 실행). `logs/merge_room_lines_last_run.log`: 마지막 실행에서 방·"찍은 방"·"이음부 사진" 줄만. "배치가 없는 구간" 줄은 로그에 없음 (모든 방이 room_hint 로 배치됨).
- `logs/run_merge_stdout.log`: merge 콘솔 출력.
- `seam_work/<쌍>/result.json`, `colmap_tail20.log`: 이음부 작업 폴더별 결과와 COLMAP 로그 마지막 20줄.
  요청한 `merged\seam_register\` 폴더는 없음. 실제 폴더 이름은 `merged\seam_work\`.
- `topdown_cameras.png`: 도면 + corridor12 카메라(회색) + 방별 카메라(색). 네모 S/E = 영상 처음·끝 5% 프레임 평균 (복도의 문 앞이어야 함). 숫자는 `placement_check.json`.
- `topdown_splats_final_v2.png`: 합친 스플랫을 위에서 본 그림 (이전에 만든 것).
- `train_summary.json` + `logs/roomN_{register,diagnose,train}.log`: 방별 학습 결과.
- `plan.json`: 도면 (방 문 정보 없음, 복도 문 5개만).

## 방별 학습 결과 (lichtfeld default, 80,000 반복, 300만 개)

| 방 | 가져온 사진 | diagnose 로 뺀 장수 | PSNR | SSIM | 반투명 |
|---|---|---|---|---|---|
| room3 | 1342 | 16 | 33.41 | 0.949 | 85.7% |
| room4 | 992 | 8 | 34.17 | 0.948 | 85.9% |
| room5 | 1399 | 12 | 33.28 | 0.939 | 85.4% |
| room6 | 1358 | 12 | 30.82 | 0.941 | 77.9% |
