# IndoorGS 계약 (설계 0단계)

영어판: [CONTRACT_EN.md](CONTRACT_EN.md)

여러 에이전트가 동시에 작업하기 전에 고정하는 약속이다. 여기 적힌 **폴더 구조, 파일 형식, 함수 모양**만 지키면 모듈끼리 서로의 코드를 몰라도 된다. 바꿔야 하면 이 문서를 먼저 고치고 모든 작업자에게 알린다. 전체 소개는 [README.md](README.md), 설계와 측정은 [docs/TECH_REPORT.md](docs/TECH_REPORT.md).

## 1. 코드 위치

이 문서가 가리키는 `experiments/`·`tools/` 경로는 연구 노트라 공개 저장소에는 없음.

```
indoorgs/                      패키지 루트 (공개본에서는 저장소 루트)
  pyproject.toml
  CONTRACT.md                  이 문서
  src/indoorgs/
    config.py                  project.yaml 읽기·검사          (공통)
    project.py                 프로젝트·구간 경로              (공통)
    schemas.py                 plan.json · path.json · priors.json · diagnose.json 형식  (공통)
    pathing.py                 동선 → 프레임별 위치 (구현됨)    (B)
    scope.py                   구간 촬영 범위 (scope.json · project.yaml rooms, 자동 = 카메라 방)  (공통)
    realign.py                 이 구간만 다시 맞추기 (register 완료 표시로 짝 검증·2차부터, GUI 12-02)  (D)
    stages/base.py             Stage 규격, 실행 순서            (공통)
    stages/extract.py          (A)    stages/register.py    (A)    stages/diagnose.py   (A)
    stages/prior.py            (B)    stages/train.py       (A)
    stages/fill.py             (C)    stages/merge.py       (C)    stages/report.py     (D)
    colmap/external_poses.py   바깥 자세 읽기 (LingBot-Map 2.0 출력, poses.json)   colmap/pose_compare.py  자세 출처 비교 (A, 12-02 실험용)
    colmap/excursion.py        갔다가 돌아오는 자세 구간 찾기·바깥 자세 고치기 (A, 12-04, register external·recover·diagnose)
    colmap/seam_register.py    합치기 이음부 사진 맞춤 (C, 12-04, merge.seam_image_align)
    colmap/period_repair.py    한 주기 밀린 덩어리 되돌리기 (A, 12-18, register.period_repair, 기본 끔)
    lingbot.py                 LingBot-Map 2.0 찾기·점검·실행 명령 (A, 12-04, poses 단계·check·init·GUI)   stages/poses.py  (A)
    depth_cues.py              LingBot 깊이 -> 모델 좌표 점·바닥/천장 면·깊이 초기 점 (A, 12-05, register depth_step·walls depth_seed)
    colmap/import_model.py     예전 정합 가져오기 (sections[].import_model -> data/, register mode import, 12-05)
    placement.py               layout_v4 y-down -> z-up·예전 건물 -> 도면(찍은 방 중심), 방 힌트 배치 (merge, 12-05)
    coverage.py                덮임 지도: 면 칸마다 본 사진·시점 칸 수, 추가 사진의 새 덮임 (A, 12-05, experiments/coverage/new_views.py)
    trainers/base.py, brush.py, lichtfeld.py                 (A)
    space/                     박스 편집·도면 불러오기          (B, 새로 만듦)
    gui/                       로컬 웹 UI                      (D, 새로 만듦)
    cli.py                     indoorgs init / status / run     (A)
  tests/
  examples/demo/               형식 예시 (영상 없음)
```

괄호는 담당: **A 코어·CLI, B 공간 도구, C 보강·합치기, D GUI**. 공통 파일은 바꾸기 전에 이 문서부터 고친다.

## 2. 프로젝트 폴더 (사용자 데이터)

```
<project>/
  project.yaml
  floorplan/plan.json          공간 (방·문). 없으면 공간 기능 꺼짐
  floorplan/plan.png           도면 이미지 (선택)
  sections/<name>/
    path.json                  동선 (선택. 예전 정합 가져오기·mode external 이면 없어도 됨 = 길 없이 진행)
    manual_offset.json         손 위치 (선택, GUI "위치 손보기", merge 가 자동 맞춤 앞에 곱함)
    scope.json                 촬영 범위 (선택, GUI 가 씀): 이 영상이 찍은 방
    frames/  frames/done.json  extract
    colmap/priors.json         prior
    colmap/db.db  colmap/sparse/<n>/   register
    colmap/sparse_pass1/ db_verified.db sparse_aligned/0   register (위치 제약 + pair_verify 일 때: 1차, 짝 지운 DB 사본, 제약에 맞춘 모델)
    colmap/sparse_floor/0      register (도면 크기가 추정일 때: 맞춘 모델의 바닥을 z = 0 으로)
    colmap/db_refine.db refine/ sparse_refined/0   register (재방문 보정: 다시 고른 짝 DB 사본, 반복 중간 결과, 보정 모델)
    colmap/db_recover.db recover/ sparse_recovered/0   register (앞뒤 프레임 재정합: 대상 짝만 앞뒤·가까운 곳으로 줄인 DB 사본, in·r<k>_reg·r<k>_acc·r<k>_tri·ba, 결과 모델)
    colmap/sparse_period_fix/{init,0}   register (register.period_repair: 되돌린 자세·점 없는 init, point_triangulator 결과. 매번 다시)
    colmap/external_pairs.txt db_external.db external/   register (mode external: 바깥 자세 짝 후보, 짝 정리한 DB 사본, init·tri·kept·ba*·external.json)
    external/                  (선택, 사용자) mode external 의 바깥 자세 기본 위치 (LingBot-Map 2.0 출력 폴더 또는 poses.json). 있으면 poses 단계 안 돎
    external/lingbot/          poses (mode external + 위 둘 다 없을 때 LingBot 자동 실행 출력, 완료 표시 indoorgs_poses.json. 다시 돌리면 lingbot_prev_<시각>, 끊긴 것 lingbot_failed_<시각>)
    external/lingbot/indoorgs_depth.npz   poses (register.lingbot_depth: k 장마다 깊이·신뢰도 float16 간추림)
    colmap/depth_points.npz depth_planes.json   register (register.lingbot_depth: 모델 좌표 깊이 점, 바닥·천장 = register.json depth_planes)
    data/images  data/sparse/0         register (왜곡 보정 사진, 학습 입력)
    diagnose.json  data_clean/         diagnose
    walls/planes.json  data_seed/      walls (도면 좌표일 때만: 면 다시 맞추기 + 초기 점 심기)
    train/<trainer>_<preset>/splat.ply  eval.json  stats.json   train
    train/<trainer>_<preset>/splat_walls.ply  walls.json      snap (벽에 붙이기, 원본 splat.ply 는 그대로)
    train/<trainer>_<preset>/splat_clean.ply  clean.json  removed_clean.ply   cleanup (학습 후 정리, 모든 구간)
    train/<trainer>_<preset>/splat_repaired.ply  repair.json  repair (면 메우기)
    fill/holes_backdrop.ply            fill
    train/<trainer>_<preset>/finetune/splat_ft.ply  finetune.json  eval.json  stats.json  train_log.txt   finetune (후처리 뒤 짧은 재학습, Brush)
  merged/building.ply  merged/layout.json   merge
  merged/seam_work/<B>__<A>/   merge 이음부 사진 맞춤 임시 (img_a·img_b·img_all 사진 링크, db.db, pairs.txt, init·tri·reg<k>·ba<k>, colmap.log, result.json)
  report.html                               report
  logs/<section>_<stage>.log
```

- 경로는 영문 권장. 한글 경로는 OpenCV `imwrite`/`imread`, COLMAP에서 조용히 실패한 적이 있다. 사진 읽기·쓰기는 `cv2.imdecode`/`imencode`로.
- 원본(영상, 이전 단계 결과)은 지우거나 덮어쓰지 않는다. 다시 돌리면 `train/brush_default_2`처럼 새 폴더.
  - `indoorgs run <proj> --rerun <단계>`(`run_all(rerun=)`)로만 다시 돈다. train 은 최신 폴더가 끝났으면 `_2`, `_3`… 새 폴더,
    다른 단계는 이전 결과(`Stage.prev_targets`)를 `<이름>_prev_<시각>`으로 옮긴 뒤 다시.
  - fill·finetune·merge·report 는 `SectionPaths.latest_train_run(trainer, preset)` = splat.ply 가 있는 가장 큰 번호 폴더를 쓴다.
  - 취소: `run_all(cancel=threading.Event)` 단계 사이에서 멈추고 `runner.run` 중인 외부 프로그램을 끝냄 (GUI `POST /api/run/cancel`).
  - 이 구간만 다시 맞추기·손 위치 (12-02): 4절 "사람이 고치기", 3절 "merge 손 위치".
  - 만들기 전 확인 (12-01): GUI `GET /api/run/plan?section=&until=` = `gui.workspace.run_plan` -> `{"sections": [{"section", "stages": [{"stage", "label",
    "again", "minutes": [lo, hi]}], "minutes", "text"}], "minutes", "long", "text"}`. 단계 = `stages.base.status` 의 todo, `again` = 그 단계 기록
    (`logs/<구간>_<단계>.log`)이 있는데 안 끝남 = 처음부터 다시 (정합은 이어 하지 않음). 시간은 `STAGE_MINUTES` 대략값. 만들기 버튼은 이 글로 confirm 뒤 시작.
  - `runner.run(timeout=초)`: 출력이 계속 나와도 시간이 지나면 프로세스를 자식까지 끝내고 code -9 (POSIX 새 프로세스 그룹 → killpg, Windows `taskkill /T /F`). 취소도 같은 방식.
- 실패한 단계의 출력 폴더는 `<이름>_failed_<시각>`으로 옆으로 치운다.

## 3. 좌표

- 단위 미터. 공간이 있으면 **도면 좌표**: x 오른쪽, y 위쪽(도면을 위에서 봄), z 위, 바닥 z = 0.
- COLMAP·학습기 좌표는 공간이 없으면 각자 좌표. merge가 구간별 4x4 변환을 `merged/layout.json`에 적는다.
- merge 이음부 맞춤 (12-01, `seams.py`, 도면 좌표 구간, 구간 순서대로, plan_align 뒤): `merge.level_floor`(기본 켬) 스플랫 바닥 평면 -> 그 자리 도면
  floor_z 수평면 (기울기 ≤ 3도, 높이 ≤ 0.3 m, 아니면 안 함), `merge.seam_align`(기본 켬) 주된 벽 방향 -> 가장 가까운 도면 벽 방향 (≤ `seam_max_yaw`, 기본 2도),
  둘째 구간부터 앞 구간들과 겹치는 벽 단면(바닥 + 0.4~1.9 m) 2 cm 점유 그림 상호상관으로 수평 이동 (≤ `seam_max_shift`, 기본 0.5 m, 벽 방향 축마다 봉우리가
  뚜렷할 때만, 탐색 끝 봉우리는 안 믿음, 회전이 한도를 넘었으면 안 함). 그 뒤 문 ICP(`merge.door_icp`)는 결과에서 **수평 회전·수평 이동만** 씀.
  `layout.json sections.<구간>`: `level` `{"applied", "cells", "tilt_deg", "dz_m", "rms_m", "one_line", "reason"}`, `seam` `{"yaw": {"applied", "wall_deg",
  "plan_deg", "yaw_deg", "pivot", "reason"}, "shift": {"applied", "shift_m", "shift_uv", "ratio_uv", "used_uv", "at_limit_uv", "near_5cm", "reason"}}`,
  `seam_correction_4x4`, ICP 면 `icp_planar`, `icp_dropped_z_m`. source 에 `+seam`·`+icp`.
- 예전 배치 입력 (12-05, `placement.py`): 사용자가 둔 `merged/layout.json` 이 layout_v4 형식(tools/layout_v4.json + `section_keys`)이면
  행렬 = 모델 -> 예전 건물 좌표(Brush y-down, 바닥 y = 0, 위 = -y, 1 = 1 m, `_convention` 또는 최상위 `up_axis` "-y"|"y"|"z").
  `merge.layout_axes` auto(도면 있을 때만)·z_up 이면 AX = [x=X, y=Z, z=-Y] (행렬식 +1) 를 앞에 곱하고, 예전 건물 -> 도면 G 를
  최상위 `to_plan_4x4` 또는 `to_plan: {yaw_deg, shift: [x, y(, z)], scale}` 로, 없고 `merge.layout_to_plan: auto` 면 찍은 방(scope.json·project.yaml
  rooms, 수동만)이 있는 layout 구간마다 카메라 중심 평균(AX M_v4 로 옮긴 것) -> 방 바닥 넓이 중심으로 2D 회전·이동 (방 2개 이상, 1개면 이동만,
  축척 1, 3개 이상이면 잔차 > max(2.5 x 중앙, 1 m) 인 하나 빼고 다시, 높이 = 방 floor_z 평균). 시작 배치 M = G AX M_v4.
  `layout.json layout_input`: `{"format", "up_axis", "axes_mode", "axes_applied", "axes_note"?, "to_plan": {"how": given|rooms|rooms_shift_only|none,
  "applied", "n", "yaw_deg", "scale", "shift", "resid_m": {구간: m}, "dropped", "rms_m", "matrix_4x4", "reason"?}}`. 도면 없는 프로젝트는 auto 면 예전 그대로(y-down).
  이어서 이음부 사진 맞춤이 앞 구간(복도 등)에 붙여 다듬음 (시작 배치 3 m·20° 안이면). project.yaml 구간 순서 = 복도 먼저.
  merge 가 쓰는 layout.json (IndoorGS 형식) 의 layout.json 출처 구간에 `input_matrix_4x4` (손 위치·자동 맞춤 전 시작 배치) 를 남기고, 다음 merge 는
  그것을 시작 배치로 읽음 (손 위치를 두 번 곱하지 않음, 없으면 예전처럼 matrix_4x4). `matrix_4x4` 가 merge 가 쓴 값(`written_sha1.matrix`)과 다르면 고친 `matrix_4x4` 가 시작 배치(실제 축척 배율은 뺌)이고 `input_matrix_4x4` 는 무시.
  다시 읽는 것 (12-20): `"source": "manual…"` (손으로 놓음, 다시 `manual` 로 씀), `source` 없는 항목(사용자가 씀), layout_v4 표, 이전 merge 의 `layout.json…` 항목. source 가 `auto_`·`room_hint`·`floorplan`·`single` 로 시작하는 항목은 다른 구간이 손으로 놓여 있어도 늘 다시 구함 (12-20 전엔 manual 하나가 모든 항목을 `layout.json` 으로 굳혔음).
  merge 가 항목마다 더 씀 (읽을 때는 모두 없어도 됨): `model_identity` (구간 data_clean, 없으면 data 의 sparse/0 `walls.model_identity`), `written_sha1` `{"entry", "matrix"}` (source·pin·matrix_4x4·input_matrix_4x4 / matrix_4x4 의 해시, 숫자는 1e-6 반올림), 손 배치면 `pinned` (항목에 `"pin": false` 가 없으면 true).
  `model_identity` 가 지금 모델과 다르면: `layout.json…`·사용자 항목은 버리고 자동으로 다시 놓음 (notes); `manual` 항목은 사용자가 확인할 때까지 merge 실패 (항목을 아무거나 고침, 예: `source` 를 다시 `manual` 로, 또는 `model_identity` 삭제). 이 필드가 없는 항목(이전 merge)은 예전대로 읽음.
  merge 가 쓴 뒤 고친 항목(`written_sha1.entry` 다름)이 있으면 merge 가 안 끝난 것 (`Merge._inputs_changed` "merged/layout.json edited by hand") -> 다음 실행에서 merge·link·joint 가 다시 돔.
  고정(손 배치) 구간: 이음부 사진 맞춤 안 함 (`seam_image_align.reason` "placed by hand"), link 도 시작 배치 그대로 둠 (`sfm_link.SectionInput.pinned`, init_align `pinned`, link.json `sections.<s>.pinned`, `link/building` 의 그 구간 이미지도 시작 자세로); 다른 구간의 기준으로는 쓰임. `"pin": false` 면 다른 layout.json 항목처럼 다듬음.
- 방 힌트 배치 (12-05, `merge.room_hint` 기본 켬, `placement.room_hint`): 도면 좌표 아님 + layout.json 에도 없는 구간이 찍은 방(수동)을 고르면
  짐벌 수평(`pair_verify.level_rotation`) -> 카메라 높이(`scale_cue.measure_floor`, `register.route_free_camera_height` 1.4 m)로 축척, 바닥 = 방 floor_z
  -> 벽 띠(바닥 + 0.4~1.9 m) 점 수평 주 방향(1°·0.1° 히스토그램 뾰족함)을 방 가장 긴 변 방향에 맞춘 4방향마다 카메라 평균 = 방 중심에서 시작해
  점 -> 방 벽 선분 이동만 다듬기 -> 점수 = 벽 0.15 m 안 점 비율 - 방 밖 카메라 비율 + 0.15 x exp(-문까지 m) (영상 처음·끝 5% 카메라 평균이 방 문 근처).
  못 재면 1 단위 = 1 m. `layout.json sections.<구간>`: source `room_hint`, `room_hint` `{"applied", "rooms", "level", "scale_from", "scale", "wall_points",
  "model_wall_deg", "room_edge_deg", "yaw_deg", "fit", "cameras_outside", "ambiguous" (2등 점수가 0.05 안), "candidates": [{yaw_deg, fit, cameras_outside,
  door_bonus, score, shift}], "register_mode"}`. 그 뒤 이음부 사진 맞춤. 찍은 방이 없으면 예전처럼 "배치가 없는 구간" 실패.
  scope.json 이 building.ply 보다 새것이면 merge 가 안 끝난 것 (손 위치와 같음).
- 도면 없는 자동 배치 (12-15, `merge.auto_place` 기본 켬, `colmap/auto_place.py`): plan.json 이 없으면 layout.json 에서 읽지 않은 구간마다 (12-20: 손으로 놓은 구간이 있어도; 그 구간은 붙일 기준이 됨, `auto_place.place(placed=, anchor=)`; 자기 `auto_frame` 은 프로젝트 첫 구간만 = 손 배치의 기준 좌표)
  수평(`pair_verify.level_rotation`) + 카메라 높이 축척(`scale_cue.measure_floor`, `register.route_free_camera_height`; 바닥이 안 보이면 연속 카메라
  간격 = 0.08 m 로 대충) + 바닥 z = 0 + 카메라 중앙 x = y = 0 (`section_frame`). 같은 모델로 만든 walls.detect `planes.json` `frame` 이 있으면 그것을 씀 (12-17, `auto_place.walls_frame`: 검출 바닥 평면에 다시 맞춘 축척, 이전엔 14~17% 작았음). 구간이 하나여도 적용 (source `auto_frame`, 모델이 없으면 `single`).
  둘째 구간부터 project.yaml 순서로, 이미 놓인 구간(최근 것부터)에 이음부 사진 맞춤 "ends" 방식(`seam_register.Opts(select="ends")`: 시작 배치를 안 믿음,
  각 영상의 처음·끝 15% 에서 1/3 씩 + 고르게, `merge.auto_place_images` 장, A x B 짝 전부, 시작 배치와 비교 없음, 카메라 퍼짐 하한 0.25 m) -> M = M_ref S
  (source `auto_images`, 이 구간은 뒤 이음부 사진 맞춤을 건너뜀). 아무 데도 못 붙으면 다른 구간 옆(x 방향 2 m 띄움)에 두고 source `auto_beside` + `warning`
  (layout.json notes, report). 작업 폴더 `merged/auto_place/<B>__<A>/`. `layout.json sections.<구간>`: `frame` `{"images", "scale_from", "scale",
  "cam_height_model"?}`, `ref`, `seam` (align_pair 기록), `tried`.
  도면 없이 `auto_beside` 구간을 손으로 고치기 (GUI "Adjust position in the building" 은 도면이 있어야 나옴): `merged/layout.json` 의 그 구간 `matrix_4x4`
  (구간 -> 건물, 4x4, z 위; 마지막 열이 x, y, z 이동; 고친 matrix_4x4 가 `input_matrix_4x4` 보다 먼저) 를 고치고 `"source": "manual"` 로 바꾼 뒤
  `indoorgs run <project>` (12-20: merge 가 수정을 알아챔; `--rerun merge` 도 됨; link 와 뒤 단계는 그 뒤에 다시 돔). 그 구간은 그 자리에 그대로 둠 (이음부 사진·link 가 안 움직임): 정확히 놓거나, 대충 놓고 다듬게 하려면 항목에 `"pin": false` (3 m·20° 안이면 이음부 사진 맞춤이 다듬음).
  배치가 없는 구간은 원인과 고칠 방법을 말하며 실패 (`merge.unplaced_reason`); 실패한 merge 는 이전 building.ply 를 되돌려 놓음 (`base.restore_prev`).
- merge 손 위치 (12-02, GUI "Adjust position in the building", 도면이 있을 때만 나옴): `sections/<구간>/manual_offset.json` `{"version": 1, "dx", "dy", "yaw_deg", "pivot": [x, y]}`
  (도면 좌표, GUI 가 0.1 m·1° 로 반올림해 씀) 이 있으면 구간 변환(plan_align·layout.json) **뒤**, 바닥 수평·이음부 맞춤 **앞**에
  x' = R(yaw)(x - pivot) + pivot + (dx, dy) 를 곱함 (`merge.manual_matrix`). 모두 0 이면 안 곱함. `layout.json sections.<구간>.manual`, source 에 `+manual`.
  manual_offset.json 이 building.ply 보다 새것이면 merge 가 안 끝난 것(`Merge.is_done`), 다시 돌 때 이전 building.ply 는 `building_prev_<시각>.ply`.
- merge 이음부 사진 맞춤 (12-04, `merge.seam_image_align` 기본 켬, `colmap/seam_register.py`, `tools.colmap` 필요): 손 위치까지 곱한 **시작 배치**에서
  카메라가 `seam_image_dist`(3 m) 안에 앞 구간과 가까운(또는 같은 도면 문 근처에 둘 다 있는) 뒤 구간 B 는, 가까운 카메라가 많은 앞 구간 A 부터 두 개까지:
  이음부 사진(25 cm x 8방향 칸마다 하나, 구간당 `seam_image_max` 40장)을 `merged/seam_work/<B>__<A>/` 로 복사 → 구간마다 `feature_extractor`
  (`--ImageReader.single_camera 1`, 카메라 값은 구간 모델 값 + prior_focal_length 1 로 DB 수정) → `matches_importer`(A x B, A x A, B x B) →
  A 자세 고정 모델 → `point_triangulator` → `image_registrator` (붙은 B 까지 삼각측량하며 3번까지) → `bundle_adjuster`·`point_triangulator`·`bundle_adjuster`
  (내부 값 고정) → 조정 모델에서 A 쪽·B 쪽 원래 자세로 각각 닮음 변환 → S = T_A T_B^-1 (B 모델 → A 모델). B 쪽 inlier ≥ `seam_image_min`(6)·비율 ≥ 0.5,
  두 쪽 자세 잔차 RMS ≤ `seam_image_max_resid`(5 cm), 카메라 퍼짐 ≥ 0.5 m, 시작 배치와 이음부 차이 ≤ `seam_image_max_change`(3 m)·20도·축척 1.4배 일 때만
  **M_B = M_A S** (A 최종 배치에 이음). 되면 B 는 plan_align·바닥 수평·벽 방향·이음부 이동·문 ICP 를 안 함 (`seam.skipped`, `icp` 에 이유).
  안 되면 예전 방식. 같은 입력(두 모델 images.bin, 고른 사진, 설정)이면 `seam_work/<B>__<A>/result.json` 을 다시 씀. 구간 출력은 읽기만.
  `layout.json sections.<B>.seam_image_align`: `{"applied", "ref", "how", "images_a", "images_b", "pairs", "points_a", "registered_rounds", "registered_b",
  "inliers", "inlier_frac", "resid_cm": {"rms", "median", "max"}, "resid_deg", "spread_m", "a_side", "b_side", "direct", "scale_b_to_a", "outliers",
  "b_to_a_4x4", "vs_start": {"shift_m", "dz_m", "rot_deg", "yaw_deg", "scale_ratio"}, "seconds", "cached", "reason", "tried"}`. source 에 `+seamimg`.
- merge 나누기 (`merge.split` = `trajectory` 기본 | `off`, 구간 둘 이상, 12-01): 배치를 곱한 뒤 스플랫마다 정합 카메라 중심(data_clean, 없으면 data)이
  수평으로 가장 가까운 구간 것만 남김. 가장 가까운 구간과 거리 차이 `split_band`(0.5 m) 안이면 그 자리를 본 시점(수평 4 m, 시야 ±45도, 25 cm x 45도 칸마다
  하나) 수가 많은 구간, 같으면 가까운 쪽. `split_bias` `{구간: m}` 을 그 구간 거리에 더함. 정합 모델 없는 구간은 다 남기고 주인이 안 됨.
  `layout.json sections.<구간>.split`: `{"applied", "kept", "dropped", "cameras", "bias_m", "band_m", "seam_points", "seam_by_views"}`, `count` = 남긴 수.
- merge 방 자르기 (예전 방식, `merge.crop_to_scope` **12-01 부터 기본 끔**·`crop_margin` 0.3·`crop_door` 1.0, 도면 좌표 구간이 둘 이상일 때만): 구간 변환을 곱한 뒤
  촬영 범위 방(수동 > walls/planes.json 자동 rooms > 카메라) 바닥 + margin 밖 스플랫을 뺌, 범위 방 문 중심 수평 문 폭/2 + crop_door 안은 남김, 높이는 안 봄.
  켜면 자른 뒤 나누기. `layout.json sections.<구간>.crop`: `{"applied", "rooms", "rooms_source", "doors_kept", "margin_m", "door_m", "kept", "dropped"}`, `notes` 에 한 줄.
- 실제 크기 (`merge.scale_correction`, 11-29): plan.json `source.scale` 이 추정이고 `scale.auto` 면 구간별 `register.json scale_cue.cue.k` x 구간 변환 축척
  (plan_align·ICP) = 도면/실제를 도면 추정 사전(`rel_sigma`)과 log 역분산 가중으로 합쳐(`colmap/scale_cue.combine`, 2.5σ 넘게 어긋나면 사전 버림)
  모든 구간 변환 앞에 원점 기준 `factor` = 1/k 배 (자르기 뒤, 바닥 z = 0 그대로). `layout.json scale`: `{"applied", "factor", "k", "rel_sigma",
  "prior_dropped", "used", "k_cues", "plan_scale", "sections": {<구간>: {"used", "k_model", "section_scale", "k_plan", ...}}, "message", "reason", "warn"}`.
  실측 도면이면 `applied: false`, 카메라 높이로 15% 넘게 다르면 `warn`.
- 줄자 실측 (12-04 N5, `scale.known_length`, `colmap/known_length.py`): 있으면 **가장 먼저**, 도면 출처·`scale.auto` 와 무관하게 그것만으로 크기.
  항목마다 보정 전 재구성 길이 (복도 폭 = 그 자리를 사이에 둔 마주 보는 맞춘 벽 쌍, 천장 높이 = 맞춘 바닥-천장 면, 면은 planes.json
  source `fit`·`fit_scaled` x 구간 배치; `points`·`model_m` = building.ply 에서 잰 값 / `building_factor`) / 실측 = k_i, k = exp(평균 log k_i).
  `layout.json scale`: `{"applied": true, "source": "known_length", "factor", "k", "message", "known_length": {"items": [{항목 + "model_m", "how",
  "k", "after_m", "resid_m", "resid_pct", "error"?, "warn"?}], "used", "max_resid_pct"}}`. 하나도 못 재면 예전 방식 + `known_warn`.
- 구간끼리 크기 일치 (12-04 N5, 늘): 최종 배치 맞춘 면으로 구간마다 천장 높이, 이름에 corr·복도·hall 이 든 구간은 복도 폭 (카메라 중앙 자리).
  `layout.json scale.consistency`: `{"ceiling_height": {구간: m}, "corridor_width": {..}, "spread_pct", "tol_pct", "warn" | null, "message"?}`.
  가장 큰 / 가장 작은 - 1 > `scale.consistency_tol`(0.02) 이면 `warn` (notes·보고서에 빨간 글씨).

## 4. 파일 형식

모든 JSON은 UTF-8, 최상위에 `"version": 1`.

### project.yaml

[`examples/demo/project.yaml`](examples/demo/project.yaml) 참고. 필드와 기본값은 `config.py`의 데이터클래스가 기준이다.
여러 구간 프로젝트 예시는 [`examples/first_run/project.yaml`](examples/first_run/project.yaml).
`scale: {auto: true, camera_height_sigma: 0.12, min_floor_points: 150}` (11-29): 도면 크기가 추정일 때 영상(카메라 높이)으로 최종 크기 고침.
12-04 (N1·N5): `scale.known_length: []` (줄자 실측 `{kind: corridor_width|ceiling_height|door_height|points, value_m, section?, where?, model_m?,
building_factor?}`, 비면 예전 그대로), `scale.consistency_tol: 0.02`, `train.eval_list: null` (`"auto"` | 이름 목록 | 목록 파일),
`walls.vr_seethrough: true`, `walls.vr_band: 0.05`.
12-16: `train.exposure: false`, `train.sor: false` (`sor_k: 5`, `sor_beta: 1.3`), `train.flat_seed: true`(기본 켬) (`flat_seed_opacity: null` = 도면 면 0.9 / 검출 면 0.6, 12-17),
`joint.exposure: false`. 12-16: `walls.detect: "auto"`(기본, 도면이 없거나 도면 좌표가 아닌 구간은 모델에서 벽·바닥·천장을 찾아
(`walls/detect.py`) planes.json·data_seed·비침 % 를 도면 구간처럼 만듦. snap·repair·fill walls 는 도면 구간만). 하나라도 켜면 `sections/<s>/data_prep/` (images + sparse/0 + 선택 init.ply + `prep.json`
`{version, source, options, source_model, resized?: {camera id: [w, h]}, exposure?: {applied, mode, observations, points, images, corrected, clipped, stops, gains},
sor?: {k, beta, tracked, removed}, flat_seed?: {points, seeds, spacing, thin, opacity}}`) 에서 학습, stats.json `prep` (gains 뺀 요약).
joint.exposure 는 `joint/data_raw` → `joint/data` (같은 prep.json, 긴 변 joint.width 로 줄여 씀: cameras·2D 점도 같은 비율), joint.json `prep`.
12-17: `train.exposure_mode` / `joint.exposure_mode`: `luma` (기본, 사진당 이득 1개) | `rgb` (채널별). prep.json version 2.
`register` 12-01 추가 (실제 영상 복도 1·2 고침): `verify_unknown: loose`, `verify_loose_gap: 12`, `verify_unknown_max_m: 0`, `refine_revisits: true`, `refine_max_offset_m: 0.6`,
`refine_epi_keep_px: 8`, `refine_schedule: [80, 40, 20, 10, 4]`, `fold_retries: null`(자동, 예전 2), `fold_far_sigma: 3`.
`diagnose: {revisit_check: true, revisit_min_gap: 30, revisit_warn_px: 5, revisit_warn_m: 0.08}` (새 항목, `DiagnoseCfg`).
12-03 (복도 1 학습 사진 약 820/1,100 고침, `experiments/real_fixes/RESULTS_recover.md`): `register.recover_neighbors: true`, `recover_max_gap: 12`,
`recover_extrap: 3`, `recover_pos_tol_m: 0.3`, `recover_rot_tol_deg: 10`, `recover_window: 10`, `recover_near_m: 1.5`, `recover_rounds: 2`;
`diagnose.exclude_by_position: auto` (동선·도면 거리로는 register 가 접힘으로 판정했을 때만 뺌, true = 늘 뺌 = 예전, false = 안 뺌); **`train.eval_split` 기본 false** (예전 true. 최종 학습은 사진 전부,
PSNR 잴 때만 true).
12-04 LingBot 자동 실행 (`stages/poses.py`, `lingbot.py`): `tools.lingbot_python`·`lingbot_repo`·`lingbot_checkpoint`(가중치 폴더 또는 model_weights.pt)·`lingbot_config`(없으면 가중치 옆 config.json),
`register.lingbot_compile: null`(자동: Windows 끔 = `--no-compile`), `lingbot_args: []`, `lingbot_timeout_min: 180`. **기본 `register.mode` 는 그대로 `two_pass`** (CC BY-NC·검증 남음).
12-05 LingBot 깊이 (`depth_cues.py`, 모두 기본 끔): `register.lingbot_depth: false`, `lingbot_depth_stride: 4`, `depth_conf_q: 0.5`(프레임 안 신뢰도 분위수),
`depth_px_step: 4`, `depth_max_dist: 8.0`; `walls.depth_seed: false`, `depth_seed_cell: 0.10`, `depth_seed_min_sfm: 2`, `depth_seed_max_frac: 0.2`,
`depth_seed_plane_tol: 0.04`, `depth_seed_min_frames: 2`.
12-05 길 없이 진행: `sections[].import_model` (예전 정합 폴더, 있으면 video 는 비어도 됨, `{section}`, 상대 경로는 프로젝트 기준),
`register.route_free_camera_height: 1.4`, `merge.layout_axes: auto` (auto|z_up|keep), `merge.layout_to_plan: auto` (auto|off), `merge.room_hint: true`.

### poses: sections/<s>/external/lingbot/ (poses가 씀, register가 읽음)
`register.mode: external` 이고 `register.external_poses` 가 비었고 `sections/<s>/external/` 에 `manifest.json`·`poses.json` 이 없을 때만 돈다.
`<lingbot_python> <repo>/infer.py --checkpoint <가중치> --config <config.json> --images frames/ --output external/lingbot --no-depth [--no-compile] [lingbot_args]`
(`register.lingbot_depth` 면 `--no-depth` 를 빼고(LingBot `--depth` 기본 켬, BooleanOptionalAction) 끝난 뒤 `lingbot_depth_stride` 장마다(0, k, 2k, …, 마지막) depth [N,h,w,1]·
depth_conf [N,h,w] 를 float16 으로 `indoorgs_depth.npz` `{names, depth (M,h,w), conf (M,h,w), input_wh, image_wh, info (json: stride, order, depth_wh)}` 에 간추림.
원래 npz 는 그대로, 실패는 경고만. `settings.no_depth` 가 바뀌면 알림만)
(cwd = repo, runner.run: `lingbot_timeout_min`, `logs/<s>_poses_lingbot.log`, 취소 때 자식까지 끝냄). Windows 또는 그 python 에서 진짜 flashinfer 가 안 읽히면
`PYTHONPATH` 앞에 `experiments/lingbot/flashinfer_shim`. 추론은 내려받기를 안 함 (truststore 는 설치·가중치 받을 때만).
출력은 LingBot 형식 그대로(`manifest.json` + npz, `colmap/external_poses.py`). 끝나면 읽어 보고 입력 순서 = 사진 이름 순서(f_<순번>_… 자연 순서)인지 확인한 뒤 완료 표시
`indoorgs_poses.json`: `{version, source: "lingbot", frames, frames_fp (이름:크기 sha1), settings {weights, config, compile, args, no_depth}, poses, input_wh, seconds, license, adopted?}`.
끝났으면 건너뜀, 사진·설정이 바뀌었으면 알림만 (`--rerun poses`). 완료 표시 없이 남은 폴더는 complete + 이름 맞으면 그대로 받음(adopted), 아니면 `_failed_` 로.
register 의 바깥 자세 기본 경로 = `sections/<s>/external`(직접 둔 것) 없으면 이 폴더.

### frames/done.json (extract가 씀)

```json
{"version": 1, "video": "D:/capture/5.MP4", "fps": 23.976, "total_frames": 6488,
 "count": 1540, "args": {"min_diff": 4, "sharp_ratio": 0.8}}
```

프레임 파일명은 `f_<순번 5자리>_<원본 프레임 번호 6자리>.jpg`. 시간(초) = 원본 프레임 번호 / fps.

사진 폴더 (12-15, `sections[].images`, video 와 같이 쓰면 설정 오류): 파일 이름 순 jpg/jpeg/png 를 EXIF 방향대로 읽어 다시 jpg 로 저장
(`f_<순번>_<사진 번호 6자리>.jpg`), 가장 많은 크기와 다른 사진·못 읽는 사진은 뺌, max_frames 넘으면 이름 순으로 고르게.
`{"version": 1, "source": "images", "folder", "fps": 1.0, "total_frames": <쓸 수 있는 사진 수>, "count", "size": [w, h],
"left_out": {"unreadable", "other_size"}, "names": [...], "args": {"max_frames"}}`. `video`·`images` 의 상대 경로는 프로젝트 폴더 기준 (12-15).

최대 장수 (`extract.max_frames`, 기본 1100, 0 = 제한 없음 = 위 예시 그대로, 11-29): 영상을 두 번 읽음 (1번째 후보·프레임 간 움직임만, 2번째 고른 것만 저장, 순번은 이어짐).
`args.max_frames` 와 함께 `"candidates"`(후보 수), `"forced_candidates"`, `"forced"`(남긴 강제 수), `"thin"` 이 붙음:
`{"method": "time_motion_bins", "applied", "budget", "candidates", "kept", "forced_candidates", "forced_kept", "bins", "time_weight",
"gap_limit_s", "max_gap_s", "cand_max_gap_s", "filled", "removed", "over_budget", "motion", "read_seconds"}` (`applied: false` 면 앞 다섯 개와 `forced_kept` 만).
바꾼 max_frames 는 `--rerun extract` 로만 적용 (이전 frames 는 `frames_prev_<시각>`). 끝난 추출이 max_frames 보다 많으면 로그에 알림만.

### floorplan/plan.json (B가 씀)

```json
{"version": 1, "units": "m",
 "rooms": [
   {"id": "corridor1", "name": "복도 1", "box": {"center": [0, 0], "size": [30, 2.4], "yaw_deg": 0}, "floor_z": 0, "ceiling_z": 2.7},
   {"id": "r101", "floor": [[-1.2, 2], [-1.2, 9], [-6, 9], [-6, 2]], "floor_z": 0, "ceiling_z": 2.6}],
 "doors": [{"id": "r101_s", "rooms": ["corridor1", "r101"], "center": [-1.2, 3.97], "width": 1.0, "height": 2.1}],
 "source": {"kind": "boxes"}}
```

- 방은 `box`(중심·크기·회전) 또는 `floor`(바닥 다각형, 반시계) 중 하나. 읽을 때 `box`로 `floor`를 계산하고, `Room.box`에 박스 정보도 남겨 다시 쓸 때 `box`로 저장한다.
- `source.kind`: `boxes` | `dxf` | `svg` | `image`. 이미지면 `px_per_m`, 원근 보정 네 점(`corners`)·`size_m`을 함께 적는다.
- `source.scale` (선택, 11-29): 도면 크기를 실제로 쟀는지. `{"source": "measured" | "estimated" | "default", "basis", "rel_sigma", ...}`.
  사진에 실제 크기·px/m 을 안 주면 `space/plan_scale.py` 가 문·복도 폭으로 추정(`estimated`, `basis` `doors`·`corridors`, `rel_sigma`,
  `range`(배율 ±2σ: 실제 크기가 추정의 lo~hi 배), `n_doors`, `n_corridors`, `iters`, 네 점이면 `aspect` `focal`|`sides`), 못 찾으면 `default`. 그때 `size_m`·`px_per_m` 은 추정값.
  **없으면 실측으로 봄** (예전 도면·박스·DXF, 예전 그대로). 추정이면 register 가 바닥을 z = 0 으로 옮기고 merge 가 카메라 높이로 최종 크기를 고침 (아래 register.json `scale_cue`, layout.json `scale`).
- `source.image_align` (선택): 도면 배경(`plan.png`) 정렬 `{"px_per_m": 50, "origin_px": [x, y], "flip_y": true}`. `origin_px`는 도면 (0, 0)이 놓이는 이미지 픽셀, `flip_y`면 이미지 y 아래 = 도면 y 위. GUI가 읽고 씀. 불러온 원본 도면은 `floorplan/source/`에 보관.
- 편집·불러오기 API는 `indoorgs.space` (`SpaceModel`, `import_dxf/svg/image`).

### sections/<name>/path.json (B가 씀)

```json
{"version": 1, "camera_height": 1.4, "sigma_xy": 0.5, "sigma_z": 0.3,
 "stroke": [[0, 0], [10, 0], [10, 5]],
 "anchors": [{"t": 0.0, "point": [0, 0]}, {"t": 42.5, "point": [10, 0]}, {"t": 60.0, "s": 15.0}]}
```

- `stroke`: 브러시로 그린 선(걸은 순서). 없으면 고정점들을 직선으로 이은 것.
- `anchors`: 고정점. `point`(도면 좌표)는 선 위 가장 가까운 곳으로 붙고, `s`는 선 시작부터의 거리(m). `t`는 영상 시간(초).
  둘 다 있으면 `point` 를 쓰고 prior 경고(`priors_warnings.json`)에 한 줄 (11-29, 예전엔 오류). 둘 다 없으면(또는 null) 오류.
- 고정점 사이는 선을 따라 일정한 속도. 첫 고정점 전·마지막 뒤는 그 자리에 멈춘 것으로 본다. 멈춤은 같은 위치에 고정점 두 개.

### sections/<name>/scope.json (GUI 가 씀, 선택)

```json
{"version": 1, "rooms": ["corridor1"]}
```

- 이 구간 영상이 찍은 plan.json 방 id. 빈 목록·파일 없음 = 자동 (카메라가 들어 있는 방, `walls/planes.rooms_for_cameras`).
- `project.yaml` `sections[].rooms` 로도 적을 수 있음. 둘 다 적고 다르면 오류(`scope.ScopeError`), 덮어쓰기 규칙 없음.
- 도면에 없는 id 는 경고하고 뺌, 하나도 안 남으면 오류. 읽기·판정은 `indoorgs.scope` (`manual_rooms`, `resolve`).
- GUI `GET/PUT /api/sections/{name}/scope`. 쓰는 곳: walls(면 만들 방), merge(방 자르기, `merge.crop_to_scope` 켤 때만).

### 사람이 고치기 (12-02, GUI, `gui/workspace.fix_items`·`realign.py`)

- `GET /api/notices` 항목에 `fix` 가 붙으면 화면 아래 막대: `{"kind": "fold"|"revisit", "section", "range": "#a~#b", "first", "last", "t0", "t1",
  "path_changed"}` (접힘 = register.json 고른 2차 시도 `fold.segments` 앞 3개, 고른 시도가 접힘일 때 / 최상위 `fold` 가 있으면 그것.
  재방문 = diagnose.json `revisit.warn` 이면 `blocks[].b` 앞 2개, `other` = a). 시간 t = 프레임 이름의 원본 번호 / done.json fps
  (`from`·`to` 이름, 없으면 번호로 frames/ 에서 찾음). `path_changed` = path.json 이 register.json 보다 새것.
  `{"kind": "seam", "section", "reason"}` = layout.json `seam.shift` 를 못 함 (2 cm 안 제외, 그 뒤 manual_offset.json 을 저장했으면 안 냄).
- 이 구간만 다시 맞추기 (`realign.run`, `POST /api/run/realign {section}`, 확인 `GET /api/run/plan?section=&realign=1` = run_plan 모양 + `ok`, `reason`, `realign`):
  register.json mode pair_verify(검증 안 건너뜀), `matching/pass1/candidates.done`·`db.db`·`sparse_pass1` 있음, prior 적용, path.json 이 priors.json 보다 새것일 때만.
  run_all(구간, until=prior, rerun=prior) → 새 priors 를 db.db `pose_priors` 에 씀 → `pass1.done` = 새 priors 지문 (1차 결과·후보 짝은 예전 동선 것 그대로)
  → `verify/mapper/refine/recover.done` 지움, `data` → `data_prev_<시각>` → run_all(구간, rerun=diagnose) (register 는 짝 검증·2차부터, 뒤 단계 다시)
  → 다른 구간이 모두 끝났으면 run_all(rerun=merge). register.py 는 안 고침 (완료 표시만 씀). 대략 시간 `realign.REGISTER_MINUTES` 60~240분.

### colmap/priors_warnings.json (prior가 씀, GUI·report가 읽음)

```json
{"version": 1, "warnings": ["..."], "outside_frames": ["f_..."], "outside_segments": [{"s0": 3.1, "s1": 4.0, "start": [x, y], "end": [x, y], "length": 0.9}], "video_duration": 120.0}
```

### colmap/priors.json (prior가 씀, register가 읽음)

```json
{"version": 1, "coordinate_system": "CARTESIAN",
 "frames": [{"image": "f_00001_000000.jpg", "t": 0.0, "xyz": [0, 0, 1.4], "sigma": [0.5, 0.5, 0.3]}]}
```

register는 이걸 COLMAP DB `pose_priors` 표에 넣고 `pose_prior_mapper`를 돌린다. 표 스키마·옵션 이름은 설치된 COLMAP에서 `-h`로 확인해 `stages/register.py` 맨 위 주석에 적는다.

`register.pair_verify`(기본 켬)이면 두 번 정합한다 (`experiments/prior_matching/RESULTS.md`, `colmap/pair_verify.py`):
sequential(앞뒤 `seq_overlap`장, `quadratic_overlap 0`, 루프 검출 없음) → `pose_prior_mapper` → `colmap/sparse_pass1`
→ 같은 `db.db`에 후보 짝 추가(`spatial_matcher` `verify_max_distance` 12 m·`verify_max_neighbors` 300·`ignore_z 1`, `matcher: exhaustive`면 exhaustive;
`register.candidates: strata` 면 위치 제약으로 `strata_near_m` 안 모두 + 그 밖 `verify_max_distance` 까지 `strata_band_m` 띠마다 `strata_every` 장에 1장, 앞뒤 `seq_overlap` 장 안은 뺌
→ `colmap/strata_pairs.txt` → `matches_importer --match_type pairs`. 후보 통계 `colmap/candidates.json`, 설정은 `candidates.done` 지문에)
→ `db.db`를 `db_verified.db`로 복사해 1차 자세(수평 맞춤 + 제약에 다시 맞춤)와 상대 회전 30°·이동 방향 45° 넘게 다른 짝을 `two_view_geometries`에서 삭제
(한쪽이라도 기준 자세가 없는 짝: `verify_unknown` `loose`(기본) = `verify_loose_gap`(12)장 간격까지 보간한 기준으로 같은 검사, 그것도 없으면
동선 위치 수평 거리 `verify_unknown_max_m`(실험용, 기본 0 = 안 봄) 안이고 일치점의 상대 회전 각과 두 사진의 동선 진행 방향 차가 90° 안일 때만 남김
(진행 방향 = 앞뒤 5장 동선 위치 차, 0.3 m 안 움직였으면 모름 = 삭제), 아니면 삭제 / `drop` = 예전, 모두 삭제 / `keep` = 검사 없이 둠.
통계 `kept_loose`·`drop_loose`·`kept_prior`·`drop_prior_far`·`drop_prior_yaw`·`kept_unknown`)
→ `db_verified.db`로 2차 `pose_prior_mapper`(실패하면 `mapper`; `register.pass2_priors: false` 면 `mapper` 먼저, 단 `gimbal_level: false` 면 그래도 `pose_prior_mapper` 먼저)
→ 가장 큰 모델을 수평 맞추고 제약에 닮음 변환으로 맞춤 → `colmap/sparse_aligned/0` → 접힘 검사(`colmap/fold.py`) → 재방문 보정 → undistort.
접힘(제약에서 `far_m` 넘는 사진 비율 > `fold_far_frac`, 맞춤 잔차 중앙 > max(`fold_resid_m`, 2.5 x sigma_xy), 순간이동 >= `fold_teleports`,
1차 기준 자세와 30° 넘게 다른 회전 비율(1차 조각마다 요 차이 중앙값을 뺀 뒤) > `fold_rot_frac` 중 하나).
`far_m` = max(1 m, `fold_far_sigma`(3) x s), s = max(priors sigma_xy, 잔차 중앙/1.177, 잔차 75%/1.665) 이되 측정값 쪽은 1 m 까지 (12-01 실제 영상 헛경고 고침).
접혔으면 `--Mapper.random_seed 1, 2, …`(global 은 `--GlobalMapper.random_seed`)로 2차부터 다시, 최대 `fold_retries` 번
(기본 null = 자동: 2차가 incremental + 제약 먼저(pose_prior_mapper)면 0, 일반 mapper·global 이면 1). 앞 시도와 수치가 사실상 같으면
(잔차 10%·먼 비율 3%p·순간이동 2 안) 더 안 함(`same_as_previous`). 접힌 시도는 `sparse_fold<k>_<시각>`·`sparse_aligned_fold<k>_<시각>` 로 옆으로,
모두 접히면 가장 나은 시도(맞춤 성공 > 안 접힘 > 잔차 작음 > 등록 많음)를 `sparse`·`sparse_aligned` 로 되돌림.
재방문 보정(`register.refine_revisits`, 기본 켬, pair_verify 흐름이고 aligned 이고 검증을 건너뛰지 않았을 때, `colmap/revisit.py`):
`db.db` 의 먼 짝(이름 순 `verify_seq_keep` 장 넘게)을 2차 모델(register.json `model`, 바닥 옮김 뒤)로 다시 고름 — 일치점 중 두 사진 모두 3D 점이 있는 것 10개 이상이면
3D 점끼리 거리 중앙 < `refine_max_offset_m`(0.6) 이면 남김(같은 곳), 아니면 삭제(닮은 다른 곳); 3D 점이 부족하면 에피폴라 오차 < `refine_epi_keep_px`(8) 일 때만 남김; 모델에 없는 사진의 짝은 삭제
→ `colmap/db_refine.db` → `refine_schedule`(80,40,20,10,4 px) 마다 `point_triangulator`(`--clear_points 1 --refine_intrinsics 0`, `Mapper.filter_max_reproj_error`·`tri_merge/complete_max_reproj_error` = 허용 px,
`tri_create/continue_max_angle_error` 4·3·2°, `Mapper.ba_refine_focal_length/extra_params 0`) → `bundle_adjuster`(`BundleAdjustment.refine_focal_length/extra_params/principal_point 0`,
`max_num_iterations 100`, `max_num_images_direct_sparse_cpu_solver 2000`) (`colmap/refine/it<k>_tri|ba`, 옵션은 실제 영상에서 검증한 값 그대로)
→ 보정 전 모델 좌표로 닮음 변환(크게 움직인 카메라를 빼며 6번) → 같은 곳 짝 에피폴라 오차 중앙이 1.05배 + 0.1 px 넘게 늘거나 사진이 줄면 안 씀,
아니면 `colmap/sparse_refined/0` 이 `model`. 완료 표시 `refine.done`(내용 = 설정 JSON). 설정이 바뀌면(또는 끄면) 보정 전 모델로 되돌리고 보정만 다시(또는 안 함), 실패하면 표시 없이
보정 전 모델 (다음 실행에 보정만 다시). `mapper.done` 이 없어지면 `refine.done` 도 무효.

앞뒤 프레임 재정합(`register.recover_neighbors`, 기본 켬, 12-03, `colmap/recover.py`): 재방문 보정 뒤 모델(register.json `model`)이 도면 좌표(`aligned` 또는
`pose_prior_mapper`)일 때만 (아니면 건너뜀, 허용 거리가 m). 모든 흐름(pair_verify·anchored·external·한 번 정합)에서.
1) 대상 = frames/ 중 모델에 없는 사진 + 순간이동·회전 튐·갔다 온 구간(diagnose 의 `find_teleports`·`find_rotation_jumps`·`find_excursion_images`, 12-04)에 걸린 사진 중 앞뒤 정상 사진 예측에서
`recover_pos_tol_m` 또는 `recover_rot_tol_deg` 넘게 다른 것 (예측과 맞으면 그대로 둠, 예측 못 하면 그대로 둠 → diagnose 가 판단).
2) 예측: 이름 순(= 시간 순) 앞뒤 가장 가까운 정상 사진 둘의 순번 간격이 `recover_max_gap` 이하면 회전 slerp·위치 직선 (비율은 원본 프레임 번호),
아니면 한쪽 `recover_extrap` 장 안에서 그쪽 정상 사진 둘로 연장. 예측 못 한 대상은 `no_prediction`.
3) 모델 DB(재방문 보정을 썼으면 `db_refine.db`, 아니면 흐름별 `db_verified.db`·`db_anchored.db`·`db_external.db`, 없으면 `db.db`) → `db_recover.db` 사본:
정상 사진이 아닌 모든 사진의 짝(two_view_geometries)을 지우고, 예측 있는 대상의 짝만 `db.db` 원본에서 다시 넣음 — 이름 순 `recover_window` 장 안이거나
예측 위치 `recover_near_m` 안의 정상 사진·다른 대상.
4) `image_registrator`(입력 = 틀린 자세 사진을 뺀 모델 `recover/in`) → 새로 붙은 사진마다 예측과 위치·회전 차이, `quality_flags`(관측 부족·재투영 오차 큼) 로 판정
(`far`·`rotation`·`few_points`·`reprojection`, 떨어진 사진은 `db_recover.db` 짝을 지움) → 받은 것이 있으면 `point_triangulator`(`--clear_points 0 --refine_intrinsics 0`,
`Mapper.ba_refine_focal_length/extra_params 0`) → 남은 대상이 있으면 다시 (`recover_rounds`, 기본 2) → `bundle_adjuster`(재방문 보정과 같은 옵션) →
틀린 자세를 뺀 모델 좌표로 닮음 변환 → 되살린 사진을 다시 판정 + 새로 생긴 순간이동·회전 튐에 걸리면 뺌(`after_ba`) → 원래 사진 이동 중앙이 `0.25 x recover_pos_tol_m`
넘으면 전체를 안 씀 → `colmap/sparse_recovered/0` 이 `model`. 되살린 사진이 없어도 틀린 자세 사진이 있으면 그것만 뺀 모델을 씀.
완료 표시 `recover.done` = `{"settings", "input"(재정합 전 model), "input_tag"(images.bin 크기·시각)}`: 같고 결과가 있으면 그대로, 다르면(재방문 보정을 다시 해 같은 경로에
새 모델이 생긴 경우 포함) 재정합만 다시, 끄면 입력 모델. 실패하면 표시 없이 입력 모델 (중간 결과 `recover_failed_<시각>`), 다음 실행에 재정합만 다시.
register.json 을 읽을 때 `recover` 가 있으면 재방문 보정 판단 전에 `model` 을 `recover.input` 으로 되돌림 (보정 → 재정합 순서 유지).
`db_verified.db`에는 매처를 다시 돌리지 않는다 (지운 짝이 되살아남). 기준 자세가 사진의 절반 미만이면 1차 결과를 그대로 쓴다.
완료 표시: `matching.done`(내용 = 방식) `pass1.done`(내용 = priors.json 지문, 바뀌면 매칭부터 다시) `candidates.done` `verify.done`(통계) `mapper.done` `refine.done` `recover.done`. sequential 매칭은 항상 `quadratic_overlap 0`.
`verify.done` settings 에 `unknown`·`loose_gap`·`unknown_max_m` (verify_unknown 이 drop 이 아닐 때).
속도 옵션 (`experiments/e2e_v4/SPEED.md`): `register.pass1_stride` (기본 3) N > 1 이면 1차를 N장마다만(`--Mapper.image_list_path colmap/pass1_images.txt`)
돌리고 빠진 사진의 기준 자세는 같은 1차 모델 안 앞뒤 이웃으로 보간(회전 slerp·중심 직선, 순서 간격 2N 이하만; `reference.interpolated`).
`pass1.done` 내용에 `|stride=N` 이 붙고(1 이면 예전 그대로), 바뀌면 후보 짝 전이면 1차부터, 후 이면 매칭부터 다시. `verify.done` settings 에도 `pass1_stride`(1 아닐 때).
`register.pass2_mapper: global`(실험용, 기본 incremental) 이면 2차를 `db_verified.db` 사본 `db_global.db` 에 `view_graph_calibrator` → `global_mapper` (위치 제약 안 씀 → 수평 맞춤 + 제약에 맞춤이 필수,
`gimbal_level: false` 면 `aligned: false`). 실패하면 위 incremental 순서. register.json 에 `pass1_stride`·`pass2_mapper`·`pass2_priors` 기록, `pass2_mapper`·`pass2_priors` 가 바뀌면 2차부터 다시
(`pass2_priors` 가 없는 예전 register.json 은 `true`(= 기본)로 봄 → 다시 안 돎).
`register.mode: anchored`(실험용, 기본 `two_pass` = 위 흐름; `experiments/anchored/RESULTS.md`, `colmap/anchored.py`)면 incremental 대신 동선 고정 정합:
sequential(위와 같음) → 앞뒤 짝 회전으로 요 → 동선 거리 `anchored_max_dist_m`·요 차이 `anchored_max_yaw_deg` 안 짝 목록 `colmap/anchored_pairs.txt` → `matches_importer --match_type pairs`
→ 자세 그래프(상대 회전 평균 + 짐벌 롤 0 + 약한 동선 요, 이동 방향 + 동선 위치) → `colmap/anchored/init` (점 없음)
→ `db_anchored.db` 사본에서 그래프 회전과 `anchored_verify_rot_deg` 넘게 다른 짝 삭제 → `point_triangulator`(자세 고정) → 관측 `anchored_min_obs` 미만 사진 빼기
→ 마무리 `anchored_finish`: `prior_mapper`(기본: `pose_prior_mapper --input_path`, 사본의 제약 sigma x `anchored_prior_sigma_scale`) | `ba`(`bundle_adjuster`↔`point_triangulator` 반복) | `windowed` | `none`,
뒤 셋은 `image_registrator` → `point_triangulator` 로 나머지 등록 → `colmap/sparse/0` → 수평·제약 맞춤 `sparse_aligned/0`. 완료 표시 `matching.done`(= `anchored`) `candidates.done`(짝 설정 지문) `mapper.done`.
register.json: `mode: anchored`, `mapper`(`pose_prior_mapper` 또는 `anchored`), `anchored`(그래프·짝 통계, 파이썬 단계 초), `anchored_finish`, `anchored_settings`(바뀌면 그래프부터 다시). 위치 제약이 없으면 기본 흐름.
동선 시간 검사(`anchored_timing_warn` > 0, `path.json` 필요): 짝 후보 때 반대 방향 짝(`anchored_cross_pairs`, 요 차이 `anchored_max_yaw_deg` 넘고 시선이 앞에서 만남, `colmap/anchored_cross.txt`)도 매칭 (그래프·1차 `db_anchored.db` 에서는 뺌)
→ 마무리 뒤 모델 회전으로 이 짝을 검사(이동 방향만 RANSAC, inlier 비율 0.7)하고 조각(점이 안 이어지는 곳에서 나뉜 모델) 사이 축척 비 + 조각 안 고정점 구간별 동선 거리/모델 거리로 구간 k
→ k 차이가 `anchored_timing_warn`(8%) 넘으면 경고 + `anchored_retime` 이면 고정점의 선 위 거리를 다시 나눈 `colmap/priors_retimed.json` 으로 그래프부터 한 번 더 (반대 방향 짝 넣음, 1차는 `colmap/anchored/pass1_*`).
register.json `anchored_timing`: `intervals`(구간 `t0 t1 k`), `segments`, `links`, `spread`, `warn`, `message`(한국어), `anchor_shift_s`(고정점별 추정 시간 오차), `retime_s`, `retimed`, `priors`, `after`.
diagnose.json `route_timing`(같은 요약) + 경고면 `warnings` 에, `retimed` 면 `far_from_prior` 를 `priors_retimed.json` 과 비교. report 진단 줄에 표시.

예전 정합 가져오기 (12-05, `sections[].import_model`, `colmap/import_model.py`): 다른 흐름 대신 그 폴더(images + sparse/0, 또는 모델 폴더 +
근처 images)의 모델을 data/ 로. 카메라가 모두 PINHOLE·SIMPLE_PINHOLE 이면 모델 파일 복사(txt·빠진 사진이 있으면 bin 으로 다시 씀), 사진은 모델에 있는 것만
복사 (`register.import_hardlink: true` 면 하드 링크, 안 되면 복사), 왜곡 카메라면 COLMAP `image_undistorter` (없으면 실패). 모델 사진의 90% 미만만 있으면 실패, 없는 사진은 모델에서 뺌.
register.json `{"mode": "import", "mapper": "import", "pair_verify": null, "aligned": false, "model": null, "import": {"source", "model_dir", "image_dir",
"images", "missing", "missing_examples", "points", "camera_models", "cameras", "undistorted", "linked", "copied", "registered", "seconds"}}`.
도면 좌표 아님 -> walls·snap·repair 건너뜀, fill 은 점으로 바닥·천장 (축 무관), merge 는 layout.json 배치 또는 방 힌트.

`register.mode: external`(실험용 12-02, `experiments/lingbot/README.md`, `colmap/external_poses.py`·`colmap/pose_compare.py`)면 바깥 자세를 초기 자세로 (위치 제약 없어도 됨):
`register.external_poses`(LingBot-Map 2.0 `infer.py --output` 폴더 = `manifest.json` + `<시작>_<끝>.npz`, 또는 일반 `poses.json`
`{"frames": [{"image", "c2w" 4x4, "K"?}], "image_wh"?}`; `{section}` 치환, 상대 경로는 프로젝트 기준, 없으면 `sections/<s>/external`(manifest.json·poses.json 이 있을 때) 또는 poses 단계 출력 `sections/<s>/external/lingbot`)를 특징점 **전에** 읽어
못 읽거나 사진의 `external_min_frac`(0.5) 미만이면 실패 → feature_extractor → sequential(위와 같음)
→ **바깥 자세 고치기**(`register.external_clean`, 기본 끔, `colmap/excursion.py`): 순번 이웃 걸음이 둘레 중앙 걸음 x 6(위치) 또는 max(20°, 둘레 회전 속도 x 5)(회전)
넘게 튀어 들어갔다가 되돌려 나오는 구간(위치 e + l ≈ 0 또는 회전 Q_l Q_e ≈ I, 짧은 짝부터). `external_clean_db`(기본 끔)면 db.db 앞뒤 짝(순번 3 안, inlier 30 이상) 일치점 상대 회전과
바깥 자세 상대 회전이 10° 넘게 다르고 그 경계를 걸친 짝의 75% 이상이 다른 걸음도 회전 튐으로. 12장 이하 구간 → 앞뒤 정상 자세로 보간(`recover.predict`, 원본 프레임 번호 비율),
더 긴 구간(사진 30% 까지, 들어가고 나오는 튐이 40°·둘레 걸음 12배 넘음) → uncertain: 동선 맞춤·짝 후보·짝 정리 기준·초기 모델에서 빼고, 보간·uncertain 이 있으면 마무리(ba·windowed) BA 전에 `image_registrator` → `point_triangulator`(`external/pre_registered`, `kept_reg`)로 먼저 붙임 (남은 것은 앞뒤 프레임 재정합).
보간한 사진도 짝 정리 기준에서 뺌 (그 짝은 남김) → 바깥 자세를 동선에 맞춤(`pose_compare.align_to_priors` =
짐벌 수평 + 요·축척·이동; 동선 없으면 수평만 x `external_scale`(없으면 1)) → 그 위치·요로 `anchored.select_pairs`(anchored 짝 설정 그대로) → `colmap/external_pairs.txt`
→ `matches_importer --match_type pairs` → `db_external.db` 사본에서 바깥 자세 회전과 `anchored_verify_rot_deg` 넘게 다른 짝 삭제 → `colmap/external/init`
(DB image_id·카메라, 초점 = 바깥 K 를 DB 카메라 크기로 되돌린 중앙값 또는 `anchored_focal`, 왜곡 0) → anchored 와 같은 삼각측량·마무리(`external_finish`:
`ba`(기본) | `prior_mapper`(동선 sigma x `anchored_prior_sigma_scale`, 동선 없으면 ba) | `none`) → `colmap/sparse/0` → 동선이 있으면 수평·제약 맞춤 `sparse_aligned/0`
→ 바닥(scale_cue) → 재방문 보정(맞춤이 없어도 함, 문턱은 모델 단위). 완료 표시 `matching.done`(= `external`) `candidates.done`(짝 설정 + 바깥 자세 지문, 바뀌면 매칭부터)
`mapper.done`. register.json: `mode: external`, `mapper: external`, `external`(`source`, `path`, `poses`, `frames`, `input`, `teleports_in`, `rot_jumps_in`,
`cleaned`(`short`, `long`, `interpolated`, `uncertain`, `unpaired_jumps`, `jumps`, `segments`: [{`first`, `last`, `n`, `kind`(pos|rot|both), `enter_ratio`, `leave_ratio`, `enter_deg`, `leave_deg`, `offset`, `offset_deg`, `action`(interpolated|uncertain)}], `where`),
`uncertain`(`images`, `where`, `registered`(마무리에서 붙은 수)), `db_check`(`pairs`, `bad`, `tol_deg`, `median_deg`, `bad_steps`) — 고치기를 끄면 셋 다 없음,
`to_plan`(`how`: priors|level_only, 맞춤 통계), `transform`, `pairs`, `focal`, `pair_check`, `weak_removed`, `finish`, `python_seconds`), `external_finish`(실제 쓴 것),
`external_settings`(바뀌면 초기 모델부터 다시, `external_clean`·`external_clean_db` 포함; 고치기 설정은 짝 후보 지문엔 안 넣음 = 매칭은 다시 안 함). 도면 좌표 판정은 `aligned` 로만. LingBot-Map 2.0 은 CC BY-NC 4.0 (비상업).
`register.lingbot_depth`(12-05, mode external + LingBot 출력일 때만): undistort 뒤 `depth_step` — 깊이(간추림 또는 npz 를 k 장마다) 화소 → 원래 사진 좌표(덮기·자르기 되돌림,
화소 가운데 = u + 0.5) → 최종 모델(`model`, 왜곡 포함 카메라) 광선 x z 깊이 x 프레임 축척 s_f (그 사진 정합 점 모델 z / LingBot 깊이 중앙값, 점 20개 미만이면 앞뒤 8장
바깥 자세 → 모델 축척 x 점/자세 축척 비, 없으면 앞뒤 값) → `colmap/depth_points.npz` `{xyz f32, nrm f16, conf f16 (프레임 문턱 대비), frame i32, rgb u8, names, cam_C, scale, meta}`
→ 수직 법선 점 RANSAC 바닥·천장 → register.json·`colmap/depth_planes.json` `depth_planes`. 실패는 경고만 (`{"ok": false, "reason"}`), 정합 결과는 그대로. 다시 돌리면 둘 다 옆으로.

### diagnose.json (diagnose가 씀)

```json
{"version": 1, "registered": 1072, "total": 1084, "reproj_error_px": 0.96,
 "teleports": [{"from": "f_00779_...", "to": "f_00795_...", "speed_x_median": 14.2}],
 "outside_space": ["f_00412_..."], "far_from_prior": [], "excluded": ["..."]}
```

`excluded`에 든 사진은 `data_clean/`에서 빠진다 (원본 `data/`는 그대로).
12-03: `excluded` = 사진 자체가 틀린 증거가 있는 것만 (teleports, rotation_jumps, excursions(12-04), low_observations, high_reproj_error). `outside_space`·`far_from_prior` 는
`diagnose.exclude_by_position` 이 true(예전)이거나 auto(기본)이고 register.json `folded` 일 때만 빼고 (접힌 조각은 사진끼리 맞아 다른 검사로 안 걸림),
아니면 `warnings` 에 "동선·도면에서 먼 사진 N장 (#a~#b ...)" 만. 새 항목 `exclude_by_position`(설정값), `excluded_position`(이번에 뺐는지), `excluded_by: {"teleports": n, "rotation_jumps": n, "low_observations": n, "high_reproj_error": n, ("outside_space", "far_from_prior")}`
(이유별 장수, 겹치면 각각 셈), `position_warnings` (빼지 않고 경고만 한 장수).
- `paired_jumps` (12-18, 보고만): `{"jumps", "shift": [x, y, z] | null, "shift_steps", "blocks": [{"first", "last", "n", "state"}], "unsure": [...], "net", "reject": null | 이유}`.
  촬영 순서 위치 점프(중앙 걸음 x 20 초과)가 모두 한 벡터의 정수배면, 그만큼 밀린 덩어리(반복 복도에서 닮은 곳에 붙음). `state` = 몇 배 밀렸나,
  `unsure` = 경계에서 오간 사진, `net` = 끝까지 밀린 꼬리. 20장 이상 덩어리가 있으면 `warnings` 에 한 줄. 사진은 빼지도 옮기지도 않음.
  되돌리기는 register 단계 `register.period_repair: true` (기본 끔, 12-18, `colmap/period_repair.py`): mapper 모델 고른 뒤·undistort 전.
  덩어리 카메라 중심을 되돌리고(회전 그대로, unsure 뺌) DB 사본으로 point_triangulator(내부 파라미터 고정) →
  등록 수 유지·점 증가·재투영 +0.1 px 이하·두 층에 걸친 점(닮은 곳을 한 점으로 묶음) 50개 이상에서 5배 이상 감소일 때만 씀, 아니면 원래 모델.
  register.json `period_repair`: `{"applied", "reason"?, "shift", "moved", "unsure", "blocks", "before"/"after": {"images", "points", "reproj", "spanning"}, "input", "output"?}`.
- `rotation_jumps`: `{"spikes": [{"image", "deg_prev", "deg_next", "deg_skip"}], "jumps": [{"from", "to", "deg", "limit_deg", "frames"}]}`.
  촬영 순서 회전이 max(15°, 둘레 ±5걸음 회전 속도 중앙값 x 5 x 프레임 간격)를 넘게 튄 곳. spike(앞뒤와 둘 다 다르고 앞뒤끼리는 가까움)는 그 사진, jump 는 양쪽을 뺌.
- `excursions` (12-04, `colmap/excursion.py`): `{"short": [{"first", "last", "n", "kind", "enter_ratio", "leave_ratio", "enter_deg", "leave_deg", "offset", "offset_deg"}], "long": [...], "images": [...]}`.
  순번 이웃 걸음이 둘레(±10걸음) 중앙 걸음 x 6 (그리고 전체 중앙 x 3) 또는 max(20°, 둘레 회전 속도 x 5) 넘게 튀어 들어갔다 되돌려 나오는 구간. 12장 이하(`short`)는 사진을 뺌
  (`excluded_by.excursions`), 긴 것은 `warnings` 만. register 의 앞뒤 프레임 재정합이 같은 검사로 먼저 다시 붙이므로 여기 남은 것은 못 고친 것.
- `low_observations` (3D 점 관측 < min(30, 중앙값 x 0.1)), `high_reproj_error` (사진별 평균 재투영 오차 > max(2 px, 중앙값 x 3), OPENCV 계열까지 계산),
  `quality_thresholds`. 둘 다 사진의 15% 넘게 걸리면 빼지 않고 `warnings` 만.
- `far_from_prior_threshold` (priors 있을 때): `{"m", "basis"}`. `basis: "align_resid"` 이면 `register.json` `align.resid_median_m` x 5 를 1~2 m 로 자른 값
  (`resid_median_m`, `k`, `min_m`, `cap_m` 함께), 아니면 `"default"` 1 m.
- `revisit` (도면 좌표이고 `diagnose.revisit_check`, 아니면 null; 사진은 안 뺌): `{"model", "min_gap", "warn_px", "warn_m", "kinds": {"same", "lookalike", "unknown", "missing"},
  "pairs", "median_px", "p90_px", "over_10px_frac", "over_warn_frac", "off_median_m", "off_p90_m",
  "blocks": [{"a": "#250~299", "b": "#300~349", "pairs", "median_px", "off_median_m"}], "warn", "message"}` 또는 `{"skipped"}`.
  db.db 짝 중 이름 순 `revisit_min_gap`(30)장 넘게 떨어진 것을 register.json `model` 로 잼: 에피폴라 오차(px) + 같은 특징점이 두 사진에서 각각 가리키는 3D 점 거리(m, 이어져 있으면 0)
  (3D 거리 ≥ `register.refine_max_offset_m` = 닮은 다른 곳은 안 셈). 50장 묶음끼리 3짝 이상이고 에피폴라 중앙 > `revisit_warn_px`(5) 또는
  3D 거리 중앙 > `revisit_warn_m`(0.08) 이면 `blocks` → `warnings`. 복도 방향 어긋남은 에피폴라로 안 보여 3D 거리가 필요.
- register.json `folded` 면 고른 시도의 이유·문제 구간을 `warnings` 에 옮김.
- `orientation` (도면 좌표일 때만, 아니면 null): `{"up_z_median", "up_down_frac", "flipped", "mirrored", "tilted", "message"}`. 카메라 위 방향(-R 둘째 행)의 z 중앙값이
  -0.5 미만(`flipped`)이거나 `align` 회전 행렬식 < 0(`mirrored`)이면 `"failed": "<이유>"` 를 적고 **단계 실패**, `data_clean/` 을 만들지 않으며 남은 것은 `data_clean_failed_<시각>` 으로 옮긴다. 0.7 미만은 `warnings` 만.

### walls/planes.json (walls가 씀), data_seed/

도면 좌표(`register.json` mapper = `pose_prior_mapper`)이고 `project.yaml` `walls.enabled`일 때만.

```json
{"version": 1, "rooms": ["corridor1"], "rooms_source": "auto", "origin": null, "rooms_auto": ["corridor1"], "source_model": "data_clean",
 "planes": [{"id": "corridor1:w1", "kind": "wall", "room": "corridor1", "n": [-1, 0, 0], "d": 1.17,
             "origin": [-1.17, -1, 0], "U": [0, 1, 0], "V": [0, 0, 1], "size": [30, 2.7], "holes": [[4.47, 5.47, 0, 2.1]]}],
 "plan_planes": [...], "fit": [{"id": "corridor1:w1", "source": "fit", "shift_m": 0.04, "tilt_deg": 0.3, "n_points": 812, "coverage": 0.6}],
 "points_flatness_before": {...}, "points_flatness_after": {...}, "seed": {"n_added": 182000}}
```

- 면: `n·x = d`, n 은 방 안쪽. 벽은 방 다각형의 변 하나, 바닥·천장은 방 하나 (`walls/planes.py`).
- `rooms`: 면을 만든 방 = 촬영 범위 (`scope.json`·`project.yaml` rooms 가 있으면 `rooms_source: "manual"`, `origin` 은 그 파일,
  없으면 `"auto"` = 카메라가 들어 있는 방). `rooms_auto` 는 늘 자동 결과, 수동이면 `cameras_inside`(카메라가 그 방들 안 비율, 0.5 미만 경고), 도면에 없어 뺀 id 는 `unknown`.
- `planes`는 정합 점으로 다시 맞춘 면(점이 모자라면 도면 그대로, `source: "plan"`), `plan_planes`는 도면 그대로.
- `fit[].source`: `"fit"`(정합 점으로 맞춤; `relaxed`·`offset_only`·`n_front_excluded` 는 느슨한 기준·기울기 0·튀어나온 물체로 뺀 점 수),
  `"fit_scaled"`(`walls.scale_search`: 1차에 못 맞춘 면을 카메라 중심 기준 축척으로 옮긴 뒤 `search_m` = search + 0.05 x 거리(최대 1.5 m) 안에서 같은 기준으로 맞춤;
  `pred_shift_m`, `scale_used`, `shift_from_scaled_m`; 맞춘 면 뒤로 카메라가 2장·1% 넘게 나가면 버림),
  `"infer"`(`walls.trust_plan_dims` 켰을 때만: 맞춘 평행 면 `inferred_from` 이 옮긴 만큼 옮김), `"plan"`(도면 그대로, `reason`, 2차 실패 이유 `reason_scaled`).
- `search_m`: 다시 맞출 때 찾는 거리, 늘 미터. `plan_units_per_m`: 도면 크기를 추정했을 때 실제 1 m 당 도면 단위 (`scale_cue.plan_for_section`; 천장·문 높이와 찾는 거리를
  이것으로 곱해 도면 단위로 바꾸고, snap·cleanup 도 미터 기준값을 같은 식으로 바꿈), 잰 도면이면 `null` (1 단위 = 1 m).
- `source_identity` 가 지금 `data_clean`(없으면 `data`) 모델과 같아야 함; 다르면 snap·repair·cleanup 이 `walls is out of date: rerun walls (walls/planes.json is from another model than the current data_clean)` (`stages/walls.STALE_MSG`) 로 멈춤 → `indoorgs run <project> --rerun walls`.
- `scale_check`: 같은 방 마주 보는 면 쌍(벽 법선 방향 축 `x`·`y`·`<각>deg`, 바닥-천장 `z`)이 둘 다 `fit`/`fit_scaled` 일 때 `axes.<축>.ratio` = 맞춘 폭/도면 폭,
  `scale` = Σ fit·plan / Σ plan², `warn` (1 에서 2% 넘게), `message`, `used_for_search` (`fit` 만으로 잰 값 = 2차 탐색에 쓴 축척). `scale_search`: 2차 시도·채택 기록.
- `plan_align` (`walls/plan_align.py`): 맞춘 면(`fit`/`fit_scaled`) -> 도면 면 닮음 변환 `x_도면 = M x_모델`. `{"apply", "enabled", "matrix_4x4", "scale", "rot_deg",
  "shift_m", "pivot", "tilt_before_deg", "tilt_after_deg", "planes_used", "dropped", "pairs", "resid_before_m", "resid_after_m", "rms_before_m", "rms_after_m", "message"}`.
  회전은 기울기를 실제로 맞춘 면 법선으로(3° 넘으면 안 함), 축척·이동은 면 위치 최소제곱, 그 면 없이 맞춘 예측 잔차가 0.15 m + 0.02 x 거리 넘는 면은 뺌.
  `apply` = 마주 보는 맞춘 면 쌍이 남고 |축척-1| ≤ 15%, 이동 ≤ 1 m. merge 가 `walls.plan_align`(기본 켬) 이고 `apply` 이고 `source_identity` 가 지금 모델과 같을 때
  그 구간 PLY 에 곱함 (layout.json `source: "floorplan+walls"`, `plan_align` 에 이유). 학습·snap·repair 는 모델 좌표 그대로.
- 도면 크기가 추정(plan.json `source.scale`)이면 `scale_check` 는 `z` 축을, `plan_align` 은 천장 면을 뺌 (천장 높이는 짐작한 m 인데 모델은 도면 좌표라 비교가 안 됨).
- `data_seed/`: `data_clean/`과 같은 사진(링크) + `sparse/0`에 면 위 초기 점(색은 사진에서, 트랙 없음)을 더한 모델. 초기 점은 맞춘 면(`fit[].source` 가 `"fit"` 또는 `"infer"`, `walls.seed_scaled` 면 `"fit_scaled"` 도)에만.
  `walls.depth_seed`(12-05, 기본 끔)면 `colmap/depth_points.npz` 에서 깊이 초기 점도 더함 (`depth_cues.seed_from_depth`): 맞춘 면(`fit`·`infer`·`fit_scaled`)과 `colmap/depth_planes.json`
  바닥·천장(방 다각형) 마다 ±0.5 m 깊이 점(카메라 4 m 안, data_clean 에 남은 사진만, 법선 30° 안)을 면 위 `depth_seed_cell` 칸으로 묶어 점 5개 이상·부호 거리 중앙값 ≤ `depth_seed_plane_tol`·
  프레임 `depth_seed_min_frames` 장 이상인 칸 → 그 3D 칸에 SfM + 면 초기 점이 `depth_seed_min_sfm` 개 미만일 때만 1개(칸 중앙 위치·색) → 상한 SfM 점 x `depth_seed_max_frac`.
  planes.json `depth_seed` `{n_added, cap, cells_on_plane, cells_off_plane, cells_few_frames, cells_dense_skipped, capped_away, too_far, planes, horizontal, reason?}`.
  train은 `data_seed` > `data_clean` > `data` 순으로 읽되, `data_seed`는 walls 가 이 구간에 적용(`walls.enabled`, 도면 좌표)되고 `walls.seed`·`walls.depth_seed` 중 하나가 켜져 있고
  `source_identity`(`{"n_images", "images_bin_sha1"}`, 만든 원본 모델)가 지금 `data_clean`(없으면 `data`) 모델과 같을 때만 쓴다.
- 검출 면 (`walls.detect: auto`, 도면 없음/도면 좌표 아님): planes.json `planes_source: "detected"`, `rooms: []`, `rooms_source: "detected"`,
  `frame` `{matrix_4x4 (모델 -> 수평·미터 좌표, 바닥 z=0, 벽이 x·y 축), m_per_unit, note}`, `detect` (검출 기록: 남긴 벽·뺀 후보와 이유, 바닥·천장, 기울기 보정),
  `detected_planes` (맞추기 전), `fit` (`source` `fit` 또는 `detected` = 다시 맞추기 실패, 안 씀), `plan_align.apply: false`. `planes` 는 **모델 좌표**
  (바닥·천장은 `polygon` 없이 사각형 + 빈 칸 `holes`). 다시 맞추기·초기 점은 frame 안에서 하고 되돌림. train `flat_seed` 크기는 모델 단위로 바꿔 씀
  (`prep.json` options `seed_spacing`·`seed_thin`). 비침 % 는 PLY 를 frame 으로 옮겨 잼 (`wall_seethrough.frame: "detected"`).
  `walls.seed_skip_near` (m, 기본 0 = 끔, 12-17): 검출 면 시드에서 기존 SfM 점 이 거리 안의 시드를 뺌 (`planes.json seed.n_skipped_near_existing`). room6 0.04 m 시험(v21)은 PSNR 이득 없음.
  depth_seed 는 아직 안 함. planes.json 출처(도면/검출)가 지금 구간과 다르면 walls 는 다시 돌고 data_seed 는 안 씀.
- snap·repair 는 맞춘 면(`fit`/`infer`)만 쓴다 (도면 그대로인 면은 실제 위치를 모름). repair 는 기본 꺼짐 (`walls.repair`, snap 필요).
  `walls.snap`·`walls.flatten` 은 기본 끔, 적은 값 그대로 (11-29 전에는 finetune+brush+seed 면 자동으로 켰음).
  repair 는 카메라가 있으면 학습 카메라 광선 덮임(면 뒤 0.5 m 까지)으로 구멍을 다시 확인한다 (`repair.json` `faces[].covered_by_rays_m2`). `--rerun` 이 앞 단계부터면 walls·snap·repair 는 적용 안 돼도 이전 결과를 `_prev_`로 옮긴다.
- "도면 좌표인가"는 모든 단계에서 `stages.diagnose.model_in_plan_coords` (= `register.json` mapper 가 `pose_prior_mapper` 이거나 `aligned`) 하나로 판정한다.

### train/<run>/splat_walls.ply, walls.json (snap이 씀)

`walls.snap` 이 켜졌을 때만 (기본 끔). (`walls.remove_behind` 면) 벽 뒤(문 구멍 아닌 곳)·바닥 아래·천장 위 부유물을 지우고, 면에서 `walls.band` 안이고
그 자리 벽 색(칸별 넓이 가중 중앙값)과 `walls.color_tol` 안인 스플랫을 면 위로 옮긴 (`walls.flatten` 이면 법선 방향으로 납작하게도 한) PLY. 속성 순서는 원본 그대로. `walls.json`에 붙인 수·지운 수·벽 평탄도(불투명 스플랫의 면까지 거리 RMS) 전후, 쓴 면(`planes_used`), 경고(`warnings`).
불투명 스플랫 절반 넘게 도면 방 밖이면 PLY 없이 `walls.json`에 `"skipped": "<이유>"`만 쓴다.
fill·merge는 `splat_repaired.ply` > `splat_clean.ply` > `splat_walls.ply` > `splat.ply` 중 설정이 켜져 있고 바로 앞 입력보다 새것을 쓴다
(walls ≥ splat.ply, clean ≥ 그 입력(유효한 walls, 없으면 splat.ply), repaired ≥ 그 입력(유효한 clean, 없으면 walls)). `clean.json`·`repair.json`의
`"input"`(입력 파일 이름)이 지금 고른 입력과 다르면(예: snap 이나 cleanup 을 끔) 그 결과도 안 쓴다 (`stages/snap.best_ply`).

### train/<run>/finetune/ (finetune이 씀)

fill 뒤·merge 앞, `finetune.enabled`(기본 켬)이고 학습기가 지원할 때만 (Brush; LichtFeld 는 밀도 조절을 끄는 확인된 방법이 없어 로그만 남기고 건너뜀).
입력 = finetune 이 없을 때 merge 가 쓰는 PLY (`fill/holes_backdrop.ply` 있으면 그것, 없으면 best_ply). `finetune/data/` 에 `data_clean`(없으면 `data`)
맨 위 항목을 링크(심볼릭 링크 > 정션 > 파일 하드 링크·복사)하고 입력을 `init.ply` 로 둔 보기 폴더를 만들어 Brush 에 줌 (원본 폴더는 안 건드림, 끝나면 폴더 링크만 지움).
원래 반복 번호 N(`export_<N>.ply`)에서 `finetune.iters` 반복, 위치·크기 학습률 시작 = 끝 (`finetune.lr_mean`·`lr_scale`), 늘리기 없음,
`finetune.refine` 이 false 면 지우고 다시 뽑기도 없음. `finetune.json`: `input`(구간 폴더 기준 경로), `input_mtime`, `input_size`, `config`
(trainer, preset, iters, lr_mean, lr_scale, refine, eval_split — 12-03 부터 늘 적음, 없는 예전 기록은 true 로 봄), `data`, `data_view`, `start_iter`, `end_iter`, `count_before`, `translucent_before`, `psnr_train`, `command`.
merge 는 `splat_ft.ply` 가 설정 켜짐·학습기 지원·`input`/`input_mtime`/`input_size`/`config` 가 지금과 같음·입력보다 새것일 때만 쓰고
(`stages/finetune.finetune_valid`), 아니면 그 입력을 쓴다. 다시 돌리면 이전 `finetune/` 은 `finetune_prev_<시각>`, 실패하면 `finetune_failed_<시각>`.

### train/<run>/splat_clean.ply, clean.json, removed_clean.ply (cleanup이 씀)

`walls/cleanup.cleanup_file`: 부유물(floaters)·아주 큰 것(huge)·바늘 쪼개기(needles)·SH 튐(sh), `project.yaml` `cleanup.steps` 순서 (기본 `[floaters]`, 11-28). 도면 좌표가 아니어도 돈다.
`cleanup.enabled`: `auto`(기본, 12-01) = `train.trainer` 가 `config.CLEANUP_AUTO_TRAINERS`(`brush`)일 때만, `true`/`false` 는 학습기와 상관없이.
판정은 `config.cleanup_on(cfg)` 하나 (Cleanup.applies, best_ply). LichtFeld 는 끔: 실제 복도 1 에서 floaters 가 벽 색을 만들던 스플랫을 지워 번짐.
도면 좌표면 planes.json 면(보호용이라 맞추지 못한 면도 도면 위치로)과 plan 을 넘긴다. `clean.json`: `input`, `plan_coords`, 단계별 정보, `quality_before/after`(count 포함 — 바늘 쪼개기로 수가 늘어남).
`removed_clean.ply`는 지운 스플랫만 (사람이 확인용).
안전장치: floaters 규칙(`camera`, `detached`, `faint`, `big`, `through`, `air`) 하나가 전체 스플랫의 20% 넘게 지우려 하면 (`walls/cleanup.MAX_RULE_FRAC = 0.2`) 적용 안 함;
로그 `warning: floaters: rule '<name>' would remove <n> of <N> splats (<p>% > 20%); not applied (wrong unit or settings?)`, `clean.json` floaters 정보의
`skipped_rules` `{규칙: 수}` 와 `warnings` 에 남김. `huge` (`fix_huge`) 는 한 스플랫을 모든 축 합쳐 최대 `max_total_pieces` (64) 조각으로 쪼개고, 쪼개서 늘어나는 수가
입력의 `max_growth` (0.5) 배를 넘으면 스플랫당 상한을 반씩 줄임; `huge.growth_capped: true` 와 `huge.params` (`max_total_pieces`, `max_growth`) 에 남김.

### train/<trainer>_<preset>/eval.json, stats.json (train이 씀)

```json
{"version": 1, "psnr": 26.79, "ssim": 0.885, "n_eval": 133, "eval_every": 8, "eval_split": true}
{"version": 1, "count": 3000000, "translucent_ratio": 0.494, "needle_ratio": 0.013,
 "wall_seethrough": {"walls_pct": 4.2, "all_pct": 3.1, "cell": 0.1, "min_cover": 0.5, "faces": {"<면 id>": {"kind", "seen_m2", "seethrough_m2", "pct"}},
   "novel": {"walls_pct": 18.0, "floor_pct": 25.1, "ceiling_pct": 3.0, "all_pct": 16.2, "walls_pct_strict": 55.0, "floor_pct_strict": 61.0,
             "ceiling_pct_strict": 9.0, "all_pct_strict": 48.0, "views": 192, "cell": 0.2, "min_cover": 0.5, "strict_cover": 0.9,
             "rays_per_cell": 3, "max_cells": 600, "faces": {"<면 id>": {"kind", "seen_m2", "seethrough_m2", "pct", "pct_strict", "rays"}}, "seconds"},
   "vr": {"walls_pct_5": 9.0, "walls_pct_9": 40.0, "walls_fog_9": 20.0, "walls_old_9": 25.0, "floor_pct_5": .., "floor_fog_9": .., "...": ..,
          "worst": {"wall": {"id", "pct_5", "pct_9", "rays"}, "floor": {..}}, "views", "cell", "band": 0.05, "behind": 0.5, "edge": 0.1,
          "recenter": 0.1, "thresholds": [0.5, 0.9], "old_window": [0.06, 0.5],
          "faces": {"<면 id>": {"kind", "seen_m2", "rays", "offset_m", "pct_5", "fog_5", "old_5", "pct_9", "fog_9", "old_9"}}, "seconds"}}}
```
`train.lichtfeld_overrides` 가 있으면 eval.json·stats.json 에 `"lichtfeld_overrides": {"keys": {"opacity_decay": 0}, "template": "<바탕 training_config.json>", "config": "lichtfeld_config.json"}`
(run 폴더의 `lichtfeld_config.json` = `--config` 로 준 optimization 표).
`train.eval_list` 이 있으면 eval.json 에 `"eval_list": {"spec", "stable": [원래 이름], "extra": [..], "dropped": [..]}`, Brush 는 `psnr` = 고정 목록만,
`psnr_all`·`n_eval_all` = 학습기가 뺀 평가 사진 전부 (`worst` 는 원래 이름). LichtFeld 는 metrics.csv 평균이라 `note` (목록 밖 몇 장 섞임).

`eval_split` = `train.eval_split` (**12-03 기본 false**: 그 옵션을 빼고 모든 사진으로 학습, `psnr` null = 최종 결과물용. true: Brush
`--eval-split-every 8 --eval-every <N> --eval-save-to-disk`, LichtFeld `--eval --test-every=8` = 설정 비교·PSNR 잴 때, 예전 기본). finetune 도 같은 값을 따름.
report 는 `eval_split: false` 이고 psnr 이 없으면 "없음 (사진 전부 학습)".
`wall_seethrough` (도면 좌표 구간이고 planes.json 이 지금 모델에서 나왔을 때만): `walls/repair.wall_seethrough` — 맞춘 면마다 학습 카메라가 볼 수 있는 면 안 10 cm 칸 중
덮임 < 0.5 (면 띠 6 cm 래스터 → ±0.3 m → 학습 카메라 광선, repair 의 구멍 판정과 같음) 인 넓이 비율 %. `walls_pct` 는 벽만, `all_pct` 는 바닥·천장 포함. finetune/stats.json 에도.
`wall_seethrough.novel` (12-04, 보고서 "새 시점 비침 (벽 / 바닥)"; 위의 값은 "벽 비침 (학습 시점)"): `walls/repair.novel_seethrough` —
학습 카메라 48대(고르게)마다 4개, 옆 ±(0.2~0.5) m·위아래 ±0.3 m·좌우 ±30도·위아래 −35~+15도로 옮기고 돌린 새 시점 (`repair.novel_views`,
면을 넘거나 면 0.15 m 안이면 줄이거나 버림, 화각 80x50도). 맞춘 면을 20 cm 칸으로 (면마다 최대 600칸 무작위), 새 시점이 보는 칸마다
최대 3개 시점에서 칸 중심으로 쏜 광선 덮임 (학습 시점과 같은 식: 면 앞 6 cm ~ 뒤 50 cm 가우시안 1 - Π(1 - α)).
`pct` = 칸마다 덮임 < 0.5 광선 비율의 평균 %, `pct_strict` = < 0.9. `walls/floor/ceiling/all_pct` = 본 넓이 가중. 계산 실패면 키 없음.
`wall_seethrough.vr` (12-04 N1, `walls.vr_seethrough`, 보고서 "VR 시점 비침 (벽 / 바닥)"): `walls/vrview.py`. 시점 = 카메라 동선 수평 1.5 m 안
1 m 격자의 눈높이 1.6·1.2 m (바닥 = 맞춘 바닥 면; 면 0.3 m 안·카메라->눈 선분이 면을 지나면 버림, 최대 40곳 무작위)에서 벽 정면(숙임 0·-25도),
바닥 수직 아래·-50도 4방향, 천장 위, 수평 -15도 8방향, 화각 90x90. 칸·광선 고르기는 novel 과 같음 (가장자리·문 10 cm 안 칸 뺌).
광선마다 덮임 세 구간: 면 위 = 면 ±`vr_band` (중심은 면 안쪽 스플랫 불투명도 가중 중앙값으로 ±10 cm 까지 옮김 = `offset_m`), 뒤 = band ~ 50 cm,
예전 = 앞 6 cm ~ 뒤 50 cm. `pct_<t>` = 면 위 덮임 < t 광선 비율 (t = 5: 0.5, 9: 0.9), `fog_<t>` = 그중 면 위+뒤로는 >= t (뒤쪽 안개·바닥은 바닥 아래
거울상이 가림), `old_<t>` = 같은 광선의 예전 구간 < t. `worst` = 광선 30개 이상인 면 중 `pct_9` 최대.

`translucent_ratio` = 불투명도 0.5 미만 비율, `needle_ratio` = 가장 긴 축 / **중간 축** > 10 비율 (`tools/ply_stats.py` 코드와 같은 정의. 복도 1 기록 16.3% 등도 이 기준).

### colmap/register.json (register가 씀)

어떤 정합 방식을 썼는지 기록: `pose_prior_mapper`(도면 좌표) / `mapper` / `global_mapper`, 전환했다면 그 이유. diagnose는 도면 좌표일 때만 공간 검사(방 밖, 위치 제약에서 1m)를 한다. 다른 좌표에서는 의미가 없기 때문이다.

```json
{"version": 1, "mapper": "pose_prior_mapper", "mode": "pair_verify", "matcher": "sequential", "camera_model": "OPENCV",
 "pair_verify": {"pairs": 18059, "kept_sequential": 2358, "kept": 6756, "drop_rot": 7770, "drop_dir": 233, "drop_unknown": 942,
                 "drop_no_pose": 0, "dropped": 8945, "ref_poses": 248, "reference": {"models": [142, 133], "poses": 248, "...": 0}},
 "aligned": true, "align": {"scale": 1.04, "leveled_deg": 0.4, "resid_median_m": 0.28, "far_1m": 18, "transform": {}},
 "model": "sparse_aligned/0"}
```
- `scale_cue` (직접 맞춤(aligned)이고 plan.json 이 있을 때, `colmap/scale_cue.py`): 맞춘 모델에서 잰 바닥·카메라 높이.
  `{"ok", "floor_z", "cam_height"(바닥 위 카메라 높이, 도면 좌표 단위), "cam_height_chunks", "spread_rel", "n_floor", "ceiling_z", "room_height",
  "plan_scale", "h_assumed"(priors z 중앙 = path.json camera_height), "cue": {"k"(= 도면 좌표/실제), "rel_sigma", "h_model", "h_assumed"} | null,
  "z_shift_m", "applied", "source_model", "reason"}`. 도면 크기가 추정이고 `scale.auto` 면 맞춘 모델을 z 로만 옮겨 바닥 = 0 →
  `colmap/sparse_floor/0`, `model` 이 그것을 가리킴 (xy 는 도면 좌표 그대로). diagnose `far_from_prior` 는 제약 z 에 `z_shift_m` 을 더해 비교.
  실측 도면이면 기록만 (15% 넘게 다르면 로그 참고).
- 도면 좌표 = `mapper == "pose_prior_mapper"` 또는 `aligned == true` (`stages.diagnose.paths_in_plan_coords`). `aligned`면 data/ 가 맞춘 모델에서 나오므로 far_from_prior 도 맞춘 뒤 좌표로 잰다.
- `pair_verify`: 검증 통계, 건너뛰었으면 `{"skipped": 이유}`, 한 번 정합(plain)이면 `null`. `model`: undistort 에 쓴 모델 (colmap/ 기준, 없으면 `sparse` 의 가장 큰 모델).
- (pair_verify 2차) `pass2_priors`, `folded`(고른 시도가 접힘 판정이면 true, 판정 못 하면 null), `pass2_attempts`: 시도마다
  `{"seed", "mapper", "images", "aligned", "seconds", "fold": {"far_1m", "far_frac", "far_n", "far_m", "sigma_xy", "sigma_eff", "n_priors", "resid_median_m", "teleports",
  "teleport_at", "rot_checked", "rot_bad", "rot_bad_raw", "rot_frac", "group_yaw_deg", "segments": [{"from", "to", "range": "#a~#b", "images", "bad", "resid_median_m", "rot_median_deg"}],
  "blocks": [[시작 #, 끝 #, 잔차 중앙 m, 문제 비율]], "images"}, "folded", "why": [한국어 이유], "moved": {"sparse", "aligned"} (옆으로 옮긴 폴더 이름), "same_as_previous", "chosen": true}`,
  2차가 실패한 시도는 `{"seed", "failed", "seconds"}`. segments = 촬영 순서로 먼 사진·회전 다른 사진이 이어진 구간 (5장 이하 끊김은 이음, 5장 미만 뺌, 큰 순 8개).
- `refine` (재방문 보정): `{"pairs": {"far_pairs", "kept_same_place", "kept_epipolar", "drop_lookalike", "drop_not_registered", "drop_unchecked", "dropped"},
  "before"/"after": {"pairs", "median_px", "p90_px", "over_10px_frac", "off_median_m", ...} (같은 곳 짝 에피폴라 오차·3D 거리), "blocks_before"/"blocks_after", "moved": {"scale", "common", "moved_median",
  "moved_p95", "moved_max"} (모델 단위), "images", "points", "applied", "rejected"|"failed", "input"(보정 전 model), "settings", "seconds"}`.
  `candidates`: 후보 짝 통계 (`method` spatial|strata|exhaustive, `seconds`; strata 면 `pairs`, `per_band`, `candidates_per_band`, 설정값).
- `depth_planes` (12-05, `register.lingbot_depth`, 모델 단위 = 도면 좌표 단위): `{"ok", "floor_z_model", "ceiling_z_model", "ceiling_height_model", "camera_height_model",
  "section"/"rooms": {<방 id>: {"floor": {"z", "n_inliers", "frac", "tilt_deg", "rms", "normal", "d", "candidates": [{"z", "frac", "tilt_deg"}]}, "ceiling": {…},
  "floor_z", "ceiling_z", "ceiling_height", "camera_height", "camera_height_p10_p90", "camera_height_chunks", "points", "cameras"}},
  "scale": {"frames", "frames_with_scale", "sim3", "median", "frame_rel_mad", "frames_off_5pct", "within_frame_mad_median", "points_median", "depth_pose_ratio",
  "chunks_rel", "drift_rel", "pose_local_vs_points_rel_mad", "from_pose_local", "filled_frames", "message", "points"}, "frames", "stride", "points", "settings",
  "model", "vs_scale_cue": {"floor_z_diff", "camera_height_ratio", "ceiling_height_ratio"}?, "seconds", "note"}`. 방은 카메라가 든 방 중 점 200개·카메라 3장 이상.
  **`ceiling_height_model` 은 손 높이 가정과 무관한 크기 단서. merge 축척(`scale_correction`)은 아직 안 씀 (기록만)**.
- `recover` (앞뒤 프레임 재정합, 12-03): `{"registered_before", "frames", "unregistered", "suspects", "bad_pose", "suspect_ok", "suspect_unknown", "targets",
  "predicted", "recovered", "recovered_unregistered", "recovered_bad", "removed_bad", "rejected": {이유: 장수} (no_prediction, not_registered, far, rotation,
  reprojection, few_points, after_ba), "pairs": {"deleted", "restored", "restored_temporal", "restored_spatial", "targets_without_pairs", "model_db"},
  "rounds": [{"registered", "accepted", "rejected", "stray"}], "moved": (align_back 통계), "moved_good": {"median", "p95", "max"}, "images": [전, 후],
  "recovered_where", "rejected_where" (순번 묶음 글), "applied", "output"(쓴 model), "skipped"|"failed"|"rejected_all", "input", "settings", "seconds"}`.

### fill/fill.json (fill이 씀)

바닥·천장 면의 출처(`plan.json` 또는 점에서 추정), 추가한 바탕층 수, 임계값(반경 배수 3, 덮임 기준 1.0).
바탕을 못 세우면(점이 적음, 바닥 못 찾음 등, 12-15) 실패하지 않고 학습 결과를 그대로 holes_backdrop.ply 로 씀:
`{"version", "source", "model", "added": 0, "train", "skipped": "<이유>"}`.
`walls`: `"off"` | `"fitted"` | `"legacy"` (실제로 쓴 벽 바탕층, `fill.walls` 가 fitted 여도 맞춘 면이 없으면 off).
`"source"` = 입력 PLY 경로. `stages.fill.fill_valid`: fill_ply 가 있고 source 의 (실행 폴더, 파일 이름)이 지금 best_ply 와 같고 그보다 새것일 때만
fill·finetune·merge 가 씀 (12-01: 정리를 끄면 정리한 것으로 만든 예전 fill 은 낡음 -> fill 이 다시 돌고 예전 것은 `_prev_`).
fitted 면 `wall_backdrop`: `{"mode": "fitted", "behind_m", "spacing_m", "cell_m", "min_cover", "dilate", "judge" ("novel"|"train"),
"novel_frac", "judge_cell_m", "novel_edge_m", "novel_views" (judge novel 일 때), "planes_used": [면 id], "seethrough_train_m2",
"faces": {id: {"kind", "seen_m2", "seethrough_m2", "seethrough_train_m2", "backdrop_m2", "samples", "skipped"?}}, "added", "seen_m2", "seethrough_m2"}` (`added` 는 전체 추가 수에도 더함).
fitted 원판: `walls/planes.json` 맞춘 벽(seed 와 같은 source)의 면 뒤 `fill.wall_behind`(1.5 cm), 학습 카메라가 본 칸 중 `repair.seethrough_cells`
덮임 < `fill.wall_min_cover` 칸(+둘레 1칸), 문 구멍 밖, 색 = `walls/facetex` 사진 투영. planes.json `source_identity` 가 fill 모델과 같을 때만.
`fill.wall_judge: novel` (12-04 기본): 그 칸들에 더해 새 시점(`repair.novel_views`, 위 `wall_seethrough.novel` 과 같은 방식) 광선 중
`fill.wall_novel_frac` 이상이 덮임 < `wall_min_cover` 인 10 cm 칸 (새 시점만 본 칸 포함, 색은 가장 가까운 사진 텍셀; 면 가장자리·문 구멍 15 cm 안은 새 시점 판정에서 뺌). `train` = 12-03 까지.
`fill.wall_floor_ceiling: true` (기본): 같은 기준으로 맞춘 바닥·천장 면에도 원판 (면 아래·위 1.5 cm). 바닥·천장 구멍 바탕층(도면 높이)은 그대로.

### link/ (link 가 씀, 12-12)
- `link/link.json`: `{"version":1, "ref", "order", "gauge_fit", "sections": {구간: {"matrix_4x4" (구간 → 건물, 최종), "start_matrix_4x4" (merge 의 layout.json), "vs_start": {scale, yaw_deg, dxy}, "fit", "images", "weak_init", "is_ref", "pinned"?}}, "contacts": [{a, b, xy, z?, kind: door|cameras, n, tracks}], "reproj_px", "warnings" (qa link gate), "notes" (약한 접점 등 보고만)}`. `init_align.json` 구간마다 `attempts` [{tag: contacts|camera_contacts|broad, registered, fit, rejected}] 와 `used`
- `link/building/sparse/0`: 모든 구간 이미지 (`<구간>__<이미지>`), 건물 좌표 (기준 구간을 시작 배치에 다시 맞춘 것)
- 나머지 (`db.db`, `img_all/`, `align_*`, `full/`, `contacts.json`, `init_align.json`) 는 이어 하기용 작업 파일. merge 배치가 바뀌면 `link_prev_<시각>` 으로 옮기고 처음부터.
  `start.json` (12-20) `{"version": 2, "start": {구간: 행렬}, "models": {구간: model_identity (이미지 수 + images.bin sha1)}, "pinned": [...]}`: 구간을 다시 정합했거나 고정이 바뀌어도 처음부터 (이전 start.json, 행렬만, 은 행렬만 비교).
- 접점 (12-20): 카메라 접점은 수평 `contact_m`·높이 1.5 m 안 (`sfm_link.MAX_DZ`; 다른 층은 접점 아님) 이고 `z` 를 가짐; 접점 근처 교차 짝 이미지도 같은 층에서만. 2 x contact_m 보다 긴 가까운 카메라 무리는 주축 방향 2 x contact_m 칸으로 잘라 칸마다 실제 카메라의 medoid 에 접점 하나 (가장 큰 칸의 25% 미만 칸은 가까운 칸에 합침); 작은 무리는 예전처럼 평균에 하나. 첫 차례에 약하게(시작 배치) 남은 구간은 뒤에 놓인 구간에 한 번 더 시도 (`retried`). 접점이 하나도 없는 구간은 경고가 아니라 메모 (qa link gate 실패 아님).

### joint/ (joint 가 씀, 12-12)
- `joint/data/`: `images/<구간>__<이미지>` (구간 data_clean 하드링크), `sparse/0` (link 모델, 없으면 merge 배치로 옮긴 구간 모델), `init.ply` (merged/parts 를 구간마다 D = M_link·M_merge⁻¹ 로 옮김, opacity logit ≤ joint.max_opacity_logit, Brush 머리말)
- `joint/building.ply`: 최종 PLY (있으면 `Project.final_ply()` 가 이것, 없으면 merged/building.ply)
- `joint/joint.json`: layout (link|merge), images, init (count, parts, clamped_opacity, moves), max_splats, health (count, nan_rows, inf_rows, translucent_ratio, opacity_q10_50_90), holdout_psnr
- `joint/holdout.json` (joint.holdout_frac > 0): 연속 궤적 덩어리 held-out (trainers/chunksplit.py) 점수

### qa.json (qa 가 씀, 12-12)
- `{"version":1, "ply", "settings", "health", "gates": {health, budget, translucent, holdout?, registration?, placement?, link?}, "door_fog"?, "holdout"?, "partly_registered"?, "link_warnings"?, "warnings", "ok"}` — 경고만, 결과는 그대로 둠
- `settings`: 쓴 `qa` 설정 (`enabled` 빼고), 바뀌면 qa 가 다시 돔. `placement` 는 어떤 구간이 `auto_beside`(다른 구간 옆에만 놓임)면 false, `registration` 은 어떤 구간이 일부만 정합되면 false.
- 최종 PLY 나 `link/link.json`·`merged/layout.json`·`joint/holdout.json`·`floorplan/plan.json` 이 qa.json 보다 새것이어도 qa 가 다시 돔 (`stages/qa.qa_inputs`).

## 5. 함수 모양

```python
class Stage:
    name: str                      # "extract" ...
    scope: "section" | "project"   # merge, report 는 project
    uses_gpu: bool                 # True 면 실행기가 한 번에 하나씩만 돌림
    def outputs(self, ctx) -> list[Path]   # 끝났는지 판단할 파일
    def is_done(self, ctx) -> bool         # 기본: outputs 가 모두 있으면 True
    def run(self, ctx) -> StageResult      # 실패는 예외 대신 StageResult(ok=False, message=...)

class TrainerAdapter:
    name: str
    def detect(self, exe) -> TrainerInfo           # 버전, --help 에 필요한 옵션이 있는지
    def presets(self) -> dict[str, Preset]
    def command(self, exe, data_dir, out_dir, preset, gpu, eval_split=True) -> list[str]
    required_options: list[str]                    # 명령·프리셋·finetune 에 쓰는 긴 옵션 모두 (--help 에 정확히 있어야 함, 앞부분만 맞으면 없음)
    def find_result(self, out_dir) -> Path | None  # 최종 PLY
```

`ctx`는 `StageContext(project, section, cfg, log)`. 단계 순서: extract → prior → poses → register → diagnose → walls → train → snap → cleanup → repair → fill → finetune → (모든 구간 후) merge → link → joint → qa → report. `walls`·`snap`·`repair`는 도면 좌표 구간에서만, `cleanup`은 모든 구간에서 돈다 (`config.cleanup_on`: 기본 Brush 만).
`finetune`은 `finetune.enabled` 이고 학습기가 지원할 때 (`TrainerAdapter.finetune_unsupported == ""`, `finetune_options`·`finetune_command`). `prior`는 `plan.json`과 `path.json`이 둘 다 있을 때만 돈다. `poses`는 `register.mode: external` 이고 직접 준 바깥 자세가 없을 때만.
길 없이 진행 (12-05, `stages.register.route_free` = "import" | "external" | None): `sections[].import_model` 이면 extract·prior·poses 안 돎 (register 가 가져옴);
`register.mode: external` 인데 path.json 이 없거나 못 읽거나 45° 꺾인 곳 체크포인트가 빠졌으면(`pathing.has_checkpoints`) prior 안 돎 (바깥 자세 수평만 정합, 배치는 merge 방 힌트).
GUI `/api/project` sections[] 에 `route_free`·`import_model` (길 대신 "이 영상은 어느 방?" 방 한 번 누르기, 할 일 3단계가 길을 안 요구).

## 6. 작업 규칙

- 외부 도구 옵션 이름은 추측하지 않는다. `--help`/`-h`로 확인하고, 확인한 버전을 코드 주석에 적는다.
- 개발 중 GPU 검증은 짧게(학습 5,000회). 긴 학습은 A가 한 번에 하나씩.
- 커밋 작성자 5undura, 커밋 메시지에 서명 줄 없음. IndoorGS 작업은 `indoorgs` 브랜치.
- 새 의존성은 `pyproject.toml`에 추가하고 이유를 커밋 메시지에 적는다. 시스템 설치(CUDA, VS 등)는 사용자에게 먼저 묻는다.

## 외부 포즈와 학습 실행 (0.2.1)
- register.json `external` (register `mode: external`): `fingerprint`(포즈 요약값), `source_id`(포즈 파일 이름·크기·수정 시각,
  빠른 확인용), `input` 개수(`nonfinite_dropped`·`invalid_dropped`·`bad_K_dropped`). 0.2.0 이 쓴 register.json 에는 fingerprint 가
  없음: 포즈 파일이 모두 register.json 보다 오래됐으면 `fingerprint_backfilled: true` 로 채우고 register 는 완료 유지, 하나라도
  새것이면 register 를 다시 함. fingerprint 가 다르면 다시 함.
- train run.json `last_export`: `--export-every N` 이 전체 스텝을 나누지 못할 때 학습기가 마지막으로 쓰는 스텝
  (floor(전체/N)*N). 전체 스텝과 다를 때만 기록하고, 중간 멈춤 판단은 이 값과 비교함.

