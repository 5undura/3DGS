# indoorgs link · joint · qa 첫 실제 실행 (PC_CHECKLIST 5⅞, 12-13 밤)

## 다시 실행 (12-13 10:24 → 16:08) — link 끝, joint 에러로 멈춤
**결론: link 는 끝남 (5시간 44분, 앞 실행의 특징·매칭·room3~5 초기 정렬 재사용). joint 는 `merged/parts/corridor12.ply missing` 으로 바로 실패 (예상대로).
qa·report 는 merge 의 `merged/building.ply` 로 돌았음 → joint10c 와의 비교는 여전히 못 함. room3 은 최종 결과에서도 틀림 (−46.4°, ×0.607, 3.2 m).**

- 공간: `sfmjoint/step2/align_room3~6` (21.6 GB, step2 방별 정렬 중간 파일, 최종은 `result.json`·`full/`) 지움 → C: 43 GB.
- 실행: `indoorgs run C:\3DGS\final_v3_pipe`, 로그 `pipeline_run/rerun/` (pipe_rerun.log, project_link.log, project_joint.log, link.json, contacts.json, init_align.json, qa.json).
- 시간: room6 정렬 10:24→11:18, 전체 번들 조정 2회 11:32→16:08.

### link 최종 (link.json, 시작 배치 대비) vs sfmjoint step2

| 방 | 등록 장수 | link yaw / scale / 이동 | step2 yaw / scale | 재투영 px |
|---|---|---|---|---|
| corridor12 (기준) | 2149 | 0 / 1 / 0 | 기준 | 1.089 |
| room3 | 1326 | **−46.38° / 0.607 / 3.29 m** | +0.06° / 0.987 | 0.841 |
| room4 | 984 | −0.19° / 1.023 / 0.02 m | −0.19° / 1.021 | 0.974 |
| room5 | 1387 | +0.09° / 1.014 / 0.02 m | +0.04° / 1.017 | 0.977 |
| room6 | 1346 | +0.91° / 1.004 / 0.02 m | +0.76° / 1.002 | 0.934 |

- 전체: 7,192 장, 점 2,636,481 개, 재투영 1.093 px (step2 와 비슷한 수준).
- room4·5·6 은 step2 와 yaw 0.15° 안, scale 0.003 안. **"room4 −91°" 는 둘 다 시작 대비 −0.19°** (−91° 는 시작 배치에 이미 들어 있는 회전).
- **room3: 처음 24장 (퍼짐 0.14 m) 초기 정렬이 틀린 채로 1326장이 그 위에 등록되고 번들 조정도 그 배치를 유지.** link 경고 ("start was off, or a wrong attachment: check doors") 는 나왔지만 weak/broad 재시도는 안 돎. 재투영이 낮아 (0.84 px) 재투영만으로는 못 잡음.
- qa gate: `link: false` (경고 20개), health·budget·translucent 는 true.

### 접점 (contacts) — 7개 문 근처인가: 아님
- 27개 모두 도면 문 4곳 (23.53,14.89) (22.33,15.20) (23.53,16.53) (13.30,15.20) 에 모든 방 쌍으로 붙음. 7개 실제 문 (room3 y0_16.16·18.70, room4 y1_22.27, room5 y0_23.59, room6 y0_26.28·28.63·29.87) 근처가 아님.
- 공유 3D 점 (tracks): corridor12–room4 4598/4981/1767, corridor12–room5 5635/5348/6352, corridor12–room6 351/0/137, room5–room6 38/0/0, **corridor12–room3 및 room3–* 전부 0**, room4–5·room4–6 0.
  → 실제로 연결을 만든 건 corridor12–room4/5 뿐. room3 은 어떤 접점에서도 공유 점이 없음.

### joint · qa
- joint 로그 끝:
```
[16:08:17] joint: previous folder -> joint_prev_20261213_160817
[16:08:32] joint: failed joint init: C:\3DGS\final_v3_pipe\merged\parts\corridor12.ply missing (merge.write_parts: true, or joint.init: points)
```
- qa (joint 결과가 없어 merge 의 `merged/building.ply` 를 봄): 13,180,460 스플랫, 반투명 63.1%, 경고 20 (모두 link). 전체 결과 `result: FAILED`, exit 1.
- joint10c 비교 (스플랫 수, 반투명, 문 안개, NaN): **joint 결과가 없어 못 함.** 지시대로 코드·설정 안 고침.

### 다음에 필요한 것 (판단은 사용자)
1. joint 시작점: `merge.write_parts: true` 로 merge 를 다시 돌리지 않고 parts 를 만드는 방법, 또는 `joint.init: points`.
2. room3 정렬: 도면 문 → 구간 대응을 고치거나, room3 초기 정렬에 퍼짐·inlier 검사 (24장/0.14 m 가 weak=False 로 통과).
3. 큰 이동 경고 (room3 3.3 m, ×0.6) 가 나오면 link 결과를 쓰지 않거나 멈추게 하기.

---
## 첫 실행 (12-13 02:46 → 05:39 실패)

**결론: link 단계가 05:39 에 에러로 멈춤 (`buffer is smaller than requested size`). 원인은 C: 디스크가 가득 참 (link 작업 폴더 46 GB).
joint 는 link 결과 없이 merge 배치로 넘어가려 해서 실행을 멈춤. qa 는 안 돌았음. 지시대로 코드는 고치지 않음.**
그 전까지 본 것: room4·room5 초기 정렬은 sfmjoint step2 와 거의 같음, **room3 은 틀림 (yaw −46°, scale 0.61)**, **접점 27개가 7개 문이 아니라 도면 문 4곳에 모든 방 쌍으로 생김 (카메라 쌍 0)**.

## 준비
- `git pull` (0f8200d: link, joint, qa 단계). `C:\3DGS\final_v3` 는 안 건드림.
- 사본 `C:\3DGS\final_v3_pipe`: project.yaml, merge_bounds.json 복사, `merged/`, `floorplan/`, `sections/<s>/data_clean` 하드링크
  (data_clean/images 는 원본과 같은 곳을 가리키는 junction).
- 처음 `indoorgs status` 사본: **merge = done**, 그러나 구간 단계 register·diagnose·train·fill 이 `-`(할 일) → 그대로 run 하면 구간 정합·학습부터 다시 돎.
  원본 status 는 모두 done 이라, 그 단계들의 결과물 (`data/sparse`, `diagnose.json`, `scope.json`, `train/lichtfeld_default/*` 파일, `fill/`, `walls/`) 도 하드링크 → 사본 status 가 원본과 같아짐 (merge done, link/joint/qa/report 할 일).
- 실행: `indoorgs run C:\3DGS\final_v3_pipe` (`chain_pipe.ps1`, 4차 학습 chain4 가 끝난 02:46 에 시작). 로그 `pipeline_run/` 에 복사.

## link (02:46 → 05:39 실패)
- `link: reference corridor12, order ['corridor12', 'room3', 'room4', 'room5', 'room6'], 27 contacts`. 특징 추출 → 매칭 → 방마다 접점 정렬 3라운드.

| 방 | 등록 장수 (라운드 1/2/3) | 맞춤 (n / inlier / 퍼짐) | link 초기값 vs 시작 (yaw / scale / 이동) | sfmjoint step2 (yaw vs ref / scale vs ref) |
|---|---|---|---|---|
| room3 | 2 / 10 / 24 | 24 / 17 / 0.14 m | **−46.4° / 0.607 / 3.29 m** (weak 표시 없음) | +0.06° / 0.987 |
| room4 | ? / 949 / 984 | 984 / 779 / 0.90 m | −0.20° / 1.022 / 0.01 m | −0.19° / 1.021 |
| room5 | 905 / 1315 / 1329 | 1329 / 958 / 0.91 m | +0.14° / 1.017 / 0.02 m | +0.04° / 1.017 |
| room6 | 210 / (reg2 쓰다 디스크 가득) | — | — | +0.76° / 1.002 |

- room4·room5 는 step2 와 yaw 0.1° 안, scale 0.001 안으로 같음. 체크리스트의 "room4 −91°" 는 step2 result.json 의 시작 대비 값으로는 −0.19° (−91° 는 시작 배치가 이미 담고 있는 방 회전으로 보임) → link 도 같은 값.
- **room3 은 24장 (퍼짐 0.14 m) 으로 정렬해 크게 틀림. 그런데 `weak=False`** → 최소 장수뿐 아니라 퍼짐·inlier 비율 검사가 필요해 보임.
- 접점 (`pipeline_run/contacts.json`): **27개 모두 `kind: door`, `n: 0`** (카메라 쌍 없음). 위치는 도면 문 4곳 (23.53,14.89) (22.33,15.20) (23.53,16.53) (13.30,15.20) 뿐이고,
  **모든 방 쌍 (corridor12–room3/4/5/6, room3–4, …) 에 같은 문이 붙음**. `floorplan/plan.json` 의 문은 `corr1_1, corr1_2, corr1_3, room5, room7` 사이 5개로 구간 이름과 안 맞음
  → 7개 실제 문 (step2: room3 y0_16.16·18.70, room4 y1_22.27, room5 y0_23.59, room6 y0_26.28·28.63·29.87) 근처가 아님. room3 정렬이 약했던 이유로 보임.
- broad 재시도: 로그에 없음 (room3 이 24장으로 weak 판정을 안 받아 안 돈 것으로 보임).
- 실패 로그 마지막:
```
[05:26:58] room6 (contacts) register round 1: 210 images
[05:26:58] colmap point_triangulator
[05:39:04] colmap image_registrator
[05:39:44] link: failed link failed: buffer is smaller than requested size (work kept in C:\3DGS\final_v3_pipe\link, rerun continues)
[05:39:44] joint.layout link: no link result (link off or not run) -> merge's placement
```
  `link/align_room6_contacts/reg2/points3D.bin` 이 171 MB 에서 잘림 (reg1 은 243 MB), 그 시각 C: 남은 공간 0 B. image_registrator 는 exit 0.
- 디스크: link 작업 폴더 46 GB (방마다 reg/tri 모델 1 GB 안팎 × 라운드). 지운 것: 내 디버그 PLY, 4차 시작점 원본 (`init_full.ply`, 다시 만들 수 있음), 4차 연결 중간 (`v4_up/sfmlink/align_*`, `full/ba1·tri*`). 지금 남은 공간 22 GB — 다시 돌리려면 더 비워야 함.

## joint · qa
- joint: link 실패 뒤 merge 배치로 시작 (`joint.layout link: no link result -> merge's placement`), 이미지 하드링크 중 멈춤 (내가 중단). 지시한 비교 (link 배치) 가 아니고 디스크도 없어서.
- `merged/parts/<구간>.ply` 가 사본·원본 모두 없음 → 그대로 갔으면 joint init 에서 `merged/parts/... missing (merge.write_parts: true, or joint.init: points)` 로 멈췄을 것 (코드 확인, 실행으로는 미확인).
- qa: 안 돌았음. joint10c 와의 비교 (스플랫 수, 반투명, 문 안개, NaN) 없음.

## 다음에 필요한 것 (고치지 않음, 판단은 사용자)
1. C: 공간 50 GB 이상 확보, 또는 link 가 끝난 라운드 모델을 지우게 하기.
2. 도면 문 → 구간 연결: plan.json 의 방 이름 (corr1_1, room7 …) 과 구간 이름 (corridor12, room3 …) 대응. 지금은 모든 쌍에 모든 문이 붙음.
3. 정렬 weak 판정에 퍼짐·inlier 비율 넣기 (room3 24장 / 0.14 m 가 통과).
4. joint 시작점: merge 다시 돌리지 않고 `merged/parts` 를 만드는 방법, 또는 `joint.init: points`.
5. 다시 돌리면 `indoorgs run C:\3DGS\final_v3_pipe` 가 link 를 이어 함 (로그: "work kept ..., rerun continues").
