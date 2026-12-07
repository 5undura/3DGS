# final_v2 merge 세 번째 (코드 31fc8c2, 2026-12-07 21:15~21:18)

- 31fc8c2 = 사진 맞춤 뒤 방이 찍은 방을 벗어나면 그 맞춤을 안 씀.
- 명령: `indoorgs run C:\3DGS\final_v2 --rerun merge --until merge` -> 성공, 5개 구간 15,782,315개 (로그 `logs/run_merge3.log`).
- 이전 merged (18:27) 는 `C:\3DGS\final_v2\merged_1827_skip\` 로 옮김. 이음부 사진 맞춤 캐시(`seam_work`)는 거기서 복사해 씀 (하드 링크 아님).
- **room4: "맞춘 뒤 카메라가 찍은 방 ['room11'] 을 벗어남 (방 안 64% -> 7%, 비슷한 다른 문에 붙은 듯) -> 안 씀"** 이 나옴. 그다음 room3 와 맞춤도 0장이라 room_hint 배치 그대로.

## 방마다 (손으로 고친 방 없음, manual 모두 null)

| 방 (찍은 방) | 방향 | 이음부 사진 맞춤 | 배치 (placement_check / topdown) | 문 캡처 | 위치 손보기 |
|---|---|---|---|---|---|
| room3 (room8) | 맞음 354.4° | 실패 (1장) | 방 안 76%, 처음·끝 복도 안. 처음·끝이 3.7 m 떨어짐 | `room3_doorE`: 문틀과 방 안이 보이지만 문 오른쪽에 방 스플랫이 복도로 삐져나와 뿌연 덩어리. `room3_doorW`: 문 없음 (벽·캐비닛) | **필요** (같은 문이면 처음·끝 3.7 m 가 0 이어야 함. 동쪽 문 기준으로 옮기고 축척 확인) |
| room4 (room11) | 맞음 200.6° (문이 북쪽 corr1_2 로) | 거절: 찍은 방 벗어남 | 방 안 59%, 처음·끝 corr1_2 남쪽 가장자리 | `room4_fromN`: 복도 가운데 뿌연 덩어리 (방 스플랫이 복도 쪽으로 겹침), `room4_fromW`: 문 왼쪽에 얼룩 | **필요** (문 위치가 room11 북쪽 벽과 맞는지, 겹침 없애기) |
| room5 (room2) | 맞음 27.1° | 실패 (room4 0장, corridor12 회전 맞는 사진 1장) | 방 안 67%, 처음·끝 corr1_2·corr1_3 만나는 곳 | `room5_fromS`: 나무 문틀 문이 또렷이 보임, 문 안이 조금 뿌옇지만 넷 중 가장 자연스러움 | **조금** (문 안쪽 이어짐만 확인) |
| room6 (room3+room4) | 맞음 177.5° | 거절 (corridor12 퍼짐 0.48 m, 시작 배치와 3.31 m) | 방 안 87%, 처음 복도·끝 방 안 | `room6_fromS`: 눈앞에 나무 기둥·가로대가 크게 걸림 = 방 스플랫이 복도 쪽으로 나와 있음 | **필요** |

## 파일

- `layout_rooms.json` (room_hint 후보 표 `corridor_ends`·`corridor_bonus` 포함, seam_image_align 전체), `placement_check.json`, `topdown_cameras.png`
- `captures/d3_*.png`: SuperSplat, 눈높이 1.5 m, 복도에서 문 쪽
- `logs/run_merge3.log`, `logs/project_merge.log`, `logs/merge_room_lines_last_run.log`, `seam_work/<쌍>/result.json`·`colmap_tail20.log`
