# final_v2 merge 다시 돌린 결과 (2026-12-07 18:22~18:27)

- 코드: `434196d` (방 배치: 영상 처음·끝이 복도에 들어가는 방향으로 180° 동점 깨기, 이음부 맞춤이 카메라 여럿인 모델을 사진 안 빼고 씀). 로컬 고친 코드는 stash 에 둠 (`git stash list`).
- 명령: `indoorgs run C:\3DGS\final_v2 --rerun merge --until merge` -> 성공, 5개 구간 16,270,647개.
- 이전 결과(05:16)는 `C:\3DGS\final_v2\merged_0516_skip\` 로 옮김 (building.ply, layout.json, run_merge.log).
- building 업로드: 드라이브 `3DGS/3_학습결과/5차_최종_v2/` (building.ply, layout.json, run_merge2.log).

## 방마다 한 줄 결론 (손으로 고친 방 없음: manual 4방 모두 null)

| 방 (찍은 방) | 방향 | 이음부 사진 맞춤 | 판정 |
|---|---|---|---|
| room3 (room8) | **맞음** 354.4° (처음·끝 둘 다 복도, corridor_bonus 0.3) | 실패: A 에 붙은 B 사진 1장 (최소 6) | room_hint 만. 문 앞 처음·끝 위치가 3.7 m 떨어짐 -> 조금 어긋남·축척 의심 |
| room4 (room11) | 방향은 **맞음** 200.6° (예전 20.6° 에서 뒤집힘) | **성공 (corridor12)**: 22장 중 inlier 17, 잔차 3.08 cm / 0.46°, 시작 배치와 2.21 m·1.17°·축척 x0.718 | **배치 틀림 의심**: 맞춤 뒤 카메라 90% 가 복도(corr1_1 동쪽 끝) 안, room11 안은 3%. 복도에서 본 그림(room4_door_eye_fromW)에 복도 한가운데 방 스플랫이 떠 있음 -> 비슷한 문에 잘못 붙은 듯 |
| room5 (room2) | **맞음** 27.1° (예전 297.1° 에서 90° 바뀜, 처음·끝 둘 다 복도) | 실패: room4 0장 / corridor12 묶음 조정 뒤 "회전이 맞는 사진 1장" | room_hint 만. 방 67% room2 안, 문은 남쪽 corr1_2·corr1_3 만나는 곳 |
| room6 (room3+room4) | **맞음** 177.5° (처음 복도, 끝 아님: 다른 양문으로 나감) | 거절: room5 0장 / corridor12 퍼짐 0.48 m < 0.5, 시작 배치와 3.31 m > 3.0 | room_hint 만. 방 87% 찍은 방 안 |

## 문마다 캡처 (`captures/`, SuperSplat, 눈높이 1.5 m, 복도에서 방 쪽)

- `d2_room3_doorE_eye.png`: room8 동쪽 문, 문틀·안쪽이 보임.
- `d2_room3_doorW_eye.png`: room8 서쪽 끝, 문 대신 벽·캐비닛만 보임.
- `d2_room4_door_eye_fromW.png`, `_fromN.png`: corr1_1 동쪽 끝. 복도 안에 방 스플랫이 떠서 뿌옇게 겹침.
- `d2_room5_door_eye.png`: 카메라 바로 앞이 벽 (문 위치가 도면과 다름, 또는 방이 남쪽으로 밀림).
- `d2_room6_door_eye.png`: 문이 보이지만 앞에 뿌연 막.
- 위에서 내려다본 캡처는 천장 위 배경 껍질만 보여 뺐음.

## 파일

- `layout_rooms.json`: room3~6 의 source, room_hint (후보 표 candidates 에 `corridor_ends`·`corridor_bonus` 포함), `room_hint_full`, seam_image_align 전체, manual, matrix_4x4.
- `logs/run_merge2.log` (콘솔), `logs/project_merge.log` (전체), `logs/merge_room_lines_last_run.log` (마지막 실행 방 관련 줄).
- `placement_check.json`, `topdown_cameras.png`: 도면 + 방별 카메라, S/E = 영상 처음·끝 5%.
- `seam_work/<쌍>/result.json`, `colmap_tail20.log`.
