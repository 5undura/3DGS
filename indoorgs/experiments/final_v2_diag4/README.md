# final_v2 진단 4 — merge4 (방 스케일) + 방 안쪽 메시 (12-08)

- `logs/run_merge4.log`: final_v2 에서 방 스케일을 맞춘 merge4. 모든 구간 register~fill 완료, merge done, `result: ok`. 그때 배치는 `layout.json`.
- `rooms_infill/`, `rooms_infill2/`: room3~6 Lichtfeld 결과에서 "카메라가 다니는 빈 곳 / 막힌 곳" 복셀 메시를 만든 기록 (voxel 0.07, 카메라 400장).
  - 1판은 카메라가 막힌 칸 안에 들어가는 경우가 있었음 (room3 4대, room4 1대, room5 9대).
  - 2판은 카메라 주변 0.3 m 를 빈 곳으로 강제(`cam_radius 0.3`) → 모든 방 0대. 나머지 숫자(삼각형 56만~78만)는 거의 같음.
- 이 메시는 이후 final_v3 의 바탕층(`fill_with_backdrop`) 방식으로 대체됨.
