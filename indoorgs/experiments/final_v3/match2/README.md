# final_v3 match2 — 방 배치 자동 맞추기 2판 (12-09)

`room_place/corridor_match.py` 2판(돌림 ±3°, 스케일 1.0 고정, 이음매 자세로 교차 확인)으로 room3~6 을 corridor12 에 맞춘 기록. 이어서 그 값으로 merge2 를 돌림.

| 방 | 고른 후보 | 돌림 | 이동 (m) | 점수 | 판정 |
|---|---|---|---|---|---|
| room3 | start (뚜렷한 봉우리 1개) | −1.8° | 3.28 | 0.380 | ok |
| room4 | 못 고름 (1·2등 비율 0.87~0.96) | 2.0° | 2.00 | 0.394 | 실패 |
| room5 | 못 고름 (1·2등 비율 0.95~0.98) | −3.5° | 3.65 | 0.519 | 실패 |
| room6 | start, 이음매 자세와 일치 | −1.0° | 3.74 | 0.528 | ok |

- room4·5 는 후보 점수가 서로 비슷해 자동으로 못 고름. 값은 1등 후보로 적혔지만 쓰지 않음.
- merge2 는 2개 방만 옮기고 끝남 (`merge2.log`, `progress.txt`). 위에서 본 비교는 `topdown_m1_vs_m2.png`, SuperSplat 캡처는 `supersplat/`.
- 이후 match3 값을 merge7 에서 써 봤으나 room3 이 room5 위로 가서 버림 (`3_train/README.md` 12-09 merge7). 방 배치는 최종적으로 SfM link 로 바뀜 (`NIGHT_sfmjoint*.md`).
