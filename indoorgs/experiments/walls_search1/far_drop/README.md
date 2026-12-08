# search1: 먼 스플랫 keep vs drop (2026-12-08)

search1 (`joint_c12_search1`, 벽 탐색 1.0 m) 의 merge 에서 **merge.far_action keep → drop 하나만** 바꿨어요.
학습과 fill 은 다시 돌리지 않았어요.

- 프로젝트: `C:\3DGS\joint_c12_search1_drop`
  - 설정·로그는 복사했고, `sections` 는 원본으로 가는 정션(읽기만)이에요. `merged` 는 새로 만들었어요.
  - merge 뒤 원본 `joint_c12_search1` 의 sections·merged 에서 바뀐 파일은 없어요.
- project.yaml 에 `merge: {far_action: drop}` 을 넣었어요.
- `indoorgs run C:\3DGS\joint_c12_search1_drop --rerun merge --until merge` → exit 0 (`logs/run_drop.log`).
  - `dropped 67,111 far floating splats outside captured area` → 6,013,347개 (keep 6,080,458개).

## 비침 측정

- `pixel_holes.py <building.ply> --layout <각자 merged/layout.json> --cams corridor12=<search1 data_clean> --radius 300`
- 반경 300 m 라서 먼 스플랫도 모두 그려요.
- 결과: `pixel_holes_r300_keep.json`, `pixel_holes_r300_drop.json`, `logs/pixel_holes_r300_*.log`.

| | keep | drop |
|---|---|---|
| 분홍 전체 | 0.0% | 0.09% |
| 비침 전체 | 0.01% | 0.22% |
| 최악 분홍 | 0.0% | 7.42% |
| 숙임 −60° 분홍 / 비침 | 0.0% / 0.01% | 0.0% / 0.04% |
| 숙임 −20° 분홍 / 비침 | 0.0% / 0.0% | 0.12% / 0.25% |
| 숙임 +20° 분홍 / 비침 | 0.0% / 0.01% | 0.15% / 0.36% |
| 눈앞 가림 | 31.52% | 31.52% |

- 먼 스플랫(67,111개)이 반투명 면 뒤를 가려 주는 배경 껍질 역할을 해요.
- 빼면 비침이 0.01% 에서 0.22% 로 늘어요. 위를 볼 때(+20°) 차이가 가장 커요. **keep (지금 기본값) 유지.**
- 이 측정은 `../train/` 의 pixel_holes 와 기준이 달라요. 그쪽은 `layout_v6_x_J2merge.json`, 복도 1·2 따로 카메라, 반경 기본값을 썼어요. 그래서 숫자를 서로 바로 비교하면 안 돼요.
