# LingBot-Map 2.0 자세 시험 (12-02, 실험용)

COLMAP incremental 정합 대신(또는 같이) **LingBot-Map 2.0** (Robbyant) 영상 자세를 쓸 수 있는지 본다.
목표: 복도 1·2 에서 LingBot 자세가 COLMAP 보다 나은지 (순간이동·재방문 이중상·축척 흐름).

- 코드: github.com/Robbyant/lingbot-map-v2, 가중치 HF `robbyant/lingbot-map-v2-base-streaming`
- **라이선스 CC BY-NC 4.0 (비상업)**: 코드·가중치 모두. 연구·시험용으로만 쓰고 결과물(PLY)을 상업적으로 쓰지 말 것.
  저장소에는 LingBot 코드·가중치를 넣지 않음 (출력 npz 를 읽는 코드만).
- 요구: CUDA GPU (BF16), torch ≥ 2.8, `flashinfer-python` (Linux 전용) → Windows 실습실 PC 는 **WSL2 Ubuntu** 에서. 설치 순서는
  [`docs/PC_CHECKLIST.md`](../../docs/PC_CHECKLIST.md) 1⅞.
- 공개 가중치는 **루프 보정(GCR) 없는 온라인 모델**: 다시 지나간 곳에서 드리프트가 남을 수 있음 → 그래서 비교 도구로 먼저 확인.

## 출력 형식 (클론한 저장소 코드로 확인, 실행은 안 함)
`python infer.py --checkpoint <..>/model_weights.pt --config <..>/config.json --images <폴더> --output <새 폴더>`

| 파일 | 내용 |
|---|---|
| `manifest.json` | `status` (`running`/`failed`/`complete`), `image_paths` (파일 이름 자연 순서), `input_wh` (처리 크기, 기본 512x288), `pose_convention: C2W`, `scene_scale: arbitrary`, `completed_outputs` |
| `<시작:06d>_<끝:06d>.npz` | `poses_c2w` [N,4,4], `intrinsics` [N,3,3] (처리 크기 기준, 주점 가운데), `raw_indices`, `depth`, `depth_conf` |

- 카메라 축 OpenCV (x 오른쪽, y 아래, z 앞) = COLMAP 과 같음. 축척·원점은 제멋대로.
- 사진은 덮기 크기 바꿈 + 가운데 자르기 (`cover_resize`). 4K 16:9 → 512x288 은 자르기 없음. 읽을 때 원래 크기로 되돌림.
- 우리 프레임 이름 `f_<순번 5자리>_<원본 번호 6자리>.jpg` (`stages/extract.py`) 은 자연 순서 = 순번 순서 → 시간 순서 그대로.
- 첫 묶음 8장(scale_frames), 그 뒤 1장씩 npz. 기억 프레임은 `ceil(N/320)` 장마다 (1,100장이면 4장마다, 281장 < max_frames 1024).

읽기: `src/indoorgs/colmap/external_poses.py` (`read_external`: LingBot 폴더 또는 일반 `poses.json`).

## 1. 비교 (`compare_poses.py`)
```
python experiments\lingbot\compare_poses.py --lingbot <LingBot 출력> --project <프로젝트 사본> --section corridor1 --out <새 폴더>
```
- COLMAP 모델은 `--colmap` 으로 주거나, 없으면 프로젝트 `register.json` 의 `model` (예: `sparse_refined/0`)
- 재방문 에피폴라는 프로젝트의 `colmap\db.db` (또는 `--db`) 먼 짝(번호 차 30 넘게, inlier 30 이상)의 일치점으로 잼 = 출처와 무관한 기준
- 출력: `compare.json`, `summary.txt` (한국어 요약 + 대략 판단), `trajectories.png` (matplotlib 없으면 `.svg`)

| 항목 | 뜻 |
|---|---|
| 맞춘 뒤 위치·회전 차 | LingBot → COLMAP 닮음 변환(회전은 카메라 방향 평균, 축척·이동은 중심, 먼 것 빼며 반복) 뒤 사진마다 차 |
| 순간이동 / 회전 튐 | 이웃 사진 이동이 중앙 걸음 x 6 넘음 / 회전이 장당 25° 넘음 (번호 간격으로 나눔) |
| 재방문 상대 자세 차 | 시간은 멀고 자리는 가까운 짝에서 두 출처의 상대 이동·회전 차 (어느 쪽이 틀렸는지는 안 알려 줌) |
| 재방문 에피폴라 | DB 먼 짝 일치점의 에피폴라 오차 (두 출처 공통 짝). 2 px 이하 비율이 높을수록 재방문이 맞음 |
| 동선 맞춤 | 짐벌 수평 + 요·축척·이동을 동선에 (register 와 같은 식). 대충 그린 동선이면 0.5~0.8 m 는 정상 |
| 축척 흐름 | 100장마다 동선 거리 / 출처 거리. COLMAP 보다 크게 흔들리면 LingBot 드리프트 |

판단 규칙 (`verdict`): 재방문 에피폴라(2점) > 순간이동·회전 튐(1점) > 축척 흐름(1점). 점수만 믿지 말고 3D 로 이중상 자리를 볼 것.

## 2. 정합에 쓰기 (`register.mode: external`, 실험용)
```yaml
register:
  mode: external
  external_poses: lingbot/{section}     # 프로젝트 폴더 기준, {section} = 구간 이름. 없으면 sections/<구간>/external
  # external_finish: ba                 # ba(기본) | prior_mapper(동선 제약 BA, 동선 있을 때만) | none
  # external_scale: null                # 동선이 없을 때 LingBot 1 단위 = 몇 m
```
흐름 (`stages/register.py` `_map_external`): 바깥 자세 읽기(특징점 전에 먼저, 사진의 50% 미만이면 실패) → 특징점 + sequential
→ 바깥 자세를 동선에 맞춤(동선 없으면 수평만) → 그 위치·방향으로 짝 후보(`anchored_max_dist_m` 등 anchored 설정 그대로) → `matches_importer`
→ `db_external.db` 사본에서 바깥 자세 회전과 10° 넘게 다른 짝 삭제 → 초기 모델(`colmap\external\init`, 초점은 LingBot)
→ `point_triangulator`(자세 고정) → `bundle_adjuster` ↔ `point_triangulator` → 나머지 등록 → 동선 맞춤 → 바닥 → **재방문 보정** → undistort.
COLMAP 명령·옵션은 anchored·재방문 보정에서 이미 쓰는 것만. 기본값(`two_pass`)은 그대로.

## 남은 것
- 실제 영상에서 아직 안 돌림 (이 PC 는 GPU 없음). 실습실 RTX 5090 에서 시간·결과 확인 필요
- LingBot 초점(내부 파라미터)이 맞는지: 정합 뒤 `bundle_adjuster` 가 초점을 고치는지 (기본 옵션) 확인
- LingBot depth 로 바닥 높이 → 축척 단서는 아직 안 씀 (지금은 동선 맞춤 + scale_cue)
