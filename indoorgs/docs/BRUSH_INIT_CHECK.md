# Brush 0.3.0: 초기 가우시안 PLY 와 가지치기·밀도 증가 확인 (평평한 벽 seed 실험 준비)

확인 대상: `C:/tools/brush/brush_app.exe` (0.3.0, 해시는 TOOLS_PIN.md), 소스 `ArthurBrussee/brush` 태그 `v0.3.0` (커밋 3edecbb).
`--help` 전체 출력: [BRUSH_HELP_0.3.0.txt](BRUSH_HELP_0.3.0.txt). 줄 번호는 v0.3.0 기준.

## 결론

| 질문 | 답 |
|---|---|
| COLMAP 폴더 학습 때 points3D 대신 초기 가우시안 PLY 를 읽나? | **읽음.** 데이터 폴더 안 `.ply` 가 1개면 그 파일, 여러 개면 이름이 정확히 `init.ply` 인 파일. points3D 를 대체함 |
| 쓰는 필드 | `x y z` (필수), `scale_0..2` (log), `rot_0..3`, `opacity` (logit), `f_dc_0..2` + `f_rest_*` 또는 `red green blue`. 각 필드는 **있으면 그대로**, 없으면 기본값 |
| 크기 초기값 (PLY 에 scale 없을 때, points3D 일 때) | kNN: 가장 가까운 2점 거리 평균의 절반, `[1e-3, 장면 중간 크기×0.1]` 로 자름, 세 축 같음 |
| 불투명도 초기값 (없을 때) | 고정 범위 무작위: sigmoid 기준 0.1~0.25 균등 |
| 회전 초기값 (없을 때) | 무작위 (정규분포 4개를 정규화) |
| 특정 묶음만 밀도 증가 끄기 | **없음.** 옵션·소스 모두 전체 공통 기준. 묶음별 마스크나 고정(freeze) 기능 없음 |

## 1. 초기 PLY 를 읽는 규칙

`crates/brush-dataset/src/formats/mod.rs`
- 51–61: 먼저 COLMAP (`colmap::load_dataset`), 아니면 nerfstudio json 으로 데이터를 읽음. COLMAP 쪽 init 은 points3D.
- 63–74: 데이터 폴더(VFS 전체, 하위 폴더 포함) 의 `.ply` 목록에서
  - 1개뿐이면 그 파일 (이름 상관없음),
  - 여러 개면 파일 이름이 `init.ply` 인 것.
  - 여러 개인데 `init.ply` 가 없으면 PLY 무시, points3D 사용.
- 76–86: 고른 PLY 가 있으면 `load_splat_from_ply(reader, subsample_points)` 결과로 **COLMAP points3D init 을 덮어씀**.
  로그: `Using ply ... as initial point cloud.`

주의: 데이터 폴더에 다른 PLY (예: `sparse/0/points3D.ply`) 가 하나만 있으면 그게 init 이 됨. seed 실험은 `init.ply` 로 이름 붙일 것.
IndoorGS finetune 은 이미 이 방식 (`stages/finetune.py` 173–187: 데이터 보기 폴더에 `init.ply` 하드링크).

`crates/brush-dataset/src/formats/colmap.rs` 166–231 (`try_load_init`): PLY 가 없을 때의 경로.
`points3D.txt` / `points3D.bin` 의 위치·RGB 만 씀 (218: `Splats::from_raw(positions, None, None, Some(colors), None)`) →
크기·회전·불투명도는 아래 기본값. `--subsample-points` 로 n 개마다 1개 (199).

## 2. PLY 필드 (brush-serde)

`crates/brush-serde/src/import.rs` 205–282:
- 214–222: `scale_0`, `rot_0`, `opacity` 가 헤더에 **있을 때만** 읽음 (`has_property`). 없으면 None → 기본값.
- 223–232: 색은 `f_rest_*`, `f_dc_*`, `r g b`, `red green blue` 개수로 SH 개수 결정.
- 245–254: `red green blue` 가 있으면 그걸 SH DC 로 바꿔 `f_dc` 를 덮어씀 (RGB 우선).
- 264–271: scale·rot·opacity 를 그대로 모음 → 277 `Splats::from_raw(...)`.
- `ply_gaussian.rs` 60–176: 필드 이름 (`x y z`, `scale_0..2`, `opacity`, `rot_0..3`, `f_dc_0..2`, `f_rest_0..44`).
  48–53: u8/u16 형식이면 0~1 로 바꿈 (u8 은 /254).
- 값의 뜻은 일반 3DGS PLY 와 같음: scale 은 log, opacity 는 sigmoid 전 값 (`from_raw` 가 그대로 log_scales, raw_opacities 로 씀).

시작 후 처리 `crates/brush-process/src/train_stream.rs`:
- 94–103: init 이 있으면 그대로, 없으면 카메라 범위×1.25 안에 무작위 (`from_random_config`).
- 105: `with_sh_degree(--sh-degree)` 로 SH 차수만 맞춤. 나머지 값은 손대지 않음.

## 3. 값이 없을 때 기본값

`crates/brush-render/src/gaussian_splats.rs` `Splats::from_raw` 96–188:
- 크기 108–142: `bounds_from_pos(0.75, ...)` 의 중간 크기 `median_size`. 각 점마다 BallTree 최근접
  (자기 제외) 2개 거리 평균 × 0.5 (134), `clamp(1e-3, median_size × 0.1)` 후 log (135). 세 축 같은 값 (137).
- 회전 148–156: 정규분포 4개를 정규화 (무작위).
- 색 158–166: 없으면 0.5.
- 불투명도 168–179: 없으면 `Uniform(inverse_sigmoid(0.1), inverse_sigmoid(0.25))` (고정 범위 무작위).

## 4. 가지치기·밀도 증가 옵션 (기본값은 --help 와 `crates/brush-train/src/config.rs`)

| 옵션 | 기본값 | config.rs | 하는 일 |
|---|---|---|---|
| `--refine-every` | 200 | 52–53 | 이 반복마다 가지치기 + 증가 (train.rs 337) |
| `--growth-grad-threshold` | 0.00004 | 56–57 | 이 값 넘는 기울기 누적 스플랫이 증가 후보 (399) |
| `--growth-select-fraction` | 0.1 | 61–62 | 후보 중 실제로 늘릴 비율 (408–409) |
| `--growth-stop-iter` | 15000 | 65–66 | 이 반복 전까지만 증가 (398). 시작 반복 옵션은 없음 (`iter > 0` 이고 refine_every 배수면 첫 refine) |
| `--max-splats` | 10000000 | 11–12 | 증가 상한 (413–415) |
| `--mean-noise-weight` | 40 | 23–24 | 거의 투명한 스플랫 위치에 잡음 (train.rs 290–315, 가중 (1-불투명도)^100) |
| `--opac-loss-weight` | 1e-9 | 73–74 | 불투명도 손실 |
| `--scale-loss-weight` | 1e-8 | 77–78 | 크기 손실 |
| `--aux-loss-time` | 0.9 | 81–82 | 위 두 손실을 전체의 이 비율까지만 (train.rs 142–143) |

옵션이 아닌 고정값 (`crates/brush-train/src/train.rs`):
- 42: `MIN_OPACITY = 2/255`. 356–360: 불투명도가 이보다 낮으면 가지치기.
- 361–367: log 크기 한 축이라도 -15 미만이면 가지치기.
- 369–378: 범위 중심에서 한 축이라도 `median_size × 10` 넘게 떨어지면 가지치기. 범위는 75% 백분위 (70, 87, 434).
- 346 주석과 같이 **가지치기는 growth-stop-iter 뒤에도 계속** 됨 (refine_every 마다).
- 386–396: 가지치기한 수만큼 불투명도 비례로 다시 뽑아 복제 (증가가 멈춘 뒤에도).
- 447–540 `refine_splats`: 복제할 때 원본·복제본 둘 다 크기를 √2 로 나누고 (486, 509–513), 불투명도를
  `1-√(1-α)` 로 낮추고 (488–491, 515–519), 위치는 자기 크기의 정규분포(σ 0.5) 만큼 반대로 벌림 (496–508).

## 5. 특정 묶음만 밀도 증가 끄기

없음. `--help` 에 해당 옵션 없음. `refine_if_needed` (train.rs 332–445) 의 가지치기·증가 마스크는 불투명도·크기·범위·기울기로만 만들고,
스플랫별 고정 표시나 그룹을 받는 입력이 없음 (brush-train 안 `mask` 는 이미지 알파 마스크 `alpha_is_mask` 뿐).
PLY 에 추가 필드를 넣어도 import 는 위 필드만 읽음.

전체에 대해서는 가능: `--growth-stop-iter 0` (또는 `--start-iter` 이하) 이면 증가 없음. 단 가지치기와 그만큼의 재복제는 남음
(벽 seed 가 불투명도 2/255 아래로 떨어지면 지워지고 다른 곳 스플랫이 복제됨). 묶음별로 다르게 하려면 Brush 수정이나 따로 학습 후 합치기가 필요.
