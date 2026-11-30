"""project.yaml 읽기·검사. 필드와 기본값은 이 파일이 기준 (CONTRACT.md 4절)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


@dataclass
class Tools:
    colmap: str | None = None       # COLMAP 4.x (Windows CUDA 빌드의 COLMAP.bat)
    brush: str | None = None        # brush_app.exe (기본 학습기)
    lichtfeld: str | None = None    # LichtFeld-Studio.exe (있으면 고화질 옵션)
    python: str = "python"


@dataclass
class Section:
    name: str
    video: str
    # 촬영 범위: 이 영상이 찍은 plan.json 방 id. 비면 자동(카메라가 들어 있는 방). GUI 는 sections/<name>/scope.json 에 씀
    # (둘 다 적고 다르면 오류, scope.py). walls 가 면을 만들 방, merge 가 자를 범위
    rooms: list[str] = field(default_factory=list)


@dataclass
class ExtractCfg:
    min_diff: float = 4.0
    sharp_ratio: float = 0.8
    # 최대 장수 (0 = 제한 없음). 넘으면 시간·움직임(회전) 기준으로 고르게 솎음 (stages/extract.thin_candidates).
    # 1100: 예전 4차 복도 1 정합이 1,100장(1,084 등록)으로 잘 됐고 매칭 25분. 2,878장은 3060 Ti 에서 매칭 10시간 넘게 멈춤,
    # 방 1,380장도 한 번 정합 약 9 h (experiments/e2e_v4/SPEED.md). 사진 수에 정합 시간이 초선형으로 늘어남
    max_frames: int = 1100


@dataclass
class RegisterCfg:
    matcher: str = "sequential"      # sequential | exhaustive
    mapper: str = "incremental"      # incremental | global  (복도 1 실험: global 은 못 씀)
    use_floorplan_prior: bool = True  # plan.json + path.json 이 있을 때만 의미 있음
    camera_model: str = "OPENCV"
    # 특징점·짝짓기 COLMAP 옵션을 그대로 덧붙임 (예: 학습된 특징점 ALIKED·LightGlue 시험. 이름은 PC 에서 -h 로 확인한 것만).
    # extract_args -> feature_extractor, match_args -> 모든 *_matcher 와 matches_importer. 바꾸면 특징점부터 다시 (db.db 는 옆으로 옮김)
    extract_args: list[str] = field(default_factory=list)
    match_args: list[str] = field(default_factory=list)
    seq_overlap: int = 20             # sequential 일 때 앞뒤 몇 장과 매칭
    loop_detection: bool = True       # sequential 일 때 같은 곳 다시 지나면 연결 (어휘 트리 필요)
    vocab_tree: str | None = None     # 어휘 트리 파일 (없으면 COLMAP 이 인터넷에서 받음, 오프라인이면 루프 검출 없이 다시)
    # 두 번 정합 + 동선 자세로 짝 검증 (위치 제약이 있을 때만. experiments/prior_matching/RESULTS.md).
    # 1차: 앞뒤 seq_overlap 장 짝 + pose_prior_mapper -> 후보 짝 추가(spatial, matcher=exhaustive 면 exhaustive)
    # -> DB 사본에서 1차 자세와 안 맞는 짝 삭제 -> 2차 정합 -> 수평 맞추고 제약에 다시 맞춤. 끄면 예전 한 번 정합
    pair_verify: bool = True
    verify_max_distance: float = 12.0  # 후보 짝: 제약 위치 이 거리(m) 안 (6 m·80장은 부족했음, 8 m 까지는 됨)
    verify_max_neighbors: int = 300    # 후보 짝: 사진마다 가까운 순 최대 장수 (COLMAP 은 0 을 못 받음)
    # 후보 짝 고르기 (matcher=exhaustive 면 무시). spatial = spatial_matcher 가까운 순 verify_max_neighbors 장.
    # strata = 위치 제약으로 strata_near_m 안 모두 + 그 밖 verify_max_distance 까지 strata_band_m 띠마다 strata_every 장에 1장
    # -> matches_importer (colmap/strata.py, SPEED.md 5절)
    candidates: str = "spatial"
    strata_near_m: float = 3.0
    strata_band_m: float = 3.0
    strata_every: int = 6
    verify_seq_keep: int = 10          # 이름 순 앞뒤 이 장수 안의 짝은 검사 안 하고 둠
    verify_rot_tol_deg: float = 30.0   # 상대 회전이 1차 자세와 이보다 다르면 삭제
    verify_dir_tol_deg: float = 45.0   # 이동 방향이 1차 자세와 이보다 다르면 삭제
    verify_max_far_m: float = 1.5      # 1차에서 제약과 이보다 먼 사진은 기준에서 뺌
    gimbal_level: bool = True          # 화면 수평 유지(짐벌) 가정으로 모델을 수평 맞춤. 손으로 기울여 찍은 영상이면 끔
    # 속도 (experiments/e2e_v4/SPEED.md). 1차는 짝 검증용 기준 자세만 있으면 되므로 N장마다만 정합하고 사이는 보간 가능
    pass1_stride: int = 3              # 1차 pose_prior_mapper 를 N장마다 (1 = 모두, 예전). 사이 사진은 같은 모델 안 앞뒤로 보간(간격 2N 이하만)
    pass2_mapper: str = "incremental"  # incremental | global (실험용·위험: 2차를 global_mapper 로, 빠르지만 seed 따라 접힘)
    # 2차 incremental 을 pose_prior_mapper(위치 제약)로 할지 (예전 흐름). false = 일반 mapper 뒤 수평·제약 맞춤 (2.6~3배 빠름).
    # 기본 true: v4 보통 밀도에서는 일반 mapper 8/9·pose_prior 7/9 맞음이지만, 3배 촘촘(781장)에서는 일반 mapper 1/3·pose_prior 3/3
    # (SPEED.md 4·5절). 실제 영상(1,380장)은 촘촘한 쪽. gimbal_level 이 꺼져 있으면 false 라도 제약 먼저
    pass2_priors: bool = True
    # 접힘 검사 + 다시 (colmap/fold.py, SPEED.md 4절). 2차 결과가 접힌 것 같으면 다른 seed(--Mapper.random_seed)로 다시
    fold_retries: int = 2              # 다시 하는 최대 횟수 (0 = 검사만). 모두 접히면 맞춤 잔차가 가장 작은 시도
    fold_far_frac: float = 0.2         # 접힘: 제약에서 1 m 넘는 사진 비율이 이보다 큼 (v4 맞음 7~10%, 접힘 14~91%)
    fold_resid_m: float = 1.0          # 접힘: 제약 맞춤 잔차 중앙(m)이 이보다 큼
    fold_teleports: int = 5            # 접힘: 순간이동이 이 이상 (v4 맞음 incremental 0·global 0~6, 접힘 대부분 9~15. 0 = 안 봄)
    fold_rot_frac: float = 0.2         # 접힘: 1차 기준 자세와 회전이 30° 넘게 다른 사진 비율이 이보다 큼
    # 동선 고정 정합 (실험용, experiments/anchored/RESULTS.md, colmap/anchored.py). 위치 제약이 있을 때만.
    # two_pass = 위 흐름 그대로 (기본). anchored = 동선 위치 + 동선 방향(요) + 짐벌 수평으로 자세를 먼저 정하고
    # 동선 근처 짝만 매칭 -> 자세 고정 삼각측량 -> 마무리(anchored_finish). incremental SfM 을 안 씀
    mode: str = "two_pass"             # two_pass | anchored
    anchored_max_dist_m: float = 6.0   # 짝 후보: 동선 위치 수평 거리 이 안 (앞뒤 seq_overlap 장은 sequential 로 이미 매칭)
    anchored_max_yaw_deg: float = 60.0  # 짝 후보: 요(보는 방향) 차이 이 안
    anchored_pairs_per_image: int = 30  # 짝 후보: 사진마다 가까운 순 최대
    anchored_verify_rot_deg: float = 10.0  # 삼각측량 전 DB 사본에서 상대 회전이 그래프 회전과 이보다 다른 짝 삭제 (0 = 안 함)
    anchored_min_obs: int = 30         # 삼각측량 뒤 3D 점 관측이 이보다 적은 사진은 빼고 마무리에서 다시 등록
    anchored_finish: str = "prior_mapper"  # prior_mapper (pose_prior_mapper --input_path: 나머지 등록 + 제약 BA) | ba | windowed | none
    anchored_prior_sigma_scale: float = 4.0  # finish=prior_mapper: db_anchored.db 의 위치 제약 sigma 배수 (v4: x1 카메라 2.7~3.1° 기울어짐, x4 0.1~0.7°, x10 1.5~4°. RESULTS.md 3절)
    anchored_ba_rounds: int = 2        # finish=ba: bundle_adjuster -> 다시 삼각측량 을 몇 번
    anchored_ba_iters: int = 100       # finish=ba/windowed: bundle_adjuster 반복 수 (BundleAdjustmentCeres.max_num_iterations)
    anchored_window: int = 40          # finish=windowed: 창 크기 (사진 수, 반씩 겹침)
    anchored_max_points_per_image: int = 0  # 마무리 전 사진마다 트랙 긴 점만 이만큼 남김 (0 = 안 줄임)
    anchored_focal: float | None = None  # 초점거리 px (없으면 F 행렬들로 추정)
    # 구간 축척 잇기·동선 시간 검사 (RESULTS.md 7절). 끝에서 도는 곳 등에서 모델이 조각으로 나뉘면 조각 축척을 동선에서 가져와
    # 고정점 시간이 틀리면 조각 축척이 틀린 채 굳음 -> 반대 방향 짝(같은 벽을 서로 다른 쪽에서 봄)으로 조각을 잇고 검사
    anchored_cross_pairs: bool = True  # 반대 방향 짝 후보도 매칭 (요 차이 anchored_max_yaw_deg 넘고 시선이 앞에서 만남). 그래프·1차 마무리엔 안 씀
    anchored_cross_max_dist_m: float = 6.0  # 반대 방향 짝 후보: 동선 수평 거리 이 안
    anchored_cross_per_image: int = 30  # 반대 방향 짝 후보: 사진마다 가까운 순 최대
    anchored_timing_warn: float = 0.08  # 고정점 구간 축척(k)이 서로 이 비율 넘게 다르면 동선 시간 경고 (0 = 검사 안 함)
    anchored_retime: bool = True       # 경고가 나면 고정점의 선 위 거리를 다시 나눈 동선으로 그래프부터 한 번 더 (반대 방향 짝 넣고)
    ba_use_gpu: bool = False           # anchored 의 BA 를 Ceres GPU 로 (--Mapper.ba_use_gpu / --BundleAdjustmentCeres.use_gpu). TODO(PC): CUDA 빌드에서만


@dataclass
class TrainCfg:
    trainer: str = "brush"           # brush | lichtfeld
    preset: str = "default"
    # 8장마다 1장을 학습에서 빼고 평가 (Brush --eval-split-every 8 / LichtFeld --eval --test-every 8). 실험 비교용 기본값
    # (복도 1 기준선 PSNR 들이 모두 이 나누기로 잰 것). 최종 결과물(Unity 용)은 false: 모든 사진으로 학습, PSNR 은 안 나옴
    eval_split: bool = True


@dataclass
class FillCfg:
    enabled: bool = True             # 학습이 못 덮은 곳 뒤에 바탕층(backdrop)을 깔아 뒤가 비치지 않게 (끄면 학습 결과 그대로)
    holes_only: bool = True          # 예전 벽 바탕층(도면 경계)은 빼고 바닥·천장 구멍만 (복도 1 결론). walls 를 적으면 walls 가 이김
    walls: str | None = None         # 벽 바탕층: off | fitted | legacy. 안 적으면(null) holes_only 에 따름 (True -> fitted, False -> legacy)
    #   기본 = fitted (11-30 experiments/wall_backdrop: 테스트 PSNR 변화 -0.06~0.00 dB(잡음 안), 비침 렌더 0.94 -> 0.64%,
    #   벽 구멍 낸 장면 +6.0 dB). 맞춘 면이 없으면(도면 좌표 아님, planes.json 없음·다른 모델) 저절로 off. 예전 기본은 walls: off
    #   fitted = walls/planes.json 의 맞춘 벽 면 뒤에, 학습 카메라가 본 칸 중 학습 스플랫이 안 덮은 곳만, 사진 투영 색 원판
    #   (fillcore/wall_backdrop.py, 도면 좌표 구간만. 아니면 off). legacy = 예전 도면 경계·점 추정 벽 (복도 1: 80% 가 5 cm 넘게 어긋남)
    wall_behind: float = 0.015       # fitted: 면 뒤(방 밖)로 미는 거리 (m)
    wall_spacing: float = 0.025      # fitted: 원판 간격 (m) = 텍스처 해상도
    wall_min_cover: float = 0.5      # fitted: 덮임이 이보다 낮은 칸에만 (벽 비침 % 와 같은 기준)


FILL_WALLS = ("off", "fitted", "legacy")


def fill_walls_mode(fc: "FillCfg") -> str:
    """fill.walls 가 비었으면 holes_only 로 정함 (holes_only: false 는 예전처럼 legacy)."""
    if fc.walls is None:
        return "fitted" if fc.holes_only else "legacy"
    return fc.walls


@dataclass
class WallsCfg:
    """벽 평탄화 (도면 좌표로 정합됐을 때만, = pose_prior_mapper). stages/walls.py, stages/snap.py"""
    enabled: bool = True             # 정합 점으로 도면 면 위치 다시 맞추기 (walls/planes.json)
    seed: bool = True                # 면 위에 초기 점 심기 -> data_seed/ 로 학습 (흰 벽 구멍·안개)
    seed_spacing: float = 0.08       # 심는 점 간격 (m)
    snap: bool = False               # 학습 후 벽 근처 스플랫을 면에 붙임 -> splat_walls.ply. 기본 끔 (근거 약함: seed+재학습과 함께 +0.24 dB, mini3dgs 1회 = 잡음 수준. 재학습 없이 붙이면 −4.4 dB)
    band: float = 0.03               # 면에서 이 거리(m) 안의 스플랫만 붙임 (액자 등 입체감 보호, 지운 의견 ±3 cm)
    color_tol: float = 0.12          # 그 자리 벽 색과 채널 최대 차이가 이보다 크면 안 붙임 (0..1, 벽에 붙은 물체 보호)
    flatten: bool = False            # snap 때 법선 방향으로 납작하게도 (False = 옮기기만). 기본 끔 (snap 과 같은 이유. 켤 때는 snap·finetune 과 함께, RESULTS2 E)
    remove_behind: bool = False      # snap 때 벽 뒤(문 구멍 아닌 곳) 부유물 지우기 (RESULTS2: 학습된 벽 일부를 지워 비침 -> 기본 끔)
    search: float = 0.30             # 도면 면에서 이 거리(m) 안의 정합 점으로 실제 면을 찾음
    trust_plan_dims: bool = False    # 줄자로 잰 도면 치수를 믿음: 점이 없어 못 맞춘 벽을 맞춘 평행 벽 + 도면 폭으로 추정 ("infer")
    scale_search: bool = True        # 못 맞춘 먼 면(끝 벽)을 맞춘 면 축척으로 옮긴 뒤 거리에 비례해 넓혀 다시 찾음 ("fit_scaled", e2e_v4)
    seed_scaled: bool = False        # "fit_scaled" 면에도 초기 점 심기 (넓힌 탐색이라 다른 면을 잡을 위험 -> 기본 끔)
    repair: bool = False             # snap 뒤 면에서 비치거나 빈 칸을 둘레 스플랫 복사로 메움 -> splat_repaired.ply (snap 필요, 기본 끔)
    repair_min_cover: float = 0.5    # 덮임(0..1)이 이보다 낮은 칸을 메움
    repair_max_hole_m2: float = 4.0  # 이보다 큰 구멍은 안 메움 (못 본 넓은 면을 지어내지 않도록)
    texture: bool = True             # 메울 색을 면 텍스처에서: 실제 사진 투영 > PatchMatch 메우기 (walls/tex/*.png, 고쳐도 됨)
    plan_align: bool = True          # 마주 보는 맞춘 면 쌍으로 모델->도면 닮음 변환(축척·수평)을 다시 맞춰 merge 때 곱함 (planes.json plan_align, 학습엔 영향 없음. 합성 v4: 카메라 도면 오차 중앙 0.31 -> 0.08 m)


CLEANUP_STEPS = ("floaters", "huge", "needles", "sh")   # walls/cleanup.STEPS 와 같은 이름


@dataclass
class CleanupCfg:
    """학습 후 자동 정리 (모든 구간, snap 뒤·repair 앞). stages/snap.Cleanup, walls/cleanup.py.
    바늘 쪼개기로 스플랫 수가 늘어남 (기본값에서 바늘 1개 -> 보통 7~8 조각). 증가는 clean.json·보고서에 기록만."""
    enabled: bool = True             # splat_clean.ply 를 만들고 repair·fill·merge 가 그것을 씀
    steps: list[str] = field(default_factory=lambda: ["floaters"])   # 차례대로 (CLEANUP_STEPS 중). RESULTS2: floaters 만 이득, 나머지는 영향 없음


FINETUNE_TRAINERS = ("brush",)   # finetune 을 지원하는 학습기 (trainers/*.finetune_unsupported == "")


@dataclass
class FinetuneCfg:
    """후처리(snap·cleanup·repair·fill) 뒤 짧은 재학습. stages/finetune.py. Brush 만 (LichtFeld 는 건너뜀).
    처리한 PLY 를 init.ply 로 두고 원래 반복 번호에서 이어 iters 반복, 밀도 조절 없음, 위치·크기 학습률 고정.
    wall_ab RESULTS2 E: 후처리 + 1000 반복 > raw + 같은 재학습 (600 반복 이상에서)."""
    enabled: bool = True             # 켜면 merge 가 train/<run>/finetune/splat_ft.ply 를 씀 (유효할 때)
    iters: int = 1000                # 300 은 후처리 손해를 다 못 메움 (RESULTS2 E)
    lr_mean: float = 1e-6            # 위치 학습률 (시작 = 끝 = 이 값). Brush 기본 일정의 끝 값 (--lr-mean-end 기본)
    lr_scale: float = 6e-3           # 크기 학습률 (시작 = 끝). Brush 기본 일정의 끝 값 (--lr-scale-end 기본)
    refine: bool = False             # True 면 죽은 스플랫 지우고 다시 뽑기(Brush refine)는 둠. 늘리기는 어느 쪽이든 없음


@dataclass
class MergeCfg:
    """합치기 (stages/merge.py). 도면 좌표 구간이 둘 이상일 때만 자름 (layout.json 배치 구간은 안 자름)."""
    crop_to_scope: bool = True       # 구간 촬영 범위(수동, 없으면 카메라 기준 자동) 방 밖 스플랫을 뺌 (복도 영상이 본 방 = 중복)
    crop_margin: float = 0.3         # 방 다각형 바깥으로 이만큼(m)은 남김 (벽 두께·도면 오차)
    crop_door: float = 1.0           # 범위 방의 문 중심에서 문 폭/2 + 이 거리(m) 안은 늘 남김 (문 이음매)


@dataclass
class ScaleCfg:
    """실제 크기 자동 (colmap/scale_cue.py, space/plan_scale.py). 도면 축척이 추정(plan.json source.scale.source 가
    estimated·default)일 때만: register 가 바닥을 z = 0 으로 옮기고, merge 가 카메라 높이로 최종 크기를 고침.
    실측 도면(기록 없음 포함)은 예전 그대로 (카메라 높이는 확인용으로 기록만)."""
    auto: bool = True
    camera_height_sigma: float = 0.12   # 들고 찍은 카메라 높이(path.json camera_height) 불확실 (m). 사람·자세 따라 1.2~1.6
    min_floor_points: int = 150         # 바닥 봉우리 점이 이보다 적으면 단서로 안 씀


@dataclass
class ProjectConfig:
    sections: list[Section]
    tools: Tools = field(default_factory=Tools)
    gpu_profile: str = "8gb"         # 8gb | 12gb
    extract: ExtractCfg = field(default_factory=ExtractCfg)
    register: RegisterCfg = field(default_factory=RegisterCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    fill: FillCfg = field(default_factory=FillCfg)
    walls: WallsCfg = field(default_factory=WallsCfg)
    cleanup: CleanupCfg = field(default_factory=CleanupCfg)
    finetune: FinetuneCfg = field(default_factory=FinetuneCfg)
    merge: MergeCfg = field(default_factory=MergeCfg)
    scale: ScaleCfg = field(default_factory=ScaleCfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ENUMS = {
    ("gpu_profile",): {"8gb", "12gb"},
    ("register", "matcher"): {"sequential", "exhaustive"},
    ("register", "mapper"): {"incremental", "global"},
    ("register", "pass2_mapper"): {"incremental", "global"},
    ("register", "candidates"): {"spatial", "strata"},
    ("register", "mode"): {"two_pass", "anchored"},
    ("register", "anchored_finish"): {"prior_mapper", "ba", "windowed", "none"},
    ("train", "trainer"): {"brush", "lichtfeld"},
    ("fill", "walls"): {None, *FILL_WALLS},
}


def _build(cls, data: dict | None, where: str):
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{where}: 모르는 항목 {sorted(unknown)} (가능: {sorted(known)})")
    return cls(**data)


def parse(data: dict) -> ProjectConfig:
    if not isinstance(data, dict):
        raise ConfigError("project.yaml 최상위는 표(매핑)여야 함")
    raw_sections = data.get("sections") or []
    if not raw_sections:
        raise ConfigError("sections 가 비어 있음: 구간을 하나 이상 적어야 함")
    sections, names = [], set()
    for i, s in enumerate(raw_sections):
        sec = _build(Section, s, f"sections[{i}]")
        if sec.rooms is None:
            sec.rooms = []
        if not isinstance(sec.rooms, list) or not all(isinstance(r, str) and r for r in sec.rooms) \
                or len(set(sec.rooms)) != len(sec.rooms):
            raise ConfigError(f"sections[{i}].rooms = {sec.rooms!r}: plan.json 방 id 목록 (겹치지 않게, 비면 자동)")
        if not sec.name.replace("_", "").replace("-", "").isalnum() or not sec.name.isascii():
            raise ConfigError(f"sections[{i}].name '{sec.name}': 영문·숫자·_·- 만 (폴더 이름이 됨)")
        if sec.name in names:
            raise ConfigError(f"구간 이름 중복: {sec.name}")
        names.add(sec.name)
        sections.append(sec)
    cfg = ProjectConfig(
        sections=sections,
        tools=_build(Tools, data.get("tools"), "tools"),
        gpu_profile=data.get("gpu_profile", "8gb"),
        extract=_build(ExtractCfg, data.get("extract"), "extract"),
        register=_build(RegisterCfg, data.get("register"), "register"),
        train=_build(TrainCfg, data.get("train"), "train"),
        fill=_build(FillCfg, data.get("fill"), "fill"),
        walls=_build(WallsCfg, data.get("walls"), "walls"),
        cleanup=_build(CleanupCfg, data.get("cleanup"), "cleanup"),
        finetune=_build(FinetuneCfg, data.get("finetune"), "finetune"),
        merge=_build(MergeCfg, data.get("merge"), "merge"),
        scale=_build(ScaleCfg, data.get("scale"), "scale"),
    )
    extra = set(data) - {"sections", "tools", "gpu_profile", "extract", "register", "train", "fill", "walls", "cleanup",
                         "finetune", "merge", "scale"}
    if extra:
        raise ConfigError(f"모르는 최상위 항목 {sorted(extra)}")
    ft = cfg.finetune
    for k in ("lr_mean", "lr_scale"):          # PyYAML 은 1e-6 (점 없음) 을 글자로 읽음
        v = getattr(ft, k)
        if isinstance(v, str):
            try:
                setattr(ft, k, float(v))
            except ValueError:
                pass
    if not isinstance(ft.iters, int) or ft.iters < 1 or not all(
            isinstance(v, (int, float)) and v > 0 for v in (ft.lr_mean, ft.lr_scale)):
        raise ConfigError(f"finetune: iters 는 1 이상 정수, lr_mean·lr_scale 은 0 보다 큰 수 ({ft})")
    # walls.snap·flatten 은 적은 값 그대로, 기본 끔 (11-29: 예전에는 finetune(Brush)+seed 면 자동으로 켰으나 근거가
    # mini3dgs 256px 1회 +0.24 dB(잡음 수준)뿐이라 끔. 켜려면 project.yaml 에 snap: true, flatten: true. docs/USAGE.md 사다리 3단계)
    st = cfg.cleanup.steps
    if not isinstance(st, list) or any(x not in CLEANUP_STEPS for x in st) or len(set(st)) != len(st):
        raise ConfigError(f"cleanup.steps = {st!r}: {list(CLEANUP_STEPS)} 중에서 겹치지 않게 (목록)")
    if cfg.fill.walls is False:                # YAML 1.1: off -> False
        cfg.fill.walls = "off"
    for path, allowed in _ENUMS.items():
        v = cfg
        for p in path:
            v = getattr(v, p)
        if v not in allowed:
            raise ConfigError(f"{'.'.join(path)} = {v!r}: {sorted(allowed, key=str)} 중 하나")
    for k in ("extract_args", "match_args"):
        v = getattr(cfg.register, k)
        if not isinstance(v, list) or not all(isinstance(a, (str, int, float)) for a in v):
            raise ConfigError(f"register.{k}: 옵션과 값을 차례로 적은 목록 (예: [\"--옵션\", \"값\"])")
    mf = cfg.extract.max_frames
    if isinstance(mf, bool) or not isinstance(mf, int) or mf < 0 or 0 < mf < 50:
        raise ConfigError(f"extract.max_frames = {mf!r}: 0(제한 없음) 또는 50 이상 정수")
    st = cfg.register.pass1_stride
    if isinstance(st, bool) or not isinstance(st, int) or st < 1:
        raise ConfigError(f"register.pass1_stride = {st!r}: 1 이상 정수")
    fr = cfg.register.fold_retries
    if isinstance(fr, bool) or not isinstance(fr, int) or fr < 0:
        raise ConfigError(f"register.fold_retries = {fr!r}: 0 이상 정수")
    ev = cfg.register.strata_every
    if isinstance(ev, bool) or not isinstance(ev, int) or ev < 1 or not (
            cfg.register.strata_band_m > 0 and cfg.register.strata_near_m >= 0):
        raise ConfigError(f"register.strata_*: every 1 이상 정수, band_m > 0, near_m >= 0 "
                          f"({ev!r}, {cfg.register.strata_band_m!r}, {cfg.register.strata_near_m!r})")
    mg = cfg.merge
    if not isinstance(mg.crop_to_scope, bool) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in (mg.crop_margin, mg.crop_door)):
        raise ConfigError(f"merge: crop_to_scope 는 true/false, crop_margin·crop_door 는 0 이상 수 ({mg})")
    sc = cfg.scale
    if not isinstance(sc.auto, bool) or not isinstance(sc.camera_height_sigma, (int, float)) \
            or isinstance(sc.camera_height_sigma, bool) or sc.camera_height_sigma <= 0 \
            or not isinstance(sc.min_floor_points, int) or sc.min_floor_points < 1:
        raise ConfigError(f"scale: auto 는 true/false, camera_height_sigma 는 0 보다 큰 수, min_floor_points 는 1 이상 정수 ({sc})")
    return cfg


def load(path: str | Path) -> ProjectConfig:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return parse(yaml.safe_load(f) or {})
