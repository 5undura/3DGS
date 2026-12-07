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
    # LingBot-Map 2.0 (CC BY-NC 4.0 비상업, register.mode external 의 poses 단계. src/indoorgs/lingbot.py).
    # python·repo·checkpoint 가 있으면 바깥 자세를 자동으로 만듦. indoorgs init 이 C:/3DGS/lingbot 등에서 찾아 채움
    lingbot_python: str | None = None      # LingBot 전용 venv 의 python (예: C:/3DGS/lingbot/.venv/Scripts/python.exe)
    lingbot_repo: str | None = None        # lingbot-map-v2 클론 (infer.py 가 있는 폴더)
    lingbot_checkpoint: str | None = None  # 가중치 폴더 (model_weights.pt + config.json) 또는 model_weights.pt
    lingbot_config: str | None = None      # config.json (없으면 가중치 옆 config.json)


@dataclass
class Section:
    name: str
    video: str = ""
    # 촬영 범위: 이 영상이 찍은 plan.json 방 id. 비면 자동(카메라가 들어 있는 방). GUI 는 sections/<name>/scope.json 에 씀
    # (둘 다 적고 다르면 오류, scope.py). walls 가 면을 만들 방, merge 가 자를 범위
    rooms: list[str] = field(default_factory=list)
    # 예전 정합 가져오기 (12-05, colmap/import_model.py): 이미 정합된 COLMAP 폴더 (data = images + sparse/0, 또는 sparse/0 하나).
    # 있으면 extract·prior·poses 를 건너뛰고 register 가 그 모델을 data/ 로 가져옴 (다시 정합 안 함). video 는 비어도 됨.
    # 상대 경로는 프로젝트 기준, {section} 은 구간 이름. 배치는 merged/layout.json (layout_v4 형식 + section_keys)
    import_model: str | None = None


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
    # 1차 기준 자세가 없는 사진의 먼 짝 (복도 1: 43,859개 중 20,491개를 지워 재방문 연결이 끊김 -> 이중상, RESULT_5070 3-4).
    # drop = 예전 (모두 지움). loose = verify_loose_gap 장까지 보간한 기준으로 같은 검사, 그래도 없으면 지움 (기본).
    # keep = 검사 없이 둠 (대피도처럼 닮은 다른 곳 가짜 짝이 2차에 들어갈 위험). 지운 짝은 refine_revisits 가 2차 모델로 다시 살림
    verify_unknown: str = "loose"
    verify_loose_gap: int = 12         # loose: 같은 1차 모델 안 앞뒤 이웃 순서 간격 이 이하면 보간 (엄격 기준은 2 x pass1_stride)
    # loose (실험용): 보간 기준도 없으면 동선 위치(priors) 수평 거리가 이 안이고 일치점 상대 회전과 동선 진행 방향 차가 90° 안인 짝만 남김.
    # 0 (기본) = 안 봄 -> 지움. 합성 재방문 장면 (experiments/real_fixes/RESULTS_register.md 1절, 1차 구멍, seed 2개):
    # 3 m 면 seed 0 은 276/276·틀림 0 이지만 seed 1 은 91장 접힘, 거리만(방향 안 봄)·keep 은 84~87장 접힘 -> 기본은 끔.
    # 지운 짝으로 생기는 이중상은 재방문 보정이 고침 (seed 1 예전 방식 20 cm -> 0.2 cm)
    verify_unknown_max_m: float = 0.0
    # 재방문 보정 (pair_verify 흐름, 2차 정합 뒤. colmap/revisit.py, 팀원 experiments/real_corridor12/1_refine_poses.py).
    # db.db 의 먼 짝을 2차 모델로 다시 고름 (같은 특징점의 3D 어긋남 < refine_max_offset_m 이면 같은 곳, 넘으면 닮은 다른 곳이라 뺌)
    # -> db_refine.db -> point_triangulator + bundle_adjuster 를 허용 오차 refine_schedule px 로 반복 (내부 파라미터 고정)
    # -> 원래 좌표에 닮음 변환 -> colmap/sparse_refined/0. 재방문 짝 에피폴라 오차가 나빠지면 안 씀. 복도 1: 25~59 px -> 0.8~0.9 px, 약 25분
    refine_revisits: bool = True
    refine_max_offset_m: float = 0.6   # 도면 좌표 m. 복도 1 의 닮은 다른 곳(대피도·안내문)은 1 m 넘게 떨어져 있었음
    refine_epi_keep_px: float = 8.0    # 3D 점이 부족한 먼 짝은 지금 자세의 에피폴라 오차가 이 아래일 때만 남김
    refine_schedule: list[float] = field(default_factory=lambda: [80.0, 40.0, 20.0, 10.0, 4.0])   # 반복마다 허용 오차 (px)
    # 시작 허용 오차 자동: 같은 곳 묶음 중 가장 크게 어긋난 곳(에피폴라 중앙 px) x 1.25 가 schedule 첫 값보다 크면
    # 그 값부터 반으로 줄여 가며 단계를 앞에 더함 (최대 refine_start_max_px). 허용보다 크게 어긋난 두 방문은 삼각측량이
    # 한 점으로 못 묶어 BA 가 당기지 못함 -> 실습실 5090 복도 2: 411 px·88 px 묶음이 80 px 시작으로는 그대로 남음 (12-03)
    refine_auto_start: bool = True
    refine_start_max_px: float = 640.0
    gimbal_level: bool = True          # 화면 수평 유지(짐벌) 가정으로 모델을 수평 맞춤. 손으로 기울여 찍은 영상이면 끔
    # 속도 (experiments/e2e_v4/SPEED.md). 1차는 짝 검증용 기준 자세만 있으면 되므로 N장마다만 정합하고 사이는 보간 가능
    pass1_stride: int = 3              # 1차 pose_prior_mapper 를 N장마다 (1 = 모두, 예전). 사이 사진은 같은 모델 안 앞뒤로 보간(간격 2N 이하만)
    pass2_mapper: str = "incremental"  # incremental | global (실험용·위험: 2차를 global_mapper 로, 빠르지만 seed 따라 접힘)
    # 2차 incremental 을 pose_prior_mapper(위치 제약)로 할지 (예전 흐름). false = 일반 mapper 뒤 수평·제약 맞춤 (2.6~3배 빠름).
    # 기본 true: v4 보통 밀도에서는 일반 mapper 8/9·pose_prior 7/9 맞음이지만, 3배 촘촘(781장)에서는 일반 mapper 1/3·pose_prior 3/3
    # (SPEED.md 4·5절). 실제 영상(1,380장)은 촘촘한 쪽. gimbal_level 이 꺼져 있으면 false 라도 제약 먼저
    pass2_priors: bool = True
    # 접힘 검사 + 다시 (colmap/fold.py, SPEED.md 4절). 2차 결과가 접힌 것 같으면 다른 seed(--Mapper.random_seed)로 다시
    # 다시 하는 최대 횟수 (0 = 검사·보고만). 모두 접히면 맞춤 잔차가 가장 작은 시도. 앞 시도와 수치가 사실상 같으면 더 안 함.
    # null(기본) = 자동: 2차가 pose_prior_mapper(pass2_priors true, pass2_mapper incremental)면 0, 일반 mapper·global 이면 1.
    # 근거: 합성 v4 에서 기본 흐름(1차 3장마다 + pose_prior_mapper)은 seed 9번 모두 안 접힘, 접힘은 일반 mapper·global·stride 1 에서만
    # seed 따라 남 (SPEED.md 2·4절). 실제 복도 1·2 는 다시 해도 수치가 같았고 회당 2~3시간 (RESULT_5070 3-2·3-3)
    fold_retries: int | None = None
    fold_far_frac: float = 0.2         # 접힘: 제약에서 far_m 넘는 사진 비율이 이보다 큼 (v4 맞음 7~10%, 접힘 14~91%)
    fold_far_sigma: float = 3.0        # far_m = max(1 m, 이 값 x 동선 오차). 동선 오차 = max(sigma_xy, 잔차 중앙/1.18) (최대 1 m) (colmap/fold.py)
    fold_resid_m: float = 1.0          # 접힘: 제약 맞춤 잔차 중앙(m)이 max(이 값, 2.5 x sigma_xy) 보다 큼
    fold_teleports: int = 5            # 접힘: 순간이동이 이 이상 (v4 맞음 incremental 0·global 0~6, 접힘 대부분 9~15. 0 = 안 봄)
    fold_rot_frac: float = 0.2         # 접힘: 1차 기준 자세와 회전이 30° 넘게 다른 사진 비율이 이보다 큼
    # 동선 고정 정합 (실험용, experiments/anchored/RESULTS.md, colmap/anchored.py). 위치 제약이 있을 때만.
    # two_pass = 위 흐름 그대로 (기본). anchored = 동선 위치 + 동선 방향(요) + 짐벌 수평으로 자세를 먼저 정하고
    # 동선 근처 짝만 매칭 -> 자세 고정 삼각측량 -> 마무리(anchored_finish). incremental SfM 을 안 씀
    mode: str = "two_pass"             # two_pass | anchored | external (바깥 자세, 아래)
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
    # 바깥 자세 정합 (실험용, mode: external. colmap/external_poses.py, experiments/lingbot/README.md).
    # LingBot-Map 2.0 같은 바깥 자세를 초기 자세로: 짝 후보(anchored_max_dist_m·anchored_max_yaw_deg·anchored_pairs_per_image)
    # -> 짝 정리(anchored_verify_rot_deg) -> 자세 고정 삼각측량(anchored_min_obs) -> 마무리 external_finish -> 동선에 맞춤 -> 재방문 보정
    external_poses: str | None = None  # LingBot 출력 폴더 또는 poses.json. {section} = 구간 이름. 상대 경로는 프로젝트 폴더 기준. 없으면 sections/<s>/external
    external_finish: str = "ba"        # ba (bundle_adjuster <-> point_triangulator, anchored_ba_rounds 번) | prior_mapper (동선 제약 BA, 동선 있을 때만) | none
    external_scale: float | None = None  # 동선이 없을 때 바깥 자세 1 단위 = 몇 m (없으면 1, 동선이 있으면 무시하고 동선에 맞춤)
    # 길 없이 진행 (12-05, 예전 정합 가져오기·mode external 동선 없음): 들고 찍은 높이 (m). merge 방 힌트 배치가 카메라 높이로 축척을 잼
    import_hardlink: bool = False    # 예전 정합 가져오기: 사진을 하드 링크로 (디스크 아낌). 기본 복사 = 원본 보호
    route_free_camera_height: float = 1.4
    external_min_frac: float = 0.5     # 바깥 자세가 있는 사진이 이 비율 미만이면 실패
    # 12-04 바깥 자세 고치기 (colmap/excursion.py, experiments/lingbot/RESULTS_fix.md): 복도 1 #612~618 이 LingBot 튐 자리에서 1.3 m·40° 틀린 채 굳음.
    # 들어가고 나오는 튐이 서로 되돌리는 구간 -> 12장 이하는 앞뒤로 보간, 더 긴 것(사진 30% 까지)은 uncertain (초기 모델에서 빼고 나중에 등록)
    # 12-04 2차 (실제 복도 1 에서 1차가 나빠짐: 등록 1042 -> 910, 맞던 #252~406 155장 오탐): 구간마다 db.db 앞뒤 짝 일치점으로 확인.
    # short 는 DB 가 바깥 자세 걸음과 맞으면 그대로 (진짜 둘러보기). long 은 external_clean_long 대로
    # 복도 2 (README 8절): 빠른 고개 돌림 12곳 67장을 보간해 25~46° 틀림 -> 기본 끔. 켜도 회전만 튄 구간은 안 고침
    external_clean: bool = False
    external_clean_long: str = "db"    # db (두 경계 모두 DB 강한 증거일 때만 uncertain, 아니면 경고만) | warn (늘 경고만) | always (12-04 1차)
    external_clean_db: bool = False    # (1차, 기본 끔) DB 상대 회전이 10° 넘게 다른 걸음을 궤적 튐에 더함. 실제 2,582 짝 중 220 bad -> 오탐
    # 마무리 뒤 자세 vs 처음 바깥 자세 (excursion.drift_guard): 둘레 차이보다 위치 external_guard_pos_m(도면 m)·회전 external_guard_rot_deg
    # 넘게 벗어난 사진 -> 앞뒤 프레임 재정합 대상 (예측 = 앞뒤 정상 사진, 없으면 바깥 자세 + 둘레 차이), 못 붙이면 뺌. #612~618 대책
    external_guard: bool = True
    external_guard_pos_m: float = 0.5
    external_guard_rot_deg: float = 15.0
    # 마무리(자세 고정 삼각측량 뒤)에서 관측 부족으로 뺀 사진을 다시 붙일 때 예측 근처에서만 (12-04 3차, external·anchored 의 ba/windowed/none):
    # 예측 = 처음 자세(바깥 자세·자세 그래프)를 지금 모델에 맞춘 것, 없으면 앞뒤 보간. 짝은 앞뒤 recover_window 장 + 예측 recover_near_m 안만
    # (db_final.db), 붙은 자세가 예측에서 recover_pos_tol_m·recover_rot_tol_deg(+앞뒤 회전 절반) 넘으면 빼서 앞뒤 프레임 재정합·진단에 넘김.
    # BA 전에도 같은 방식으로 먼저 붙이고 (빈틈 메움), BA 한 번마다 처음 자세와 덩어리째 1 m 넘게 달라지면 그 BA 를 안 씀
    finish_guard: bool = True
    # poses 단계 (LingBot 자동 실행, register.mode external + 직접 준 바깥 자세 없을 때. stages/poses.py)
    lingbot_compile: bool | None = None  # torch.compile. null = 자동 (Windows 끔 -> --no-compile, 12-03 실습실 PC 와 같음)
    lingbot_args: list[str] = field(default_factory=list)  # infer.py 에 그대로 덧붙임 (이름은 --help 로 확인한 것만)
    lingbot_timeout_min: float = 180.0   # 이보다 오래 걸리면 멈춤 (5090 1,100장 3~5분)
    # LingBot 깊이 (12-05, depth_cues.py, experiments/lingbot/RESULTS_depth.md). 켜면 poses 가 --no-depth 를 빼고 돌려
    # lingbot_depth_stride 장마다 깊이를 float16 으로 간추림 -> register 끝에 프레임별 축척(정합 점 기준)으로 모델 좌표 점
    # (colmap/depth_points.npz) + 바닥·천장 면 (register.json depth_planes, colmap/depth_planes.json). merge 축척에는 아직 안 씀 (기록만)
    lingbot_depth: bool = False
    lingbot_depth_stride: int = 4      # 깊이를 남길 간격 (1,100장 -> 275장, 약 160 MB)
    depth_conf_q: float = 0.5          # 프레임 안 신뢰도 이 분위수 이상 화소만 (LingBot conf 는 절대 크기를 몰라 백분위로)
    depth_px_step: int = 4             # 깊이 화소 몇 칸마다 점 하나
    depth_max_dist: float = 8.0        # 카메라에서 이 거리(모델 단위) 넘는 깊이 점은 버림
    ba_use_gpu: bool = False           # anchored 의 BA 를 Ceres GPU 로 (--Mapper.ba_use_gpu / --BundleAdjustmentCeres.use_gpu). TODO(PC): CUDA 빌드에서만
    # 앞뒤 프레임으로 다시 정합 (12-03, colmap/recover.py, experiments/real_fixes/RESULTS_recover.md). 2차·재방문 보정 뒤
    # 정합 안 된 사진 + 순간이동·회전 튐으로 자세가 틀린 사진을 앞뒤 정상 프레임 자세(slerp·직선)로 예측하고, 짝을 앞뒤
    # recover_window 장 + 예측 위치 recover_near_m 안으로 줄인 DB 사본에서 image_registrator -> 예측에서 recover_pos_tol_m·
    # recover_rot_tol_deg 안이고 관측·재투영 오차가 괜찮을 때만 받음 -> point_triangulator -> bundle_adjuster. 도면 좌표 모델만
    recover_neighbors: bool = True
    recover_max_gap: int = 12          # 양쪽 정상 이웃의 순번 간격이 이 이하일 때만 보간 (verify_loose_gap 과 같은 값)
    recover_extrap: int = 3            # 한쪽만 있으면 이 장수 안에서만 연장
    recover_pos_tol_m: float = 0.3     # 받을 위치 차이 (도면 좌표 m). 닮은 다른 곳·순간이동은 1 m 넘게 틀림
    recover_rot_tol_deg: float = 10.0  # 받을 회전 차이 (도)
    recover_window: int = 10           # 대상 사진 짝: 앞뒤 이 장수 안 (verify_seq_keep 과 같은 값)
    recover_near_m: float = 1.5        # 대상 사진 짝: 예측 위치에서 이 거리 안 정상 사진 (다시 지나간 곳)
    recover_rounds: int = 2            # image_registrator -> point_triangulator 를 몇 번 (긴 빈 구간 가운데 사진)


@dataclass
class DiagnoseCfg:
    """진단 (stages/diagnose.py). 재방문 일관성: 시간이 revisit_min_gap 장 넘게 떨어졌는데 일치점이 많은 짝(다시 찍은 곳)을
    최종 모델로 에피폴라 오차·같은 점의 3D 어긋남을 재어, 사진 번호 50장 단위로 revisit_warn_px·revisit_warn_m 넘는 곳을 경고 (사진은 안 뺌).
    PSNR·다른 검사가 통과해도 남는 이중상(복도 1 소화전, 보정 전 25~59 px)을 잡으려는 것. 3D 어긋남이
    register.refine_max_offset_m 넘는 짝은 닮은 다른 곳으로 보고 안 셈. 도면 좌표 모델에서만"""
    revisit_check: bool = True
    revisit_min_gap: int = 30
    revisit_warn_px: float = 5.0
    revisit_warn_m: float = 0.08       # 50장 묶음의 두 방문 3D 어긋남 중앙이 이보다 크면 경고 (도면 좌표 m. 이어진 모델 0, 합성 이중상 0.39~0.53 m)
    # 12-03: 대충 그린 동선·도면과의 거리는 사진이 틀린 증거가 아님 (복도 1: "동선에서 멂" 75장을 뺌) -> 경고만.
    # 동선에서 먼 사진(far_from_prior)·도면 방 밖 사진(outside_space)을: "auto" = register 가 모델을 접힘으로 판정했을 때만 뺌
    # (접힌 조각은 사진끼리는 맞아 순간이동·재투영으로 안 걸림: 합성 A1 접힌 44장이 학습에 34장 들어갔음), true = 늘 뺌 (예전),
    # false = 안 뺌. 사진 자체 증거(재투영 오차 큼·순간이동·회전 튐·관측 부족)로는 그대로 뺌
    exclude_by_position: bool | str = "auto"


@dataclass
class TrainCfg:
    trainer: str = "brush"           # brush | lichtfeld
    preset: str = "default"
    # true = 8장마다 1장을 학습에서 빼고 평가 (Brush --eval-split-every 8 / LichtFeld --eval --test-every 8): 설정 비교·PSNR 잴 때.
    # 12-03 기본 false (최종 = merge 로 가는 학습은 모든 사진, PSNR 없음). 복도 1 은 평가로 118장(11%)이 학습에서 빠져 구멍이 남.
    # 두 번 학습(점수용 + 최종)은 LichtFeld 46~90분이 두 배라 기본으로 안 함. 기준선 PSNR 비교는 true 로 (명령은 예전과 같음)
    eval_split: bool = False
    # 평가 사진 고정 (12-04 N5, trainers/evalsplit.py, eval_split: true 일 때만). null = 예전 (등록 순번 8장마다 -> 등록 장수가 바뀌면
    # 평가 사진이 밀려 실행끼리 PSNR 직접 비교 불가). "auto" = 프레임 순번(f_<순번>_..)이 8의 배수인 사진. 목록 = 사진 이름들,
    # 또는 "eval.txt" (프로젝트 폴더 기준, 한 줄에 하나). data_eval/ (이름 바꾼 사진 링크) 로 학습해 학습기 8장마다 규칙에 맞춤
    eval_list: str | list | None = None
    # 학습기 명령 끝에 그대로 덧붙일 옵션 (이름은 --help 로 확인한 것만). 예: LichtFeld ["--bg-mode=random"] (12-04 비침 시험).
    # 같은 이름 옵션(--x=... 꼴)이 기본 명령에 있으면 기본 쪽을 빼고 이걸 씀
    extra_args: list[str] = field(default_factory=list)
    # LichtFeld --config 로 바꿀 학습 설정 (12-05, 예 {opacity_decay: 0}). 비면(기본) 예전 명령 그대로.
    # 바탕 = lichtfeld_template (training_config.json 또는 그 폴더, 프로젝트 기준) > 이 구간(없으면 다른 구간)의 가장 최근
    # LichtFeld 실행 training_config.json (평가 켠 실행만 생김). 아는 키만, 명령 옵션이 정하는 키(iterations 등)는 안 됨.
    # run 폴더 lichtfeld_config.json -> --config=. trainers/lichtfeld.py build_config
    lichtfeld_overrides: dict = field(default_factory=dict)
    lichtfeld_template: str | None = None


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
    # 12-04 experiments/seethrough: 학습 시점 광선만으로는 겹친 반투명 스플랫이 불투명해 보여 (복도 1·2 '벽 비침 0.0%') 원판이 적었음
    wall_judge: str = "novel"        # fitted 바탕층 판정: novel (학습 시점 + 학습 카메라를 옆·위아래로 옮기고 돌린 새 시점 광선) | train (학습 시점만, 예전)
    wall_novel_frac: float = 0.33    # novel: 그 칸을 본 새 시점 광선(최대 3개) 중 이 비율 이상이 덮임 < wall_min_cover 면 깜 (0.33 = 하나라도, 0.5 = 둘 이상)
    # 도면 자리 그대로인 벽(SfM 점이 모자라 못 맞춤)을 학습 스플랫으로 다시 맞춰 바탕층 대상에 넣기 (12-07 J2 fill09: 맞춘 면 3개뿐이라
    # 기준 0.9 로도 원판 0개). 도면 면 ±wall_refit_band m 안 작은 스플랫의 법선 방향 거리 봉우리 = 실제 면. 기본 끔 (실험)
    wall_refit_splats: bool = False
    wall_refit_band: float = 0.5
    wall_floor_ceiling: bool = True  # fitted: 맞춘 바닥·천장 면에도 같은 원판 (바닥·천장 구멍 바탕층(도면 높이)은 그대로 둠)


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
    # VR 시점 비침 (12-04 N1, walls/vrview.py): 학습 뒤 stats.json wall_seethrough.vr. 눈높이 1.6·1.2 m 격자에서 벽 정면·바닥 아래,
    # 면 ±vr_band(m) 안 불투명도만 '막힘'. 300만 개 구간 CPU 1~2분 더 걸림 -> 끄려면 false
    vr_seethrough: bool = True
    vr_band: float = 0.05
    texture: bool = True             # 메울 색을 면 텍스처에서: 실제 사진 투영 > PatchMatch 메우기 (walls/tex/*.png, 고쳐도 됨)
    plan_align: bool = True          # 마주 보는 맞춘 면 쌍으로 모델->도면 닮음 변환(축척·수평)을 다시 맞춰 merge 때 곱함 (planes.json plan_align, 학습엔 영향 없음. 합성 v4: 카메라 도면 오차 중앙 0.31 -> 0.08 m)
    # LingBot 깊이로 초기 점 (12-05, depth_cues.seed_from_depth, register.lingbot_depth 결과 colmap/depth_points.npz 필요).
    # 맞춘 면(fit·infer·fit_scaled) 또는 깊이 바닥·천장에서 depth_seed_plane_tol 안인 깊이 점만, depth_seed_cell 칸 중
    # SfM·면 초기 점이 depth_seed_min_sfm 개 미만이고 깊이가 depth_seed_min_frames 장 이상에서 온 칸에 1개. 상한 SfM 점 x max_frac
    depth_seed: bool = False
    depth_seed_cell: float = 0.10
    depth_seed_min_sfm: int = 2
    depth_seed_max_frac: float = 0.2
    depth_seed_plane_tol: float = 0.04
    depth_seed_min_frames: int = 2


CLEANUP_STEPS = ("floaters", "huge", "needles", "sh")   # walls/cleanup.STEPS 와 같은 이름


@dataclass
class CleanupCfg:
    """학습 후 자동 정리 (모든 구간, snap 뒤·repair 앞). stages/snap.Cleanup, walls/cleanup.py.
    바늘 쪼개기로 스플랫 수가 늘어남 (기본값에서 바늘 1개 -> 보통 7~8 조각). 증가는 clean.json·보고서에 기록만."""
    # splat_clean.ply 를 만들고 repair·fill·merge 가 그것을 씀. auto(기본) = 학습기가 CLEANUP_AUTO_TRAINERS 일 때만 켬
    # (12-01 실제 영상: LichtFeld 결과에 floaters 를 쓰면 벽 색을 만들던 스플랫까지 지워 벽이 번짐 -> LichtFeld 는 끔.
    #  Brush 는 11-28 RESULTS2 그대로 켬). true/false 로 적으면 학습기와 상관없이 그대로
    enabled: bool | str = "auto"
    steps: list[str] = field(default_factory=lambda: ["floaters"])   # 차례대로 (CLEANUP_STEPS 중). RESULTS2: floaters 만 이득, 나머지는 영향 없음


CLEANUP_AUTO_TRAINERS = ("brush",)   # cleanup.enabled: auto 일 때 정리를 켜는 학습기


def cleanup_on(cfg: "ProjectConfig") -> bool:
    """정리를 실제로 하는지: cleanup.enabled 가 true/false 면 그대로, auto 면 학습기로 (CLEANUP_AUTO_TRAINERS)."""
    e = cfg.cleanup.enabled
    if isinstance(e, bool):
        return e
    return cfg.train.trainer in CLEANUP_AUTO_TRAINERS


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
    """합치기 (stages/merge.py, seams.py). 12-01 실제 영상(복도 1·2, docs/RESULT_5070_CORRIDOR12.md) 뒤 기본 바꿈:
    방 단위 자르기 끔 -> 촬영 위치 기준 나누기, 도면 좌표 구간은 바닥 수평·벽 방향·이음부 벽으로 맞춤, 문 ICP 는 수평만."""
    split: str = "trajectory"        # trajectory: 스플랫마다 카메라 중심이 수평으로 더 가까운 구간 것만 남김 (구간 둘 이상, 카메라 있는 구간) | off
    split_band: float = 0.5          # 가까운 구간과 거리 차이가 이 안(m)인 이음부는 그 자리를 본 카메라가 많은 구간이 가짐
    split_bias: dict = field(default_factory=dict)   # {구간: m} 그 구간 거리에 더함 (음수 = 그 구간이 더 가짐, 손 보정)
    # 남 몫으로 판정된 스플랫도 그 구간이 이 거리(m) 안에 남긴 스플랫이 없으면 남김 (벽 뒤 배경막 보호, 12-05). 0 = 예전 (다 뺌)
    split_cover: float = 0.15
    # 위 남김은 모든 구간 카메라 중심(걸어간 길)에서 3D 로 이 거리(m)보다 먼 것만 = 벽 뒤·바닥 밑 배경막 (v5 수평 거리는 바닥 밑까지 지움). 길 가까운 공중의 뜬 덩어리는 예전처럼 뺌
    split_cover_cam_m: float = 0.8
    crop_to_scope: bool = False      # 예전 방식: 구간 촬영 범위 방 밖 스플랫을 뺌. 12-01 기본 끔 (벽 색 만들던 방 밖 스플랫까지 버려 검은 구멍)
    crop_margin: float = 0.3         # crop_to_scope: 방 다각형 바깥으로 이만큼(m)은 남김 (벽 두께·도면 오차)
    crop_door: float = 1.0           # crop_to_scope: 범위 방의 문 중심에서 문 폭/2 + 이 거리(m) 안은 늘 남김 (문 이음매)
    level_floor: bool = True         # 도면 좌표 구간: 스플랫 바닥 평면을 도면 floor_z 수평면으로 (기울기 3도·높이 0.3 m 까지)
    seam_align: bool = True          # 도면 좌표 구간: 주된 벽 방향을 도면 벽 방향에 (수평 회전), 뒤 구간은 앞 구간과 이음부 벽 단면으로 수평 이동
    # 수평 회전 한도 (도). 넘으면 안 돌림. 12-01(체크포인트 전) 복도 1 은 4.9도 필요해 8 이었음. 12-03 5차: 동선 제약만으로
    # 벽이 도면 축과 맞는데(합치기 전 그림) 벽 방향 추정이 실행마다 0.6 / 3.2 / 5.4 / 8 넘음으로 흔들려 구간을 비틂 -> 2
    seam_max_yaw: float = 2.0
    # 이음부 수평 이동 한도 (m). 12-01(체크포인트 전) 복도 1 은 약 1.8 m 어긋나 2.5 였음. 12-03 5차(꺾임 체크포인트 필수):
    # 동선만으로 구간 위치 오차 약 0.2 m, 2.5 m 한도에서는 복도 폭만큼 옆 벽에 잘못 붙음(1.98 m) -> 0.5
    seam_max_shift: float = 0.5
    # 도면 벽 기준 변환(walls/planes.json plan_align)의 축척이 1 에서 이만큼 넘게 다른 구간이 하나라도 있으면 모든 구간에서 안 씀
    # (도면이 대피도 사진처럼 거칠면 복도 폭이 실제와 달라 구간을 늘이고 옮김. 12-03 5차: 복도 2 x1.119 -> 이음부 2 m 어긋남)
    plan_align_max_scale: float = 0.08     # 5차: 복도 1 1.021 (씀), 복도 2 1.119 (안 씀). 합성 시험 1.05
    # 멀리 떠다니는 스플랫 빼기 (12-01 실제 복도 1·2: 촬영한 곳 바깥 멀리 뜬 것). 구간 하나여도 함.
    # 도면 좌표 구간: 찍은 방(구간 촬영 범위의 합, 모르면 도면 모든 방) 바닥 + far_margin(m) 밖, 또는 바닥 - far_z ~ 천장 + far_z 밖,
    # 또는 모든 구간 카메라에서 수평 far_cam_m 넘게 먼 스플랫을 뺌 (안 찍은 방 자리에 뜬 것도).
    # 도면 없는 구간: 카메라에서 수평 far_cam_m 넘게, 또는 카메라 높이 범위 ± far_cam_z 밖이면 뺌.
    far_crop: bool = True
    far_margin: float = 3.0          # 12-05 merge_v4: 1 m 는 벽 뒤 배경막까지 지움, 3 m 밖 뜬 것은 2,410개뿐
    # 높이로 자르기 (m, null = 안 자름 = 기본). 12-06 J2: 바닥 2 m 아래·천장 3 m 위 큰 배경막 8.2만 개를 지워 천장·벽에 사각 구멍.
    # VR 은 건물 안에서만 보므로 위아래 것은 반투명 바닥·천장 너머 배경 역할만 함
    far_z: float | None = None
    far_cam_m: float = 8.0
    far_cam_z: float | None = None   # 카메라 높이 범위 ± 이 값 밖 빼기 (null = 안 자름, 위 far_z 와 같은 이유)
    # 도면 방 다각형 + far_margin / 높이 far_z 로도 자르기. 12-05 구멍 진단(복도 2): 벽·바닥 뒤 큰 '배경막' 스플랫을 지워
    # 반투명 면이 비침 (도면 축척이 실제와 몇 % 달라 1 m 여유로는 모자람). 끄면 카메라 거리(far_cam_m·far_cam_z)만
    # 위 판정으로 '먼 것'이 된 스플랫을 어떻게 할지 (12-06 J2: 그것은 학습이 만든 배경 껍질 = 안에서 반투명 면 뒤를 가려 줌):
    #   keep (기본, A) = 그대로 둠 (VR 안에서 가장 깨끗, 밖에서 보면 멀리 떠 있음)
    #   pull (B) = 가장 가까운 카메라 쪽으로 같은 방향에서 도면 방 밖 far_pull_behind(m) 까지 당기고 크기도 같은 비율로 줄임
    #              (그 카메라에서 같은 자리·크기로 보임, 도면 없으면 카메라에서 far_pull_m)
    #   drop = 뺌 (예전, 천장·벽 사각 구멍)
    far_action: str = "keep"
    far_pull_behind: float = 0.5
    far_pull_m: float = 4.0
    far_plan: bool = True            # merge_v4(끔): 둘레 8 m 안 뜬 것이 다시 생김 -> 켜되 여유를 넓힘 (far_margin 3, far_z 2)
    # 입력 layout.json 이 layout_v4 형식(예전 Unity·Brush 배치, "_convention" y-down)일 때 (12-05, placement.py):
    # layout_axes: auto = 도면(plan.json)이 있으면 y-down -> z-up(도면 좌표: x=X, y=Z, z=-Y)으로 바꿈, 없으면 그대로(예전 그대로)
    #              | z_up = 늘 바꿈 | keep = 안 바꿈
    # layout_to_plan: auto = 입력의 to_plan_4x4·to_plan 이 없으면 찍은 방(scope.json)이 있는 layout 구간 카메라 중심 -> 방 중심으로
    #                 수평 회전·이동 추정 (방 2개 이상, 1개면 이동만) | off = 안 함 (to_plan 을 주면 그것만)
    layout_axes: str = "auto"
    layout_to_plan: str = "auto"
    # 배치 없는 구간(도면 좌표 아님·layout.json 에 없음)이 찍은 방을 고르면 그 방에 대충 놓기 (placement.room_hint):
    # 수평(짐벌) + 카메라 높이로 축척 + 방 중심 + 벽 맞춤 방향 4개 중 가장 나은 것. 그 뒤 이음부 사진 맞춤이 다듬음
    room_hint: bool = True
    write_parts: bool = True         # 구간별 결과도 merged/parts/<구간>.ply 로 (같은 자르기·건물 좌표, 디스크 약 2배)
    door_icp: bool = True            # 문 근처 ICP 미세 정렬. 결과에서 수평 회전·수평 이동만 씀 (겹침 적을 때 높이를 12 cm 틀어 놓은 일)
    # 이음부 사진 맞춤 (12-04, colmap/seam_register.py): 카메라가 가까운 두 구간의 이음부 사진을 뒤 구간(B) -> 앞 구간(A)
    # 모델에 image_registrator 로 붙이고 닮음 변환을 구해 M_B = M_A S 로 씀 (도면 기준 변환·벽 선·문 ICP 대신, 못 하면 그것들로).
    # 합성: 도면 거칠기(축척 1.1·1.5도·15 cm) 이음부 오차 65 cm -> 2 cm (벽 선은 축척을 못 고침). tools.colmap 필요
    seam_image_align: bool = True
    seam_image_dist: float = 3.0     # 이음부 사진: 시작 배치에서 다른 구간 카메라와 수평 거리 (m)
    seam_image_max: int = 40         # 구간당 이음부 사진 최대 수
    seam_image_min: int = 6          # 맞춤에 쓸 B 사진 최소 수 (inlier)
    seam_image_max_resid: float = 0.05     # 자세 잔차 RMS 한도 (m). 넘으면 안 씀
    seam_image_max_change: float = 3.0     # 시작 배치와 이음부 위치 차이 한도 (m). 넘으면 잘못 붙은 것으로 보고 안 씀


MERGE_SPLITS = ("trajectory", "off")


@dataclass
class ScaleCfg:
    """실제 크기 자동 (colmap/scale_cue.py, space/plan_scale.py). 도면 축척이 추정(plan.json source.scale.source 가
    estimated·default)일 때만: register 가 바닥을 z = 0 으로 옮기고, merge 가 카메라 높이로 최종 크기를 고침.
    실측 도면(기록 없음 포함)은 예전 그대로 (카메라 높이는 확인용으로 기록만)."""
    auto: bool = True
    camera_height_sigma: float = 0.12   # 들고 찍은 카메라 높이(path.json camera_height) 불확실 (m). 사람·자세 따라 1.2~1.6
    min_floor_points: int = 150         # 바닥 봉우리 점이 이보다 적으면 단서로 안 씀
    # 줄자 실측 (12-04 N5, colmap/known_length.py). 있으면 merge 크기를 이것만으로 (가장 먼저, 도면 출처·auto 와 무관).
    # [{kind: corridor_width|ceiling_height|door_height|points, value_m, section?, where?, model_m?, building_factor?}]
    known_length: list = field(default_factory=list)
    consistency_tol: float = 0.02       # merge 뒤 구간끼리 천장 높이·복도 폭이 이 비율 넘게 다르면 경고


@dataclass
class ProjectConfig:
    sections: list[Section]
    tools: Tools = field(default_factory=Tools)
    gpu_profile: str = "8gb"         # 8gb | 12gb
    extract: ExtractCfg = field(default_factory=ExtractCfg)
    register: RegisterCfg = field(default_factory=RegisterCfg)
    diagnose: DiagnoseCfg = field(default_factory=DiagnoseCfg)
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
    ("register", "mode"): {"two_pass", "anchored", "external"},
    ("merge", "layout_axes"): {"auto", "z_up", "keep"},
    ("merge", "layout_to_plan"): {"auto", "off"},
    ("register", "external_finish"): {"ba", "prior_mapper", "none"},
    ("register", "external_clean_long"): {"db", "warn", "always"},
    ("register", "anchored_finish"): {"prior_mapper", "ba", "windowed", "none"},
    ("train", "trainer"): {"brush", "lichtfeld"},
    ("fill", "walls"): {None, *FILL_WALLS},
    ("fill", "wall_judge"): {"novel", "train"},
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
        if sec.video is None:
            sec.video = ""
        if not isinstance(sec.video, str):
            raise ConfigError(f"sections[{i}].video: 영상 경로 (글자, 비면 자리 표시 구간)")
        if sec.import_model is not None and (not isinstance(sec.import_model, str) or not sec.import_model.strip()):
            raise ConfigError(f"sections[{i}].import_model: 정합 폴더 경로 (글자)")
        names.add(sec.name)
        sections.append(sec)
    cfg = ProjectConfig(
        sections=sections,
        tools=_build(Tools, data.get("tools"), "tools"),
        gpu_profile=data.get("gpu_profile", "8gb"),
        extract=_build(ExtractCfg, data.get("extract"), "extract"),
        register=_build(RegisterCfg, data.get("register"), "register"),
        diagnose=_build(DiagnoseCfg, data.get("diagnose"), "diagnose"),
        train=_build(TrainCfg, data.get("train"), "train"),
        fill=_build(FillCfg, data.get("fill"), "fill"),
        walls=_build(WallsCfg, data.get("walls"), "walls"),
        cleanup=_build(CleanupCfg, data.get("cleanup"), "cleanup"),
        finetune=_build(FinetuneCfg, data.get("finetune"), "finetune"),
        merge=_build(MergeCfg, data.get("merge"), "merge"),
        scale=_build(ScaleCfg, data.get("scale"), "scale"),
    )
    extra = set(data) - {"sections", "tools", "gpu_profile", "extract", "register", "diagnose", "train", "fill",
                         "walls", "cleanup", "finetune", "merge", "scale"}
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
    lb = cfg.register
    if not isinstance(lb.lingbot_args, list) or not all(isinstance(a, (str, int, float)) for a in lb.lingbot_args) \
            or not (lb.lingbot_compile is None or isinstance(lb.lingbot_compile, bool)) \
            or isinstance(lb.lingbot_timeout_min, bool) or not isinstance(lb.lingbot_timeout_min, (int, float)) \
            or lb.lingbot_timeout_min <= 0:
        raise ConfigError("register.lingbot_*: lingbot_args 는 목록, lingbot_compile 은 true/false/null(자동), "
                          "lingbot_timeout_min 은 0 보다 큰 수")
    if not isinstance(lb.lingbot_depth, bool) or isinstance(lb.lingbot_depth_stride, bool) \
            or not isinstance(lb.lingbot_depth_stride, int) or lb.lingbot_depth_stride < 1 \
            or isinstance(lb.depth_px_step, bool) or not isinstance(lb.depth_px_step, int) or lb.depth_px_step < 1 \
            or isinstance(lb.depth_conf_q, bool) or not isinstance(lb.depth_conf_q, (int, float)) \
            or not 0 <= lb.depth_conf_q < 1 or isinstance(lb.depth_max_dist, bool) \
            or not isinstance(lb.depth_max_dist, (int, float)) or lb.depth_max_dist <= 0:
        raise ConfigError("register: lingbot_depth 는 true/false, lingbot_depth_stride·depth_px_step 은 1 이상 정수, "
                          "depth_conf_q 는 0 이상 1 미만, depth_max_dist 는 0 보다 큰 수")
    wd = cfg.walls
    if not isinstance(wd.depth_seed, bool) or any(isinstance(v, bool) or not isinstance(v, int) or v < lo for v, lo in (
            (wd.depth_seed_min_sfm, 1), (wd.depth_seed_min_frames, 1))) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0
            for v in (wd.depth_seed_cell, wd.depth_seed_max_frac, wd.depth_seed_plane_tol)):
        raise ConfigError("walls.depth_seed*: depth_seed 는 true/false, min_sfm·min_frames 는 1 이상 정수, "
                          "cell·max_frac·plane_tol 은 0 보다 큰 수")
    mf = cfg.extract.max_frames
    if isinstance(mf, bool) or not isinstance(mf, int) or mf < 0 or 0 < mf < 50:
        raise ConfigError(f"extract.max_frames = {mf!r}: 0(제한 없음) 또는 50 이상 정수")
    st = cfg.register.pass1_stride
    if isinstance(st, bool) or not isinstance(st, int) or st < 1:
        raise ConfigError(f"register.pass1_stride = {st!r}: 1 이상 정수")
    fr = cfg.register.fold_retries
    if fr is not None and (isinstance(fr, bool) or not isinstance(fr, int) or fr < 0):
        raise ConfigError(f"register.fold_retries = {fr!r}: 0 이상 정수 또는 null(자동)")
    dg = cfg.diagnose
    if not isinstance(dg.revisit_check, bool) or isinstance(dg.revisit_min_gap, bool) \
            or not isinstance(dg.revisit_min_gap, int) or dg.revisit_min_gap < 1 \
            or isinstance(dg.revisit_warn_px, bool) or not isinstance(dg.revisit_warn_px, (int, float)) \
            or dg.revisit_warn_px <= 0 or isinstance(dg.revisit_warn_m, bool) \
            or not isinstance(dg.revisit_warn_m, (int, float)) or dg.revisit_warn_m <= 0:
        raise ConfigError(f"diagnose: revisit_check 는 true/false, revisit_min_gap 은 1 이상 정수, "
                          f"revisit_warn_px·revisit_warn_m 은 0 보다 큰 수 ({dg})")
    if not (isinstance(dg.exclude_by_position, bool) or dg.exclude_by_position == "auto"):
        raise ConfigError(f"diagnose.exclude_by_position = {dg.exclude_by_position!r}: auto | true | false")
    rg = cfg.register
    if not isinstance(rg.recover_neighbors, bool) or any(
            isinstance(v, bool) or not isinstance(v, int) or v < lo for v, lo in (
                (rg.recover_max_gap, 2), (rg.recover_extrap, 0), (rg.recover_window, 1), (rg.recover_rounds, 1))) \
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 for v in (
                rg.recover_pos_tol_m, rg.recover_rot_tol_deg, rg.recover_near_m)):
        raise ConfigError("register.recover_*: recover_neighbors 는 true/false, recover_max_gap 2 이상·recover_extrap 0 이상·"
                          "recover_window·recover_rounds 1 이상 정수, recover_pos_tol_m·recover_rot_tol_deg·recover_near_m 은 "
                          "0 보다 큰 수")
    if rg.verify_unknown not in ("drop", "loose", "keep"):
        raise ConfigError(f"register.verify_unknown = {rg.verify_unknown!r}: drop | loose | keep")
    sch = rg.refine_schedule
    if isinstance(rg.verify_loose_gap, bool) or not isinstance(rg.verify_loose_gap, int) or rg.verify_loose_gap < 2 \
            or not isinstance(sch, list) or not sch or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                              and v > 0 for v in sch) \
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
                       for v in (rg.refine_max_offset_m, rg.refine_epi_keep_px, rg.fold_far_sigma)) \
            or isinstance(rg.verify_unknown_max_m, bool) or not isinstance(rg.verify_unknown_max_m, (int, float)) \
            or rg.verify_unknown_max_m < 0:
        raise ConfigError("register: verify_loose_gap 는 2 이상 정수, verify_unknown_max_m 은 0 이상 수, "
                          "refine_schedule 은 0 보다 큰 수 목록, "
                          "refine_max_offset_m·refine_epi_keep_px·fold_far_sigma 는 0 보다 큰 수 "
                          f"({rg.verify_loose_gap!r}, {sch!r}, {rg.refine_max_offset_m!r}, {rg.refine_epi_keep_px!r}, "
                          f"{rg.fold_far_sigma!r})")
    es, ef = rg.external_scale, rg.external_min_frac
    if (es is not None and (isinstance(es, bool) or not isinstance(es, (int, float)) or es <= 0)) \
            or isinstance(ef, bool) or not isinstance(ef, (int, float)) or not 0 < ef <= 1 \
            or (rg.external_poses is not None and not isinstance(rg.external_poses, str)) \
            or not isinstance(rg.external_clean, bool) or not isinstance(rg.external_clean_db, bool) \
            or not isinstance(rg.external_guard, bool) or not isinstance(rg.finish_guard, bool) or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0
                for v in (rg.external_guard_pos_m, rg.external_guard_rot_deg)):
        raise ConfigError(f"register: external_scale 는 0 보다 큰 수 또는 null, external_min_frac 은 0~1, "
                          f"external_poses 는 경로 글자, external_clean·external_clean_db·external_guard·finish_guard 는 true/false, "
                          f"external_guard_pos_m·external_guard_rot_deg 는 0 보다 큰 수 "
                          f"({es!r}, {ef!r}, {rg.external_poses!r}, {rg.external_clean!r}, {rg.external_clean_db!r}, "
                          f"{rg.external_guard!r}, {rg.external_guard_pos_m!r}, {rg.external_guard_rot_deg!r})")
    ev = cfg.register.strata_every
    if isinstance(ev, bool) or not isinstance(ev, int) or ev < 1 or not (
            cfg.register.strata_band_m > 0 and cfg.register.strata_near_m >= 0):
        raise ConfigError(f"register.strata_*: every 1 이상 정수, band_m > 0, near_m >= 0 "
                          f"({ev!r}, {cfg.register.strata_band_m!r}, {cfg.register.strata_near_m!r})")
    if cfg.cleanup.enabled is None:
        cfg.cleanup.enabled = "auto"
    if not (isinstance(cfg.cleanup.enabled, bool) or cfg.cleanup.enabled == "auto"):
        raise ConfigError(f"cleanup.enabled = {cfg.cleanup.enabled!r}: auto, true, false 중 하나")
    mg = cfg.merge
    if mg.split is False:                      # YAML 1.1: off -> False
        mg.split = "off"
    if not all(isinstance(getattr(mg, k), bool) for k in ("crop_to_scope", "level_floor", "seam_align", "door_icp")) \
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                       for v in (mg.crop_margin, mg.crop_door, mg.split_band, mg.seam_max_yaw, mg.seam_max_shift,
                                 mg.plan_align_max_scale)):
        raise ConfigError(f"merge: crop_to_scope·level_floor·seam_align·door_icp 는 true/false, 거리·각도는 0 이상 수 ({mg})")
    if not isinstance(mg.seam_image_align, bool) or not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 2 for v in (mg.seam_image_max, mg.seam_image_min)) \
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
                       for v in (mg.seam_image_dist, mg.seam_image_max_resid, mg.seam_image_max_change)):
        raise ConfigError("merge: seam_image_align 은 true/false, seam_image_max·seam_image_min 은 2 이상 정수, "
                          "seam_image_dist·max_resid·max_change 는 0 보다 큰 수")
    if mg.split not in MERGE_SPLITS:
        raise ConfigError(f"merge.split = {mg.split!r}: {list(MERGE_SPLITS)} 중 하나")
    if mg.far_action not in ("keep", "pull", "drop"):
        raise ConfigError(f"merge.far_action = {mg.far_action!r}: keep | pull | drop")
    if isinstance(mg.split_cover, bool) or not isinstance(mg.split_cover, (int, float)) or mg.split_cover < 0:
        raise ConfigError(f"merge.split_cover = {mg.split_cover!r}: 0 이상 m (0 = 남 몫이면 다 뺌)")
    if not isinstance(mg.split_bias, dict) or not all(
            isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) for k, v in mg.split_bias.items()):
        raise ConfigError(f"merge.split_bias = {mg.split_bias!r}: {{구간 이름: m}} (음수 = 그 구간이 더 가짐)")
    unknown = set(mg.split_bias) - {s.name for s in cfg.sections}
    if unknown:
        raise ConfigError(f"merge.split_bias: 모르는 구간 {sorted(unknown)}")
    sc = cfg.scale
    if not isinstance(sc.auto, bool) or not isinstance(sc.camera_height_sigma, (int, float)) \
            or isinstance(sc.camera_height_sigma, bool) or sc.camera_height_sigma <= 0 \
            or not isinstance(sc.min_floor_points, int) or sc.min_floor_points < 1:
        raise ConfigError(f"scale: auto 는 true/false, camera_height_sigma 는 0 보다 큰 수, min_floor_points 는 1 이상 정수 ({sc})")
    _check_n1_n5(cfg)
    return cfg


def _check_n1_n5(cfg: ProjectConfig) -> None:
    """12-04 N1·N5 항목 검사 (walls.vr_*, train.eval_list, scale.known_length·consistency_tol)."""
    wc = cfg.walls
    if not isinstance(wc.vr_seethrough, bool) or isinstance(wc.vr_band, bool) \
            or not isinstance(wc.vr_band, (int, float)) or not 0 < wc.vr_band <= 0.3:
        raise ConfigError(f"walls: vr_seethrough 는 true/false, vr_band 는 0 초과 0.3 이하 (m) ({wc.vr_seethrough}, {wc.vr_band})")
    el = cfg.train.eval_list
    if not (el is None or el == "auto" or (isinstance(el, str) and el.strip())
            or (isinstance(el, list) and el and all(isinstance(x, str) and x for x in el))):
        raise ConfigError(f"train.eval_list = {el!r}: null, \"auto\", 사진 이름 목록, 또는 목록 파일 경로")
    lo, lt = cfg.train.lichtfeld_overrides, cfg.train.lichtfeld_template
    if not isinstance(lo, dict) or not all(isinstance(k, str) and k and not isinstance(v, dict) for k, v in lo.items()):
        raise ConfigError(f"train.lichtfeld_overrides = {lo!r}: {{키: 값}} 표 (예: {{opacity_decay: 0}})")
    if lo and cfg.train.trainer != "lichtfeld":
        raise ConfigError("train.lichtfeld_overrides 는 trainer: lichtfeld 일 때만")
    if not (lt is None or (isinstance(lt, str) and lt.strip())):
        raise ConfigError(f"train.lichtfeld_template = {lt!r}: null 또는 training_config.json (폴더) 경로")
    sc = cfg.scale
    from .colmap import known_length
    errs = known_length.validate(sc.known_length, {s.name for s in cfg.sections})
    if errs:
        raise ConfigError("; ".join(errs))
    if isinstance(sc.consistency_tol, bool) or not isinstance(sc.consistency_tol, (int, float)) \
            or not 0 < sc.consistency_tol < 0.5:
        raise ConfigError(f"scale.consistency_tol = {sc.consistency_tol!r}: 0 초과 0.5 미만")


def load(path: str | Path) -> ProjectConfig:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return parse(yaml.safe_load(f) or {})
