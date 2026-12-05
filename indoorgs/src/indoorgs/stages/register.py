"""2. 정합 (담당 A). frames/ (+ colmap/priors.json) -> colmap/db.db, colmap/sparse/<n>, data/

저장소 2_register/register_all.ps1 를 옮김:
  feature_extractor(single_camera=1, camera_model=cfg) -> {sequential|exhaustive}_matcher
  -> mapper (priors 있으면 pose_prior_mapper, 실패하면 mapper 로 자동 전환)
  -> 등록 사진이 가장 많은 모델 -> image_undistorter -> data/ (+ data/sparse/0)
복도 1 실험: global_mapper 는 사진 9장이 수천 단위 밖으로 튀어 못 씀 -> 기본 incremental.

위치 제약(priors.json)이 있고 register.pair_verify 이면 "두 번 정합 + 동선 자세로 짝 검증"
(experiments/prior_matching/RESULTS.md 4·5절. 합성 복도에서 255/255장, 틀린 사진 0, 순간이동 0):
  1) feature_extractor -> sequential_matcher(앞뒤 seq_overlap 장, quadratic_overlap 0, loop_detection 0)
  2) write_pose_priors -> pose_prior_mapper -> colmap/sparse_pass1           (pass1.done)
  3) 같은 db.db 에 후보 짝 추가: spatial_matcher (matcher=exhaustive 면 exhaustive_matcher)  (candidates.done)
     register.candidates strata 면 위치 제약으로 거리 띠별로 솎은 짝 목록 colmap/strata_pairs.txt -> matches_importer
     (colmap/strata.py. spatial_matcher 는 사진마다 가까운 순 max_num_neighbors 장만 = 4.2.1 controllers/pairing.cc
     SpatialPairGenerator 의 faiss kNN, max_distance 넘으면 끊음 -> 촘촘한 영상에서 먼 짝이 빠짐). 통계 colmap/candidates.json
  4) db.db -> db_verified.db 복사, 사본에서 1차 자세와 안 맞는 짝 삭제 (colmap/pair_verify.py)  (verify.done = 통계 JSON)
     ※ 사본에는 매처를 다시 돌리지 않는다 (지운 짝이 되살아남: 4.2.1 controllers/feature_matching_utils.cc)
  5) pose_prior_mapper --database_path db_verified.db -> colmap/sparse (실패하면 mapper).
     register.pass2_priors false 면 일반 mapper 먼저 (실패하면 pose_prior_mapper; gimbal_level 이 꺼져 있으면 위 방향을 몰라
     도면에 못 맞추므로 그래도 제약 먼저). 일반 mapper 는 2.6~3배 빠르지만 3배 촘촘한 복도에서 seed 3개 중 2번 접힘,
     pose_prior_mapper 는 3/3 맞음 -> 기본 true (experiments/e2e_v4/SPEED.md 4·5절)
  6) 가장 큰 모델을 수평 맞추고 제약에 다시 맞춤 -> colmap/sparse_aligned/0
     -> 접힘 검사 (colmap/fold.py: 제약에서 먼 사진 비율(동선 오차에 맞춘 far_m), 맞춤 잔차, 순간이동, 1차 기준 자세와
     회전 차(1차 조각마다 요 차이를 빼고)) + 문제 구간(사진 번호 범위)을 register.json·로그에.
     접혔으면 --Mapper.random_seed 1, 2, ... 로 5)~6) 다시 (최대 register.fold_retries 번, 기본 자동 = pose_prior_mapper 면 0).
     앞 시도와 수치가 사실상 같으면 더 안 함. 접힌 시도는 sparse_fold<k>_<시각>·sparse_aligned_fold<k>_<시각> 로 옆으로,
     모두 접히면 가장 나은 시도를 되돌림. register.json pass2_attempts·folded  (mapper.done)
  7) 재방문 보정 (register.refine_revisits, colmap/revisit.py): db.db 의 먼 짝을 2차 모델로 다시 고름 (같은 특징점 3D 어긋남
     < refine_max_offset_m) -> db_refine.db -> point_triangulator + bundle_adjuster 를 refine_schedule px 로 반복 (colmap/refine/)
     -> 원래 좌표에 닮음 변환 -> colmap/sparse_refined/0. 재방문 짝 에피폴라 오차가 나빠지면 안 씀. register.json refine
     (refine.done = 설정 JSON, 바뀌면 보정만 다시)
  8) 앞뒤 프레임으로 다시 정합 (register.recover_neighbors, colmap/recover.py, 도면 좌표 모델만): 정합 안 된 사진 + 순간이동·회전 튐
     으로 걸리고 앞뒤 예측과 다른 사진 -> 앞뒤 정상 프레임으로 자세 예측 (slerp·직선, 양쪽 간격 recover_max_gap 장 이하, 한쪽만이면
     recover_extrap 장 안) -> 모델 DB 사본 db_recover.db 에서 대상 짝을 앞뒤 recover_window 장 + 예측 위치 recover_near_m 안으로만
     (db.db 원본 짝에서) -> image_registrator -> 예측에서 recover_pos_tol_m·recover_rot_tol_deg 안·관측·재투영 괜찮은 것만 받음
     -> point_triangulator (점 유지) x recover_rounds -> bundle_adjuster -> 원래 좌표 -> 다시 판정 -> colmap/sparse_recovered/0.
     register.json recover (되살림·뺌·이유), recover.done = 설정 + 입력 모델 지문 (바뀌면 이것만 다시) -> image_undistorter
  기준 자세가 사진의 절반 미만이거나 검증이 실패하면 1차 결과를 그대로 씀 (경고). 1차가 실패하면 db.db 로 mapper.
속도 (experiments/e2e_v4/SPEED.md):
  register.pass1_stride N > 1 (기본 3, v4 seed 3개에서 1 보다 접힘이 적음): 2) 의 1차를 N장마다만 (--Mapper.image_list_path colmap/pass1_images.txt).
    4) 에서 빠진 사진의 기준 자세는 같은 1차 모델 안 앞뒤 이웃으로 보간 (회전 slerp, 중심 직선, 순서 간격 2N 이하만).
  register.pass2_mapper global (실험용: v4 에서 seed 따라 크게 접힘): 5) 를 db_verified.db 사본(db_global.db)에 view_graph_calibrator -> global_mapper.
    global_mapper 는 위치 제약을 안 씀 (명령줄 옵션 없음, 4.2.1 sfm/global_mapper.cc 는 끝에 Normalize) -> 좌표가 제멋대로라
    6) 수평 맞추기(gimbal_level) + 제약에 다시 맞춤이 꼭 필요. 실패하면 5) 의 incremental 순서로.
동선 고정 정합 register.mode: anchored (실험용, experiments/anchored/RESULTS.md, colmap/anchored.py). 위치 제약이 있을 때만:
  1) feature_extractor -> sequential_matcher (위와 같음)                                  (matching.done = "anchored")
  2) 앞뒤 짝만으로 회전 -> 요. 동선 위치 거리 anchored_max_dist_m·요 차이 anchored_max_yaw_deg 안 짝 목록
     -> colmap/anchored_pairs.txt -> matches_importer --match_type pairs                    (candidates.done)
  3) 자세 그래프 (점 없음): 상대 회전 평균 + 짐벌 수평 + 약한 동선 요, 이동 방향 + 동선 위치 -> colmap/anchored/init
     db.db -> db_anchored.db 사본에서 그래프 회전과 안 맞는 짝 삭제 (anchored_verify_rot_deg)
  4) point_triangulator (자세 고정) -> 관측 적은 사진 빼기 -> 마무리 anchored_finish:
     prior_mapper = pose_prior_mapper --input_path (나머지 사진 등록 + 위치 제약 전역 BA, 기본)
     ba = (bundle_adjuster -> point_triangulator) x anchored_ba_rounds -> image_registrator -> point_triangulator
     windowed = 영상 순서 창마다 bundle_adjuster (창 입력 자세에 닮음 맞춤) -> point_triangulator -> image_registrator -> ...
     none = image_registrator -> point_triangulator
     finish_guard (ba·windowed·none, 12-04 3차): 빠진 사진은 예측(처음 자세를 지금 모델에 맞춘 것 / 앞뒤 보간) 근처 짝만 남긴
     db_pre.db·db_final.db 로 붙이고 예측에서 먼 것은 뺌 (BA 전에도 먼저), BA 한 번마다 처음 자세와 덩어리째 1 m 넘게 달라지면 그 BA 안 씀
     -> colmap/sparse/0 -> 6) 과 같이 수평·제약 맞춤 -> sparse_aligned/0
  5) 동선 시간 검사 (anchored_timing_warn > 0, path.json 있을 때): 2) 에서 반대 방향 짝 후보(anchored_cross.txt, 요 차이
     anchored_max_yaw_deg 넘고 시선이 앞에서 만남)도 같이 매칭해 두고 (그래프·db_anchored.db 에서는 뺌), 모델 회전으로 검사한 짝의
     3D 점으로 조각끼리 축척 비 + 조각 안 고정점 구간마다 동선 거리/모델 거리 -> 구간 k 가 서로 다르면 경고 (register.json
     anchored_timing). anchored_retime 이면 고정점 선 위 거리를 다시 나눈 동선(priors_retimed.json)과 반대 방향 짝으로
     3)~4) 한 번 더 (1차 결과는 anchored/pass1_*) -> image_undistorter  (mapper.done)
바깥 자세 정합 register.mode: external (실험용, experiments/lingbot/README.md, colmap/external_poses.py). 위치 제약은 없어도 됨:
  0) 바깥 자세 읽기 (register.external_poses: LingBot-Map 2.0 출력 폴더 또는 poses.json). 사진의 external_min_frac 미만이면 실패
  1) feature_extractor -> sequential_matcher (anchored 와 같음)                              (matching.done = "external")
  2) 바깥 자세를 도면 좌표로: 동선이 있으면 짐벌 수평 + 요·축척·이동을 동선에 맞춤 (pair_verify.similarity_to_priors),
     없으면 수평만 + external_scale. 그 위치·요로 anchored 와 같은 짝 후보 -> colmap/external_pairs.txt -> matches_importer
                                                                                          (candidates.done = 설정 + 자세 지문)
  3) db.db -> db_external.db 사본에서 바깥 자세 회전과 anchored_verify_rot_deg 넘게 다른 짝 삭제
     -> 초기 모델 colmap/external/init (바깥 자세, DB 카메라에 바깥 자세 초점) -> point_triangulator (자세 고정)
     -> 관측 anchored_min_obs 미만 사진 빼기 -> 마무리 external_finish (ba | prior_mapper | none, anchored 와 같은 명령)
     -> colmap/sparse/0 -> 동선이 있으면 수평·제약 맞춤 sparse_aligned/0 -> 바닥 (scale_cue) -> 재방문 보정 (7) 과 같음)
     -> image_undistorter  (mapper.done, register.json external·external_settings, 바뀌면 3) 부터)
  4) register.lingbot_depth (12-05): undistort 뒤 LingBot 깊이 -> 프레임별 축척(정합 점) -> 모델 좌표 점 colmap/depth_points.npz
     + 바닥·천장 면 register.json depth_planes (depth_cues.py). 기록만, 실패는 경고만. merge 축척은 안 바꿈

확인한 버전·출처 (2026-11-27)
- COLMAP 4.2.1 (태그 4.2.1, 커밋 bd1fcf6 = 사용자 PC 버전과 같음) 소스 github.com/colmap/colmap
  - src/colmap/exe/colmap.cc: 명령 feature_extractor, sequential_matcher, exhaustive_matcher, spatial_matcher, mapper,
    pose_prior_mapper, image_undistorter, view_graph_calibrator, global_mapper, image_deleter, model_analyzer
  - src/colmap/exe/sfm.cc RunPosePriorMapper: --database_path --image_path --input_path --output_path(필수, 있는 폴더)
    --overwrite_priors_covariance --prior_position_std_x/y/z --use_robust_loss_on_prior_position
    --prior_position_loss_scale. use_prior_position 은 자동으로 켜짐. 끝에 모델을 priors 좌표로 맞춤
    (controllers/incremental_pipeline.cc AlignReconstructionToPosePriors) -> 결과가 도면 좌표
  - controllers/option_manager.cc AddMapperOptions: --Mapper.image_list_path (PostParse 에서 ReadTextFileLines ->
    mapper->image_names; util/file.cc 는 줄 앞뒤 공백 자르고 빈 줄 건너뜀). RunPosePriorMapper 는 AddMapperOptions 를 부름.
    controllers/incremental_pipeline.cc CreateDatabaseCacheOptions: image_names 의 사진만 DB 에서 읽음
  - exe/sfm.cc RunGlobalMapper: --database_path --image_path --output_path(필수, 있는 폴더) + GlobalMapper.*.
    RunViewGraphCalibrator: --database_path (+ 선택 옵션). controllers/global_pipeline.cc: 초점거리 사전값이 없으면
    view_graph_calibrator 를 먼저 돌리라고 경고
  - controllers/option_manager.cc: --ImageReader.camera_model, --ImageReader.single_camera,
    --SequentialMatching.overlap/quadratic_overlap/loop_detection/vocab_tree_path,
    --SpatialMatching.max_distance/max_num_neighbors/ignore_z (2026-11-28, 4.2.1 소스 사본 + pycolmap 4.2.1 바이너리 문자열로 확인)
  - exe/feature.cc RunSpatialMatcher: AddSpatialPairingOptions + --database_path. controllers/pairing.cc
    SpatialPairingOptions::Check: max_num_neighbors > 0 (0 = 제한 없음이 아님)
  - exe/image.cc RunImageUndistorter: --image_path --input_path --output_path --output_type {COLMAP,...}
  - pose_priors 표 스키마: colmap/database.py 주석 (pycolmap 4.2.1 로 실제 DB 만들어 확인)
- 저장소 3_train/PROGRESS.md "도구 확인": 사용자 PC COLMAP 4.2.1 에서 ImageReader.*, view_graph_calibrator,
  global_mapper 있음 확인
아래 상수 중 PC 에서 직접 -h 로 안 본 것은 TODO 표시.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from .. import schemas
from ..colmap import anchored, database, fold, model as cmodel, pair_verify, revisit, runner, strata
from ..colmap.runner import move_aside
from .base import Stage, StageContext, StageResult

# ---- COLMAP 명령·옵션 이름 (4.2.1 소스로 확인) ----
CMD_FEATURES = "feature_extractor"
CMD_MAPPER = "mapper"
CMD_PRIOR_MAPPER = "pose_prior_mapper"          # PC -h 확인 (COLMAP 4.2.1, 11-29)
CMD_UNDISTORT = "image_undistorter"
CMD_VGC = "view_graph_calibrator"
CMD_GLOBAL = "global_mapper"                    # PC -h 확인 (COLMAP 4.2.1, 11-29)
CMD_SPATIAL = "spatial_matcher"                 # PC -h 확인 (COLMAP 4.2.1, 11-29)
OPT_SINGLE_CAMERA = "--ImageReader.single_camera"
OPT_CAMERA_MODEL = "--ImageReader.camera_model"
OPT_SEQ_OVERLAP = "--SequentialMatching.overlap"
# 4.2.1 기본값 quadratic_overlap=1 이면 앞뒤 overlap 장을 다 잇지 않고 1, 2, 4, ... 2^(overlap-1) 장 떨어진 사진만 잇는다
# (controllers/pairing.cc SequentialPairGenerator). 64·128·512 장 떨어진 짝이 가짜 짝이 됨 -> 항상 0.
OPT_SEQ_QUADRATIC = "--SequentialMatching.quadratic_overlap"
OPT_SEQ_LOOP = "--SequentialMatching.loop_detection"
# 어휘 트리: 4.2.1 controllers/pairing.cc 는 vocab_tree_path 가 비면 retrieval/resources.h 의 기본 URI
# (github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin) 를 받아
# ~/.cache/colmap 에 저장해 씀 (util/file.cc). 오프라인이면 실패 -> register.vocab_tree 로 받아 둔 파일 지정,
# 그래도 실패하면 loop_detection 0 으로 한 번 더 (아래 run).
OPT_SEQ_VOCAB = "--SequentialMatching.vocab_tree_path"
OPT_SPA_MAX_DIST = "--SpatialMatching.max_distance"
OPT_SPA_MAX_NN = "--SpatialMatching.max_num_neighbors"
OPT_SPA_IGNORE_Z = "--SpatialMatching.ignore_z"
CMD_MATCHES_IMPORTER = "matches_importer"       # PC -h 확인 (COLMAP 4.2.1, 11-29): --match_list_path, --match_type {pairs,raw,inliers}
OPT_MATCH_LIST = "--match_list_path"            # 필수. 줄마다 '이름1 이름2' (controllers/pairing.cc ReadImagePairsText)
OPT_MATCH_TYPE = "--match_type"                 # {pairs, raw, inliers}. pairs = 짝만 주고 매칭·기하 검증은 COLMAP
CMD_TRIANGULATOR = "point_triangulator"         # PC -h 확인 (COLMAP 4.2.1, 11-29): --Mapper.fix_existing_frames 있음. 자세 고정(fix_existing_frames) + 점만 BA
CMD_BA = "bundle_adjuster"                      # PC -h 확인 (COLMAP 4.2.1, 11-29) (--input_path --output_path + BundleAdjustment*)
CMD_REGISTRATOR = "image_registrator"           # PC -h 확인 (COLMAP 4.2.1, 11-29) (--database_path --input_path --output_path + Mapper.*, --image_path 없음)
OPT_BA_ITERS = "--BundleAdjustmentCeres.max_num_iterations"   # option_manager.cc AddBundleAdjustmentOptions
OPT_BA_GPU = "--BundleAdjustmentCeres.use_gpu"                 # PC -h 확인 (COLMAP 4.2.1, 11-29). CUDA 빌드여야 함 (아니면 CPU 로 경고 후 계속, bundle_adjustment_ceres.cc)
OPT_MAPPER_GPU = "--Mapper.ba_use_gpu"                         # option_manager.cc AddMapperOptions
# 2차 다시(접힘)용 seed. 4.2.1 controllers/option_manager.cc AddMapperOptions "Mapper.random_seed" (기본 -1 = 매번 다름),
# AddGlobalMapperOptions "GlobalMapper.random_seed". mapper·pose_prior_mapper 는 AddMapperOptions 를 부름 (exe/sfm.cc)
OPT_MAPPER_SEED = "--Mapper.random_seed"         # PC -h 확인 (COLMAP 4.2.1, 11-29) (mapper·pose_prior_mapper)
OPT_GLOBAL_SEED = "--GlobalMapper.random_seed"   # PC -h 확인 (COLMAP 4.2.1, 11-29)
OPT_MAPPER_IMAGE_LIST = "--Mapper.image_list_path"   # PC -h 확인 (COLMAP 4.2.1, 11-29)
# 재방문 보정 (point_triangulator·bundle_adjuster). 팀원이 RTX 5070 PC 의 COLMAP 4.2.1 로 실제로 돌린 옵션 그대로
# (experiments/real_corridor12/1_refine_poses.py iterate, 12-01, 복도 1 6번 반복 약 25분). 다른 이름은 쓰지 않음
OPT_TRI_CLEAR = "--clear_points"
OPT_TRI_REFINE_INTR = "--refine_intrinsics"
OPT_FILTER_REPROJ = "--Mapper.filter_max_reproj_error"
OPT_TRI_MERGE_REPROJ = "--Mapper.tri_merge_max_reproj_error"
OPT_TRI_COMPLETE_REPROJ = "--Mapper.tri_complete_max_reproj_error"
OPT_TRI_CREATE_ANG = "--Mapper.tri_create_max_angle_error"
OPT_TRI_CONT_ANG = "--Mapper.tri_continue_max_angle_error"
OPT_MAPPER_REFINE_F = "--Mapper.ba_refine_focal_length"
OPT_MAPPER_REFINE_EXTRA = "--Mapper.ba_refine_extra_params"
OPT_BA_REFINE_F = "--BundleAdjustment.refine_focal_length"
OPT_BA_REFINE_EXTRA = "--BundleAdjustment.refine_extra_params"
OPT_BA_REFINE_PP = "--BundleAdjustment.refine_principal_point"
OPT_BA_SPARSE_MAX = "--BundleAdjustmentCeres.max_num_images_direct_sparse_cpu_solver"
# priors.json 의 sigma 를 DB 에 넣으므로 공분산을 덮어쓰지 않음 (기본값도 false 이지만 명시).
# exe/sfm.cc: bool overwrite_priors_covariance 를 AddDefaultOption 으로 등록 -> boost program_options 의 bool 값이라
# 0/1/true/false 모두 받음 (다른 bool 옵션 --SiftExtraction.use_gpu 0 과 같은 방식)
PRIOR_MAPPER_EXTRA = ["--overwrite_priors_covariance", "0"]

MATCH_DONE = "matching.done"      # 내용: 매칭 방식 ("plain" | "pair_verify"). 방식이 바뀌면 매칭부터 다시
PASS1_DONE = "pass1.done"         # 내용: 1차에 쓴 priors.json 의 지문 (바뀌면 매칭부터 다시)
CAND_DONE = "candidates.done"
VERIFY_DONE = "verify.done"       # 내용: 짝 검증 통계 JSON
MAPPER_DONE = "mapper.done"
REFINE_DONE = "refine.done"       # 내용: 재방문 보정 설정 JSON (바뀌면 보정만 다시)
RECOVER_DONE = "recover.done"     # 내용: 앞뒤 프레임 재정합 설정 + 입력 모델 지문 JSON (바뀌면 이것만 다시)
INFO = "register.json"      # 어떤 mapper 를 썼는지 (diagnose 가 좌표가 도면 좌표인지 판단할 때 씀)
DB_VERIFIED = "db_verified.db"
SPARSE_PASS1 = "sparse_pass1"
SPARSE_ALIGNED = "sparse_aligned"
SPARSE_FLOOR = "sparse_floor"   # 도면 축척이 추정일 때: 맞춘 모델을 바닥 z = 0 으로 올리거나 내린 것 (colmap/scale_cue.py)
DB_GLOBAL = "db_global.db"
PASS1_LIST = "pass1_images.txt"
ANCH_DIR = "anchored"            # 동선 고정 정합 중간 결과 (init, tri, kept, ...)
ANCH_PAIRS = "anchored_pairs.txt"
ANCH_CROSS = "anchored_cross.txt"   # 그중 반대 방향 짝 (그래프·1차 마무리에서 뺌, 동선 시간 검사·다시 정합에 씀)
PRIORS_RETIMED = "priors_retimed.json"   # 동선 시간 경고로 고정점 거리를 다시 나눈 위치 제약 (diagnose 가 이것과 비교)
DB_ANCHORED = "db_anchored.db"
EXT_DIR = "external"                   # 바깥 자세 정합 중간 결과 (init, tri, kept, ba*)
EXT_PAIRS = "external_pairs.txt"       # 바깥 자세로 고른 짝 후보 (matches_importer 입력)
EXT_PLAN = "external_plan.json"         # external/ 안: 처음 바깥 자세 (도면 좌표) + 안 믿는 사진 (마무리 뒤 비교용)
DB_EXTERNAL = "db_external.db"         # 바깥 자세와 안 맞는 짝을 지운 db.db 사본
FINISH_ROUNDS = 3                       # finish_guard: 예측 근처 등록 -> 받은 것만 점 만들기 를 몇 번 (빈 구간 가운데 사진)
REASONS_FINISH = {"far": "예측 위치와 멂", "rotation": "예측 회전과 다름", "no_prediction": "예측 못 함"}
STRATA_PAIRS = "strata_pairs.txt"      # register.candidates strata: 거리 띠별로 고른 후보 짝 (matches_importer 입력)
CAND_INFO = "candidates.json"          # 후보 짝 통계 (strata 띠별 짝 수, 시간)
DB_REFINE = "db_refine.db"             # 재방문 보정: db.db 사본에서 2차 모델로 다시 고른 짝만
REFINE_DIR = "refine"                  # 재방문 보정 중간 결과 it<k>_tri, it<k>_ba
SPARSE_REFINED = "sparse_refined"      # 재방문 보정 결과 (보정 전 모델 좌표)
DB_RECOVER = "db_recover.db"           # 앞뒤 프레임 재정합: 모델 DB 사본, 대상 사진 짝은 앞뒤·가까운 곳만
RECOVER_DIR = "recover"                # 앞뒤 프레임 재정합 중간 결과 in, r<k>_reg, r<k>_tri, ba
SPARSE_RECOVERED = "sparse_recovered"  # 앞뒤 프레임 재정합 결과 (입력 모델 좌표)
MIN_REF_FRAC = 0.5          # 기준 자세가 사진의 이 비율 미만이면 검증 안 하고 1차 결과를 씀


def colmap_exe(ctx: StageContext) -> str | None:
    return ctx.project.cfg.tools.colmap


def best_model(sparse: Path) -> tuple[Path | None, int]:
    """등록 사진이 가장 많은 sparse/<n> (model_analyzer 대신 images.bin 을 직접 셈)."""
    best, n_best = None, -1
    if not sparse.is_dir():
        return None, 0
    for d in sorted(p for p in sparse.iterdir() if p.is_dir()):
        try:
            n = cmodel.count_images(d)
        except (FileNotFoundError, OSError, ValueError):
            continue
        if n > n_best:
            best, n_best = d, n
    return best, max(n_best, 0)


def _has_models(sparse: Path) -> bool:
    return best_model(sparse)[0] is not None


def _priors_tag(path: Path) -> str:
    """priors.json 내용의 지문. 1차 정합·후보 짝·짝 검증·2차 정합이 모두 이 제약으로 만들어짐."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()



def _cand_tag(rc) -> str:
    """후보 짝 단계 설정 지문 (바뀌면 후보 짝을 다시 찾아야 함). spatial 은 예전 지문 그대로."""
    if rc.matcher != "exhaustive" and rc.candidates == "strata":
        return (f"{rc.matcher}|strata|{rc.verify_max_distance}|{rc.strata_near_m}|{rc.strata_band_m}|"
                f"{rc.strata_every}|{rc.seq_overlap}")
    return f"{rc.matcher}|{rc.verify_max_distance}|{rc.verify_max_neighbors}"


def _verify_settings(rc) -> dict:
    """짝 검증 설정 (verify.done 에 같이 적어 두고, 바뀌면 검증부터 다시).
    pass1_stride 는 1 이 아닐 때만 넣음 (예전 verify.done 과 지문이 같게)."""
    d = {"seq_keep": rc.verify_seq_keep, "rot_tol_deg": rc.verify_rot_tol_deg,
         "dir_tol_deg": rc.verify_dir_tol_deg, "max_far_m": rc.verify_max_far_m,
         "gimbal_level": rc.gimbal_level}
    if rc.pass1_stride != 1:
        d["pass1_stride"] = rc.pass1_stride
    if rc.verify_unknown != "drop":
        d["unknown"] = rc.verify_unknown
        if rc.verify_unknown == "loose":
            d["loose_gap"] = rc.verify_loose_gap
            d["unknown_max_m"] = rc.verify_unknown_max_m
    return d


def _refine_settings(rc) -> dict:
    """재방문 보정 설정 (refine.done 내용). 바뀌면 보정만 다시."""
    return {"max_offset_m": rc.refine_max_offset_m, "epi_keep_px": rc.refine_epi_keep_px,
            "schedule": [float(v) for v in rc.refine_schedule], "seq_keep": rc.verify_seq_keep,
            "ba_use_gpu": rc.ba_use_gpu, "auto_start": rc.refine_auto_start, "start_max_px": rc.refine_start_max_px}


def refine_schedule_for(schedule: list[float], worst_px: float | None, auto: bool = True,
                        start_max: float = 640.0, margin: float = 1.25) -> list[float]:
    """재방문 보정 허용 오차 목록. auto 이고 가장 크게 어긋난 묶음(px) x margin 이 첫 값보다 크면 그 값(최대 start_max)부터
    반씩 줄여 첫 값 직전까지 앞에 더함. 예: [80, 40, ...] + 411 px -> [514, 257, 128, 80, 40, ...]."""
    sch = [float(v) for v in schedule]
    if not auto or not worst_px or not sch or worst_px * margin <= sch[0]:
        return sch
    e = min(float(worst_px) * margin, float(start_max))
    pre = []
    while e > sch[0] * 1.2:
        pre.append(round(e))
        e /= 2
    return pre + sch


def _recover_settings(rc) -> dict:
    """앞뒤 프레임 재정합 설정 (recover.done 내용의 일부). 바뀌면 재정합만 다시."""
    d = {k: getattr(rc, k) for k in ("recover_max_gap", "recover_extrap", "recover_pos_tol_m", "recover_rot_tol_deg",
                                     "recover_window", "recover_near_m", "recover_rounds", "ba_use_gpu")}
    if rc.mode == "external":                  # 기본 two_pass 의 recover.done 은 예전과 같게
        d.update({k: getattr(rc, k) for k in ("external_guard", "external_guard_pos_m", "external_guard_rot_deg")})
    return d


def _model_tag(d: Path) -> str:
    """모델 폴더 지문 (images.bin 크기·시각). 재방문 보정을 다시 해 같은 경로에 새 모델이 생기면 바뀜."""
    try:
        f = cmodel.find_model(d)[0] / "images.bin"
        st = f.stat()
        return f"{st.st_size}|{st.st_mtime_ns}"
    except (FileNotFoundError, OSError):
        return ""


def _unrecover(info: dict) -> tuple[dict, dict | None]:
    """register.json 에서 앞뒤 프레임 재정합을 떼어 냄: model 을 재정합 전 모델로. 돌려줌 (새 info, 떼어 낸 recover)."""
    rv = info.get("recover")
    if not rv:
        return info, None
    out = dict(info)
    out.pop("recover", None)
    if rv.get("input"):
        out["model"] = rv["input"]
    return out, rv


def plan_coords(info: dict) -> bool:
    """register.json 이 도면 좌표 모델인지 (diagnose.paths_in_plan_coords 와 같은 판정)."""
    return bool(info.get("aligned")) or info.get("mapper") == CMD_PRIOR_MAPPER


def fold_retries(rc) -> int:
    """접힘 다시 횟수. null = 자동: 2차가 pose_prior_mapper(incremental + 제약 먼저)면 0, 아니면 1 (config.py 근거)."""
    if rc.fold_retries is not None:
        return max(0, int(rc.fold_retries))
    prior_first = rc.pass2_priors or not rc.gimbal_level
    return 0 if (rc.pass2_mapper == "incremental" and prior_first) else 1


def _anch_cand_tag(rc) -> str:
    """동선 고정 정합의 짝 후보 설정 지문 (바뀌면 db.db 매칭부터 다시: 짝이 이미 DB 에 들어감)."""
    tag = f"anchored|{rc.seq_overlap}|{rc.anchored_max_dist_m}|{rc.anchored_max_yaw_deg}|{rc.anchored_pairs_per_image}"
    if rc.anchored_cross_pairs:
        tag += f"|cross|{rc.anchored_cross_max_dist_m}|{rc.anchored_cross_per_image}"
    return tag


def _read_pair_names(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        a = line.split()
        if len(a) == 2:
            out.append((a[0], a[1]))
    return out


def _timing_message(tc: dict, knots_t: list[float]) -> str:
    """동선 시간 검사 결과 -> 한국어 한 줄 (경고 아니면 요약)."""
    ivs = [iv for iv in tc.get("intervals", []) if iv.get("k") is not None]
    ktxt = ", ".join(f"{iv['t0']:g}~{iv['t1']:g}초 {iv['k']:.2f}" for iv in ivs)
    if not tc.get("warn"):
        return f"동선 시간 검사 통과 (구간 축척 차이 {tc.get('spread', 0):.0%}" + (f": {ktxt})" if ktxt else ")")
    sh = tc.get("anchor_shift_s") or []
    bad = [(a, t, d) for a, (t, d) in enumerate(zip(knots_t, sh)) if abs(d) >= 0.5]
    if bad:
        who = ", ".join(f"{a + 1}번 고정점(t={t:g}초 -> 약 {t + d:.1f}초, {d:+.1f}초)" for a, t, d in bad)
    else:
        lo = min(ivs, key=lambda iv: iv["k"])
        hi = max(ivs, key=lambda iv: iv["k"])
        who = f"{lo['t0']:g}~{lo['t1']:g}초 / {hi['t0']:g}~{hi['t1']:g}초 구간 앞뒤 고정점"
    return (f"동선 시간이 틀렸을 수 있음: 고정점 구간마다 동선 간격과 영상 속 이동 거리 비가 최대 {tc['spread']:.0%} 다름"
            f" ({ktxt}). 의심: {who}. 영상에서 그 고정점 시각을 다시 확인할 것")


def _anch_settings(rc) -> dict:
    """짝 후보 뒤 단계 설정 (register.json 에 적고, 바뀌면 그 뒤만 다시)."""
    d = {k: getattr(rc, k) for k in ("anchored_verify_rot_deg", "anchored_min_obs", "anchored_finish",
                                     "anchored_prior_sigma_scale", "anchored_ba_rounds", "anchored_ba_iters", "anchored_window",
                                     "anchored_max_points_per_image", "anchored_focal", "ba_use_gpu",
                                     "gimbal_level", "anchored_timing_warn", "anchored_retime")}
    if rc.anchored_finish != "prior_mapper":        # prior_mapper 마무리는 finish_guard 를 안 씀 (예전 결과 그대로 둠)
        d["finish_guard"] = rc.finish_guard
    return d


def _ext_cand_tag(rc, fp: str) -> str:
    """바깥 자세 짝 후보 지문 (설정 + 바깥 자세 내용). 바뀌면 매칭부터 다시 (짝이 이미 db.db 에 들어감)."""
    return (f"external|{rc.seq_overlap}|{rc.anchored_max_dist_m}|{rc.anchored_max_yaw_deg}|{rc.anchored_pairs_per_image}|"
            f"{rc.gimbal_level}|{rc.external_scale}|{fp}")


def _ext_settings(rc) -> dict:
    """짝 후보 뒤 단계 설정 (register.json external_settings, 바뀌면 3) 부터 다시)."""
    d = {k: getattr(rc, k) for k in ("anchored_verify_rot_deg", "anchored_min_obs", "external_finish", "external_clean",
                                     "external_clean_db", "external_clean_long",
                                     "anchored_prior_sigma_scale", "anchored_ba_rounds", "anchored_ba_iters",
                                     "anchored_focal", "ba_use_gpu", "gimbal_level", "external_scale")}
    if rc.external_finish != "prior_mapper":
        d["finish_guard"] = rc.finish_guard
    return d


def external_path(ctx) -> Path:
    """register.external_poses -> 경로. {section} 은 구간 이름, 상대 경로는 프로젝트 폴더 기준. 없으면 sections/<s>/external
    (manifest.json·poses.json 이 있을 때, 직접 둔 것), 아니면 poses 단계가 만든 sections/<s>/external/lingbot."""
    v = ctx.project.cfg.register.external_poses
    if not v:
        from .poses import out_dir, user_external
        return user_external(ctx) or out_dir(ctx.paths)
    q = Path(str(v).replace("{section}", ctx.section.name))
    return q if q.is_absolute() else ctx.project.root / q


def _pass1_tag(path: Path, rc) -> str:
    """pass1.done 내용: priors.json 지문 (+ 1차 설정, 기본이면 안 붙임 -> 예전 pass1.done 과 같음)."""
    t = _priors_tag(path)
    return t if rc.pass1_stride == 1 else f"{t}|stride={rc.pass1_stride}"


def pass1_image_list(names: list[str], stride: int) -> list[str]:
    """1차에 쓸 사진 (이름 순으로 stride 장마다 + 마지막 사진). stride 1 이면 전부."""
    names = sorted(names)
    if stride <= 1 or not names:
        return names
    out = names[::stride]
    if out[-1] != names[-1]:
        out.append(names[-1])
    return out

def import_spec(ctx) -> str | None:
    """sections[].import_model (예전 정합 가져오기, colmap/import_model.py). 없으면 None."""
    sec = ctx.section
    v = getattr(sec, "import_model", None) if sec is not None else None
    return str(v) if v and str(v).strip() else None


def route_free(ctx) -> str | None:
    """동선 없이 진행하는 구간인지: "import" (예전 정합 가져오기) | "external" (mode external 인데 동선 체크포인트가 없음) | None.
    GUI 가 길 그리기 대신 "이 영상은 어느 방?" 을 보여 주고, prior 는 건너뜀."""
    if import_spec(ctx):
        return "import"
    if ctx.project.cfg.register.mode == "external":
        from ..pathing import has_checkpoints
        if not has_checkpoints(ctx.paths.path_json):
            return "external"
    return None


def _read_priors(path: Path) -> dict | None:
    try:
        d = schemas.read_json(path)
    except Exception:  # noqa: BLE001
        return None
    return d if d.get("frames") else None


class Register(Stage):
    name = "register"

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.data_model]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        # colmap/ 통째로 옮기면 priors.json 까지 빠지므로 register 결과만. 완료 표시 파일은 db 가 없으면 run 이 지움
        p = ctx.paths
        c = p.colmap
        return [p.db, p.sparse, p.data, c / INFO, c / SPARSE_PASS1, c / DB_VERIFIED, c / SPARSE_ALIGNED,
                c / DB_GLOBAL, c / PASS1_LIST, c / ANCH_DIR, c / ANCH_PAIRS, c / DB_ANCHORED, c / STRATA_PAIRS,
                c / CAND_INFO, c / DB_REFINE, c / REFINE_DIR, c / SPARSE_REFINED, c / EXT_DIR, c / EXT_PAIRS,
                c / DB_EXTERNAL, c / DB_RECOVER, c / RECOVER_DIR, c / SPARSE_RECOVERED,
                c / "depth_points.npz", c / "depth_planes.json"]

    def verify_mode(self, ctx: StageContext) -> bool:
        rc, p = ctx.project.cfg.register, ctx.paths
        return bool(rc.pair_verify and rc.use_floorplan_prior and p.priors.exists() and _read_priors(p.priors))

    def anchored_mode(self, ctx: StageContext) -> bool:
        rc, p = ctx.project.cfg.register, ctx.paths
        return bool(rc.mode == "anchored" and rc.use_floorplan_prior and p.priors.exists() and _read_priors(p.priors))

    def run(self, ctx: StageContext) -> StageResult:
        if import_spec(ctx):
            return self._run_import(ctx)
        p = ctx.paths
        exe = colmap_exe(ctx)
        if not exe or not Path(exe).exists():
            return StageResult(False, f"COLMAP 없음: {exe} (project.yaml tools.colmap)")
        if not p.frames_done.exists():
            return StageResult(False, "frames/done.json 없음 (extract 먼저)")
        frames = sorted(p.frames.glob("f_*.jpg"))
        if not frames:
            return StageResult(False, "frames/ 에 사진 없음")
        rc = ctx.project.cfg.register
        MA = [str(a) for a in rc.match_args]
        col, db, sparse, data = p.colmap, p.db, p.sparse, p.data
        col.mkdir(parents=True, exist_ok=True)
        tool_log = ctx.project.logs / f"{ctx.section.name}_register_colmap.log"
        anch = self.anchored_mode(ctx)
        if rc.mode == "anchored" and not anch:
            ctx.log("경고: register.mode anchored 는 위치 제약(priors.json)이 있어야 함 -> 기본 흐름으로")
        ext = rc.mode == "external"
        ext_poses = None
        if ext:                                   # 몇 시간짜리 특징점·매칭 전에 먼저 읽어 봄
            from ..colmap import external_poses as xp
            src = external_path(ctx)
            try:
                ext_poses = xp.read_external(src, frames_dir=p.frames)
            except xp.ExternalPoseError as e:
                return StageResult(False, f"바깥 자세(register.external_poses) 못 읽음: {e}")
            have = sum(1 for f in frames if f.name in ext_poses.c2w)
            if have < rc.external_min_frac * len(frames):
                return StageResult(False, f"바깥 자세가 있는 사진이 {have}/{len(frames)}장 ({src}). 같은 frames 폴더로 "
                                          f"돌렸는지, 사진 이름이 같은지 확인 (external_min_frac {rc.external_min_frac})")
            ctx.log(f"바깥 자세 {ext_poses.source}: {have}/{len(frames)}장 ({src})"
                    + (" — LingBot-Map 2.0 은 CC BY-NC 4.0 (비상업)" if ext_poses.source == "lingbot" else ""))
        verify = self.verify_mode(ctx) and not anch and not ext
        mode = "external" if ext else "anchored" if anch else "pair_verify" if verify else "plain"
        if rc.extract_args or rc.match_args:      # 특징점·짝짓기 옵션이 바뀌면 매칭부터 다시
            mode += "|feat=" + json.dumps([list(map(str, rc.extract_args)), list(map(str, rc.match_args))],
                                          ensure_ascii=False)

        def colmap(*args) -> runner.ToolResult:
            ctx.log(f"COLMAP {args[0]}")
            return runner.run([exe, *args], log_file=tool_log)

        mk = {n: col / n for n in (MATCH_DONE, PASS1_DONE, CAND_DONE, VERIFY_DONE, MAPPER_DONE, REFINE_DONE,
                                   RECOVER_DONE)}
        match_done, mapper_done = mk[MATCH_DONE], mk[MAPPER_DONE]
        pass1_dir, dbv, aligned_dir = col / SPARSE_PASS1, col / DB_VERIFIED, col / SPARSE_ALIGNED
        # --rerun 으로 다시 돌리는 중이면 이어서 하지 않음 (앞 단계가 다시 돌아 사진·제약이 바뀌었을 수 있음.
        # 끝난 결과는 run_all 이 _prev_ 로 옮겼고, 끝나지 않은 중간 결과는 아래에서 옆으로 치움)
        if ctx.rerun and any(f.exists() for f in mk.values()):
            ctx.log("--rerun: 끝나지 않은 이전 실행은 이어서 하지 않고 처음부터")
            for f in mk.values():
                f.unlink(missing_ok=True)
        # 1차 정합 뒤에 위치 제약(priors.json)이 바뀌었으면 1차 자세·후보 짝·DB 의 제약이 모두 낡음 -> 매칭부터 다시
        if verify and mk[PASS1_DONE].exists():
            tag = mk[PASS1_DONE].read_text(encoding="utf-8").strip()
            if tag and tag.split("|")[0] != _priors_tag(p.priors):
                ctx.log("위치 제약(priors.json)이 1차 정합 뒤에 바뀜 -> 매칭부터 다시")
                match_done.unlink(missing_ok=True)
            elif tag and tag != _pass1_tag(p.priors, rc) and not mapper_done.exists():
                # 1차는 앞뒤 짝만 있는 db.db 로 돌아야 함. 후보 짝을 이미 넣었으면 매칭부터 다시
                if mk[CAND_DONE].exists():
                    ctx.log(f"1차 설정(pass1_stride {rc.pass1_stride})이 바뀜 -> 후보 짝이 이미 들어가 매칭부터 다시")
                    match_done.unlink(missing_ok=True)
                else:
                    ctx.log(f"1차 설정(pass1_stride {rc.pass1_stride})이 바뀜 -> 1차부터 다시")
                    mk[PASS1_DONE].unlink()
        if anch and mk[CAND_DONE].exists() and mk[CAND_DONE].read_text(encoding="utf-8").strip() != _anch_cand_tag(rc):
            ctx.log("동선 짝 후보 설정이 바뀜 -> 매칭부터 다시 (짝이 이미 db.db 에 들어감)")
            match_done.unlink(missing_ok=True)
        if ext and mk[CAND_DONE].exists() and \
                mk[CAND_DONE].read_text(encoding="utf-8").strip() != _ext_cand_tag(rc, ext_poses.fingerprint()):
            ctx.log("바깥 자세나 짝 후보 설정이 바뀜 -> 매칭부터 다시 (짝이 이미 db.db 에 들어감)")
            match_done.unlink(missing_ok=True)
        # 후보 짝·짝 검증 설정이 바뀌었으면 그 단계부터 다시 (끝난 register 는 mapper.done 으로 건너뜀)
        if verify and not mapper_done.exists():
            if mk[CAND_DONE].exists() and mk[CAND_DONE].read_text(encoding="utf-8").strip() not in (
                    "", _cand_tag(rc)):
                ctx.log("후보 짝 설정이 바뀜 -> 후보 짝부터 다시 (db.db 는 매칭부터 다시)")
                match_done.unlink(missing_ok=True)
            if mk[VERIFY_DONE].exists():
                try:
                    old_set = json.loads(mk[VERIFY_DONE].read_text(encoding="utf-8")).get("settings")
                except ValueError:
                    old_set = None
                if old_set is not None and old_set != _verify_settings(rc):
                    ctx.log("짝 검증 설정이 바뀜 -> 짝 검증부터 다시")
                    mk[VERIFY_DONE].unlink()
        # 완료 표시 파일 정리: 앞 단계가 안 끝났으면 뒤 단계 표시도 무효
        if match_done.exists() and match_done.read_text(encoding="utf-8").strip() not in (
                (mode,) if (verify or anch or ext) else ("", mode)):
            ctx.log(f"매칭 방식이 바뀜 (-> {mode}) -> 매칭부터 다시")
            match_done.unlink()
        if not db.exists():
            match_done.unlink(missing_ok=True)
        if not match_done.exists():
            for f in mk.values():
                f.unlink(missing_ok=True)
        # pair_verify 중간 단계: 앞 단계가 안 끝났으면 뒤 단계 표시도 무효
        steps = [MATCH_DONE, CAND_DONE] if (anch or ext) else [MATCH_DONE, PASS1_DONE, CAND_DONE, VERIFY_DONE]
        for a, b in zip(steps, steps[1:]):
            if not mk[a].exists():
                mk[b].unlink(missing_ok=True)
        # mapper.done 은 register.json 이 같은 방식으로 끝났다고 할 때만 (1차 실패로 mapper 만 돈 경우도 끝난 것)
        info_path = col / INFO
        if mapper_done.exists() and not (info_path.exists()
                                         and schemas.read_json(info_path).get("mode", "plain") == mode):
            mapper_done.unlink()
        # 2차 정합 방식이 바뀌었으면 2차부터 다시 (1차·후보 짝·검증은 그대로)
        if verify and mapper_done.exists() and \
                schemas.read_json(info_path).get("pass2_mapper", "incremental") != rc.pass2_mapper:
            ctx.log(f"2차 정합 방식이 바뀜 (-> {rc.pass2_mapper}) -> 2차 정합부터 다시")
            mapper_done.unlink()
        # 2차 위치 제약 사용이 바뀌었으면 2차부터 다시 (pass2_priors 없는 예전 register.json = pose_prior_mapper = true)
        if verify and mapper_done.exists() and \
                bool(schemas.read_json(info_path).get("pass2_priors", True)) != bool(rc.pass2_priors):
            ctx.log(f"2차 위치 제약 사용이 바뀜 (pass2_priors -> {rc.pass2_priors}) -> 2차 정합부터 다시")
            mapper_done.unlink()
        if anch and mapper_done.exists() and schemas.read_json(info_path).get("anchored_settings") != _anch_settings(rc):
            ctx.log("동선 고정 정합 설정이 바뀜 -> 자세 그래프부터 다시 (매칭은 그대로)")
            mapper_done.unlink()
        if ext and mapper_done.exists() and schemas.read_json(info_path).get("external_settings") != _ext_settings(rc):
            ctx.log("바깥 자세 정합 설정이 바뀜 -> 초기 모델부터 다시 (매칭은 그대로)")
            mapper_done.unlink()
        if not mapper_done.exists():
            mk[REFINE_DONE].unlink(missing_ok=True)
            mk[RECOVER_DONE].unlink(missing_ok=True)
        # 표시 파일 없이 남은 결과 = 끊긴 실행 -> 옆으로 치움 (삭제 안 함)
        if db.exists() and not match_done.exists():
            ctx.log(f"끝나지 않은 db.db -> {move_aside(db).name}")
        if verify and pass1_dir.exists() and not mk[PASS1_DONE].exists():
            ctx.log(f"끝나지 않은 {SPARSE_PASS1} -> {move_aside(pass1_dir).name}")
        if verify and dbv.exists() and not mk[VERIFY_DONE].exists():
            ctx.log(f"끝나지 않은 {DB_VERIFIED} -> {move_aside(dbv).name}")
        if verify and (col / DB_GLOBAL).exists() and not mapper_done.exists():
            ctx.log(f"끝나지 않은 {DB_GLOBAL} -> {move_aside(col / DB_GLOBAL).name}")
        for nm in (ANCH_DIR, DB_ANCHORED, PRIORS_RETIMED):
            if anch and (col / nm).exists() and not mapper_done.exists():
                ctx.log(f"끝나지 않은 {nm} -> {move_aside(col / nm).name}")
        for nm in (EXT_DIR, DB_EXTERNAL):
            if ext and (col / nm).exists() and not mapper_done.exists():
                ctx.log(f"끝나지 않은 {nm} -> {move_aside(col / nm).name}")
        if sparse.exists() and not mapper_done.exists():
            ctx.log(f"끝나지 않은 sparse -> {move_aside(sparse).name}")
        if aligned_dir.exists() and not mapper_done.exists():
            ctx.log(f"끝나지 않은 {SPARSE_ALIGNED} -> {move_aside(aligned_dir).name}")
        if (col / SPARSE_FLOOR).exists() and not mapper_done.exists():
            ctx.log(f"끝나지 않은 {SPARSE_FLOOR} -> {move_aside(col / SPARSE_FLOOR).name}")
        for nm in (REFINE_DIR, DB_REFINE, SPARSE_REFINED):
            if (col / nm).exists() and not mk[REFINE_DONE].exists():
                ctx.log(f"끝나지 않은 {nm} -> {move_aside(col / nm).name}")
        for nm in (RECOVER_DIR, DB_RECOVER, SPARSE_RECOVERED):
            if (col / nm).exists() and not mk[RECOVER_DONE].exists():
                ctx.log(f"끝나지 않은 {nm} -> {move_aside(col / nm).name}")
        if data.exists():
            ctx.log(f"끝나지 않은 data -> {move_aside(data).name}")

        def fail(msg: str) -> StageResult:
            return StageResult(False, f"{msg} (COLMAP 출력: {tool_log})")

        # 1) 특징점 + 매칭 (pair_verify 면 1차용 sequential 만)
        if not match_done.exists():
            r = colmap(CMD_FEATURES, "--database_path", db, "--image_path", p.frames,
                       OPT_SINGLE_CAMERA, "1", OPT_CAMERA_MODEL, rc.camera_model, *map(str, rc.extract_args))
            if not r.ok:
                move_aside(db)
                return fail(f"{CMD_FEATURES} 실패 (코드 {r.code})")
            matcher = "sequential" if (verify or anch or ext) else rc.matcher
            loop = matcher == "sequential" and rc.loop_detection and not (verify or anch or ext)

            def seq_args(lp: bool) -> list:
                # 옵션 이름: COLMAP 4.2.1 controllers/option_manager.cc
                a = [OPT_SEQ_OVERLAP, str(rc.seq_overlap), OPT_SEQ_QUADRATIC, "0", OPT_SEQ_LOOP, "1" if lp else "0"]
                if lp and rc.vocab_tree:
                    a += [OPT_SEQ_VOCAB, rc.vocab_tree]
                return a
            margs = ["--database_path", db] + (seq_args(loop) if matcher == "sequential" else []) + MA
            r = colmap(f"{matcher}_matcher", *margs)
            if not r.ok and loop:
                # 어휘 트리 다운로드 실패(오프라인) 등 -> 루프 검출 없이 다시. 매칭은 DB 에 이어 쓰므로 그대로 다시 돌림
                ctx.log(f"경고: loop_detection 매칭 실패 (코드 {r.code}) -> loop_detection 0 으로 다시 "
                        "(어휘 트리를 받아 두고 project.yaml register.vocab_tree 에 경로를 적으면 루프 검출 가능)")
                r = colmap(f"{matcher}_matcher", "--database_path", db, *seq_args(False), *MA)
            if not r.ok:
                move_aside(db)
                return fail(f"{matcher}_matcher 실패 (코드 {r.code})")
            match_done.write_text(mode, encoding="utf-8")
            ctx.log("매칭 끝")

        # 2) 정합
        info: dict = {}
        if mapper_done.exists():
            info = schemas.read_json(col / INFO) if (col / INFO).exists() else {}
        else:
            if ext:
                res = self._map_external(ctx, colmap, mk, frames, ext_poses)
                if isinstance(res, StageResult):
                    return fail(res.message)
                info = res
            elif anch:
                res = self._map_anchored(ctx, colmap, mk, frames)
                if isinstance(res, StageResult):
                    return fail(res.message)
                info = res
            elif verify:
                res = self._map_verified(ctx, colmap, mk, frames)
                if isinstance(res, StageResult):
                    return fail(res.message)
                info = res
            else:
                sparse.mkdir(parents=True, exist_ok=True)
                used = self._map(ctx, exe, colmap, db, sparse)
                if used is None:
                    old = move_aside(sparse)
                    return fail(f"정합 실패: 모델 없음 (중간 결과 {old.name if old else '-'})")
                info = {"mapper": used, "pair_verify": None, "aligned": False}
            info = self._floor_scale(ctx, info)
            info = {"version": schemas.VERSION, **info, "matcher": rc.matcher, "camera_model": rc.camera_model,
                    "mode": mode}
            mapper_done.touch()
            schemas.write_json(col / INFO, info)
        # 앞뒤 프레임 재정합은 재방문 보정 뒤 모델에서: 보정 판단 전에 재정합 전 모델로 되돌려 두고, 보정 뒤 다시 판단
        info, rec_old = _unrecover(info)
        info = self._refine_step(ctx, colmap, info, mk, verify or ext)
        info = self._recover_step(ctx, colmap, info, mk, rec_old)
        used = info.get("mapper")

        # 3) 사용할 모델 -> undistort
        if info.get("model"):
            best = col / info["model"]
            try:
                n = cmodel.count_images(best)
            except (FileNotFoundError, OSError, ValueError):
                return fail(f"{info['model']} 에 모델 없음")
        else:
            best, n = best_model(sparse)
        if best is None:
            return fail("sparse 에 모델 없음")
        ctx.log(f"사용할 모델: {best.relative_to(col)} ({n} / {len(frames)} 장), 정합 {used}"
                + (", 제약에 직접 맞춤" if info.get("aligned") else ""))
        r = colmap(CMD_UNDISTORT, "--image_path", p.frames, "--input_path", best,
                   "--output_path", data, "--output_type", "COLMAP")
        dsp = data / "sparse"
        if not r.ok or not any((dsp / f"images.{e}").exists() for e in ("bin", "txt")):
            old = move_aside(data)
            return fail(f"{CMD_UNDISTORT} 실패 (코드 {r.code}, 중간 결과 {old.name if old else '-'})")
        # image_undistorter 는 모델을 data/sparse/ 바로 아래에 씀 -> 학습기가 찾는 data/sparse/0/ 으로
        tmp = data / "sparse_0_tmp"
        tmp.mkdir()
        for f in [f for f in dsp.iterdir() if f.is_file()]:
            shutil.move(str(f), str(tmp / f.name))
        tmp.rename(p.data_model)
        info = self._depth_step(ctx, info, best, ext_poses)
        pv = info.get("pair_verify") or {}
        extra = f", 짝 검증 {pv['dropped']}개 삭제" if "dropped" in pv else ""
        rf = info.get("refine") or {}
        if rf.get("applied"):
            extra += (f", 재방문 보정 {rf['before'].get('median_px')} -> {rf['after'].get('median_px')} px"
                      if rf.get("before", {}).get("pairs") else ", 재방문 보정")
        rv = info.get("recover") or {}
        if rv.get("applied"):
            extra += f", 앞뒤 프레임으로 {rv.get('recovered', 0)}장 되살림"
        dpl = info.get("depth_planes") or {}
        if dpl.get("ceiling_height_model"):
            extra += f", 깊이 천장 높이 {dpl['ceiling_height_model']:.2f}"
        return StageResult(True, f"{n}/{len(frames)} 장 등록 ({used}{extra})", [p.data_model])

    def _run_import(self, ctx) -> StageResult:
        """예전 정합 가져오기 (sections[].import_model): 다시 정합하지 않고 data/ 를 만듦. register.json mode import.
        도면 좌표 아님 (aligned false) -> walls·snap 은 건너뛰고, fill 은 점으로 바닥·천장, merge 는 layout.json 배치."""
        from ..colmap import import_model as im
        p = ctx.paths
        p.colmap.mkdir(parents=True, exist_ok=True)
        if p.data.exists():
            ctx.log(f"끝나지 않은 data -> {move_aside(p.data).name}")
        spec = import_spec(ctx)
        try:
            rec = im.import_model(spec, ctx.project.root, ctx.section.name, p.data, colmap_exe(ctx), ctx.log,
                                  ctx.project.logs / f"{ctx.section.name}_register_colmap.log",
                                  hardlink=bool(getattr(ctx.project.cfg.register, "import_hardlink", False)))
        except (im.ImportError_, OSError, ValueError) as e:
            return StageResult(False, f"예전 정합 가져오기 실패: {e}")
        plan = bool(rec.get("plan_coords")) and ctx.project.has_space
        info = {"version": schemas.VERSION, "mode": "import", "mapper": "import", "pair_verify": None, "aligned": plan,
                "model": None, "import": rec}
        if plan:
            ctx.log("같이 학습 묶음 (joint.json plan_coords): 도면 좌표로 봄 -> 벽 맞추기·바탕층 도면 기준, merge 배치 그대로")
        schemas.write_json(p.colmap / INFO, info)
        return StageResult(True, f"{rec['registered']}장 가져옴 (다시 정합 안 함, 모델 좌표 그대로 -> 배치는 merge layout.json)",
                           [p.data_model])

    def _depth_step(self, ctx, info: dict, best: Path, ep) -> dict:
        """register.lingbot_depth (12-05): LingBot 깊이 -> 모델 좌표 점 (colmap/depth_points.npz) + 바닥·천장
        (register.json depth_planes, colmap/depth_planes.json). 실패는 경고만 (정합 결과는 그대로)."""
        rc, p = ctx.project.cfg.register, ctx.paths
        if not rc.lingbot_depth:
            return info
        col = p.colmap
        if ep is None or ep.source != "lingbot":
            ctx.log("참고: register.lingbot_depth 는 mode external + LingBot 출력일 때만 (깊이 바닥·천장 건너뜀)")
            return info
        from .. import depth_cues as dc
        from ..colmap import external_poses as xp
        try:
            ds = xp.read_lingbot_depth(external_path(ctx), stride=rc.lingbot_depth_stride, frames_dir=p.frames)
            plan = schemas.load_plan(ctx.project.plan_json) if (ctx.project.has_space and info.get("aligned")) else None
            cfg = dc.DepthCfg(conf_q=rc.depth_conf_q, px_step=rc.depth_px_step, max_dist=rc.depth_max_dist)
            rec, dp = dc.section_depth_cues(cmodel.read_model(best), ds, ep=ep, frames_dir=p.frames, cfg=cfg,
                                            plan=plan, log=ctx.log)
        except Exception as e:  # noqa: BLE001
            ctx.log(f"경고: LingBot 깊이 바닥·천장 실패 ({e})")
            info["depth_planes"] = {"ok": False, "reason": str(e)[:300]}
            schemas.write_json(col / INFO, info)
            return info
        rec["model"] = str(best.relative_to(col))
        cmp_ = dc.scale_cue_compare(rec, info.get("scale_cue"))
        if cmp_:
            rec["vs_scale_cue"] = cmp_
        dc.save_points(col / dc.DEPTH_POINTS, dp, {"model": rec["model"], "stride": rec["stride"]})
        schemas.write_json(col / dc.DEPTH_PLANES, rec)
        info["depth_planes"] = rec
        schemas.write_json(col / INFO, info)
        sr = rec.get("scale", {})
        ctx.log(f"LingBot 깊이 {rec['frames']}장 -> 점 {rec['points']:,}개: {sr.get('message', '')}")
        ctx.log(f"깊이 바닥 z {rec.get('floor_z_model')}, 천장 z {rec.get('ceiling_z_model')}, "
                f"천장 높이 {rec.get('ceiling_height_model')}, 카메라 높이 {rec.get('camera_height_model')} (모델 단위)")
        return info

    # ---------------------------------------------------------------- 두 번 정합 + 짝 검증
    def _map_verified(self, ctx, colmap, mk: dict, frames: list) -> dict | StageResult:
        """pair_verify 흐름의 2)~6). 돌려줌: register.json 에 넣을 dict, 실패하면 StageResult(False)."""
        p, rc = ctx.paths, ctx.project.cfg.register
        MA = [str(a) for a in rc.match_args]
        col, db, sparse = p.colmap, p.db, p.sparse
        pass1_dir, dbv = col / SPARSE_PASS1, col / DB_VERIFIED
        priors = _read_priors(p.priors)

        # 2) 1차: 앞뒤 짝만 + 위치 제약
        if not mk[PASS1_DONE].exists():
            try:
                n, missing = database.write_pose_priors(db, priors)
                ctx.log(f"위치 제약 {n}장 DB 에 씀" + (f", DB 에 없는 사진 {len(missing)}장" if missing else ""))
            except Exception as e:  # noqa: BLE001
                n = 0
                ctx.log(f"경고: 위치 제약 쓰기 실패 {e}")
            ok = False
            if n:
                pass1_dir.mkdir(parents=True, exist_ok=True)
                extra = []
                if rc.pass1_stride > 1:
                    sub = pass1_image_list([f.name for f in frames], rc.pass1_stride)
                    (col / PASS1_LIST).write_text("\n".join(sub) + "\n", encoding="utf-8")
                    extra = [OPT_MAPPER_IMAGE_LIST, col / PASS1_LIST]
                    ctx.log(f"1차는 {rc.pass1_stride}장마다: {len(sub)}/{len(frames)}장 ({PASS1_LIST})")
                r = colmap(CMD_PRIOR_MAPPER, "--database_path", db, "--image_path", p.frames,
                           "--output_path", pass1_dir, *PRIOR_MAPPER_EXTRA, *extra)
                ok = r.ok and _has_models(pass1_dir)
            if not ok:
                old = move_aside(pass1_dir)
                ctx.log(f"경고: 1차 정합 실패 -> 짝 검증 없이 db.db 로 {CMD_MAPPER}. 중간 결과 {old.name if old else '-'}")
                sparse.mkdir(parents=True, exist_ok=True)
                r = colmap(CMD_MAPPER, "--database_path", db, "--image_path", p.frames, "--output_path", sparse)
                if not (r.ok and _has_models(sparse)):
                    old = move_aside(sparse)
                    return StageResult(False, f"정합 실패: 모델 없음 (중간 결과 {old.name if old else '-'})")
                return {"mapper": CMD_MAPPER, "pair_verify": {"skipped": "1차 정합 실패"}, "aligned": False,
                        **self._pass2_tags(rc)}
            mk[PASS1_DONE].write_text(_pass1_tag(p.priors, rc), encoding="utf-8")
            ctx.log(f"1차 정합 끝: {SPARSE_PASS1} 가장 큰 모델 {best_model(pass1_dir)[1]}장")

        # 3) 후보 짝 추가 (같은 db.db. 이미 매칭한 짝은 COLMAP 이 건너뜀)
        if not mk[CAND_DONE].exists():
            t0 = time.time()
            cinfo: dict = {"method": "exhaustive" if rc.matcher == "exhaustive" else rc.candidates}
            if rc.matcher == "exhaustive":
                r = colmap("exhaustive_matcher", "--database_path", db, *MA)
            elif rc.candidates == "strata":
                names = sorted(f.name for f in frames)
                pairs, sst = strata.strata_pairs(strata.priors_positions(priors, names), rc.seq_overlap,
                                                 rc.strata_near_m, rc.strata_band_m, rc.verify_max_distance,
                                                 rc.strata_every)
                anchored.write_pairs_file(col / STRATA_PAIRS, names, pairs)
                cinfo.update(sst)
                ctx.log(f"후보 짝 (거리 띠): {len(pairs)}개 ({STRATA_PAIRS}, 띠별 {sst['per_band']})")
                r = runner.ToolResult(0)
                if pairs:
                    r = colmap(CMD_MATCHES_IMPORTER, "--database_path", db, OPT_MATCH_LIST, col / STRATA_PAIRS,
                               OPT_MATCH_TYPE, "pairs", *MA)
            else:
                r = colmap(CMD_SPATIAL, "--database_path", db, OPT_SPA_MAX_DIST, str(rc.verify_max_distance),
                           OPT_SPA_MAX_NN, str(rc.verify_max_neighbors), OPT_SPA_IGNORE_Z, "1", *MA)
            if not r.ok:
                return StageResult(False, f"후보 짝 매칭 실패 (코드 {r.code}). 다시 실행하면 이어서 함")
            cinfo["seconds"] = round(time.time() - t0, 1)
            schemas.write_json(col / CAND_INFO, cinfo)
            mk[CAND_DONE].write_text(_cand_tag(rc), encoding="utf-8")

        # 4) 사본에서 짝 검증
        if not mk[VERIFY_DONE].exists():
            stats = self._verify(ctx, priors, [f.name for f in frames])
            stats["settings"] = _verify_settings(rc)
            mk[VERIFY_DONE].write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
        try:
            stats = json.loads(mk[VERIFY_DONE].read_text(encoding="utf-8"))
        except ValueError:
            stats = {"skipped": "verify.done 을 못 읽음"}

        # 5) 2차 정합 (검증한 사본으로. 1차 결과를 그대로 쓰는 경우는 건너뜀) + 6) 수평·제약 맞춤 + 접힘 검사·다시
        if stats.get("skipped"):
            best, n = best_model(pass1_dir)
            out = {"mapper": CMD_PRIOR_MAPPER, "pair_verify": stats, "aligned": False,
                   "model": str(best.relative_to(col).as_posix()), **self._pass2_tags(rc)}
            return self._align(ctx, best, priors, CMD_PRIOR_MAPPER, out)
        out = self._pass2_with_retries(ctx, colmap, priors, stats)
        if isinstance(out, dict) and (col / CAND_INFO).exists():
            try:
                out["candidates"] = schemas.read_json(col / CAND_INFO)
            except Exception:  # noqa: BLE001
                pass
        return out

    @staticmethod
    def _pass2_tags(rc) -> dict:
        """register.json 에 적는 2차 설정 (바뀌면 2차부터 다시)."""
        return {"pass1_stride": rc.pass1_stride, "pass2_mapper": rc.pass2_mapper, "pass2_priors": rc.pass2_priors}

    def _pass2_chain(self, ctx) -> list[str]:
        """2차 incremental 순서 (앞이 실패하면 다음). gimbal_level 이 꺼져 있으면 일반 mapper 결과의 위 방향을 몰라 제약 먼저."""
        rc = ctx.project.cfg.register
        if rc.pass2_priors or not rc.gimbal_level:
            return [CMD_PRIOR_MAPPER, CMD_MAPPER]
        return [CMD_MAPPER, CMD_PRIOR_MAPPER]

    def _pass2_once(self, ctx, colmap, seed: int | None) -> str | StageResult:
        """db_verified.db -> colmap/sparse 한 번 (global -> incremental 순서로 실패하면 다음). 돌려줌: 쓴 명령 또는 실패."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col, sparse, dbv = p.colmap, p.sparse, p.colmap / DB_VERIFIED
        sparse.mkdir(parents=True, exist_ok=True)
        if rc.pass2_mapper == "global":
            # view_graph_calibrator 가 DB 를 고치므로 사본에서 (db_verified.db 는 실패 시 incremental 이 그대로 씀)
            dbg = col / DB_GLOBAL
            if dbg.exists():
                move_aside(dbg)
            shutil.copy2(dbv, dbg)
            r = colmap(CMD_VGC, "--database_path", dbg)
            if r.ok:
                r = colmap(CMD_GLOBAL, "--database_path", dbg, "--image_path", p.frames, "--output_path", sparse,
                           *([] if seed is None else [OPT_GLOBAL_SEED, str(seed)]))
            if r.ok and _has_models(sparse):
                return CMD_GLOBAL
            old = move_aside(sparse, "global_failed")
            sparse.mkdir(parents=True, exist_ok=True)
            ctx.log(f"경고: 2차 {CMD_GLOBAL} 실패 (코드 {r.code}) -> {self._pass2_chain(ctx)[0]} 로 다시. "
                    f"중간 결과 {old.name if old else '-'}")
        chain = self._pass2_chain(ctx)
        seed_arg = [] if seed is None else [OPT_MAPPER_SEED, str(seed)]
        for k, cmd in enumerate(chain):
            extra = PRIOR_MAPPER_EXTRA if cmd == CMD_PRIOR_MAPPER else []
            r = colmap(cmd, "--database_path", dbv, "--image_path", p.frames, "--output_path", sparse, *extra, *seed_arg)
            if r.ok and _has_models(sparse):
                return cmd
            tag = "prior_failed" if cmd == CMD_PRIOR_MAPPER else "mapper_failed"
            old = move_aside(sparse, tag) if k + 1 < len(chain) else move_aside(sparse)
            if k + 1 < len(chain):
                sparse.mkdir(parents=True, exist_ok=True)
                ctx.log(f"경고: 2차 {cmd} 실패 (코드 {r.code}) -> {chain[k + 1]} 로 다시. 중간 결과 {old.name if old else '-'}")
            else:
                return StageResult(False, f"2차 정합 실패: 모델 없음 (중간 결과 {old.name if old else '-'})")
        return StageResult(False, "2차 정합 실패")      # 닿지 않음

    def _fold_reference(self, ctx, priors: dict) -> pair_verify.Reference | None:
        """접힘 검사의 회전 비교용 1차 기준 자세 (짝 검증과 같은 load_reference, 조각 번호 group 포함). 못 읽으면 None."""
        p, rc = ctx.paths, ctx.project.cfg.register
        kw = {}
        if rc.pass1_stride > 1:
            kw = {"order": sorted(f.name for f in p.frames.glob("f_*.jpg")), "interp_max_gap": 2 * rc.pass1_stride}
        try:
            return pair_verify.load_reference(p.colmap / SPARSE_PASS1, priors, max_far_m=rc.verify_max_far_m,
                                              level=rc.gimbal_level, **kw)
        except Exception as e:  # noqa: BLE001
            ctx.log(f"접힘 검사: 1차 기준 자세 못 읽음 ({e}) -> 회전 비교 없이")
            return None

    def _pass2_with_retries(self, ctx, colmap, priors: dict, stats: dict) -> dict | StageResult:
        """2차 정합 -> 수평·제약 맞춤 -> 접힘 검사. 접혔으면 다른 seed 로 최대 fold_retries 번 더.
        접힌 시도는 sparse_fold<k>_<시각>·sparse_aligned_fold<k>_<시각> 로 옆으로 (삭제 안 함).
        모두 접히면 가장 나은 시도(fold.score)를 colmap/sparse·sparse_aligned 로 되돌림."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col, sparse, aligned_dir = p.colmap, p.sparse, p.colmap / SPARSE_ALIGNED
        ref = None
        attempts: list[dict] = []
        outs: list[dict] = []
        nret = fold_retries(rc)
        for k in range(1 + nret):
            seed = None if k == 0 else k            # 첫 시도는 COLMAP 기본 seed, 다시 할 때 1, 2, ...
            t0 = time.time()
            used = self._pass2_once(ctx, colmap, seed)
            if isinstance(used, StageResult):
                if not outs:
                    return used
                attempts.append({"seed": seed, "failed": used.message, "seconds": round(time.time() - t0, 1)})
                ctx.log(f"경고: 다시 한 2차 정합 실패 -> 앞 시도 중 가장 나은 것을 씀 ({used.message})")
                break
            best, n = best_model(sparse)
            out = {"mapper": used, "pair_verify": stats, "aligned": False, "model": str(best.relative_to(col).as_posix()),
                   **self._pass2_tags(rc)}
            out = self._align(ctx, best, priors, used, out)
            att = {"seed": seed, "mapper": used, "images": n, "aligned": bool(out.get("aligned")),
                   "seconds": round(time.time() - t0, 1)}
            if out.get("aligned"):
                if ref is None:
                    ref = self._fold_reference(ctx, priors) or False
                try:
                    m = fold.fold_metrics(cmodel.read_model(col / out["model"]), out["align"],
                                          ref.poses if ref else None, priors=priors, far_sigma=rc.fold_far_sigma,
                                          ref_group=ref.group if ref else None)
                    why = fold.judge(m, rc.fold_far_frac, rc.fold_resid_m, rc.fold_teleports, rc.fold_rot_frac)
                except Exception as e:  # noqa: BLE001
                    m, why = {"error": str(e)}, []
                att.update({"fold": m, "folded": bool(why), "why": why})
            else:
                att.update({"fold": None, "folded": None, "why": ["제약에 맞추지 못해 접힘 검사 못 함"]})
            attempts.append(att)
            outs.append(out)
            fm = att.get("fold") or {}
            loc = fold.where(fm)
            if fm.get("far_m"):
                ctx.log(f"접힘 검사: 제약에서 {fm['far_m']:.2f} m 넘는 사진 {fm.get('far_n')}/{fm.get('n_priors')} "
                        f"(동선 오차 {fm.get('sigma_eff')} m 기준), 잔차 중앙 {fm.get('resid_median_m')} m, "
                        f"순간이동 {fm.get('teleports')}, 회전 다름 {fm.get('rot_bad', '-')}/{fm.get('rot_checked', '-')}")
            if att["folded"]:
                ctx.log(f"경고: 2차 결과가 접힌 것 같음 ({'; '.join(att['why'])})"
                        + (f". 문제 구간: {loc}" if loc else ""))
            elif loc:
                ctx.log(f"참고: 제약에서 먼 구간 (접힘 아님): {loc}")
            if not att["folded"]:
                break                                   # 안 접힘(또는 판정 불가: 다시 해도 같음)
            if k >= 1 and fold.same_result(attempts[k - 1].get("fold"), fm):
                att["same_as_previous"] = True
                ctx.log("다시 한 2차 결과의 수치가 앞 시도와 사실상 같음 -> 더 다시 하지 않음 (seed 문제가 아님: "
                        "동선·짝 문제일 가능성. 위 문제 구간의 동선과 영상을 확인)")
                break
            if k < nret:
                att["moved"] = self._move_attempt(ctx, k + 1)
                ctx.log(f"다른 seed({k + 1})로 2차 다시 ({k + 1}/{nret}). 접힌 결과 {att['moved']}")
        # 가장 나은 시도 고르기 (옆으로 안 옮긴 마지막 시도가 colmap/sparse 에 있음)
        done = [i for i, a in enumerate(attempts) if "failed" not in a]
        bi = min(done, key=lambda i: fold.score(attempts[i]))
        if "moved" in attempts[bi]:
            last = done[-1]
            if "moved" not in attempts[last]:
                attempts[last]["moved"] = self._move_attempt(ctx, last + 1)
            mv = attempts[bi].pop("moved")
            for src_name, dst in ((mv.get("sparse"), sparse), (mv.get("aligned"), aligned_dir)):
                if src_name and (col / src_name).exists():
                    (col / src_name).rename(dst)
            ctx.log(f"2차 시도 {len(attempts)}번 중 맞춤 잔차가 가장 작은 {bi + 1}번째 시도를 씀"
                    + (" (모두 접힘)" if all(attempts[i].get("folded") for i in done) else ""))
        out = outs[bi]
        attempts[bi]["chosen"] = True
        out["pass2_attempts"] = attempts
        out["folded"] = attempts[bi].get("folded")
        return out

    def _move_attempt(self, ctx, k: int) -> dict:
        """접힌 2차 시도를 옆으로: sparse -> sparse_fold<k>_<시각>, sparse_aligned -> sparse_aligned_fold<k>_<시각>."""
        col = ctx.paths.colmap
        a = move_aside(ctx.paths.sparse, f"fold{k}")
        b = move_aside(col / SPARSE_ALIGNED, f"fold{k}")
        return {"sparse": a.name if a else None, "aligned": b.name if b else None}

    def _align(self, ctx, best: Path, priors: dict, used: str, out: dict) -> dict:
        """best 모델을 수평 맞추고 제약에 다시 맞춰 sparse_aligned/0 에 씀. out 에 결과를 더해 돌려줌 (실패하면 그대로)."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col = p.colmap
        try:
            if used not in (CMD_PRIOR_MAPPER, "external") and not rc.gimbal_level:
                # 일반 mapper·global_mapper 결과는 좌표가 제멋대로라 위가 어디인지 모름. 수평 맞추기 없이 수직축 회전만으로는 못 맞춤
                raise ValueError(f"{used} 결과인데 gimbal_level 이 꺼져 있어 위 방향을 모름")
            new, ast = pair_verify.align_model_to_priors(cmodel.read_model(best), priors, level=rc.gimbal_level)
            tgt = col / SPARSE_ALIGNED / "0"
            tmp = col / SPARSE_ALIGNED / "0_tmp"
            cmodel.write_model(new, tmp)
            tmp.rename(tgt)
            out.update({"aligned": True, "align": ast, "model": f"{SPARSE_ALIGNED}/0"})
            ctx.log(f"제약에 직접 맞춤: 수평 {ast['leveled_deg']}°, 축척 {ast['scale']:.3f}, "
                    f"오차 중앙 {ast['resid_median_m']:.2f} m, 1 m 넘는 사진 {ast['far_1m']}")
        except Exception as e:  # noqa: BLE001
            old = move_aside(col / SPARSE_ALIGNED)
            ctx.log(f"경고: 제약에 직접 맞추기 실패 {e} -> {best.relative_to(col)} 그대로 씀"
                    + (f" (중간 결과 {old.name})" if old else ""))
        return out

    def _floor_scale(self, ctx, info: dict) -> dict:
        """카메라 높이 단서 (colmap/scale_cue.py). 직접 맞춘 모델(aligned)에서 바닥·카메라 높이를 재어 info["scale_cue"] 에 기록.
        도면 축척이 추정(plan.json source.scale)이고 scale.auto 면 모델을 z 로만 옮겨 바닥 = 0 (xy 는 도면 좌표 그대로)
        -> colmap/sparse_floor/0 을 쓰고 info["model"] 을 바꿈. 최종 크기 고침은 merge 가 함 (구간 모두의 단서를 모아서).
        실측 도면이면 기록만 (예전 그대로)."""
        if not info.get("aligned") or not info.get("model") or not ctx.project.has_space:
            return info
        from ..colmap import scale_cue
        from ..space import plan_scale
        p, sc = ctx.paths, ctx.project.cfg.scale
        col = p.colmap
        try:
            plan = schemas.load_plan(ctx.project.plan_json)
            pinfo = plan_scale.plan_scale_info(plan.source)
            pri = _read_priors(p.priors) or {}
            zs = [f["xyz"][2] for f in pri.get("frames", [])]
            h = float(np.median(zs)) if zs else 1.4
            model = cmodel.read_model(col / info["model"])
            meas = scale_cue.measure_model(model, h)
        except Exception as e:  # noqa: BLE001
            ctx.log(f"경고: 카메라 높이 재기 실패 {e}")
            info["scale_cue"] = {"ok": False, "reason": str(e)}
            return info
        cue = scale_cue.camera_cue(meas, h, sc.camera_height_sigma)
        if cue and meas.get("n_floor", 0) < sc.min_floor_points:
            meas["reason"] = f"바닥 점 {meas['n_floor']}개 < {sc.min_floor_points}"
            cue = None
        rec = {**{k: (round(v, 4) if isinstance(v, float) else v) for k, v in meas.items()},
               "plan_scale": pinfo["source"], "h_assumed": round(h, 4),
               "cue": {k: round(v, 4) for k, v in cue.items()} if cue else None, "z_shift_m": 0.0, "applied": False}
        if cue:
            ctx.log(f"카메라 높이: 바닥 위 {meas['cam_height']:.2f} (도면 좌표), 가정 {h:.2f} m -> 도면/실제 {cue['k']:.3f}"
                    + (f", 천장까지 {meas['room_height']:.2f}" if meas.get("room_height") else ""))
        else:
            ctx.log(f"카메라 높이 못 잼: {meas.get('reason', '')}")
        if pinfo["source"] != "measured" and sc.auto and cue:
            dz = -float(meas["floor_z"])
            tgt, tmp = col / SPARSE_FLOOR / "0", col / SPARSE_FLOOR / "0_tmp"
            cmodel.write_model(pair_verify.transform_model(model, 1.0, np.eye(3), np.array([0.0, 0.0, dz])), tmp)
            tmp.rename(tgt)
            rec.update(z_shift_m=round(dz, 4), applied=True, source_model=info["model"])
            info["model"] = f"{SPARSE_FLOOR}/0"
            ctx.log(f"도면 크기가 추정이라 바닥을 z = 0 으로 ({dz:+.2f}), 최종 크기는 merge 에서 고침")
        elif pinfo["source"] == "measured" and cue and abs(math.log(cue["k"])) > 0.15:
            ctx.log(f"참고: 카메라 높이로 보면 도면 크기가 {cue['k']:.2f} 배 (실측 도면이라 안 고침, 도면 치수·path.json camera_height 확인)")
        info["scale_cue"] = rec
        return info

    # ---------------------------------------------------------------- 재방문 보정 (pair_verify 흐름의 7))
    def _refine_step(self, ctx, colmap, info: dict, mk: dict, verify: bool) -> dict:
        """mapper.done 뒤: 재방문 보정을 (다시) 할지 정하고 돌림. register.json 의 model·refine 을 고쳐 돌려줌.
        refine.done = 설정 JSON. 설정이 바뀌거나 끄면 보정 전 모델(refine.input)로 되돌리고 (껐으면) 거기서 멈춤."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col = p.colmap
        done = mk[REFINE_DONE]
        sett = _refine_settings(rc)
        rf = info.get("refine") or {}
        base = rf.get("input") or info.get("model")
        pv = info.get("pair_verify") or {}
        # 바깥 자세 정합은 동선이 없어 맞춤(aligned)이 없어도 함 (refine_max_offset_m 은 모델 단위 = external_scale 로 m)
        want = bool(verify and rc.refine_revisits and base and not pv.get("skipped")
                    and (info.get("aligned") or info.get("mapper") == "external"))
        if want and done.exists():
            try:
                old = json.loads(done.read_text(encoding="utf-8"))
            except ValueError:
                old = None
            if old == sett and rf:
                return info
            ctx.log("재방문 보정 설정이 바뀜 -> 보정만 다시")
        done.unlink(missing_ok=True)
        if rf:
            info = {**info, "model": base}
            info.pop("refine", None)
        if not want:
            if rf:
                ctx.log(f"재방문 보정 안 함 -> 보정 전 모델 {base}")
                schemas.write_json(col / INFO, info)
            return info
        for nm in (REFINE_DIR, DB_REFINE, SPARSE_REFINED):
            if (col / nm).exists():
                ctx.log(f"이전 {nm} -> {move_aside(col / nm).name}")
        t0 = time.time()
        try:
            res = self._refine(ctx, colmap, col / base)
        except Exception as e:  # noqa: BLE001
            res = {"failed": f"{type(e).__name__}: {e}", "applied": False}
        res.update({"input": base, "settings": sett, "seconds": round(time.time() - t0, 1)})
        if res.get("applied"):
            info["model"] = f"{SPARSE_REFINED}/0"
        info["refine"] = res
        schemas.write_json(col / INFO, info)
        if "failed" in res:
            ctx.log(f"경고: 재방문 보정 실패 ({res['failed']}) -> 보정 전 모델 {base} 를 씀. 다시 실행하면 보정만 다시")
            return info
        done.write_text(json.dumps(sett), encoding="utf-8")
        return info

    def _refine(self, ctx, colmap, base_dir: Path) -> dict:
        """db.db 의 먼 짝을 base_dir 모델로 다시 골라 db_refine.db -> (point_triangulator -> bundle_adjuster) x refine_schedule
        -> 원래 좌표로 -> 재방문 짝 에피폴라 오차가 나빠지지 않았으면 sparse_refined/0. 돌려줌: register.json refine."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col = p.colmap
        base = cmodel.read_model(base_dir)
        cam = next(iter(base.cameras.values()))
        t0 = time.time()
        pd = revisit.read_pairs(p.db, cam, min_gap=rc.verify_seq_keep)
        recs = revisit.assess(base, pd, rc.refine_max_offset_m)
        drop, same, sst = revisit.select(recs, rc.refine_epi_keep_px)
        before = revisit.summarize(recs)
        dc = ctx.project.cfg.diagnose
        bl0 = revisit.blocks(recs, pd.names, warn_px=dc.revisit_warn_px, warn_m=dc.revisit_warn_m)
        ctx.log(f"재방문 보정: db.db 의 먼 짝 {sst['far_pairs']}개 중 같은 곳 {sst.get('kept_same_place', 0)}, "
                f"자세와 맞음 {sst.get('kept_epipolar', 0)} 남김 / 닮은 다른 곳 {sst.get('drop_lookalike', 0)}, "
                f"모델에 없는 사진 {sst.get('drop_not_registered', 0)}, 확인 못 함 {sst.get('drop_unchecked', 0)} 뺌. "
                f"같은 곳 짝 에피폴라 오차 중앙 {before.get('median_px')} px, 10 px 넘는 짝 "
                f"{before.get('over_10px_frac', 0):.0%}, 3D 어긋남 중앙 {before.get('off_median_m')} ({time.time() - t0:.0f}초)")
        if bl0:
            ctx.log("  어긋난 곳 (보정 전): " + ", ".join(f"{b['a']} <-> {b['b']} {b['off_median_m'] * 100:.0f} cm·"
                                                       f"{b['median_px']} px" for b in bl0[:5]))
        dbr = col / DB_REFINE
        shutil.copy2(p.db, dbr)
        revisit.delete_pairs(dbr, drop)
        work = col / REFINE_DIR
        work.mkdir(parents=True)
        gpu_m = [OPT_MAPPER_GPU, "1"] if rc.ba_use_gpu else []
        gpu_b = [OPT_BA_GPU, "1"] if rc.ba_use_gpu else []
        cur = base_dir
        worst = max((b["median_px"] for b in bl0), default=None)
        schedule = refine_schedule_for(rc.refine_schedule, worst, rc.refine_auto_start, rc.refine_start_max_px)
        if len(schedule) > len(rc.refine_schedule):
            ctx.log(f"재방문 보정 시작 허용을 넓힘: 가장 크게 어긋난 곳 {worst} px -> "
                    f"{' -> '.join(f'{v:g}' for v in schedule)} px (허용보다 크게 어긋나면 한 점으로 못 묶음)")
        for k, e in enumerate(schedule, 1):
            tri, ba = work / f"it{k}_tri", work / f"it{k}_ba"
            tri.mkdir()
            ba.mkdir()
            ang = 4 if e >= 60 else 3 if e >= 30 else 2         # 삼각측량 각 오차 (도): 팀원 스크립트 그대로
            ev = f"{e:g}"
            r = colmap(CMD_TRIANGULATOR, "--database_path", dbr, "--image_path", p.frames, "--input_path", cur,
                       "--output_path", tri, OPT_TRI_CLEAR, "1", OPT_TRI_REFINE_INTR, "0",
                       OPT_FILTER_REPROJ, ev, OPT_TRI_MERGE_REPROJ, ev, OPT_TRI_COMPLETE_REPROJ, ev,
                       OPT_TRI_CREATE_ANG, str(ang), OPT_TRI_CONT_ANG, str(ang),
                       OPT_MAPPER_REFINE_F, "0", OPT_MAPPER_REFINE_EXTRA, "0", *gpu_m)
            if not (r.ok and (tri / "images.bin").exists()):
                raise RuntimeError(f"{CMD_TRIANGULATOR} 실패 ({k}번째, 코드 {r.code})")
            r = colmap(CMD_BA, "--input_path", tri, "--output_path", ba, OPT_BA_REFINE_F, "0", OPT_BA_REFINE_EXTRA, "0",
                       OPT_BA_REFINE_PP, "0", OPT_BA_ITERS, "100", OPT_BA_SPARSE_MAX, "2000", *gpu_b)
            if not (r.ok and (ba / "images.bin").exists()):
                raise RuntimeError(f"{CMD_BA} 실패 ({k}번째, 코드 {r.code})")
            cur = ba
            ctx.log(f"재방문 보정 {k}/{len(schedule)} (허용 {ev} px) 끝")
        new = cmodel.read_model(cur)
        ali, ast = revisit.align_back(new, base)
        recs2 = revisit.assess(ali, pd, rc.refine_max_offset_m, pids=same)
        sset = set(same)
        b0 = revisit.summarize([r for r in recs if r["pid"] in sset])
        b1 = revisit.summarize([{**r, "kind": "same"} for r in recs2])
        bl1 = revisit.blocks([{**r, "kind": "same"} for r in recs2], pd.names, warn_px=dc.revisit_warn_px,
                             warn_m=dc.revisit_warn_m)
        out = {"pairs": sst, "before": b0, "after": b1, "blocks_before": bl0, "blocks_after": bl1, "moved": ast,
               "images": [len(base.images), len(ali.images)], "points": [len(base.points), len(ali.points)]}
        why = []
        if b0.get("pairs") and b1.get("pairs") and b1["median_px"] > 1.05 * b0["median_px"] + 0.1:
            why.append(f"재방문 짝 오차가 늘어남 ({b0['median_px']} -> {b1['median_px']} px)")
        if len(ali.images) < len(base.images):
            why.append(f"사진이 줄어듦 ({len(base.images)} -> {len(ali.images)})")
        if why:
            out.update({"applied": False, "rejected": "; ".join(why)})
            ctx.log(f"경고: 재방문 보정 결과를 안 씀 ({out['rejected']}) -> 보정 전 모델")
            return out
        tgt, tmp = col / SPARSE_REFINED / "0", col / SPARSE_REFINED / "0_tmp"
        cmodel.write_model(ali, tmp)
        tmp.rename(tgt)
        out["applied"] = True
        ctx.log(f"재방문 보정 씀: 같은 곳 짝 {b1.get('pairs', 0)}개 오차 중앙 {b0.get('median_px')} -> {b1.get('median_px')} px, "
                f"3D 어긋남 중앙 {b0.get('off_median_m')} -> {b1.get('off_median_m')}, "
                f"10 px 넘는 짝 {b0.get('over_10px_frac', 0):.0%} -> {b1.get('over_10px_frac', 0):.0%}, "
                f"카메라 이동 중앙 {ast['moved_median']:.3f} 최대 {ast['moved_max']:.2f} (모델 단위)")
        return out

    # ---------------------------------------------------------------- 앞뒤 프레임 재정합 (8))
    @staticmethod
    def _model_db(paths, info: dict) -> Path:
        """지금 모델을 만든 짝이 든 DB (점 다시 만들기·다시 붙이기에 씀). 닮은 다른 곳 짝이 빠진 사본을 고름."""
        col = paths.colmap
        mode = str(info.get("mode", "plain")).split("|")[0]
        cand = []
        if (info.get("refine") or {}).get("applied"):
            cand.append(col / DB_REFINE)
        cand += {"pair_verify": [col / DB_VERIFIED], "anchored": [col / DB_ANCHORED],
                 "external": [col / DB_EXTERNAL]}.get(mode, [])
        return next((d for d in cand if d.exists()), paths.db)

    def _recover_step(self, ctx, colmap, info: dict, mk: dict, old: dict | None) -> dict:
        """재방문 보정 뒤: 앞뒤 프레임 재정합을 (다시) 할지 정하고 돌림. register.json 의 model·recover 를 고쳐 돌려줌.
        recover.done = {설정, 입력 모델, 입력 지문}. 같으면 앞 결과를 그대로, 다르면 다시, 끄면 입력 모델 그대로."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col = p.colmap
        done = mk[RECOVER_DONE]
        base = info.get("model")
        want = bool(rc.recover_neighbors and base and plan_coords(info) and (col / base).exists())
        tag = {"settings": _recover_settings(rc), "input": base, "input_tag": _model_tag(col / base) if base else ""}
        if want and old and done.exists():
            try:
                prev = json.loads(done.read_text(encoding="utf-8"))
            except ValueError:
                prev = None
            out_ok = not old.get("applied") or (col / str(old.get("output", ""))).exists()
            if prev == tag and old.get("input") == base and out_ok:
                info = {**info, "recover": old}
                if old.get("applied"):
                    info["model"] = old["output"]
                schemas.write_json(col / INFO, info)
                return info
            ctx.log("앞뒤 프레임 재정합: 설정이나 입력 모델이 바뀜 -> 재정합만 다시")
        done.unlink(missing_ok=True)
        if not want:
            if old:
                ctx.log(f"앞뒤 프레임 재정합 안 함 -> 재정합 전 모델 {base}")
            elif rc.recover_neighbors and not plan_coords(info):
                ctx.log("앞뒤 프레임 재정합 건너뜀: 모델이 도면 좌표(m)가 아님 (허용 거리를 m 로 못 잼)")
            schemas.write_json(col / INFO, info)
            return info
        for nm in (RECOVER_DIR, DB_RECOVER, SPARSE_RECOVERED):
            if (col / nm).exists():
                ctx.log(f"이전 {nm} -> {move_aside(col / nm).name}")
        t0 = time.time()
        try:
            res = self._recover(ctx, colmap, info)
        except Exception as e:  # noqa: BLE001
            res = {"failed": f"{type(e).__name__}: {e}", "applied": False}
        res.update({"input": base, "settings": tag["settings"], "seconds": round(time.time() - t0, 1)})
        info = dict(info)
        if res.get("applied"):
            res["output"] = f"{SPARSE_RECOVERED}/0"
            info["model"] = res["output"]
        info["recover"] = res
        schemas.write_json(col / INFO, info)
        if "failed" in res:
            old_dir = move_aside(col / RECOVER_DIR, "failed") if (col / RECOVER_DIR).exists() else None
            ctx.log(f"경고: 앞뒤 프레임 재정합 실패 ({res['failed']}) -> 재정합 전 모델 {base} 를 씀. 다시 실행하면 재정합만 다시"
                    + (f" (중간 결과 {old_dir.name})" if old_dir else ""))
            return info
        done.write_text(json.dumps(tag), encoding="utf-8")
        return info

    def _recover(self, ctx, colmap, info: dict) -> dict:
        """빠진 사진·틀린 자세 사진을 앞뒤 정상 프레임 예측 근처에서만 다시 붙임 (머리말 8)). 돌려줌 register.json recover."""
        from ..colmap import recover as rcv
        from .diagnose import find_excursion_images, find_rotation_jumps, find_teleports, image_quality, quality_flags
        p, rc = ctx.paths, ctx.project.cfg.register
        col = p.colmap
        base = cmodel.read_model(col / info["model"])
        order = sorted(f.name for f in p.frames.glob("f_*.jpg"))
        regd = {im.name for im in base.images.values()}
        unreg = [n for n in order if n not in regd]

        def suspects_of(m: cmodel.Model) -> set[str]:
            ims = list(m.images.values())
            nm = [im.name for im in ims]
            C = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
            out = set()
            for t in find_teleports(nm, C):
                out |= {t["from"], t["to"]}
            rj = find_rotation_jumps(nm, [im.R for im in ims])
            out |= {x["image"] for x in rj["spikes"]}
            for t in rj["jumps"]:
                out |= {t["from"], t["to"]}
            out |= find_excursion_images(nm, [im.R for im in ims], C)     # 갔다가 돌아오는 구간 (12-04)
            return out

        sus = suspects_of(base)
        guard = self._guard(ctx, info, base)                # 마무리 뒤 바깥 자세와 크게 다른 사진 (external, 12-04 2차)
        gflag = set(guard.get("flagged") or []) if guard and not guard.get("warn_only") else set()
        sus |= gflag
        bad, ok_s, unk_s = rcv.split_suspects(base, order, sus, rc.recover_max_gap, rc.recover_extrap,
                                              rc.recover_pos_tol_m, rc.recover_rot_tol_deg)
        gpred = {n: p_ for n, p_ in (guard or {}).get("pred", {}).items() if n in gflag}
        cur_g = rcv.poses_of(base, gflag & unk_s)
        for n in sorted(gflag & unk_s):                     # 앞뒤 정상 사진이 멀면 바깥 자세 예측으로 판정
            if n in gpred and n in cur_g:
                dp, dr = rcv.pose_error(*cur_g[n], gpred[n])
                if dp > rc.recover_pos_tol_m or dr > rcv.rot_tol_for(gpred[n], rc.recover_rot_tol_deg):
                    unk_s.discard(n)
                    bad.add(n)
        good_m, _ = cmodel.remove_images(base, bad)
        good = rcv.poses_of(good_m)
        targets = unreg + sorted(bad)
        preds = rcv.predict(order, good, targets, rc.recover_max_gap, rc.recover_extrap)
        for n in bad & gflag:
            if n not in preds and n in gpred:
                preds[n] = gpred[n]
        out: dict = {"registered_before": len(base.images), "frames": len(order), "unregistered": len(unreg),
                     "suspects": len(sus), "bad_pose": len(bad), "suspect_ok": len(ok_s), "suspect_unknown": len(unk_s),
                     "targets": len(targets), "predicted": len(preds), "recovered": 0, "recovered_unregistered": 0,
                     "recovered_bad": 0, "rejected": {}, "removed_bad": 0, "applied": False}
        if guard:
            out["guard"] = {k: guard.get(k) for k in ("checked", "core", "dev_pos", "dev_rot", "warn_only", "skipped",
                                                       "far_abs")}
            if guard.get("far_abs"):
                ctx.log(f"경고: 바깥 자세와 전체적으로 {2 * rc.external_guard_pos_m:g} m 넘게 다른 사진 {guard['far_abs']}장 "
                        f"({rcv.ranges(guard['far_abs_names'])}): 긴 덩어리가 흘렀을 수 있음 (재정합 대상은 아님, 3D 로 확인)")
            out["guard"].update(flagged=len(guard.get("flagged") or []), where=rcv.ranges(guard.get("flagged") or []),
                                bad=len(bad & gflag), ok=len(ok_s & gflag),
                                predicted_external=sum(1 for n in bad & gflag if preds.get(n, {}).get("how") == "external"),
                                worst=(guard.get("worst") or [])[:5])
        no_pred = {t: "no_prediction" for t in targets if t not in preds}
        ctx.log(f"앞뒤 프레임 재정합: 정합 안 된 사진 {len(unreg)}장, 순간이동·회전 튐 {len(sus)}장 중 앞뒤와 안 맞음 {len(bad)}"
                f" (맞음 {len(ok_s)}, 판단 못 함 {len(unk_s)}) -> 대상 {len(targets)}장 중 예측 {len(preds)}장"
                + (f" ({rcv.ranges(no_pred)} 는 앞뒤 정상 프레임이 멀어 못 함)" if no_pred else ""))
        if not preds:
            out["rejected"] = rcv.count_reasons(no_pred)
            out["skipped"] = "대상 없음" if not targets else "예측할 수 있는 대상 없음"
            out["removed_bad"] = 0
            ctx.log(f"앞뒤 프레임 재정합: {out['skipped']} -> 모델 그대로")
            return out
        dbm = self._model_db(p, info)
        dbr = col / DB_RECOVER
        shutil.copy2(dbm, dbr)
        good_C = {n: c for n, (_, c) in good.items()}
        pst = rcv.restrict_db(dbr, p.db, order, good_C, preds, rc.recover_window, rc.recover_near_m)
        out["pairs"] = {**pst, "model_db": dbm.name}
        work = col / RECOVER_DIR
        work.mkdir(parents=True)
        cmodel.write_model(good_m, work / "in")
        cur = work / "in"
        gpu_m = [OPT_MAPPER_GPU, "1"] if rc.ba_use_gpu else []
        gpu_b = [OPT_BA_GPU, "1"] if rc.ba_use_gpu else []
        accepted: list[str] = []
        rejected: dict[str, str] = {}
        rounds = []
        for k in range(rc.recover_rounds):
            reg = work / f"r{k}_reg"
            reg.mkdir()
            r = colmap(CMD_REGISTRATOR, "--database_path", dbr, "--input_path", cur, "--output_path", reg)
            if not (r.ok and (reg / "images.bin").exists()):
                raise RuntimeError(f"{CMD_REGISTRATOR} 실패 ({k + 1}번째, 코드 {r.code})")
            m = cmodel.read_model(reg)
            have = {im.name for im in cmodel.read_model(cur).images.values()}
            new = sorted(im.name for im in m.images.values() if im.name not in have)
            stray = [n for n in new if n not in preds]
            q = quality_flags(image_quality(m))
            acc, rej = rcv.judge(m, [n for n in new if n in preds], preds, rc.recover_pos_tol_m,
                                 rc.recover_rot_tol_deg, q)
            m, _ = cmodel.remove_images(m, set(rej) | set(stray))
            rejected.update(rej)
            rcv.drop_pairs_of(dbr, set(rej))
            accepted += acc
            rounds.append({"registered": len(new), "accepted": len(acc), "rejected": rcv.count_reasons(rej),
                           "stray": len(stray)})
            ctx.log(f"앞뒤 프레임 재정합 {k + 1}/{rc.recover_rounds}: COLMAP 이 {len(new)}장 붙임, 받음 {len(acc)}"
                    + (f", 뺌 {len(rej)} ({rcv.reason_text(rcv.count_reasons(rej))})" if rej else ""))
            if not acc:
                break
            cmodel.write_model(m, work / f"r{k}_acc")
            tri = work / f"r{k}_tri"
            tri.mkdir()
            r = colmap(CMD_TRIANGULATOR, "--database_path", dbr, "--image_path", p.frames, "--input_path",
                       work / f"r{k}_acc", "--output_path", tri, OPT_TRI_CLEAR, "0", OPT_TRI_REFINE_INTR, "0",
                       OPT_MAPPER_REFINE_F, "0", OPT_MAPPER_REFINE_EXTRA, "0", *gpu_m)
            if not (r.ok and (tri / "images.bin").exists()):
                raise RuntimeError(f"{CMD_TRIANGULATOR} 실패 ({k + 1}번째, 코드 {r.code})")
            cur = tri
            if all(t in accepted or t in rejected for t in preds):
                break
        out["rounds"] = rounds
        for t in preds:
            if t not in accepted and t not in rejected:
                rejected[t] = "not_registered"
        if not accepted:
            rejected.update(no_pred)
            out["rejected"] = rcv.count_reasons(rejected)
            out["removed_bad"] = len(bad)
            ctx.log(f"앞뒤 프레임 재정합: 되살린 사진 없음 ({rcv.reason_text(out['rejected'])})"
                    + (f" -> 틀린 자세 {len(bad)}장만 뺀 모델" if bad else " -> 모델 그대로"))
            if bad:                                 # 틀린 자세 사진은 빼고 (진단이 빼던 것과 같음)
                tgt, tmp = col / SPARSE_RECOVERED / "0", col / SPARSE_RECOVERED / "0_tmp"
                cmodel.write_model(good_m, tmp)
                tmp.rename(tgt)
                out.update(applied=True, images=[len(base.images), len(good_m.images)])
            return out
        ba = work / "ba"
        ba.mkdir()
        r = colmap(CMD_BA, "--input_path", cur, "--output_path", ba, OPT_BA_REFINE_F, "0", OPT_BA_REFINE_EXTRA, "0",
                   OPT_BA_REFINE_PP, "0", OPT_BA_ITERS, "100", OPT_BA_SPARSE_MAX, "2000", *gpu_b)
        if not (r.ok and (ba / "images.bin").exists()):
            raise RuntimeError(f"{CMD_BA} 실패 (코드 {r.code})")
        ali, ast = revisit.align_back(cmodel.read_model(ba), good_m)
        out["moved"] = ast
        # 다듬기 뒤 다시: 예측에서 벗어났거나 순간이동·회전 튐에 걸린 되살린 사진은 뺌
        acc2, rej2 = rcv.judge(ali, accepted, preds, rc.recover_pos_tol_m, rc.recover_rot_tol_deg)
        sus2 = suspects_of(ali) - sus
        late = {n: "after_ba" for n in acc2 if n in sus2}
        late.update({n: "after_ba" for n in rej2})
        accepted = [n for n in acc2 if n not in late]
        rejected.update(late)
        rejected.update(no_pred)
        good_names = set(good_C)
        moved_good = None
        try:
            bc = {im.name: im.center for im in good_m.images.values()}
            d = [float(np.linalg.norm(im.center - bc[im.name])) for im in ali.images.values() if im.name in good_names]
            moved_good = {"median": round(float(np.median(d)), 4), "p95": round(float(np.percentile(d, 95)), 4),
                          "max": round(float(np.max(d)), 4)} if d else None
        except Exception:  # noqa: BLE001
            pass
        out["moved_good"] = moved_good
        if moved_good and moved_good["median"] > 0.25 * rc.recover_pos_tol_m:
            out["rejected"] = rcv.count_reasons(rejected)
            out["rejected_all"] = (f"다듬기가 원래 사진을 많이 옮김 (중앙 {moved_good['median']:.3f}, 허용 "
                                   f"{0.25 * rc.recover_pos_tol_m:.3f}) -> 안 씀")
            ctx.log(f"경고: 앞뒤 프레임 재정합 결과를 안 씀 ({out['rejected_all']})")
            out["removed_bad"] = 0
            return out
        final, _ = cmodel.remove_images(ali, set(late))
        tgt, tmp = col / SPARSE_RECOVERED / "0", col / SPARSE_RECOVERED / "0_tmp"
        cmodel.write_model(final, tmp)
        tmp.rename(tgt)
        acc_set = set(accepted)
        out.update(applied=True, recovered=len(accepted), recovered_unregistered=len(acc_set & set(unreg)),
                   recovered_bad=len(acc_set & bad), removed_bad=len(bad - acc_set),
                   rejected=rcv.count_reasons(rejected), images=[len(base.images), len(final.images)],
                   recovered_where=rcv.ranges(accepted), rejected_where=rcv.ranges(rejected))
        ctx.log(f"앞뒤 프레임 재정합 씀: {len(base.images)} -> {len(final.images)}장 (빠진 사진 {out['recovered_unregistered']}"
                f" + 틀린 자세 {out['recovered_bad']} 되살림, 틀린 자세 {out['removed_bad']} 뺌)"
                + (f", 못 살림 {len(rejected)} ({rcv.reason_text(out['rejected'])})" if rejected else "")
                + (f", 원래 사진 이동 중앙 {moved_good['median']:.3f} 최대 {moved_good['max']:.2f}" if moved_good else ""))
        return out

    def _guard(self, ctx, info: dict, base: cmodel.Model) -> dict | None:
        """register.mode external: 지금 모델을 처음 바깥 자세(external/external_plan.json)와 비교 (excursion.drift_guard).
        복도 1 #612~618: LingBot·COLMAP 2차는 맞는데 external 최종만 틀림 -> 걸린 사진을 앞뒤 프레임 재정합 대상으로.
        걸린 사진이 GUARD_MAX_FRAC 넘으면 바깥 자세 전체가 안 맞는 것 -> warn_only. 해당 없으면 None."""
        from ..colmap import excursion as xc, pose_compare as pc
        from ..colmap.recover import ranges
        rc = ctx.project.cfg.register
        if not rc.external_guard or str(info.get("mode", "")).split("|")[0] != "external":
            return None
        f = ctx.paths.colmap / EXT_DIR / EXT_PLAN
        if not f.exists():
            return None
        try:
            d = schemas.read_json(f)
            ext = {n: (np.asarray(R, float), np.asarray(C, float)) for n, R, C in zip(d["names"], d["R"], d["C"])}
            trusted = set(d["names"]) - set(d.get("untrusted") or [])
            g = xc.drift_guard(pc.from_model(base), ext, trusted=trusted, pos_tol=rc.external_guard_pos_m,
                               rot_tol=rc.external_guard_rot_deg)
        except Exception as e:  # noqa: BLE001
            ctx.log(f"경고: 바깥 자세 비교 실패 ({type(e).__name__}: {e}) -> 안 씀")
            return None
        fl = g.get("flagged") or []
        if fl and len(fl) > xc.GUARD_MAX_FRAC * max(1, g.get("checked", 0)):
            g["warn_only"] = True
            ctx.log(f"경고: 바깥 자세와 크게 다른 사진이 {len(fl)}/{g['checked']}장 (너무 많음 = 바깥 자세 전체가 안 맞음) "
                    f"-> 재정합 대상에 안 넣음 ({ranges(fl)})")
        elif fl:
            ctx.log(f"바깥 자세와 비교: 둘레보다 {rc.external_guard_pos_m:g} m·{rc.external_guard_rot_deg:g}° 넘게 다른 사진 "
                    f"{len(fl)}장 ({ranges(fl)}) -> 앞뒤 프레임 재정합 대상")
        return g

    # ---------------------------------------------------------------- 동선 고정 정합 (실험용)
    def _map_anchored(self, ctx, colmap, mk: dict, frames: list) -> dict | StageResult:
        """register.mode anchored 의 2)~5) + 수평·제약 맞춤. 돌려줌: register.json 에 넣을 dict, 실패하면 StageResult(False)."""
        p, rc = ctx.paths, ctx.project.cfg.register
        MA = [str(a) for a in rc.match_args]
        col, db, sparse = p.colmap, p.db, p.sparse
        priors = _read_priors(p.priors)
        names = [f.name for f in frames]
        secs: dict[str, float] = {}
        try:
            n_pri, _ = database.write_pose_priors(db, priors)      # pose_prior_mapper 마무리용 (다른 마무리는 안 씀)
        except Exception as e:  # noqa: BLE001
            n_pri = 0
            ctx.log(f"경고: 위치 제약 쓰기 실패 {e}")

        # 2) 동선 근처 짝 후보 (+ 반대 방향 짝 후보) -> matches_importer
        pst: dict = {}
        if not mk[CAND_DONE].exists():
            t0 = time.time()
            order, P, _, _ = anchored.route_order(priors, names)
            try:
                g0 = anchored.solve_graph(db, priors, names, anchored.GraphParams(focal=rc.anchored_focal))
                yaw, src = anchored.graph_yaw(g0), "graph"
            except Exception as e:  # noqa: BLE001
                ctx.log(f"경고: 앞뒤 짝만으로 회전 못 구함 {e} -> 동선 진행 방향을 요로")
                yaw, src = anchored.route_headings(P, anchored.route_order(priors, names)[2])["yaw"], "route"
            pairs = [(i, j) for i, j in anchored.select_pairs(P, yaw, seq_window=rc.seq_overlap,
                                                                 max_dist_m=rc.anchored_max_dist_m,
                                                                 max_yaw_deg=rc.anchored_max_yaw_deg,
                                                                 max_per_image=rc.anchored_pairs_per_image)
                     if j - i > rc.seq_overlap]                 # 앞뒤 seq_overlap 장은 sequential 이 이미 매칭
            cross = []
            if rc.anchored_cross_pairs:
                have = set(pairs)
                cross = [c for c in anchored.select_cross_pairs(P, yaw, max_dist_m=rc.anchored_cross_max_dist_m,
                                                                min_yaw_deg=rc.anchored_max_yaw_deg,
                                                                max_per_image=rc.anchored_cross_per_image,
                                                                min_gap=rc.seq_overlap) if c not in have]
            anchored.write_pairs_file(col / ANCH_PAIRS, order, pairs + cross)
            anchored.write_pairs_file(col / ANCH_CROSS, order, cross)
            secs["pairs_select"] = round(time.time() - t0, 2)
            pst = {"pairs": len(pairs), "cross_pairs": len(cross), "yaw_source": src}
            ctx.log(f"동선 짝 후보 {len(pairs)}개 + 반대 방향 짝 후보 {len(cross)}개 ({ANCH_PAIRS}, 요 {src})")
            if pairs or cross:
                r = colmap(CMD_MATCHES_IMPORTER, "--database_path", db, OPT_MATCH_LIST, col / ANCH_PAIRS,
                           OPT_MATCH_TYPE, "pairs", *MA)
                if not r.ok:
                    return StageResult(False, f"{CMD_MATCHES_IMPORTER} 실패 (코드 {r.code}). 다시 실행하면 이어서 함")
            mk[CAND_DONE].write_text(_anch_cand_tag(rc), encoding="utf-8")
        cross_names = _read_pair_names(col / ANCH_CROSS)
        prm = anchored.GraphParams(focal=rc.anchored_focal, exclude=frozenset(frozenset(c) for c in cross_names))

        # 3)~4) 자세 그래프 -> 삼각측량 -> 마무리 (반대 방향 짝은 빼고)
        work = col / ANCH_DIR
        if work.exists():
            move_aside(work)
        work.mkdir(parents=True)
        res = self._anchored_pass(ctx, colmap, priors, names, prm, work, col / DB_ANCHORED, n_pri, cross_names, None, secs)
        if isinstance(res, StageResult):
            return res
        st = {**res.pop("anchored"), "pairs": pst or None, "python_seconds": secs}
        out = self._align(ctx, sparse / "0", priors, res["mapper"], {**res, "anchored_settings": _anch_settings(rc)})

        # 5) 동선 시간 검사 (+ 경고가 나면 다시 나눈 동선으로 한 번 더)
        tc = None
        if rc.anchored_timing_warn > 0:
            t0 = time.time()
            tc, crosses = self._anchored_timing(ctx, col / out["model"], priors, names, cross_names)
            secs["timing_check"] = round(time.time() - t0, 2)
            if tc.get("warn"):
                ctx.log("경고: " + tc["message"])
            if tc.get("warn") and rc.anchored_retime and tc.get("retime_s"):
                out2 = self._anchored_retime(ctx, colmap, tc, crosses, names, prm, work, cross_names, secs)
                if out2 is not None:
                    out2["anchored"]["pass1"] = {"model": out.get("model"), "align": out.get("align"), "graph": st.get("graph")}
                    st, out = {**st, **out2.pop("anchored")}, out2
                    tc = out.get("anchored_timing", tc)
        schemas.write_json(work / "anchored.json", st)
        out.update({"anchored": st, "anchored_finish": rc.anchored_finish, "anchored_settings": _anch_settings(rc)})
        if tc is not None:
            out["anchored_timing"] = tc
        return out

    # ---------------------------------------------------------------- 바깥 자세 정합 (실험용)
    def _map_external(self, ctx, colmap, mk: dict, frames: list, ep) -> dict | StageResult:
        """register.mode external 의 2)~3) + 동선 맞춤. ep: external_poses.ExternalPoses (run 이 미리 읽음).
        돌려줌: register.json 에 넣을 dict, 실패하면 StageResult(False)."""
        from ..colmap import excursion as xc, pose_compare as pc
        from ..colmap.recover import ranges
        p, rc = ctx.paths, ctx.project.cfg.register
        MA = [str(a) for a in rc.match_args]
        col, db, sparse = p.colmap, p.db, p.sparse
        secs: dict[str, float] = {}
        order = [f.name for f in frames if f.name in ep.c2w]          # 이름 순 = 시간 순
        E = pc.from_external(ep)
        priors = _read_priors(p.priors) if (rc.use_floorplan_prior and p.priors.exists()) else None
        tp = pc.teleports(E)
        st: dict = {"source": ep.source, "path": str(external_path(ctx)), "poses": len(order), "frames": len(frames),
                    "input": {k: v for k, v in ep.info.items() if k in ("status", "input_wh", "image_wh", "aspect_cropped",
                                                                     "keyframe_interval", "scene_scale", "license")},
                    "teleports_in": tp["teleports"], "rot_jumps_in": tp["rot_jumps"]}
        dbd = anchored.read_db(db)
        _, _, w, h, _ = dbd.camera
        ep.scale_K_to((int(w), int(h)))
        focal = rc.anchored_focal or ep.focal()
        # 1.5) 바깥 자세 고치기 (colmap/excursion.py): 갔다가 돌아오는 튐 구간 -> 짧으면 보간, 길면 uncertain
        unc: set[str] = set()
        fixed: set[str] = set()
        if rc.external_clean:
            t0 = time.time()
            extra, err = None, None
            K, dist = anchored.camera_K(dbd, focal)
            try:                                       # 구간마다 DB 로 확인 (12-04 2차). 실패하면 궤적만
                err = xc.db_pair_errors(dbd, order, {n: E[n][0] for n in order}, K, dist, C={n: E[n][1] for n in order})
                st["db_check"] = xc.db_bad_summary(err)
            except Exception as e:  # noqa: BLE001
                ctx.log(f"경고: 바깥 자세 DB 확인 실패 ({type(e).__name__}: {e}) -> 궤적만으로 판정")
            if rc.external_clean_db and err is not None:
                dbc = xc.db_rotation_check(dbd, order, {}, K, dist, err=err)
                extra = dbc.pop("steps")
                st["db_check"]["bad_steps"] = dbc["bad_steps"]
            E2, unc, cst = xc.clean_external(E, order, extra_rot=extra, db_err=err, long_mode=rc.external_clean_long)
            fixed = {n for n in order if E2[n] is not E[n]} - unc
            E = E2
            secs["clean"] = round(time.time() - t0, 2)
            st["cleaned"] = {**cst, "where": ranges(fixed)}
            st["uncertain"] = {"images": len(unc), "where": ranges(unc)}
            dc = st.get("db_check") or {}
            if cst["short"] or cst["long"] or dc.get("bad_steps"):
                ctx.log(f"바깥 자세 고치기: 튐 구간 {cst['short'] + cst['long']}곳 -> 앞뒤로 보간 {len(fixed)}장"
                        + (f" ({ranges(fixed)})" if fixed else "") + f", uncertain {len(unc)}장"
                        + (f" ({ranges(unc)}, 초기 모델에서 빼고 나중에 등록)" if unc else "")
                        + (f", DB 가 맞다고 해 그대로 {cst['kept_db_ok']}곳" if cst.get("kept_db_ok") else "")
                        + (f"; DB 앞뒤 짝 상대 회전 {dc['pairs']}짝 중 {dc['bad']}짝이 {dc['tol_deg']:g}° 넘게 다름"
                           if dc.get("pairs") else ""))
            for sg in cst["segments"]:
                if sg["action"] == "warn":
                    ctx.log(f"경고: 바깥 자세 긴 튐 구간 {sg['first']} ~ {sg['last']} ({sg['n']}장, {sg['enter_deg']}°/"
                            f"{sg['leave_deg']}°) -> DB 강한 증거 없어 그대로 씀 (DB {sg['db']}, external_clean_long "
                            f"{rc.external_clean_long})")
        trust = [n for n in order if n not in unc]
        # 2) 도면 좌표로: 동선이 있으면 동선에 맞춤, 없으면 수평만 + external_scale
        s = A = b = None
        if priors:
            try:
                s, A, b, fit = pc.align_to_priors({n: E[n] for n in trust}, priors, level=rc.gimbal_level)
                st["to_plan"] = {"how": "priors", **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in fit.items()}}
                ctx.log(f"바깥 자세 -> 동선 맞춤: 축척 {s:.4f}, 잔차 중앙 {fit['resid_median_m']:.2f} m, 1 m 넘는 사진 {fit['far_1m']}")
            except ValueError as e:
                ctx.log(f"경고: 바깥 자세를 동선에 못 맞춤 ({e}) -> 수평만")
        if s is None:
            R0 = np.array([E[n][0] for n in trust])
            C0 = np.array([E[n][1] for n in trust])
            A = pair_verify.level_rotation(R0, C0) if rc.gimbal_level else np.eye(3)
            s, b = float(rc.external_scale or 1.0), np.zeros(3)
            st["to_plan"] = {"how": "level_only", "scale": s}
            if not rc.external_scale:
                ctx.log("참고: 동선이 없어 바깥 자세 축척을 모름 -> 1 단위 = 1 m 로 봄 (짝 거리·재방문 보정 문턱이 이 단위). "
                        "register.external_scale 로 줄 수 있음")
        Ew = pc.apply_sim({n: E[n] for n in order}, s, A, b)
        st["transform"] = {"scale": float(s), "rotation": np.asarray(A).tolist(), "translation": np.asarray(b).tolist()}
        R2 = np.array([Ew[n][0] for n in order])
        C2 = np.array([Ew[n][1] for n in order])
        if tp["teleports"] or tp["rot_jumps"]:
            ctx.log(f"참고: 바깥 자세에 순간이동 {tp['teleports']}곳·회전 튐 {tp['rot_jumps']}곳 "
                    + ", ".join(f"{x['a']}->{x['b']}" for x in tp["list"][:3]))

        # 짝 후보 -> matches_importer
        if not mk[CAND_DONE].exists():
            t0 = time.time()
            yaw = np.array([anchored.R_yaw(r) for r in R2])
            pairs = [(i, j) for i, j in anchored.select_pairs(C2, yaw, seq_window=rc.seq_overlap,
                                                                 max_dist_m=rc.anchored_max_dist_m,
                                                                 max_yaw_deg=rc.anchored_max_yaw_deg,
                                                                 max_per_image=rc.anchored_pairs_per_image)
                     if j - i > rc.seq_overlap and order[i] not in unc and order[j] not in unc]
            anchored.write_pairs_file(col / EXT_PAIRS, order, pairs)
            secs["pairs_select"] = round(time.time() - t0, 2)
            ctx.log(f"바깥 자세 짝 후보 {len(pairs)}개 ({EXT_PAIRS})")
            if pairs:
                r = colmap(CMD_MATCHES_IMPORTER, "--database_path", db, OPT_MATCH_LIST, col / EXT_PAIRS,
                           OPT_MATCH_TYPE, "pairs", *MA)
                if not r.ok:
                    return StageResult(False, f"{CMD_MATCHES_IMPORTER} 실패 (코드 {r.code}). 다시 실행하면 이어서 함")
            mk[CAND_DONE].write_text(_ext_cand_tag(rc, ep.fingerprint()), encoding="utf-8")
        st["pairs"] = len(_read_pair_names(col / EXT_PAIRS))

        # 3) 사본 짝 정리 -> 초기 모델 -> 삼각측량 -> 마무리
        dbd = anchored.read_db(db)
        st["focal"] = None if focal is None else round(float(focal), 2)
        work = col / EXT_DIR
        if work.exists():
            move_aside(work)
        work.mkdir(parents=True)
        dbx = col / DB_EXTERNAL
        if dbx.exists():
            move_aside(dbx)
        shutil.copy2(db, dbx)
        fin, n_pri = rc.external_finish, 0
        if fin == "prior_mapper":
            if priors:
                k = float(rc.anchored_prior_sigma_scale)      # 바깥 자세로 이미 동선 근처: 흐름만 막게 느슨히 (anchored 와 같음)
                loose = {**priors, "frames": [{**f, "sigma": [k * float(v) for v in f.get("sigma", [1.0, 1.0, 1.0])]}
                                              for f in priors["frames"]]}
                try:
                    n_pri, _ = database.write_pose_priors(dbx, loose)
                except Exception as e:  # noqa: BLE001
                    ctx.log(f"경고: 위치 제약 쓰기 실패 {e}")
            if not n_pri:
                ctx.log("경고: external_finish prior_mapper 는 동선(priors.json)이 있어야 함 -> ba 로")
                fin = "ba"
        if rc.anchored_verify_rot_deg > 0:
            t0 = time.time()
            K, dist = anchored.camera_K(dbd, focal)
            # 고친(보간)·uncertain 사진은 기준에서 뺌 (drop_unknown False = 그 짝은 남김)
            ref = pair_verify.Reference({n: (R2[k], C2[k]) for k, n in enumerate(order) if n not in unc and n not in fixed},
                                        K, dist,
                                        {"poses": len(order), "source": "external"})
            vst = pair_verify.verify_pairs(dbx, ref, seq_keep=5, rot_tol_deg=rc.anchored_verify_rot_deg, dir_tol_deg=180.0,
                                           drop_unknown=False)
            secs["pair_check"] = round(time.time() - t0, 2)
            st["pair_check"] = vst
            ctx.log(f"짝 정리 (바깥 자세 회전): {vst['pairs']}개 중 {vst['dropped']}개 삭제 (회전 {vst['drop_rot']}, "
                    f"자세 못 구함 {vst['drop_no_pose']})")
        init = anchored.initial_model(dbd, order, R2, C2, np.array([n not in unc for n in order], bool), focal)
        if len(init.images) < 2:
            return StageResult(False, f"바깥 자세 정합: 초기 자세 {len(init.images)}장 (DB 사진 이름과 안 맞음)")
        t0 = time.time()
        fst = self._tri_finish(ctx, colmap, init, dbx, work, fin, n_pri, "바깥 자세 정합", pre_register=bool(unc or fixed),
                              free=unc)
        if isinstance(fst, StageResult):
            return fst
        weak = fst.pop("_weak", set())
        secs["finish"] = round(time.time() - t0, 2)
        # 마무리 뒤 자세 vs 처음 바깥 자세 (기록, 실제 대책은 앞뒤 프레임 재정합 _recover 에서)
        untrusted = set(unc) | set(fixed)
        schemas.write_json(work / EXT_PLAN, {"names": order, "R": R2.tolist(), "C": C2.tolist(),
                                             "untrusted": sorted(untrusted)})
        if rc.external_guard:
            try:
                g = xc.drift_guard(pc.from_model(cmodel.read_model(sparse / "0")), Ew,
                                   trusted=set(order) - untrusted, pos_tol=rc.external_guard_pos_m,
                                   rot_tol=rc.external_guard_rot_deg)
                st["guard_finish"] = {k: g.get(k) for k in ("checked", "core", "dev_pos", "dev_rot", "fit", "skipped",
                                                            "far_abs")}
                if g.get("far_abs"):
                    ctx.log(f"경고: 마무리 뒤 바깥 자세와 전체적으로 {2 * rc.external_guard_pos_m:g} m 넘게 다른 사진 {g['far_abs']}장 "
                            f"({ranges(g['far_abs_names'])}): 긴 덩어리가 통째로 흘렀을 수 있음 (둘레 비교로는 못 잡음, 재방문 보정 뒤 다시 봄)")
                st["guard_finish"].update(flagged=len(g["flagged"]), where=ranges(g["flagged"]), worst=g.get("worst", [])[:5],
                                          weak_flagged=len(set(g["flagged"]) & weak))
                if g["flagged"]:
                    wk = set(g["flagged"]) & weak
                    ctx.log(f"마무리 뒤 바깥 자세와 크게 다른 사진 {len(g['flagged'])}장 ({ranges(g['flagged'])}, 둘레보다 "
                            f"{rc.external_guard_pos_m:g} m·{rc.external_guard_rot_deg:g}° 넘게) -> 앞뒤 프레임 재정합 대상"
                            + (f". 그중 {len(wk)}장은 관측 부족으로 빠졌다가 다시 붙인 사진"
                               + (" (finish_guard: 예측 근처에서만 받았는데도)" if fst.get("final_register") else
                                  " (finish_guard 끔: 마지막 image_registrator 가 바깥 자세 없이)") if wk else ""))
            except Exception as e:  # noqa: BLE001
                ctx.log(f"경고: 마무리 뒤 바깥 자세 비교 실패 ({type(e).__name__}: {e})")
        if unc:
            got = {im.name for im in cmodel.read_model(sparse / "0").images.values()} & unc
            st["uncertain"]["registered"] = len(got)
            ctx.log(f"uncertain {len(unc)}장 중 {len(got)}장이 마무리(image_registrator)에서 붙음 (나머지는 앞뒤 프레임 재정합 대상)")
        st.update({**fst, "finish": fin, "python_seconds": secs})
        schemas.write_json(work / "external.json", st)
        out = {"mapper": "external", "pair_verify": None, "aligned": False, "model": f"{sparse.name}/0"}
        if priors:
            out = self._align(ctx, sparse / "0", priors, "external", out)
        out.update({"external": st, "external_finish": fin, "external_settings": _ext_settings(rc)})
        return out

    def _anchored_pass(self, ctx, colmap, priors: dict, names: list[str], prm, work: Path, dbx: Path, n_pri: int,
                       cross_names: list, keep_cross: set | None, secs: dict) -> dict | StageResult:
        """자세 그래프 -> dbx 사본(제약 sigma 배수, 짝 정리, 반대 방향 짝 중 keep_cross 만 남김) -> 삼각측량 -> 마무리 -> sparse/0.
        돌려줌 {"mapper", "pair_verify", "aligned", "model", "anchored": 통계} 또는 StageResult(False)."""
        p, rc = ctx.paths, ctx.project.cfg.register
        db = p.db
        t0 = time.time()
        try:
            g = anchored.solve_graph(db, priors, names, prm)
        except Exception as e:  # noqa: BLE001
            return StageResult(False, f"동선 고정 정합: 자세 그래프 실패 {e}")
        secs["graph" if keep_cross is None else "graph2"] = round(time.time() - t0, 2)
        gst = g["stats"]
        ctx.log(f"자세 그래프: {gst['used']}/{gst['frames']}장 (연결 {gst['connected']}, 동선에서 먼 것 {gst['dropped_far']}), "
                f"초점 {gst['focal']}, 상대 회전 잔차 중앙 {gst['rotation'].get('rel_res_median_deg')}°, "
                f"동선 표시(멈춤·급회전) {gst['route_flagged']}장")
        if dbx.exists():
            move_aside(dbx)
        shutil.copy2(db, dbx)
        if rc.anchored_finish == "prior_mapper" and n_pri:
            # 그래프·삼각측량으로 이미 동선 근처라 제약은 흐름(drift)만 막으면 됨. 원래 sigma(0.5 m)로 묶으면
            # 직선 복도에서 위치를 동선에 맞추려고 카메라 전체가 복도 축 둘레로 2~3° 기울어짐 (v4, RESULTS.md 3절)
            k = float(rc.anchored_prior_sigma_scale)
            loose = {**priors, "frames": [{**f, "sigma": [k * float(v) for v in f.get("sigma", [1.0, 1.0, 1.0])]}
                                          for f in priors["frames"]]}
            database.write_pose_priors(dbx, loose)
        keep_ids: set = set()
        if cross_names:
            ids = anchored.pair_ids(dbx, cross_names)
            keep_ids = {pid for key, pid in ids.items() if keep_cross and key in keep_cross}
            anchored.delete_pairs(dbx, [pid for pid in ids.values() if pid not in keep_ids])
        vst = None
        if rc.anchored_verify_rot_deg > 0:
            t0 = time.time()
            vst = pair_verify.verify_pairs(dbx, anchored.reference_from_graph(g), seq_keep=prm.seq_graph,
                                           rot_tol_deg=rc.anchored_verify_rot_deg, dir_tol_deg=180.0,
                                           drop_unknown=False, keep_pairs=keep_ids or None)
            secs["pair_check" if keep_cross is None else "pair_check2"] = round(time.time() - t0, 2)
            ctx.log(f"짝 정리: {vst['pairs']}개 중 {vst['dropped']}개 삭제 (회전 {vst['drop_rot']}, 자세 못 구함 {vst['drop_no_pose']})"
                    + (f", 반대 방향 짝 {len(keep_ids)}개 넣음" if keep_ids else ""))
        init = anchored.initial_model(g["dbd"], g["order"], g["R"], g["C"], g["use"], g["focal"])
        if len(init.images) < 2:
            return StageResult(False, f"동선 고정 정합: 초기 자세 {len(init.images)}장")
        fst = self._tri_finish(ctx, colmap, init, dbx, work, rc.anchored_finish, n_pri, "동선 고정 정합")
        if isinstance(fst, StageResult):
            return fst
        fst.pop("_weak", None)
        fin = rc.anchored_finish
        used = CMD_PRIOR_MAPPER if fin == "prior_mapper" else "anchored"
        st = {"graph": gst, "pair_check": vst, **fst, "cross_kept": len(keep_ids)}
        return {"mapper": used, "pair_verify": None, "aligned": False, "model": f"{p.sparse.name}/0", "anchored": st}

    def _tri_finish(self, ctx, colmap, init: cmodel.Model, dbx: Path, work: Path, fin: str, n_pri: int,
                    label: str, pre_register: bool = False, free=()) -> dict | StageResult:
        """점 없는 초기 모델 init -> point_triangulator (자세 고정, dbx 의 짝) -> 관측 anchored_min_obs 미만 사진 빼기
        -> 마무리 fin (prior_mapper | ba | windowed | none) -> sparse/0. anchored·external 이 같이 씀.
        pre_register: BA 전에 image_registrator -> point_triangulator 로 빠진 사진(바깥 자세 uncertain·보간 사진)을 먼저 붙임
        (합성: uncertain 27장을 빼고 바로 BA 하면 그 앞 조각이 한쪽만 이어져 1 m 흘렀음, RESULTS_fix.md).
        finish_guard (ba | windowed | none, 12-04 3차): 빠진 사진은 예측(init 자세를 지금 모델에 맞춘 것, 없으면 앞뒤 보간) 근처
        짝만 남긴 db_<단계>.db 로 붙이고 예측과 먼 것은 뺌 (_guarded_register). BA 전에도 같은 방식으로 먼저 붙여 빈틈을 메우고,
        BA 한 번마다 init 과 덩어리째 크게 달라지면 그 BA 를 안 씀. free: 예측이 없어도 예전처럼 붙일 사진 (external uncertain).
        돌려줌 {"weak_removed", "thin", "windows", "final_register"} 또는 StageResult(False)."""
        from ..colmap import excursion as xc, pose_compare as pc
        from ..colmap.recover import ranges
        p, rc = ctx.paths, ctx.project.cfg.register
        sparse = p.sparse
        gpu_m = [OPT_MAPPER_GPU, "1"] if rc.ba_use_gpu else []
        gpu_b = [OPT_BA_GPU, "1"] if rc.ba_use_gpu else []
        cmodel.write_model(init, work / "init")
        guard = bool(rc.finish_guard) and fin in ("ba", "windowed", "none")
        prior = pc.from_model(init)                        # 처음 자세 (바깥 자세·자세 그래프, 도면 좌표)
        fg: dict | None = {"ba_check": []} if guard else None

        def tri(src: Path, dst: Path, db: Path | None = None) -> bool:
            dst.mkdir(parents=True, exist_ok=True)
            r = colmap(CMD_TRIANGULATOR, "--database_path", db or dbx, "--image_path", p.frames, "--input_path", src,
                       "--output_path", dst, *gpu_m)
            return r.ok and (dst / "images.bin").exists()

        def ba(src: Path, dst: Path) -> bool:
            dst.mkdir(parents=True, exist_ok=True)
            r = colmap(CMD_BA, "--input_path", src, "--output_path", dst, OPT_BA_ITERS, str(rc.anchored_ba_iters), *gpu_b)
            return r.ok and (dst / "images.bin").exists()

        def register_rest(src: Path, dst: Path, reg_name: str = "registered") -> bool:
            reg = work / reg_name
            reg.mkdir(parents=True, exist_ok=True)
            r = colmap(CMD_REGISTRATOR, "--database_path", dbx, "--input_path", src, "--output_path", reg)
            return r.ok and (reg / "images.bin").exists() and tri(reg, dst)

        if not tri(work / "init", work / "tri"):
            return StageResult(False, f"{CMD_TRIANGULATOR} 실패 (초기 자세 {len(init.images)}장)")
        m = cmodel.read_model(work / "tri")
        weak = anchored.weak_images(m, rc.anchored_min_obs)
        m, _ = cmodel.remove_images(m, weak)
        thin = None
        if rc.anchored_max_points_per_image > 0:
            m, thin = anchored.thin_points(m, rc.anchored_max_points_per_image)
        cmodel.write_model(m, work / "kept")
        ctx.log(f"자세 고정 삼각측량: 점 {len(m.points)}개, 관측 {rc.anchored_min_obs} 미만 사진 {len(weak)}장 뺌"
                + (f", 점 줄임 {thin}" if thin else ""))

        # 4) 마무리
        out0 = sparse / "0"
        sparse.mkdir(parents=True, exist_ok=True)
        ok, wst = False, None
        if fin == "prior_mapper":
            if not n_pri:
                return StageResult(False, f"{label}: 위치 제약을 DB 에 못 써서 pose_prior_mapper 마무리 불가")
            out0.mkdir(parents=True, exist_ok=True)
            r = colmap(CMD_PRIOR_MAPPER, "--database_path", dbx, "--image_path", p.frames, "--input_path", work / "kept",
                       "--output_path", out0, *PRIOR_MAPPER_EXTRA, *gpu_m)
            ok = r.ok and (out0 / "images.bin").exists()
        else:
            cur = work / "kept"
            pre_acc: list[str] = []
            if fin in ("ba", "windowed") and (pre_register or guard):
                n0 = len(m.images)
                if guard:                                  # 관측 부족 사진도 예측 근처에서 먼저 (빈틈 = 덩어리 흐름 막기)
                    res = self._guarded_register(ctx, colmap, cur, work / "kept_reg", dbx, work, prior, set(free), "pre",
                                                 tri, label)
                    if isinstance(res, StageResult):
                        return res
                    pre_acc = res.pop("_accepted", [])
                    fg["pre"] = res
                elif not register_rest(cur, work / "kept_reg", "pre_registered"):
                    return StageResult(False, f"{CMD_REGISTRATOR}/{CMD_TRIANGULATOR} 실패 (BA 전 먼저 붙이기)")
                ctx.log(f"BA 전 먼저 붙이기: {n0} -> {cmodel.count_images(work / 'kept_reg')}장")
                cur = work / "kept_reg"
            if fin == "ba":
                lim_pos = rc.external_guard_pos_m
                far_prev = len(xc.chunk_far(pc.from_model(cmodel.read_model(cur)), prior, lim_pos)) if guard else 0
                for k in range(max(1, rc.anchored_ba_rounds)):
                    if not ba(cur, work / f"ba{k}") or not tri(work / f"ba{k}", work / f"ba{k}_tri"):
                        return StageResult(False, f"{CMD_BA}/{CMD_TRIANGULATOR} 실패 ({k + 1}번째)")
                    if guard:                              # BA 한 번마다: 처음 자세와 덩어리째 달라졌으면 그 BA 를 안 씀
                        mk_ = cmodel.read_model(work / f"ba{k}_tri")
                        far = xc.chunk_far(pc.from_model(mk_), prior, lim_pos)
                        lim = far_prev + max(3, int(0.01 * len(mk_.images)))
                        chk = {"round": k + 1, "far": len(far), "before": far_prev, "used": len(far) <= lim}
                        if far:
                            chk["where"] = ranges(far)
                        fg["ba_check"].append(chk)
                        if len(far) > lim:
                            ctx.log(f"경고: BA {k + 1}번째 뒤 처음 자세와 덩어리째 {2 * lim_pos:g} m 넘게 다른 사진 {len(far)}장 "
                                    f"({ranges(far)}, 앞 {far_prev}장) -> 이 BA 결과는 안 씀 ({cur.name} 로 마무리)")
                            break
                        far_prev = len(far)
                    cur = work / f"ba{k}_tri"
            elif fin == "windowed":
                base = cmodel.read_model(cur)
                ordn = sorted(im.name for im in base.images.values())
                res = []
                for w, (win, core) in enumerate(anchored.windows(ordn, rc.anchored_window)):
                    wd = work / "win" / f"{w:03d}"
                    cmodel.write_model(anchored.submodel(base, set(win)), wd / "in")
                    if not ba(wd / "in", wd / "out"):
                        return StageResult(False, f"{CMD_BA} 실패 (창 {w})")
                    res.append((core, cmodel.read_model(wd / "out")))
                merged, wst = anchored.merge_windows(base, res)
                cmodel.write_model(merged, work / "win_merged")
                if not tri(work / "win_merged", work / "win_tri"):
                    return StageResult(False, f"{CMD_TRIANGULATOR} 실패 (창 BA 뒤)")
                cur = work / "win_tri"
            if guard and pre_acc:                          # BA 뒤 다시: 먼저 붙인 사진이 예측에서 벗어났으면 빼고 마지막에 다시
                late = self._finish_recheck(cmodel.read_model(cur), prior, pre_acc, rc)
                fg["pre"]["after_ba_removed"] = len(late)
                if late:
                    mm, _ = cmodel.remove_images(cmodel.read_model(cur), set(late))
                    cmodel.write_model(mm, work / "ba_checked")
                    cur = work / "ba_checked"
                    fg["pre"]["after_ba_where"] = ranges(late)
                    ctx.log(f"BA 뒤 다시 보기: 먼저 붙인 사진 중 {len(late)}장 ({ranges(late)}) 이 예측에서 벗어남 -> 빼고 마지막에 다시")
            if guard:
                res = self._guarded_register(ctx, colmap, cur, out0, dbx, work, prior, set(free), "final", tri, label)
                if isinstance(res, StageResult):
                    return res
                res.pop("_accepted", None)
                fg["final"] = res
                ok = (out0 / "images.bin").exists()
            else:
                ok = register_rest(cur, out0)
        if not ok:
            old = move_aside(sparse)
            return StageResult(False, f"{label} 마무리({fin}) 실패 (중간 결과 {old.name if old else '-'})")
        return {"weak_removed": len(weak), "thin": thin, "windows": wst, "final_register": fg, "_weak": set(weak)}

    @staticmethod
    def _finish_preds(model: dict, prior: dict, names: list[str], targets, rc) -> tuple[dict, dict]:
        """마무리 등록 대상의 예측 두 가지: (처음 자세를 지금 모델에 맞춘 것, 앞뒤 정상 사진 보간). recover.predict 꼴."""
        from ..colmap import excursion as xc, recover as rcv
        pp = xc.prior_predict(model, prior, targets)
        ip = rcv.predict(names, model, targets, rc.recover_max_gap, rc.recover_extrap)
        return pp, ip

    @staticmethod
    def _finish_judge(R: np.ndarray, C: np.ndarray, preds: list[dict], rc) -> tuple[str, float, float] | None:
        """붙은 자세가 예측들 중 하나에서 recover_pos_tol_m·recover_rot_tol_deg(+예측에 쓴 회전 절반) 안이면 None (받음).
        아니면 (이유 far | rotation, 가장 가까운 예측과의 위치·회전 차)."""
        from ..colmap import recover as rcv
        best = None
        for pr in preds:
            dp, dr = rcv.pose_error(R, C, pr)
            if dp <= rc.recover_pos_tol_m and dr <= rcv.rot_tol_for(pr, rc.recover_rot_tol_deg):
                return None
            if best is None or dp / rc.recover_pos_tol_m + dr / rc.recover_rot_tol_deg < best[1] / rc.recover_pos_tol_m \
                    + best[2] / rc.recover_rot_tol_deg:
                best = ("far" if dp > rc.recover_pos_tol_m else "rotation", dp, dr)
        return best

    def _finish_recheck(self, m: cmodel.Model, prior: dict, names: list[str], rc) -> list[str]:
        """BA 뒤: names (먼저 붙인 사진) 중 예측(자기들 빼고 다시 구함)에서 벗어난 것."""
        from ..colmap import pose_compare as pc
        mp = pc.from_model(m)
        names = [n for n in names if n in mp]
        rest = {n: v for n, v in mp.items() if n not in set(names)}
        order = pc.order_names(mp)
        pp, ip = self._finish_preds(rest, prior, order, names, rc)
        late = []
        for n in names:
            prs = [x for x in (pp.get(n), ip.get(n)) if x is not None]
            if prs and self._finish_judge(*mp[n], prs, rc) is not None:
                late.append(n)
        return late

    def _guarded_register(self, ctx, colmap, src: Path, dst: Path, dbx: Path, work: Path, prior: dict, free: set,
                          tag: str, tri, label: str) -> dict | StageResult:
        """src 모델에 없는 DB 사진을 예측 근처에서만 붙임 -> dst (마지막 point_triangulator 는 dbx 전체 짝).
        복도 1 external #612~618 원인 추정 (README 9절): 관측 부족으로 빠진 사진을 image_registrator 가 바깥 자세 없이 다시 붙여
        닮은 곳 짝으로 1.3~1.5 m 옆에 붙음. 그래서 (recover 와 같은 방식):
          예측  처음 자세(prior)를 지금 모델에 맞춘 것 (excursion.prior_predict) + 앞뒤 정상 사진 보간 (recover.predict)
          짝    dbx 사본 db_<tag>.db 에서 대상 사진 짝을 앞뒤 recover_window 장 + 예측 recover_near_m 안 사진만 (recover.restrict_db).
                예측이 없으면 짝을 다 지움 (free = external uncertain 은 예전처럼 둠)
          판정  붙은 자세가 예측 하나에서 recover_pos_tol_m·recover_rot_tol_deg(+회전 절반) 안이면 받음, 아니면 모델에서 빼고 짝도 지움
          차례  FINISH_ROUNDS 번: 받은 사진만 점을 만든 뒤(point_triangulator, db_<tag>.db) 다음 차례 (뺀 사진은 점을 못 만듦 =
                다음 등록의 닻이 안 됨. image_registrator 는 한 번 안에서 점을 안 만듦)
        돌려줌 register.json external/anchored .final_register.<tag> (+ "_accepted" 이름 목록) 또는 StageResult(False)."""
        import sqlite3
        from contextlib import closing
        from ..colmap import pose_compare as pc, recover as rcv
        rc = ctx.project.cfg.register
        base = cmodel.read_model(src)
        have = {im.name for im in base.images.values()}
        with closing(sqlite3.connect(str(dbx))) as c:
            order = pc.order_names([r[0] for r in c.execute("SELECT name FROM images")])
        targets = [n for n in order if n not in have]
        st: dict = {"tried": len(targets), "accepted": 0, "rejected": 0, "reasons": {}, "rounds": []}
        if not targets:
            if not tri(src, dst):
                return StageResult(False, f"{CMD_TRIANGULATOR} 실패 ({label} 마무리 {tag})")
            st["_accepted"] = []
            return st
        dbf = work / f"db_{tag}.db"
        shutil.copy2(dbx, dbf)
        cur = src
        accepted: list[str] = []
        how: dict[str, str] = {}
        rejected: dict[str, dict] = {}
        for k in range(FINISH_ROUNDS):
            m0 = cmodel.read_model(cur)
            mp = pc.from_model(m0)
            left = [t for t in targets if t not in how and t not in rejected]
            if not left:
                break
            pp, ip = self._finish_preds(mp, prior, pc.order_names(set(mp) | set(left)), left, rc)
            main = {}
            for t in left:                             # 짝 고르기 기준: 처음 자세 예측, 없으면 보간
                a = pp.get(t)
                if a is not None and ip.get(t) is not None:
                    a = {**a, "turn": ip[t]["turn"]}   # 회전 허용 = 10° + 앞뒤 회전 절반 (recover 와 같게)
                    pp[t] = a
                if a is not None or ip.get(t) is not None:
                    main[t] = a if a is not None else ip[t]
            loose = [t for t in left if t not in main and t in free]
            pst = rcv.restrict_db(dbf, dbx, order, {n: c_ for n, (_, c_) in mp.items()}, main, rc.recover_window,
                                  rc.recover_near_m, keep=loose)
            if k == 0:
                st["pairs"] = {kk: pst[kk] for kk in ("restored", "restored_temporal", "restored_spatial",
                                                      "targets_without_pairs")}
                st["predicted"] = {"prior": sum(1 for t in main if t in pp), "interp": sum(1 for t in main if t not in pp),
                                   "none": len(left) - len(main), "free": len(loose)}
            reg = work / f"{tag}_r{k}"
            if reg.exists():
                move_aside(reg)
            reg.mkdir(parents=True)
            r = colmap(CMD_REGISTRATOR, "--database_path", dbf, "--input_path", cur, "--output_path", reg)
            if not (r.ok and (reg / "images.bin").exists()):
                return StageResult(False, f"{CMD_REGISTRATOR} 실패 ({label} 마무리 {tag} {k + 1}번째, 코드 {r.code})")
            m = cmodel.read_model(reg)
            new = [im for im in m.images.values() if im.name not in mp]
            acc, rej = [], {}
            for im in sorted(new, key=lambda x: x.name):
                n = im.name
                prs = [x for x in (pp.get(n), ip.get(n)) if x is not None]
                if not prs:
                    if n in free:
                        acc.append(n)
                        how[n] = "free"
                    else:
                        rej[n] = {"image": n, "reason": "no_prediction"}
                    continue
                bad = self._finish_judge(im.R.T, im.center, prs, rc)
                if bad is None:
                    acc.append(n)
                    how[n] = "prior" if n in pp else "interp"
                else:
                    rej[n] = {"image": n, "reason": bad[0], "pos": round(bad[1], 3), "rot": round(bad[2], 1)}
            if rej:
                m, _ = cmodel.remove_images(m, set(rej))
                rcv.drop_pairs_of(dbf, set(rej))
                rejected.update(rej)
            accepted += acc
            st["rounds"].append({"registered": len(new), "accepted": len(acc), "rejected": len(rej)})
            if not acc:
                break
            cmodel.write_model(m, work / f"{tag}_r{k}_acc")
            if not tri(work / f"{tag}_r{k}_acc", work / f"{tag}_r{k}_tri", dbf):
                return StageResult(False, f"{CMD_TRIANGULATOR} 실패 ({label} 마무리 {tag} {k + 1}번째)")
            cur = work / f"{tag}_r{k}_tri"
        if not tri(cur, dst):
            return StageResult(False, f"{CMD_TRIANGULATOR} 실패 ({label} 마무리 {tag})")
        left = [t for t in targets if t not in how and t not in rejected]
        reasons = rcv.count_reasons({n: v["reason"] for n, v in rejected.items()})
        st.update(accepted=len(accepted), rejected=len(rejected), reasons=reasons, not_registered=len(left),
                  accepted_how={h: sum(1 for v in how.values() if v == h) for h in ("prior", "interp", "free")},
                  accepted_where=rcv.ranges(accepted), rejected_where=rcv.ranges(rejected),
                  rejected_list=sorted(rejected.values(), key=lambda v: -(v.get("pos") or 0))[:20])
        st["_accepted"] = accepted
        what = "BA 전 먼저 붙이기" if tag == "pre" else "마지막 등록"
        ctx.log(f"{label} {what} (예측 근처만): 대상 {len(targets)}장 -> 받음 {len(accepted)}"
                + (f", 뺌 {len(rejected)} ({rcv.reason_text(reasons)}: {rcv.ranges(rejected)})" if rejected else "")
                + (f", 못 붙음 {len(left)}" if left else "")
                + (" -> 뺀 사진은 앞뒤 프레임 재정합·진단으로" if rejected else ""))
        for v in st["rejected_list"][:5]:
            if v.get("pos") is not None:
                ctx.log(f"  뺌 {v['image']}: 예측과 {v['pos']:.2f} m·{v['rot']:.0f}° ({REASONS_FINISH.get(v['reason'], v['reason'])})")
        return st

    def _anchored_timing(self, ctx, model_dir: Path, priors: dict, names: list[str], cross_names: list,
                         knots_s: list[float] | None = None):
        """5) 동선 시간 검사 (anchored.timing_check). knots_s: 고정점 선 위 거리를 바꿔 검사 (다시 나눈 동선).
        돌려줌 (register.json 에 넣을 dict, 검사 통과한 반대 방향 짝 목록)."""
        p, rc = ctx.paths, ctx.project.cfg.register
        if not p.path_json.exists():
            return {"skipped": "path.json 없음 (고정점 시간을 모름)"}, []
        try:
            from ..pathing import PathModel
            from .prior import section_path
            pm = PathModel(section_path(p)[0])      # priors.json 과 같은 동선 (자동 끝 = 영상 길이)
            if knots_s is not None:
                pm.ss = [float(x) for x in knots_s]
            m = cmodel.read_model(model_dir)
            order, _, T, _ = anchored.route_order(priors, names)
            idx = {nm: k for k, nm in enumerate(order)}
            cp = [(idx[a], idx[b]) for a, b in cross_names if a in idx and b in idx]
            crosses = []
            if cp:
                want = {frozenset(c) for c in cross_names}
                dbd = anchored.read_db(p.db)
                dbd.geoms = {k: v for k, v in dbd.geoms.items()
                             if frozenset((dbd.names.get(k[0]), dbd.names.get(k[1]))) in want}
                cam = next(iter(m.cameras.values()))
                K, dist = pair_verify.camera_to_cv(cam)
                Rw = {im.name: im.R.T for im in m.images.values()}
                crosses = anchored.verify_cross_pairs(dbd, order, Rw, K, dist, cp)
            tc = anchored.timing_check(m, order, T, pm.ts, pm.ss, crosses, warn_frac=rc.anchored_timing_warn)
        except Exception as e:  # noqa: BLE001
            ctx.log(f"경고: 동선 시간 검사 실패 {e}")
            return {"skipped": f"검사 실패: {e}"}, []
        tc["cross_candidates"], tc["cross_verified"] = len(cross_names), len(crosses)
        for q in tc["parts"]:
            q["w"] = round(float(q["w"]), 3)
        ks = [iv["k"] for iv in tc["intervals"]]
        if tc["compared_intervals"] >= 2:
            ns = anchored.retime_knots(pm.ts, pm.ss, ks)
            tc["retime_s"] = [round(x, 3) for x in ns]
            tc["anchor_shift_s"] = anchored.anchor_time_shifts(pm.ts, pm.ss, ns)
        tc["message"] = _timing_message(tc, pm.ts)
        ctx.log(f"동선 시간 검사: 조각 {len(tc['segments'])}개, 반대 방향 짝 {len(crosses)}/{len(cross_names)}개 통과, "
                f"구간 k " + ", ".join(f"{iv['t0']:g}~{iv['t1']:g}s {iv['k'] if iv['k'] is not None else '-'}"
                                      for iv in tc["intervals"]) + f", 차이 {tc['spread']:.1%}")
        return tc, crosses

    def _anchored_retime(self, ctx, colmap, tc: dict, crosses: list, names: list[str], prm, work: Path,
                         cross_names: list, secs: dict) -> dict | None:
        """경고가 난 뒤: 고정점의 선 위 거리를 tc["retime_s"] 로 바꾼 동선 -> priors_retimed.json -> 그래프부터 한 번 더
        (검사 통과한 반대 방향 짝을 넣어 조각을 3D 점으로 이음). 1차 결과는 work/pass1_* 로 옮김. 실패하면 1차로 되돌리고 None."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col, sparse = p.colmap, p.sparse
        from ..pathing import build_priors
        from ..schemas import Anchor, CameraPath
        t0 = time.time()
        from .prior import section_path
        path = section_path(p)[0]                   # priors.json 과 같은 동선 (자동 끝 = 영상 길이)
        anc = sorted(path.anchors, key=lambda a: a.t)
        new = CameraPath([Anchor(a.t, a.point, s) for a, s in zip(anc, tc["retime_s"])], path.stroke,
                         path.camera_height, path.sigma_xy, path.sigma_z)
        fps = float(schemas.read_json(p.frames_done)["fps"])
        pri2, _ = build_priors(new, names, fps)
        schemas.write_json(col / PRIORS_RETIMED, pri2)
        n2 = len(pri2["frames"])                    # db_anchored.db 에는 _anchored_pass 가 씀 (db.db 의 제약은 원래 동선 그대로)
        moved = {}
        for nm, dst in ((p.sparse.name, "pass1_sparse"), (SPARSE_ALIGNED, "pass1_aligned"), (DB_ANCHORED, "pass1_db_anchored.db")):
            if (col / nm).exists():
                (col / nm).rename(work / dst)
                moved[nm] = work / dst
        order = anchored.route_order(pri2, names)[0]
        keep = {frozenset((order[c["i"]], order[c["j"]])) for c in crosses}
        ctx.log(f"동선을 다시 나눔 (고정점 시간 오차 추정 " + ", ".join(f"{s:+.1f}s" for s in tc.get("anchor_shift_s", []))
                + f") -> {PRIORS_RETIMED}, 반대 방향 짝 {len(keep)}개 넣고 그래프부터 다시")
        w2 = work / "retime"
        w2.mkdir(parents=True, exist_ok=True)
        res = self._anchored_pass(ctx, colmap, pri2, names, prm, w2, col / DB_ANCHORED, n2, cross_names, keep, secs)
        if isinstance(res, StageResult):
            ctx.log(f"경고: 다시 나눈 동선으로 정합 실패 ({res.message}) -> 1차 결과를 씀")
            if sparse.exists():
                move_aside(sparse)
            for nm, src in moved.items():
                if (col / nm).exists():
                    move_aside(col / nm)
                src.rename(col / nm)
            return None
        out = self._align(ctx, sparse / "0", pri2, res["mapper"], {**res})
        tc2, _ = self._anchored_timing(ctx, col / out["model"], pri2, names, cross_names, knots_s=tc["retime_s"])
        secs["retime_total"] = round(time.time() - t0, 2)
        out["anchored_timing"] = {**tc, "retimed": True, "priors": PRIORS_RETIMED,
                                  "after": {k: tc2.get(k) for k in ("intervals", "spread", "links", "segments", "warn")}}
        st = res["anchored"]
        out["anchored"] = {"retime": st}
        return out

    def _verify(self, ctx, priors: dict, names: list[str]) -> dict:
        """load_reference + db_verified.db 복사 + verify_pairs. 못 하면 {"skipped": 이유, ...}.
        names: 전체 사진 이름 (시간 순). pass1_stride > 1 이면 1차에 빠진 사진을 보간 (간격 2 x stride 이하)."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col, db = p.colmap, p.db
        dbv = col / DB_VERIFIED
        n_frames = len(names)
        kw = {}
        if rc.pass1_stride > 1:
            kw = {"order": sorted(names), "interp_max_gap": 2 * rc.pass1_stride}
        try:
            ref = pair_verify.load_reference(col / SPARSE_PASS1, priors, max_far_m=rc.verify_max_far_m,
                                             level=rc.gimbal_level, **kw)
        except Exception as e:  # noqa: BLE001
            ctx.log(f"경고: 1차 기준 자세 읽기 실패 {e} -> 1차 결과를 그대로 씀")
            return {"skipped": f"기준 자세 실패: {e}"}
        ri = {k: ref.info[k] for k in ("models", "poses", "far_dropped", "unfit_models", "leveled_deg",
                                       "interpolated", "interp_far_dropped") if k in ref.info}
        if len(ref.poses) < MIN_REF_FRAC * n_frames:
            ctx.log(f"경고: 1차 기준 자세 {len(ref.poses)}/{n_frames}장 (절반 미만) -> 짝 검증 안 하고 1차 결과를 그대로 씀")
            return {"skipped": "기준 자세가 절반 미만", "reference": ri}
        ref_loose = None
        if rc.verify_unknown == "loose":
            try:
                ref_loose = pair_verify.load_reference(col / SPARSE_PASS1, priors, max_far_m=rc.verify_max_far_m,
                                                       level=rc.gimbal_level, order=sorted(names),
                                                       interp_max_gap=max(rc.verify_loose_gap, 2 * rc.pass1_stride))
                ri["loose_poses"] = len(ref_loose.poses)
            except Exception as e:  # noqa: BLE001
                ctx.log(f"경고: 느슨한 기준 자세 실패 {e} -> 기준 없는 짝은 지움")
        shutil.copy2(db, dbv)
        try:
            st = pair_verify.verify_pairs(dbv, ref, seq_keep=rc.verify_seq_keep, rot_tol_deg=rc.verify_rot_tol_deg,
                                          dir_tol_deg=rc.verify_dir_tol_deg,
                                          drop_unknown=rc.verify_unknown != "keep", ref_loose=ref_loose,
                                          prior_pos=pair_verify._prior_map(priors) if rc.verify_unknown == "loose" else None,
                                          unknown_max_m=rc.verify_unknown_max_m,
                                          route_yaw=pair_verify.route_headings(priors) if rc.verify_unknown == "loose" else None)
        except Exception as e:  # noqa: BLE001
            old = move_aside(dbv)
            ctx.log(f"경고: 짝 검증 실패 {e} -> 1차 결과를 그대로 씀 (사본 {old.name if old else '-'})")
            return {"skipped": f"짝 검증 실패: {e}", "reference": ri}
        st["reference"] = ri
        ctx.log(f"짝 검증: 짝 {st['pairs']}개 중 {st['dropped']}개 삭제 (회전 {st['drop_rot']}, 방향 {st['drop_dir']}, "
                f"기준 없음 {st['drop_unknown']}, 자세 못 구함 {st['drop_no_pose']}"
                + (f", 느슨한 기준으로 삭제 {st['drop_loose']}" if "drop_loose" in st else "")
                + f"), 기준 자세 {len(ref.poses)}장"
                + (f" (보간 {ref.info['interpolated']}장)" if ref.info.get("interpolated") else "")
                + (f", 느슨한 기준으로 남김 {st['kept_loose']}" if "kept_loose" in st else "")
                + (f", 기준 없이 동선 {rc.verify_unknown_max_m:g} m 안·진행 방향 맞아 남김 {st['kept_prior']}"
                   f"·멀어 삭제 {st['drop_prior_far']}·방향 달라 삭제 {st['drop_prior_yaw']}" if "kept_prior" in st else "")
                + (f", 기준 없는 짝 {st.get('kept_unknown', 0)}개를 검사 없이 남김" if rc.verify_unknown == "keep" else ""))
        return st

    # ---------------------------------------------------------------- 한 번 정합 (예전 흐름)
    def _map(self, ctx, exe, colmap, db: Path, sparse: Path) -> str | None:
        """정합을 돌리고 쓴 방식 이름을 돌려줌. 실패하면 None."""
        p, rc = ctx.paths, ctx.project.cfg.register
        if p.priors.exists() and rc.use_floorplan_prior:
            try:
                n, missing = database.write_pose_priors(db, schemas.read_json(p.priors))
                ctx.log(f"위치 제약 {n}장 DB 에 씀" + (f", DB 에 없는 사진 {len(missing)}장" if missing else ""))
            except Exception as e:  # noqa: BLE001
                n = 0
                ctx.log(f"경고: 위치 제약 쓰기 실패 {e} -> mapper 로")
            if n:
                r = colmap(CMD_PRIOR_MAPPER, "--database_path", db, "--image_path", p.frames,
                           "--output_path", sparse, *PRIOR_MAPPER_EXTRA)
                if r.ok and _has_models(sparse):
                    return CMD_PRIOR_MAPPER
                old = move_aside(sparse, "prior_failed")
                sparse.mkdir(parents=True, exist_ok=True)
                ctx.log(f"경고: {CMD_PRIOR_MAPPER} 실패 (코드 {r.code}) -> mapper 로 다시. 중간 결과 {old.name if old else '-'}")
        if rc.mapper == "global":
            # GLOMAP 은 초점거리 추정이 필요 (영상 프레임엔 EXIF 없음) -> view_graph_calibrator.
            # DB 를 직접 고치므로 사본에서 (incremental 로 돌아갈 때 원본 DB 를 그대로 씀)
            dbg = db.with_name("db_global.db")
            shutil.copy2(db, dbg)
            r = colmap(CMD_VGC, "--database_path", dbg)
            if r.ok:
                r = colmap(CMD_GLOBAL, "--database_path", dbg, "--image_path", p.frames, "--output_path", sparse)
            if r.ok and _has_models(sparse):
                return CMD_GLOBAL
            old = move_aside(sparse, "global_failed")
            sparse.mkdir(parents=True, exist_ok=True)
            ctx.log(f"경고: global 정합 실패 -> incremental 로 다시. 중간 결과 {old.name if old else '-'}")
        r = colmap(CMD_MAPPER, "--database_path", db, "--image_path", p.frames, "--output_path", sparse)
        if r.ok and _has_models(sparse):
            return CMD_MAPPER
        return None
