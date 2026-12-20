"""2. Registration (owner A). frames/ (+ colmap/priors.json) -> colmap/db.db, colmap/sparse/<n>, data/

Port of the repo's 2_register/register_all.ps1:
  feature_extractor(single_camera=1, camera_model=cfg) -> {sequential|exhaustive}_matcher
  -> mapper (pose_prior_mapper if priors exist, falls back to mapper on failure)
  -> model with the most registered images -> image_undistorter -> data/ (+ data/sparse/0)
Corridor 1 test: global_mapper threw 9 images thousands of units away -> default incremental.

With position priors (priors.json) and register.pair_verify: two-pass registration + pair verification by route poses
(experiments/prior_matching/RESULTS.md sections 4·5. Synthetic corridor: 255/255 images, 0 wrong, 0 teleports):
  1) feature_extractor -> sequential_matcher(seq_overlap neighbors, quadratic_overlap 0, loop_detection 0)
  2) write_pose_priors -> pose_prior_mapper -> colmap/sparse_pass1           (pass1.done)
  3) add candidate pairs to the same db.db: spatial_matcher (exhaustive_matcher if matcher=exhaustive)
     (candidates.done). With register.candidates strata: pairs thinned per distance band by position priors,
     colmap/strata_pairs.txt -> matches_importer (colmap/strata.py. spatial_matcher keeps only the
     max_num_neighbors nearest per image = 4.2.1 controllers/pairing.cc SpatialPairGenerator faiss kNN, cut at
     max_distance -> far pairs are lost in dense videos). Stats colmap/candidates.json
  4) copy db.db -> db_verified.db, delete pairs inconsistent with pass-1 poses in the copy (colmap/pair_verify.py)
     (verify.done = stats JSON)
     Note: matchers are never rerun on the copy (deleted pairs come back: 4.2.1 controllers/feature_matching_utils.cc)
  5) pose_prior_mapper --database_path db_verified.db -> colmap/sparse (mapper on failure).
     With register.pass2_priors false, plain mapper first (pose_prior_mapper on failure; with gimbal_level off the
     up direction is unknown and can't be fitted to the floor plan, so priors first anyway). Plain mapper is 2.6~3x
     faster but folded 2 of 3 seeds in a 3x denser corridor, pose_prior_mapper got 3/3 -> default true
     (experiments/e2e_v4/SPEED.md sections 4·5)
  6) level the largest model and refit to priors -> colmap/sparse_aligned/0
     -> fold check (colmap/fold.py: fraction of images far from priors (far_m scaled to route error), fit residual,
     teleports, rotation difference vs. pass-1 reference poses (minus per-piece yaw offset)) + problem spans
     (image index ranges) to register.json·log.
     If folded, redo 5)~6) with --Mapper.random_seed 1, 2, ... (max register.fold_retries, default auto = 0 for
     pose_prior_mapper). Stops if numbers match the previous attempt. Folded attempts are moved aside to
     sparse_fold<k>_<time>·sparse_aligned_fold<k>_<time>; if all fold, the best attempt is restored.
     register.json pass2_attempts·folded  (mapper.done)
  7) revisit refinement (register.refine_revisits, colmap/revisit.py): re-select far pairs of db.db with the pass-2
     model (same-feature 3D offset < refine_max_offset_m) -> db_refine.db -> repeat point_triangulator +
     bundle_adjuster over refine_schedule px (colmap/refine/) -> similarity transform to original coords
     -> colmap/sparse_refined/0. Not used if revisit-pair epipolar error gets worse. register.json refine
     (refine.done = settings JSON, change redoes refinement only)
  8) re-register from neighbor frames (register.recover_neighbors, colmap/recover.py, floor-plan-coordinate models
     only): unregistered images + images flagged by teleport·rotation jump and inconsistent with neighbors
     -> predict pose from good neighbor frames (slerp·linear, gap <= recover_max_gap on both sides, or within
     recover_extrap with one side) -> in model DB copy db_recover.db, limit target pairs to recover_window neighbors
     + within recover_near_m of the predicted position (from db.db's original pairs) -> image_registrator -> accept
     only within recover_pos_tol_m·recover_rot_tol_deg of the prediction with OK observations·reprojection
     -> point_triangulator (keep points) x recover_rounds -> bundle_adjuster -> original coords -> re-judge
     -> colmap/sparse_recovered/0. register.json recover (recovered·dropped·reasons), recover.done = settings +
     input model fingerprint (change redoes only this) -> image_undistorter
  If reference poses cover under half the images or verification fails, the pass-1 result is used as-is (warning). If
  pass 1 fails, mapper on db.db.
Speed (experiments/e2e_v4/SPEED.md):
  register.pass1_stride N > 1 (default 3, fewer folds than 1 on 3 v4 seeds): pass 1 of 2) on every Nth image only
  (--Mapper.image_list_path colmap/pass1_images.txt).
    In 4), reference poses of skipped images are interpolated from neighbors in the same pass-1 model
    (rotation slerp, center linear, order gap <= 2N only).
  register.pass2_mapper global (experimental: folds badly depending on seed on v4): 5) runs view_graph_calibrator
  -> global_mapper on a db_verified.db copy (db_global.db).
    global_mapper ignores position priors (no CLI option, 4.2.1 sfm/global_mapper.cc ends with Normalize)
    -> arbitrary coordinates, so 6) leveling (gimbal_level) + refit to priors is required. On failure, falls back to
    5)'s incremental order.
Route-anchored registration register.mode: anchored (experimental, experiments/anchored/RESULTS.md,
colmap/anchored.py). Only with position priors:
  1) feature_extractor -> sequential_matcher (same as above)                (matching.done = "anchored")
  2) rotations -> yaw from neighbor pairs only. Pairs within route-position distance anchored_max_dist_m and yaw
     difference anchored_max_yaw_deg
     -> colmap/anchored_pairs.txt -> matches_importer --match_type pairs                    (candidates.done)
  3) pose graph (no points): relative rotation averaging + gimbal level + weak route yaw, travel direction + route
     position -> colmap/anchored/init
     in db.db -> db_anchored.db copy, delete pairs inconsistent with graph rotations (anchored_verify_rot_deg)
  4) point_triangulator (fixed poses) -> remove images with few observations -> finish anchored_finish:
     prior_mapper = pose_prior_mapper --input_path (register remaining images + global BA with position priors,
                    default)
     ba = (bundle_adjuster -> point_triangulator) x anchored_ba_rounds -> image_registrator -> point_triangulator
     windowed = bundle_adjuster per video-order window (similarity fit to window input poses) -> point_triangulator
                -> image_registrator -> ...
     none = image_registrator -> point_triangulator
     finish_guard (ba·windowed·none, 12-04 pass 3): missing images are attached via db_pre.db·db_final.db keeping
     only pairs near the prediction (initial poses fitted to the current model / neighbor interpolation); ones far
     from the prediction are dropped (also before BA). A BA round is discarded if the block moves over 1 m from initial
     poses
     -> colmap/sparse/0 -> leveling·prior fit as in 6) -> sparse_aligned/0
  5) route timing check (anchored_timing_warn > 0, with path.json): in 2) opposite-direction candidates
     (anchored_cross.txt, yaw difference over anchored_max_yaw_deg and lines of sight meet ahead) are also matched
     (excluded from the graph·db_anchored.db). From 3D points of pairs checked with model rotations: scale ratio
     between pieces + per anchor span route distance/model distance -> warn if span k values differ
     (register.json anchored_timing). With anchored_retime, redo 3)~4) once with the route re-split by along-line
     anchor distance (priors_retimed.json) and opposite-direction pairs (pass-1 results in anchored/pass1_*) ->
     image_undistorter  (mapper.done)
External-pose registration register.mode: external (experimental, experiments/lingbot/README.md,
colmap/external_poses.py). Position priors optional:
  0) read external poses (register.external_poses: LingBot-Map 2.0 output folder or poses.json). Fails below
     external_min_frac of images
  1) feature_extractor -> sequential_matcher (same as anchored)              (matching.done = "external")
  2) external poses to floor plan coords: with a route, gimbal level + yaw·scale·translation fitted to the route
     (pair_verify.similarity_to_priors), else level only + external_scale. Same pair candidates as anchored from
     those positions·yaws -> colmap/external_pairs.txt -> matches_importer
                                                                  (candidates.done = settings + pose fingerprint)
  3) in db.db -> db_external.db copy, delete pairs whose rotation differs from external poses by over
     anchored_verify_rot_deg
     -> initial model colmap/external/init (external poses, external focal on DB cameras) -> point_triangulator
     (fixed poses) -> remove images with fewer than anchored_min_obs observations -> finish external_finish
     (ba | prior_mapper | none, same commands as anchored)
     -> colmap/sparse/0 -> with a route, leveling·prior fit sparse_aligned/0 -> floor (scale_cue) -> revisit refinement
     (same as 7))
     -> image_undistorter  (mapper.done, register.json external·external_settings, redone from 3) on change)
  4) register.lingbot_depth (12-05): after undistort, LingBot depth -> per-frame scale (registered points)
     -> model-space points colmap/depth_points.npz + floor·ceiling planes register.json depth_planes
     (depth_cues.py). Record only, failures only warn. merge scale unchanged

Verified versions·sources (2026-11-27)
- COLMAP 4.2.1 (tag 4.2.1, commit bd1fcf6 = same as the user's PC) source github.com/colmap/colmap
  - src/colmap/exe/colmap.cc: commands feature_extractor, sequential_matcher, exhaustive_matcher, spatial_matcher,
    mapper, pose_prior_mapper, image_undistorter, view_graph_calibrator, global_mapper, image_deleter, model_analyzer
  - src/colmap/exe/sfm.cc RunPosePriorMapper: --database_path --image_path --input_path --output_path(required,
    existing folder) --overwrite_priors_covariance --prior_position_std_x/y/z --use_robust_loss_on_prior_position
    --prior_position_loss_scale. use_prior_position is enabled automatically. At the end the model is aligned to
    priors coordinates (controllers/incremental_pipeline.cc AlignReconstructionToPosePriors) -> result is in floor plan
    coords
  - controllers/option_manager.cc AddMapperOptions: --Mapper.image_list_path (PostParse ReadTextFileLines ->
    mapper->image_names; util/file.cc trims line whitespace and skips empty lines). RunPosePriorMapper calls
    AddMapperOptions. controllers/incremental_pipeline.cc CreateDatabaseCacheOptions: reads only image_names images from
    the DB
  - exe/sfm.cc RunGlobalMapper: --database_path --image_path --output_path(required, existing folder) + GlobalMapper.*.
    RunViewGraphCalibrator: --database_path (+ optional options). controllers/global_pipeline.cc: without focal
    length priors it warns to run view_graph_calibrator first
  - controllers/option_manager.cc: --ImageReader.camera_model, --ImageReader.single_camera,
    --SequentialMatching.overlap/quadratic_overlap/loop_detection/vocab_tree_path,
    --SpatialMatching.max_distance/max_num_neighbors/ignore_z (2026-11-28, checked against a 4.2.1 source copy +
    pycolmap 4.2.1 binary strings)
  - exe/feature.cc RunSpatialMatcher: AddSpatialPairingOptions + --database_path. controllers/pairing.cc
    SpatialPairingOptions::Check: max_num_neighbors > 0 (0 does not mean unlimited)
  - exe/image.cc RunImageUndistorter: --image_path --input_path --output_path --output_type {COLMAP,...}
  - pose_priors table schema: comments in colmap/database.py (checked by building a real DB with pycolmap 4.2.1)
- repo 3_train/PROGRESS.md "tool check": the user's PC COLMAP 4.2.1 has ImageReader.*, view_graph_calibrator,
  global_mapper
Constants below not checked with -h on the PC are marked TODO.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
import struct
import time
from pathlib import Path

import numpy as np

from .. import schemas
from ..colmap import anchored, database, fold, model as cmodel, pair_verify, period_repair, revisit, runner, self_join, strata
from ..colmap.runner import move_aside, overlaps
from .base import Stage, StageContext, StageResult, kept_note

# ---- COLMAP command·option names (checked against 4.2.1 source) ----
CMD_FEATURES = "feature_extractor"
CMD_MAPPER = "mapper"
CMD_PRIOR_MAPPER = "pose_prior_mapper"          # checked with -h on PC (COLMAP 4.2.1, 11-29)
CMD_UNDISTORT = "image_undistorter"
CMD_VGC = "view_graph_calibrator"
CMD_GLOBAL = "global_mapper"                    # checked with -h on PC (COLMAP 4.2.1, 11-29)
CMD_SPATIAL = "spatial_matcher"                 # checked with -h on PC (COLMAP 4.2.1, 11-29)
OPT_SINGLE_CAMERA = "--ImageReader.single_camera"
OPT_CAMERA_MODEL = "--ImageReader.camera_model"
OPT_SEQ_OVERLAP = "--SequentialMatching.overlap"
# With the 4.2.1 default quadratic_overlap=1, only images 1, 2, 4, ... 2^(overlap-1) apart are linked instead of all
# overlap neighbors (controllers/pairing.cc SequentialPairGenerator).
# Pairs 64·128·512 apart become fake pairs -> always 0.
OPT_SEQ_QUADRATIC = "--SequentialMatching.quadratic_overlap"
OPT_SEQ_LOOP = "--SequentialMatching.loop_detection"
# Vocabulary tree: with an empty vocab_tree_path, 4.2.1 controllers/pairing.cc downloads the default URI from
# retrieval/resources.h (github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin)
# and caches it in ~/.cache/colmap (util/file.cc). Fails offline -> point register.vocab_tree to a downloaded file; if
# it still fails, retry once with loop_detection 0 (run below).
OPT_SEQ_VOCAB = "--SequentialMatching.vocab_tree_path"
OPT_SPA_MAX_DIST = "--SpatialMatching.max_distance"
OPT_SPA_MAX_NN = "--SpatialMatching.max_num_neighbors"
OPT_SPA_IGNORE_Z = "--SpatialMatching.ignore_z"
# checked with -h on PC (COLMAP 4.2.1, 11-29): --match_list_path, --match_type {pairs,raw,inliers}
CMD_MATCHES_IMPORTER = "matches_importer"
# required. One 'name1 name2' per line (controllers/pairing.cc ReadImagePairsText)
OPT_MATCH_LIST = "--match_list_path"
# {pairs, raw, inliers}. pairs = give pairs only, COLMAP does matching·geometric verification
OPT_MATCH_TYPE = "--match_type"
# checked with -h on PC (COLMAP 4.2.1, 11-29): has --Mapper.fix_existing_frames. Fixed poses (fix_existing_frames) +
# points-only BA
CMD_TRIANGULATOR = "point_triangulator"
# checked with -h on PC (COLMAP 4.2.1, 11-29) (--input_path --output_path + BundleAdjustment*)
CMD_BA = "bundle_adjuster"
# checked with -h on PC (COLMAP 4.2.1, 11-29) (--database_path --input_path --output_path + Mapper.*, no --image_path)
CMD_REGISTRATOR = "image_registrator"
OPT_BA_ITERS = "--BundleAdjustmentCeres.max_num_iterations"   # option_manager.cc AddBundleAdjustmentOptions
# checked with -h on PC (COLMAP 4.2.1, 11-29). Needs a CUDA build (else
# warns and continues on CPU, bundle_adjustment_ceres.cc)
OPT_BA_GPU = "--BundleAdjustmentCeres.use_gpu"
OPT_MAPPER_GPU = "--Mapper.ba_use_gpu"                         # option_manager.cc AddMapperOptions
# Seed for pass-2 retries (folds). 4.2.1 controllers/option_manager.cc AddMapperOptions "Mapper.random_seed" (default -1
# = different each run), AddGlobalMapperOptions "GlobalMapper.random_seed".
# mapper·pose_prior_mapper call AddMapperOptions (exe/sfm.cc)
# checked with -h on PC (COLMAP 4.2.1, 11-29) (mapper·pose_prior_mapper)
OPT_MAPPER_SEED = "--Mapper.random_seed"
OPT_GLOBAL_SEED = "--GlobalMapper.random_seed"   # checked with -h on PC (COLMAP 4.2.1, 11-29)
OPT_MAPPER_IMAGE_LIST = "--Mapper.image_list_path"   # checked with -h on PC (COLMAP 4.2.1, 11-29)
# Revisit refinement (point_triangulator·bundle_adjuster). Exactly the options a team member actually ran with COLMAP 4.2.1
# on the RTX 5070 PC (experiments/real_corridor12/1_refine_poses.py iterate,
# 12-01, corridor 1 6 iterations about 25 min). No other names used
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
# priors.json sigma is written to the DB, so covariance is not overwritten (default is false too, but explicit).
# exe/sfm.cc: bool overwrite_priors_covariance is registered with AddDefaultOption -> a boost program_options bool, so
# accepts 0/1/true/false (same as other bool options like --SiftExtraction.use_gpu 0)
PRIOR_MAPPER_EXTRA = ["--overwrite_priors_covariance", "0"]

# content: matching method ("plain" | "pair_verify"). Method change redoes from matching
MATCH_DONE = "matching.done"
PASS1_DONE = "pass1.done"         # content: fingerprint of the priors.json used in pass 1 (change redoes from matching)
CAND_DONE = "candidates.done"
VERIFY_DONE = "verify.done"       # content: pair verification stats JSON
MAPPER_DONE = "mapper.done"
REFINE_DONE = "refine.done"       # content: revisit refinement settings JSON (change redoes refinement only)
# content: neighbor re-registration settings + input model fingerprint JSON (change redoes only this)
RECOVER_DONE = "recover.done"
INFO = "register.json"      # which mapper was used (diagnose uses it to decide if coords are floor plan coords)
DB_VERIFIED = "db_verified.db"
SPARSE_PASS1 = "sparse_pass1"
SPARSE_ALIGNED = "sparse_aligned"
# estimated floor plan scale: fitted model shifted so the floor is at z = 0 (colmap/scale_cue.py)
SPARSE_FLOOR = "sparse_floor"
DB_GLOBAL = "db_global.db"
PASS1_LIST = "pass1_images.txt"
NO_MODEL_NEXT = 'next: see docs/TROUBLESHOOTING.md, section "Before / during the run"'
ANCH_DIR = "anchored"            # route-anchored registration intermediates (init, tri, kept, ...)
ANCH_PAIRS = "anchored_pairs.txt"
# opposite-direction pairs among them (excluded from graph·pass-1 finish, used for timing check·re-registration)
ANCH_CROSS = "anchored_cross.txt"
# position priors with anchor distances re-split after a timing warning (diagnose compares against it)
PRIORS_RETIMED = "priors_retimed.json"
DB_ANCHORED = "db_anchored.db"
EXT_DIR = "external"                   # external-pose registration intermediates (init, tri, kept, ba*)
EXT_PAIRS = "external_pairs.txt"       # pair candidates chosen from external poses (matches_importer input)
SELF_DIR = "self_pass1"                # register.mode self: sequential-only COLMAP pass whose poses act as external poses
SELF_DONE = "self.done"                # content: pass-1 settings tag (change redoes the self pass)
# in external/: initial external poses (floor plan coords) + untrusted images (for post-finish comparison)
EXT_PLAN = "external_plan.json"
DB_EXTERNAL = "db_external.db"         # db.db copy with pairs inconsistent with external poses deleted
# finish_guard: rounds of register-near-prediction -> triangulate accepted only (images mid-gap)
FINISH_ROUNDS = 3
REASONS_FINISH = {"far": "far from prediction", "rotation": "rotation off prediction", "no_prediction": "no prediction"}
# register.candidates strata: candidate pairs chosen per distance band (matches_importer input)
STRATA_PAIRS = "strata_pairs.txt"
CAND_INFO = "candidates.json"          # candidate pair stats (pairs per strata band, time)
DB_REFINE = "db_refine.db"             # revisit refinement: db.db copy with only pairs re-selected by the pass-2 model
REFINE_DIR = "refine"                  # revisit refinement intermediates it<k>_tri, it<k>_ba
SPARSE_REFINED = "sparse_refined"      # revisit refinement result (pre-refinement model coords)
# neighbor re-registration: model DB copy, target image pairs limited to neighbors·nearby
DB_RECOVER = "db_recover.db"
RECOVER_DIR = "recover"                # neighbor re-registration intermediates in, r<k>_reg, r<k>_tri, ba
SPARSE_RECOVERED = "sparse_recovered"  # neighbor re-registration result (input model coords)
SPARSE_PERIOD_FIX = "sparse_period_fix"  # register.period_repair result (colmap/period_repair.py)
# if reference poses cover less than this fraction of images, skip verification and use pass 1
MIN_REF_FRAC = 0.5
LOW_REG_FIXES = ("Try register.matcher exhaustive (unordered photos), splitting the walk into shorter sections, "
                 "a lower extract.min_diff (more frames), or recapturing slower with more overlap and light; then "
                 "--rerun register (register.min_registered 0 keeps a partial model)")


def colmap_exe(ctx: StageContext) -> str | None:
    return ctx.project.cfg.tools.colmap


MODEL_READ_ERRORS = (FileNotFoundError, OSError, ValueError, EOFError, struct.error)


def best_model(sparse: Path) -> tuple[Path | None, int]:
    """sparse/<n> with the most registered images (counts images.bin directly instead of model_analyzer)."""
    if not sparse.is_dir():
        return None, 0
    found = []
    for d in sorted(p for p in sparse.iterdir() if p.is_dir()):
        try:
            found.append((cmodel.count_images(d), d))
        except MODEL_READ_ERRORS:
            continue
    # largest first (ties: first folder); the header count alone is not trusted: a truncated images.bin (crash or
    # full disk while COLMAP wrote it) is skipped for the next largest
    for n, d in sorted(found, key=lambda t: -t[0]):
        try:
            cmodel.check_images(d)
        except MODEL_READ_ERRORS:
            continue
        return d, n
    return None, 0


def photo_camera_groups(p) -> int:
    """Number of COLMAP cameras register will make for this section's photo folder (frames/done.json camera_of,
    P14-4); 1 for video frames and single-camera photo folders."""
    try:
        done = schemas.read_json(p.frames_done) if p.frames_done.is_file() else {}
    except Exception:  # noqa: BLE001
        return 1
    camera_of = done.get("camera_of")
    return max(1, len(set(camera_of.values()))) if isinstance(camera_of, dict) and camera_of else 1


def multi_camera_message(ncam: int, mode: str) -> str:
    """register.mode external / self (and the poses stage before them) on a photo folder with several cameras."""
    return (f"this photo folder keeps {ncam} cameras/lenses (extract.mixed_cameras), which register.mode {mode} "
            "does not support yet. Use register.mode two_pass, or extract.mixed_cameras: largest")


def split_photo_cameras(p, db, log) -> dict | None:
    """Photo folder with more than one camera/lens kept (frames/done.json camera_of, stages/extract.pick_photos): give
    each group its own COLMAP camera right after feature_extractor (P14-4). Video frames: nothing to do."""
    try:
        done = schemas.read_json(p.frames_done) if p.frames_done.is_file() else {}
    except Exception:  # noqa: BLE001
        return None
    camera_of = done.get("camera_of")
    if not isinstance(camera_of, dict) or len(set(camera_of.values())) < 2:
        # one camera: its EXIF 35 mm focal still sets the prior focal when COLMAP had none (first photo re-saved
        # upright, so its EXIF was lost). Video frames have no camera_focal35: unchanged
        f35 = (done.get("camera_focal35") or [None])[0] if done.get("source") == "images" else None
        if f35:
            try:
                if database.set_prior_focal(Path(db), float(f35)):
                    log(f"prior focal length from EXIF: {float(f35):g} mm (35 mm equiv.)")
            except (sqlite3.Error, TypeError, ValueError) as e:
                log(f"warning: could not set the EXIF focal length ({e})")
        return None
    out = database.split_cameras(Path(db), camera_of, done.get("camera_focal35"))
    cams = done.get("cameras") or []
    desc = ", ".join(f"{cams[g][0]} {cams[g][1]} mm{' (held the other way)' if cams[g][3:] == ['turned'] else ''}: {n}"
                     if g < len(cams) else f"group {g}: {n}"
                     for g, n in sorted(out["images"].items()))
    log(f"{out['cameras']} COLMAP cameras, one per camera/lens ({desc})")
    return out


def registered_cover(sparse: Path, n_used: int, n_frames: int) -> dict:
    """{"images", "frames", "frac", "pieces" (image counts of every model under sparse, largest first), "pieces_10"
    (models with >= 10 images), "split"} for register.json "registered" (P14-1)."""
    pieces = []
    if sparse.is_dir():
        for d in sorted(q for q in sparse.iterdir() if q.is_dir()):
            try:
                pieces.append(int(cmodel.count_images(d)))
            except MODEL_READ_ERRORS:
                continue
    pieces.sort(reverse=True)
    return {"images": int(n_used), "frames": int(n_frames), "frac": round(n_used / n_frames, 4) if n_frames else 0.0,
            "pieces": pieces, "pieces_10": sum(1 for k in pieces if k >= 10),
            # 2+ real models whose images were not brought into the model used (recover / fold can merge them)
            "split": sum(1 for k in pieces if k >= 10) > 1 and n_used < sum(pieces)}


def partly_registered(cover: dict | None, min_frac: float) -> bool:
    """register.json "registered" below min_frac, or split into models; min_frac 0 turns both off."""
    if not cover or not min_frac:
        return False
    return cover.get("frac", 1.0) < min_frac or bool(cover.get("split"))


def _write_text_atomic(path: Path, text: str) -> None:
    """Write via a temp file and replace (a crash leaves the old file or none, never half a file)."""
    from ..fsutil import replace_retry
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    replace_retry(tmp, path)


def _has_models(sparse: Path) -> bool:
    return best_model(sparse)[0] is not None


def _priors_tag(path: Path) -> str:
    """Fingerprint of priors.json. Pass 1, candidate pairs, pair verification and pass 2 all derive from it."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()



def _cand_tag(rc) -> str:
    """Candidate pair settings fingerprint (change -> find candidates again). spatial keeps the old fingerprint."""
    if rc.matcher != "exhaustive" and rc.candidates == "strata":
        return (f"{rc.matcher}|strata|{rc.verify_max_distance}|{rc.strata_near_m}|{rc.strata_band_m}|"
                f"{rc.strata_every}|{rc.seq_overlap}")
    return f"{rc.matcher}|{rc.verify_max_distance}|{rc.verify_max_neighbors}"


def _verify_settings(rc) -> dict:
    """Pair verification settings (also written to verify.done; change -> redo from verification).
    pass1_stride is included only when not 1 (keeps old verify.done fingerprints equal)."""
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
    """Revisit refinement settings (refine.done content). Change -> redo refinement only."""
    return {"max_offset_m": rc.refine_max_offset_m, "epi_keep_px": rc.refine_epi_keep_px,
            "schedule": [float(v) for v in rc.refine_schedule], "seq_keep": rc.verify_seq_keep,
            "ba_use_gpu": rc.ba_use_gpu, "auto_start": rc.refine_auto_start, "start_max_px": rc.refine_start_max_px}


def refine_schedule_for(schedule: list[float], worst_px: float | None, auto: bool = True,
                        start_max: float = 640.0, margin: float = 1.25) -> list[float]:
    """Revisit refinement tolerance list. If auto and the worst group (px) x margin exceeds the first value,
    prepend values starting there (max start_max), halving until just above the first value.
    E.g. [80, 40, ...] + 411 px -> [514, 257, 128, 80, 40, ...]."""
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
    """Neighbor re-registration settings (part of recover.done). Change -> redo re-registration only."""
    d = {k: getattr(rc, k) for k in ("recover_max_gap", "recover_extrap", "recover_pos_tol_m", "recover_rot_tol_deg",
                                     "recover_window", "recover_near_m", "recover_rounds", "ba_use_gpu")}
    if rc.mode in ("external", "self"):        # keep default two_pass recover.done the same as before
        d.update({k: getattr(rc, k) for k in ("external_guard", "external_guard_pos_m", "external_guard_rot_deg")})
    return d


def _model_tag(d: Path) -> str:
    """Model folder fingerprint (images.bin size·mtime). Changes when re-refinement writes a new model to the same
    path."""
    try:
        f = cmodel.find_model(d)[0] / "images.bin"
        st = f.stat()
        return f"{st.st_size}|{st.st_mtime_ns}"
    except (FileNotFoundError, OSError):
        return ""


def _unrecover(info: dict) -> tuple[dict, dict | None]:
    """Strip neighbor re-registration from register.json (model -> pre-re-registration model).
    Returns (new info, stripped recover)."""
    rv = info.get("recover")
    if not rv:
        return info, None
    out = dict(info)
    out.pop("recover", None)
    if rv.get("input"):
        out["model"] = rv["input"]
    return out, rv


def plan_coords(info: dict) -> bool:
    """Whether register.json describes a floor-plan-coordinate model (same test as diagnose.paths_in_plan_coords)."""
    return bool(info.get("aligned")) or info.get("mapper") == CMD_PRIOR_MAPPER


def fold_retries(rc) -> int:
    """Fold retry count. null = auto: 0 if pass 2 is pose_prior_mapper (incremental + priors first), else 1
    (see config.py)."""
    if rc.fold_retries is not None:
        return max(0, int(rc.fold_retries))
    prior_first = rc.pass2_priors or not rc.gimbal_level
    return 0 if (rc.pass2_mapper == "incremental" and prior_first) else 1


def _anch_cand_tag(rc) -> str:
    """Pair candidate settings fingerprint for route-anchored registration (change -> redo db.db matching: the
    pairs are already in the DB)."""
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
    """Route timing check result -> one log line (summary unless warning)."""
    ivs = [iv for iv in tc.get("intervals", []) if iv.get("k") is not None]
    ktxt = ", ".join(f"{iv['t0']:g}~{iv['t1']:g}s {iv['k']:.2f}" for iv in ivs)
    if not tc.get("warn"):
        return f"route timing check ok (span scale spread {tc.get('spread', 0):.0%}" + (f": {ktxt})" if ktxt else ")")
    sh = tc.get("anchor_shift_s") or []
    bad = [(a, t, d) for a, (t, d) in enumerate(zip(knots_t, sh)) if abs(d) >= 0.5]
    if bad:
        who = ", ".join(f"anchor {a + 1} (t={t:g}s -> ~{t + d:.1f}s, {d:+.1f}s)" for a, t, d in bad)
    else:
        lo = min(ivs, key=lambda iv: iv["k"])
        hi = max(ivs, key=lambda iv: iv["k"])
        who = f"anchors around spans {lo['t0']:g}~{lo['t1']:g}s / {hi['t0']:g}~{hi['t1']:g}s"
    return (f"route timing may be wrong: route spacing vs. video travel distance differs up to {tc['spread']:.0%}"
            f" between anchor spans ({ktxt}). suspect: {who}. recheck those anchor times in the video")


def _anch_settings(rc) -> dict:
    """Post-candidate step settings (written to register.json; change -> redo only those steps)."""
    d = {k: getattr(rc, k) for k in ("anchored_verify_rot_deg", "anchored_min_obs", "anchored_finish",
                                     "anchored_prior_sigma_scale", "anchored_ba_rounds", "anchored_ba_iters", "anchored_window",
                                     "anchored_max_points_per_image", "anchored_focal", "ba_use_gpu",
                                     "gimbal_level", "anchored_timing_warn", "anchored_retime")}
    # prior_mapper finish doesn't use finish_guard (old results kept as-is)
    if rc.anchored_finish != "prior_mapper":
        d["finish_guard"] = rc.finish_guard
    return d


def _ext_cand_tag(rc, fp: str) -> str:
    """External-pose pair candidate fingerprint (settings + external pose content). Change -> redo from matching
    (pairs are already in db.db)."""
    return (f"external|{rc.seq_overlap}|{rc.anchored_max_dist_m}|{rc.anchored_max_yaw_deg}|{rc.anchored_pairs_per_image}|"
            f"{rc.gimbal_level}|{rc.external_scale}|{fp}")


def _ext_settings(rc) -> dict:
    """Post-candidate step settings (register.json external_settings; change -> redo from step 3)."""
    d = {k: getattr(rc, k) for k in ("anchored_verify_rot_deg", "anchored_min_obs", "external_finish", "external_clean",
                                     "external_clean_db", "external_clean_long",
                                     "anchored_prior_sigma_scale", "anchored_ba_rounds", "anchored_ba_iters",
                                     "anchored_focal", "ba_use_gpu", "gimbal_level", "external_scale")}
    if rc.external_finish != "prior_mapper":
        d["finish_guard"] = rc.finish_guard
    if rc.mode == "self":                      # the self pass's own settings: a change redoes it and what follows
        d["self"] = _self_tag(rc)
    return d


def _self_tag(rc) -> dict:
    return {"stride": rc.self_stride, "cam_height": rc.route_free_camera_height, "seq_overlap": rc.seq_overlap,
            "mapper_args": list(map(str, rc.mapper_args)), "join": 1, "bridge": rc.self_bridge_pairs}


def external_path(ctx) -> Path:
    """register.external_poses -> path. {section} = section name, relative to the project folder. Default:
    sections/<s>/external if it holds manifest.json·poses.json (placed by the user), else
    sections/<s>/external/lingbot made by the poses stage."""
    v = ctx.project.cfg.register.external_poses
    if not v:
        from .poses import out_dir, user_external
        return user_external(ctx) or out_dir(ctx.paths)
    q = Path(str(v).replace("{section}", ctx.section.name))
    return q if q.is_absolute() else ctx.project.root / q


def _ext_source_files(p: Path) -> list[Path] | None:
    """The external pose files register reads (manifest.json, the npz files, poses.json, or the .json file itself).
    None if the path is missing. OSError passes through."""
    from ..colmap import external_poses as xp
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.name in (xp.LINGBOT_MANIFEST, xp.POSE_JSON) or xp._NPZ_RE.match(f.name))
    return None


def ext_source_id(path: Path) -> str | None:
    """Cheap identity of the external pose files (name, size, mtime of manifest.json, the npz files, poses.json or the
    .json file). Same id = same poses without reading them; a different id only means "read and compare the
    fingerprint". None if the path is missing."""
    p = Path(path)
    try:
        files = _ext_source_files(p)
        if files is None:
            return None
        h = hashlib.sha1(str(p).encode())
        for f in files:
            stt = f.stat()
            h.update(f"{f.name}:{stt.st_size}:{stt.st_mtime_ns}\n".encode())
        return h.hexdigest()
    except OSError:
        return None


_EXT_FP_CACHE: dict[tuple[str, str], str] = {}      # (path, source_id) -> fingerprint (GUI status polls is_done)


def external_changed(ctx) -> str | None:
    """Why a finished register.mode external result no longer matches the external poses it would read now (LingBot
    rerun, a failed --rerun poses then a plain run, register.external_poses folder edited or pointed elsewhere), else
    None. Old register.json without a fingerprint: _backfill_external. Poses unreadable right now count as
    unchanged: the run itself reports unreadable poses."""
    rc = ctx.project.cfg.register
    if rc.mode != "external" or import_spec(ctx):
        return None
    path = ctx.paths.colmap / INFO
    try:
        info = schemas.read_json(path) if path.exists() else {}
    except Exception:  # noqa: BLE001
        return None
    ex = info.get("external") if isinstance(info, dict) else None
    if str(info.get("mode", "")).split("|")[0] != "external" or not isinstance(ex, dict):
        return None
    if not ex.get("fingerprint"):
        return _backfill_external(ctx, path, info, ex)
    src = external_path(ctx)
    sid = ext_source_id(src)
    if sid is None:
        return None
    if sid == ex.get("source_id") and str(src) == ex.get("path"):
        return None
    fp = _EXT_FP_CACHE.get((str(src), sid))
    if fp is None:
        from ..colmap import external_poses as xp
        try:
            fp = xp.read_external(src, frames_dir=ctx.paths.frames).fingerprint()
        except xp.ExternalPoseError:
            return None
        _EXT_FP_CACHE[(str(src), sid)] = fp
    if fp != ex["fingerprint"]:
        return f"external poses changed since register ran ({src})"
    return None


def _backfill_external(ctx, path: Path, info: dict, ex: dict) -> str | None:
    """register.json from 0.2.0 has no external.fingerprint (upgrade review 12-20: it counted as unchanged forever).
    Pose files all older than register.json: the poses it was built from -> record their fingerprint now (register.json
    keeps its modification time) and treat as unchanged. Any newer: changed (register runs again)."""
    src = external_path(ctx)
    try:
        files = _ext_source_files(src)
        if not files:
            return None                               # missing poses: the run itself reports them
        done_ns = path.stat().st_mtime_ns
        newer = [f.name for f in files if f.stat().st_mtime_ns > done_ns]
    except OSError:
        return None
    if newer:
        return (f"external poses changed since register ran ({src}: {', '.join(newer[:3])}"
                f"{' …' if len(newer) > 3 else ''} newer than register.json, which an older version wrote without "
                "a pose fingerprint)")
    from ..colmap import external_poses as xp
    try:
        fp = xp.read_external(src, frames_dir=ctx.paths.frames).fingerprint()
    except xp.ExternalPoseError:
        return None
    sid = ext_source_id(src)
    ex.update({"fingerprint": fp, "source_id": sid, "fingerprint_backfilled": True})
    ex.setdefault("path", str(src))
    try:
        stt = path.stat()
        schemas.write_json(path, info)
        os.utime(path, ns=(stt.st_atime_ns, stt.st_mtime_ns))   # later stages compare times with register.json
    except OSError:
        pass
    if sid:
        _EXT_FP_CACHE[(str(src), sid)] = fp
    return None


def _pass1_tag(path: Path, rc) -> str:
    """pass1.done content: priors.json fingerprint (+ pass-1 settings unless default -> same as old pass1.done)."""
    t = _priors_tag(path)
    return t if rc.pass1_stride == 1 else f"{t}|stride={rc.pass1_stride}"


def pass1_image_list(names: list[str], stride: int) -> list[str]:
    """Pass-1 images (every stride-th in name order + the last one). All if stride is 1."""
    names = sorted(names)
    if stride <= 1 or not names:
        return names
    out = names[::stride]
    if out[-1] != names[-1]:
        out.append(names[-1])
    return out

def import_spec(ctx) -> str | None:
    """sections[].import_model (old registration import, colmap/import_model.py). None if unset."""
    sec = ctx.section
    v = getattr(sec, "import_model", None) if sec is not None else None
    return str(v) if v and str(v).strip() else None


def route_free(ctx) -> str | None:
    """Whether the section proceeds without a route: "import" (old registration import) | "external" (mode
    external without route checkpoints) | None.
    The GUI asks "which room is this video?" instead of route drawing, and prior is skipped."""
    if import_spec(ctx):
        return "import"
    if ctx.project.cfg.register.mode in ("external", "self"):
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

    def stale_settings(self, ctx: StageContext) -> str | None:
        """register.json vs current extract/match/mapper args, matcher, camera model, pass-2 mapper (P13-4)."""
        path = ctx.paths.colmap / INFO
        if not ctx.paths.data_model.exists() or not path.exists():
            return None
        try:
            info = schemas.read_json(path) or {}
        except Exception:  # noqa: BLE001
            return None
        rc = ctx.project.cfg.register
        mode = str(info.get("mode", ""))
        if mode.split("|")[0] in ("import", ""):
            return None
        diff = []
        feat = json.dumps([list(map(str, rc.extract_args)), list(map(str, rc.match_args))], ensure_ascii=False) \
            if rc.extract_args or rc.match_args else None
        had = mode.split("|feat=", 1)[1].split("|map=", 1)[0] if "|feat=" in mode else None
        if feat != had:
            diff.append("extract_args/match_args")
        if "mapper_args" in info:
            had_ma = info["mapper_args"]
        elif "|map=" in mode:
            try:
                had_ma = json.loads(mode.split("|map=", 1)[1])
            except ValueError:
                had_ma = None
        else:
            had_ma = []
        if had_ma is not None and had_ma != list(map(str, rc.mapper_args)):
            diff.append("mapper_args")
        for k in ("matcher", "camera_model", "pass2_mapper"):
            if k in info and info[k] != getattr(rc, k, info[k]):
                diff.append(k)
        # register.mode: anchored may fall back to the default flow (no priors, several lenses), so only a change
        # between the pose-source modes and the rest counts
        base = mode.split("|")[0]
        if (rc.mode in ("external", "self") and base != rc.mode) or (
                rc.mode not in ("external", "self") and base in ("external", "self")) or (
                rc.mode == "two_pass" and base == "anchored"):
            diff.append("mode")
        out = ", ".join(f"register.{d}" for d in diff)
        why = external_changed(ctx)
        return ", ".join(x for x in (out, why) if x) or None

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.data_model]

    def is_done(self, ctx: StageContext) -> bool:
        """Also not done when the external poses it was built from changed (external_changed): later stages would
        otherwise keep training on the old poses. On --rerun run_all moves the old result aside itself."""
        if not super().is_done(ctx):
            return False
        if getattr(ctx, "rerun", False):
            return True
        why = external_changed(ctx)
        if why:
            ctx.log(f"note: {why} -> register runs again (old results are moved aside, not deleted)")
            return False
        return True

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        # Moving colmap/ whole would take priors.json too, so register outputs
        # only. Done markers are removed by run if db is missing
        p = ctx.paths
        c = p.colmap
        return [p.db, p.sparse, p.data, c / INFO, c / SPARSE_PASS1, c / DB_VERIFIED, c / SPARSE_ALIGNED,
                c / DB_GLOBAL, c / PASS1_LIST, c / ANCH_DIR, c / ANCH_PAIRS, c / DB_ANCHORED, c / STRATA_PAIRS,
                c / CAND_INFO, c / DB_REFINE, c / REFINE_DIR, c / SPARSE_REFINED, c / EXT_DIR, c / EXT_PAIRS,
                c / DB_EXTERNAL, c / DB_RECOVER, c / RECOVER_DIR, c / SPARSE_RECOVERED, c / SELF_DIR,
                c / "depth_points.npz", c / "depth_planes.json"]

    def verify_mode(self, ctx: StageContext) -> bool:
        rc, p = ctx.project.cfg.register, ctx.paths
        return bool(rc.pair_verify and rc.use_floorplan_prior and p.priors.exists() and _read_priors(p.priors))

    def anchored_mode(self, ctx: StageContext) -> bool:
        rc, p = ctx.project.cfg.register, ctx.paths
        # anchored undistorts and estimates the focal with one camera (anchored.read_db cams[0]): off for photo
        # folders that get one camera per lens (P14-4 review; pair_verify handles each image's camera since 4825de7)
        return bool(rc.mode == "anchored" and rc.use_floorplan_prior and p.priors.exists() and _read_priors(p.priors)
                    and photo_camera_groups(p) < 2)

    def run(self, ctx: StageContext) -> StageResult:
        if import_spec(ctx):
            return self._run_import(ctx)
        p = ctx.paths
        exe = colmap_exe(ctx)
        if not exe or not Path(exe).exists():
            return StageResult(False, f"COLMAP not found: {exe} (project.yaml tools.colmap)")
        if not p.frames_done.exists():
            return StageResult(False, "frames/done.json missing (run extract first)")
        frames = sorted(p.frames.glob("f_*.jpg"))
        if not frames:
            return StageResult(False, "no images in frames/")
        rc = ctx.project.cfg.register
        MA = [str(a) for a in rc.match_args]
        col, db, sparse, data = p.colmap, p.db, p.sparse, p.data
        col.mkdir(parents=True, exist_ok=True)
        tool_log = ctx.project.logs / f"{ctx.section.name}_register_colmap.log"
        anch = self.anchored_mode(ctx)
        ncam = photo_camera_groups(p)
        if ncam > 1 and rc.mode == "anchored" and rc.use_floorplan_prior and p.priors.exists():
            ctx.log(f"warning: {ncam} cameras/lenses in this photo folder: anchored mode assumes one camera "
                    "-> default flow")
        elif rc.mode == "anchored" and not anch:
            ctx.log("warning: register.mode anchored needs position priors (priors.json) -> default flow")
        selfm = rc.mode == "self"                 # P14-1: own sequential-only pass as external poses (no plan needed)
        ext = rc.mode in ("external", "self")
        if ext and ncam > 1:                      # anchored already falls back to the default flow above
            # the external flows build one shared camera (read_db) and would hand COLMAP images whose camera is
            # missing: stop with the way out instead
            return StageResult(False, multi_camera_message(ncam, rc.mode))
        ext_poses = None
        if ext and not selfm:                     # read before hours of features·matching
            from ..colmap import external_poses as xp
            src = external_path(ctx)
            try:
                ext_poses = xp.read_external(src, frames_dir=p.frames)
            except xp.ExternalPoseError as e:
                return StageResult(False, f"cannot read external poses (register.external_poses): {e}")
            have = sum(1 for f in frames if f.name in ext_poses.c2w)
            if have < rc.external_min_frac * len(frames):
                return StageResult(False, f"external poses for {have}/{len(frames)} images ({src}). check frames folder "
                                          f"and image names match (external_min_frac {rc.external_min_frac})")
            ctx.log(f"external poses {ext_poses.source}: {have}/{len(frames)} images ({src})"
                    + ((" — LingBot-Map 1.0, Apache-2.0" if ext_poses.info.get("lingbot_version") == 1 else
                        " — LingBot-Map 2.0 is CC BY-NC 4.0 (non-commercial)") if ext_poses.source == "lingbot" else ""))
            for note in xp.pose_notes(ext_poses):
                ctx.log(note)
        verify = self.verify_mode(ctx) and not anch and not ext
        mode = "self" if selfm else "external" if ext else "anchored" if anch else "pair_verify" if verify else "plain"
        if rc.extract_args or rc.match_args:      # feature·matching options changed -> redo from matching
            mode += "|feat=" + json.dumps([list(map(str, rc.extract_args)), list(map(str, rc.match_args))],
                                          ensure_ascii=False)
        if rc.mapper_args and not verify:         # plain path: mapper options changed -> redo mapping (pair_verify: pass-2 tag)
            mode += "|map=" + json.dumps(list(map(str, rc.mapper_args)), ensure_ascii=False)

        def colmap(*args) -> runner.ToolResult:
            ctx.log(f"COLMAP {args[0]}")
            return runner.run([exe, *args], log_file=tool_log)

        mk = {n: col / n for n in (MATCH_DONE, PASS1_DONE, CAND_DONE, VERIFY_DONE, MAPPER_DONE, REFINE_DONE,
                                   RECOVER_DONE, SELF_DONE)}
        match_done, mapper_done = mk[MATCH_DONE], mk[MAPPER_DONE]
        pass1_dir, dbv, aligned_dir = col / SPARSE_PASS1, col / DB_VERIFIED, col / SPARSE_ALIGNED
        # On --rerun, don't resume (an earlier stage may have rerun and changed images·priors.
        # finished results were moved to _prev_ by run_all; unfinished intermediates are moved aside below)
        if ctx.rerun and any(f.exists() for f in mk.values()):
            ctx.log("--rerun: not resuming unfinished previous run, starting over")
            for f in mk.values():
                f.unlink(missing_ok=True)
        # If priors.json changed after pass 1, pass-1 poses·candidate
        # pairs·DB priors are all stale -> redo from matching
        if verify and mk[PASS1_DONE].exists():
            tag = mk[PASS1_DONE].read_text(encoding="utf-8").strip()
            if tag and tag.split("|")[0] != _priors_tag(p.priors):
                ctx.log("priors.json changed after pass 1 -> redo from matching")
                match_done.unlink(missing_ok=True)
            elif tag and tag != _pass1_tag(p.priors, rc) and not mapper_done.exists():
                # Pass 1 must run on db.db with neighbor pairs only. If
                # candidates were already added, redo from matching
                if mk[CAND_DONE].exists():
                    ctx.log(f"pass-1 settings changed (pass1_stride {rc.pass1_stride}), candidates in db -> redo from matching")
                    match_done.unlink(missing_ok=True)
                else:
                    ctx.log(f"pass-1 settings changed (pass1_stride {rc.pass1_stride}) -> redo from pass 1")
                    mk[PASS1_DONE].unlink()
        if anch and mk[CAND_DONE].exists() and mk[CAND_DONE].read_text(encoding="utf-8").strip() != _anch_cand_tag(rc):
            ctx.log("route pair candidate settings changed -> redo from matching (pairs already in db.db)")
            match_done.unlink(missing_ok=True)
        if ext and ext_poses is not None and mk[CAND_DONE].exists() and \
                mk[CAND_DONE].read_text(encoding="utf-8").strip() != _ext_cand_tag(rc, ext_poses.fingerprint()):
            ctx.log("external poses or pair candidate settings changed -> redo from matching (pairs already in db.db)")
            match_done.unlink(missing_ok=True)
        # Candidate·verification settings changed -> redo from that step (finished register skipped via mapper.done)
        if verify and not mapper_done.exists():
            if mk[CAND_DONE].exists() and mk[CAND_DONE].read_text(encoding="utf-8").strip() not in (
                    "", _cand_tag(rc)):
                ctx.log("candidate pair settings changed -> redo from candidates (db.db from matching)")
                match_done.unlink(missing_ok=True)
            if mk[VERIFY_DONE].exists():
                try:
                    old_set = json.loads(mk[VERIFY_DONE].read_text(encoding="utf-8")).get("settings")
                except ValueError:
                    old_set = None
                if old_set is not None and old_set != _verify_settings(rc):
                    ctx.log("pair verification settings changed -> redo from verification")
                    mk[VERIFY_DONE].unlink()
        # Done marker cleanup: if an earlier step isn't done, later markers are invalid
        if match_done.exists() and match_done.read_text(encoding="utf-8").strip() not in (
                (mode,) if (verify or anch or ext) else ("", mode)):
            ctx.log(f"matching method changed (-> {mode}) -> redo from matching")
            match_done.unlink()
        if not db.exists():
            match_done.unlink(missing_ok=True)
        if not match_done.exists():
            for f in mk.values():
                f.unlink(missing_ok=True)
        # pair_verify intermediate steps: if an earlier step isn't done, later markers are invalid
        steps = [MATCH_DONE, CAND_DONE] if (anch or ext) else [MATCH_DONE, PASS1_DONE, CAND_DONE, VERIFY_DONE]
        for a, b in zip(steps, steps[1:]):
            if not mk[a].exists():
                mk[b].unlink(missing_ok=True)
        # mapper.done only if register.json says it finished the same way (mapper-only after pass-1 failure also counts)
        info_path = col / INFO
        if mapper_done.exists() and not (info_path.exists()
                                         and schemas.read_json(info_path).get("mode", "plain") == mode):
            mapper_done.unlink()
        # pass-2 method changed -> redo from pass 2 (pass 1·candidates·verification kept)
        if verify and mapper_done.exists() and \
                schemas.read_json(info_path).get("pass2_mapper", "incremental") != rc.pass2_mapper:
            ctx.log(f"pass-2 mapper changed (-> {rc.pass2_mapper}) -> redo from pass 2")
            mapper_done.unlink()
        # pass-2 prior use changed -> redo from pass 2 (old
        # register.json without pass2_priors = pose_prior_mapper = true)
        if verify and mapper_done.exists() and \
                bool(schemas.read_json(info_path).get("pass2_priors", True)) != bool(rc.pass2_priors):
            ctx.log(f"pass-2 prior use changed (pass2_priors -> {rc.pass2_priors}) -> redo from pass 2")
            mapper_done.unlink()
        # register.mapper_args changed -> redo from pass 2 (old register.json without the key = none)
        if verify and mapper_done.exists() and                 schemas.read_json(info_path).get("mapper_args", []) != list(map(str, rc.mapper_args)):
            ctx.log("register.mapper_args changed -> redo from pass 2")
            mapper_done.unlink()
        if anch and mapper_done.exists() and schemas.read_json(info_path).get("anchored_settings") != _anch_settings(rc):
            ctx.log("route-anchored settings changed -> redo from pose graph (matching kept)")
            mapper_done.unlink()
        if ext and mapper_done.exists() and schemas.read_json(info_path).get("external_settings") != _ext_settings(rc):
            ctx.log("external-pose settings changed -> redo from initial model (matching kept)")
            mapper_done.unlink()
        if not mapper_done.exists():
            mk[REFINE_DONE].unlink(missing_ok=True)
            mk[RECOVER_DONE].unlink(missing_ok=True)
        # Results left without done markers = interrupted run -> move aside (never delete)
        if db.exists() and not match_done.exists():
            ctx.log(f"unfinished db.db -> {move_aside(db).name}")
        if verify and pass1_dir.exists() and not mk[PASS1_DONE].exists():
            ctx.log(f"unfinished {SPARSE_PASS1} -> {move_aside(pass1_dir).name}")
        if verify and dbv.exists() and not mk[VERIFY_DONE].exists():
            ctx.log(f"unfinished {DB_VERIFIED} -> {move_aside(dbv).name}")
        if verify and (col / DB_GLOBAL).exists() and not mapper_done.exists():
            ctx.log(f"unfinished {DB_GLOBAL} -> {move_aside(col / DB_GLOBAL).name}")
        for nm in (ANCH_DIR, DB_ANCHORED, PRIORS_RETIMED):
            if anch and (col / nm).exists() and not mapper_done.exists():
                ctx.log(f"unfinished {nm} -> {move_aside(col / nm).name}")
        for nm in (EXT_DIR, DB_EXTERNAL):
            if ext and (col / nm).exists() and not mapper_done.exists():
                ctx.log(f"unfinished {nm} -> {move_aside(col / nm).name}")
        if sparse.exists() and not mapper_done.exists():
            ctx.log(f"unfinished sparse -> {move_aside(sparse).name}")
        if aligned_dir.exists() and not mapper_done.exists():
            ctx.log(f"unfinished {SPARSE_ALIGNED} -> {move_aside(aligned_dir).name}")
        if (col / SPARSE_FLOOR).exists() and not mapper_done.exists():
            ctx.log(f"unfinished {SPARSE_FLOOR} -> {move_aside(col / SPARSE_FLOOR).name}")
        for nm in (REFINE_DIR, DB_REFINE, SPARSE_REFINED):
            if (col / nm).exists() and not mk[REFINE_DONE].exists():
                ctx.log(f"unfinished {nm} -> {move_aside(col / nm).name}")
        for nm in (RECOVER_DIR, DB_RECOVER, SPARSE_RECOVERED):
            if (col / nm).exists() and not mk[RECOVER_DONE].exists():
                ctx.log(f"unfinished {nm} -> {move_aside(col / nm).name}")
        if data.exists():
            ctx.log(f"unfinished data -> {move_aside(data).name}")

        def fail(msg: str) -> StageResult:
            return StageResult(False, f"{msg} (COLMAP output: {tool_log})")

        # 1) features + matching (pair_verify: sequential only, for pass 1)
        if not match_done.exists():
            # several cameras/lenses or photos held both ways: one camera per image (COLMAP skips images whose size
            # differs from a shared camera), folded into one camera per group by split_photo_cameras
            single = "0" if ncam > 1 else "1"
            r = colmap(CMD_FEATURES, "--database_path", db, "--image_path", p.frames,
                       OPT_SINGLE_CAMERA, single, OPT_CAMERA_MODEL, rc.camera_model, *map(str, rc.extract_args))
            if not r.ok:
                move_aside(db)
                return fail(f"{CMD_FEATURES} failed (code {r.code})")
            split_photo_cameras(p, db, ctx.log)
            matcher = "sequential" if (verify or anch or ext) else rc.matcher
            loop = matcher == "sequential" and rc.loop_detection and not (verify or anch or ext)

            def seq_args(lp: bool) -> list:
                # option names: COLMAP 4.2.1 controllers/option_manager.cc
                a = [OPT_SEQ_OVERLAP, str(rc.seq_overlap), OPT_SEQ_QUADRATIC, "0", OPT_SEQ_LOOP, "1" if lp else "0"]
                if lp and rc.vocab_tree:
                    a += [OPT_SEQ_VOCAB, rc.vocab_tree]
                return a
            margs = ["--database_path", db] + (seq_args(loop) if matcher == "sequential" else []) + MA
            r = colmap(f"{matcher}_matcher", *margs)
            if not r.ok and loop:
                # vocabulary tree download failed (offline) etc. -> retry without
                # loop detection. Matching appends to the DB, so just rerun
                ctx.log(f"warning: loop_detection matching failed (code {r.code}) -> retry with loop_detection 0 "
                        "(set project.yaml register.vocab_tree to a downloaded vocab tree for loop detection)")
                r = colmap(f"{matcher}_matcher", "--database_path", db, *seq_args(False), *MA)
            if not r.ok:
                move_aside(db)
                return fail(f"{matcher}_matcher failed (code {r.code})")
            match_done.write_text(mode, encoding="utf-8")
            ctx.log("matching done")

        if selfm and not mapper_done.exists():
            ext_poses = self._self_poses(ctx, colmap, mk, frames)
            if isinstance(ext_poses, StageResult):
                return fail(ext_poses.message)
            if mk[CAND_DONE].exists() and \
                    mk[CAND_DONE].read_text(encoding="utf-8").strip() != _ext_cand_tag(rc, ext_poses.fingerprint()):
                # candidate pairs from older self poses are already in db.db: harmless extra pairs (the copy is
                # cleaned against the new poses), so only the candidate step reruns
                mk[CAND_DONE].unlink()

        # 2) registration
        info: dict = {}
        fresh = not mapper_done.exists()          # mapped in this run (a finished registration is not re-judged)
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
                    return fail(f"COLMAP could not build a model{kept_note(old)}. {NO_MODEL_NEXT}")
                info = {"mapper": used, "pair_verify": None, "aligned": False}
            info = self._floor_scale(ctx, info)
            info = {"version": schemas.VERSION, **info, "matcher": rc.matcher, "camera_model": rc.camera_model,
                    "mode": mode}
            mapper_done.touch()
            schemas.write_json(col / INFO, info)
        # Neighbor re-registration runs on the post-refinement model: revert to the pre-re-registration model before
        # the refinement decision, decide again after refinement
        info, rec_old = _unrecover(info)
        info = self._refine_step(ctx, colmap, info, mk, verify or ext)
        info = self._recover_step(ctx, colmap, info, mk, rec_old)
        used = info.get("mapper")

        # 3) model to use -> undistort
        if info.get("model"):
            best = col / info["model"]
            try:
                n = cmodel.count_images(best)
            except MODEL_READ_ERRORS:
                return fail(f"no model in {info['model']}")
        else:
            best, n = best_model(sparse)
        if best is None:
            return fail("no model in sparse")
        ctx.log(f"model: {best.relative_to(col)} ({n} / {len(frames)} images), mapper {used}"
                + (", fitted directly to priors" if info.get("aligned") else ""))
        if ctx.project.cfg.register.period_repair:
            best = self._period_repair_step(ctx, colmap, info, best)
        else:
            info.pop("period_repair", None)    # an earlier run's record would point diagnose at a model data/ is not from
        cover = registered_cover(sparse, n, len(frames))
        info["registered"] = cover            # later writers of register.json (lingbot_depth) start from info
        try:
            reg_info = schemas.read_json(col / INFO) if (col / INFO).exists() else {}
            if "period_repair" not in info:
                reg_info.pop("period_repair", None)
            schemas.write_json(col / INFO, {**reg_info, "registered": cover})
        except Exception:  # noqa: BLE001
            pass
        low = None
        min_reg = float(getattr(ctx.project.cfg.register, "min_registered", 0) or 0)
        if fresh and min_reg and cover["frac"] < min_reg:
            mapper_done.unlink(missing_ok=True)   # next run maps again (this sparse/ is moved aside then)
            return fail(f"only {n}/{len(frames)} images ({cover['frac']:.0%}) registered, under "
                        f"register.min_registered {min_reg:g}; models: {cover['pieces'][:5]}. " + LOW_REG_FIXES)
        if partly_registered(cover, ctx.project.cfg.register.min_registered_frac):
            low = f"only {n}/{len(frames)} images ({cover['frac']:.0%}) registered"
            ctx.log(f"warning: only {n}/{len(frames)} images ({cover['frac']:.0%}) are in the model used; "
                    f"models: {cover['pieces'][:5]}. The result covers part of the section. Try register.matcher "
                    "exhaustive (unordered photos), more overlap or splitting into sections, then --rerun register")
        r = colmap(CMD_UNDISTORT, "--image_path", p.frames, "--input_path", best,
                   "--output_path", data, "--output_type", "COLMAP")
        dsp = data / "sparse"
        if not r.ok or not any((dsp / f"images.{e}").exists() for e in ("bin", "txt")):
            old = move_aside(data)
            return fail(f"{CMD_UNDISTORT} exited with code {r.code}{kept_note(old)}")
        # image_undistorter writes the model directly under data/sparse/ -> move to data/sparse/0/ where trainers look
        tmp = data / "sparse_0_tmp"
        tmp.mkdir()
        for f in [f for f in dsp.iterdir() if f.is_file()]:
            shutil.move(str(f), str(tmp / f.name))
        tmp.rename(p.data_model)
        info = self._depth_step(ctx, info, best, ext_poses)
        pv = info.get("pair_verify") or {}
        extra = f", pair verification removed {pv['dropped']}" if "dropped" in pv else ""
        rf = info.get("refine") or {}
        if rf.get("applied"):
            extra += (f", revisit refinement {rf['before'].get('median_px')} -> {rf['after'].get('median_px')} px"
                      if rf.get("before", {}).get("pairs") else ", revisit refinement")
        rv = info.get("recover") or {}
        if rv.get("applied"):
            extra += f", recovered {rv.get('recovered', 0)} from neighbor frames"
        dpl = info.get("depth_planes") or {}
        if dpl.get("ceiling_height_model"):
            extra += f", depth ceiling height {dpl['ceiling_height_model']:.2f}"
        return StageResult(True, f"{n}/{len(frames)} images registered ({used}{extra})"
                           + (f". warning: {low}, the result covers part of the section" if low else ""),
                           [p.data_model])

    def _run_import(self, ctx) -> StageResult:
        """Old registration import (sections[].import_model): build data/ without re-registering. register.json mode
        import. Not floor plan coords (aligned false) -> walls·snap skipped, fill uses points for floor·ceiling,
        merge uses layout.json."""
        from ..colmap import import_model as im
        p = ctx.paths
        p.colmap.mkdir(parents=True, exist_ok=True)
        spec = import_spec(ctx)
        src = Path(str(spec).replace("{section}", ctx.section.name))
        src = src if src.is_absolute() else ctx.project.root / src
        if p.data.exists() and overlaps(src, p.data):
            return StageResult(False, f"import_model {src} is (inside) the work folder {p.data}, which this stage "
                                      "replaces; move it elsewhere and point import_model there")
        if p.data.exists():
            ctx.log(f"unfinished data -> {move_aside(p.data).name}")
        try:
            rec = im.import_model(spec, ctx.project.root, ctx.section.name, p.data, colmap_exe(ctx), ctx.log,
                                  ctx.project.logs / f"{ctx.section.name}_register_colmap.log",
                                  hardlink=bool(getattr(ctx.project.cfg.register, "import_hardlink", False)))
        except (im.ImportError_, OSError, ValueError) as e:
            return StageResult(False, f"old registration import failed: {e}")
        plan = bool(rec.get("plan_coords")) and ctx.project.has_space
        info = {"version": schemas.VERSION, "mode": "import", "mapper": "import", "pair_verify": None, "aligned": plan,
                "model": None, "import": rec}
        if plan:
            ctx.log("joint training bundle (joint.json plan_coords): floor plan coords -> walls·backdrop from plan, "
                    "merge layout kept")
        schemas.write_json(p.colmap / INFO, info)
        return StageResult(True, f"{rec['registered']} images imported (no re-registration, model coords; "
                                 f"layout via merge layout.json)",
                           [p.data_model])

    def _self_poses(self, ctx, colmap, mk: dict, frames: list):
        """register.mode self (P14-1, plan-free pair verification): COLMAP mapper on db.db's neighbor pairs only (every
        self_stride-th image). Its models are cut at capture gaps and scale breaks and joined again
        (colmap/self_join.py: through shared images, else through 3D points of a few far pairs matched between the
        parts, colmap/self_pass1/bridge_pairs.txt, checked against the walk's continuity), leveled and scaled to metres
        by the camera height (auto_place.section_frame), skipped images interpolated -> colmap/self_pass1/poses.json
        (+ join.json), read like any external poses. The
        external flow then adds far pair candidates from these positions, drops pairs whose rotation disagrees with
        them, and finishes from them, so a false loop pair cannot fold the model the way one mapper run on all pairs
        can. Returns ExternalPoses or StageResult(False)."""
        from ..colmap import auto_place
        from ..colmap import external_poses as xp
        p, rc = ctx.paths, ctx.project.cfg.register
        col, db = p.colmap, p.db
        sd = col / SELF_DIR
        tag = json.dumps(_self_tag(rc))
        pj = sd / xp.POSE_JSON
        if mk[SELF_DONE].exists() and mk[SELF_DONE].read_text(encoding="utf-8").strip() == tag and pj.is_file():
            try:
                ep = xp.read_external(sd)
                return self._self_coverage(rc, len(ep.c2w), len(frames)) or ep
            except xp.ExternalPoseError as e:
                ctx.log(f"self pass: cached {SELF_DIR}/{xp.POSE_JSON} unreadable ({e}) -> redo")
        if sd.exists():
            (sd / "db_self.db").unlink(missing_ok=True)       # a full copy of db.db: not worth keeping aside
            move_aside(sd)
        (sd / "sparse").mkdir(parents=True)
        names = [f.name for f in frames]
        extra = []
        if rc.self_stride > 1:
            sub = pass1_image_list(names, rc.self_stride)
            (sd / "images.txt").write_text("\n".join(sub) + "\n", encoding="utf-8")
            extra = [OPT_MAPPER_IMAGE_LIST, sd / "images.txt"]
            ctx.log(f"self pass: every {rc.self_stride} images, neighbor pairs only: {len(sub)}/{len(names)}")
        # the pass runs on a copy holding neighbor pairs only: db.db can already hold far pairs (candidates of an
        # earlier run), and one false far pair is what folds a model
        dbs = sd / "db_self.db"
        shutil.copy2(db, dbs)
        nd = self_join.keep_neighbor_pairs(dbs, rc.seq_overlap)
        ctx.log(f"self pass: {nd} far pairs left out of its database copy") if nd else None
        r = colmap(CMD_MAPPER, "--database_path", dbs, "--image_path", p.frames, "--output_path", sd / "sparse",
                   *extra, *map(str, rc.mapper_args))
        best, n = best_model(sd / "sparse")
        if not r.ok or best is None:
            return StageResult(False, f"self pass {CMD_MAPPER} failed (code {r.code})")
        models = []
        for d in sorted(q for q in (sd / "sparse").iterdir() if q.is_dir()):
            try:
                mm = cmodel.read_model(d)
            except MODEL_READ_ERRORS:
                continue
            if len(mm.images) >= 3:
                models.append(mm)
        order = sorted(names)
        pieces = [{im.name: (im.R.T, im.center) for im in mm.images.values()} for mm in models]
        gap = 3 * max(1, rc.self_stride)
        poses, jinfo = self_join.join_pieces(order, pieces, max_gap=gap, models=models)
        if not poses:
            return StageResult(False, f"self pass registered too few images ({n} in the largest of {len(models)} "
                                      "models): the walk has too little overlap between neighbor frames. Use "
                                      "register.mode two_pass, or a route/floor plan")
        if len(jinfo["group_names"]) > 1:
            # the parts share no image: match a few far pairs between them (into the copy) and join through 3D
            # points seen in both
            groups = jinfo["group_names"]
            pairs = self_join.bridge_pairs(order, groups, rc.self_bridge_pairs)
            if pairs:
                bp = sd / "bridge_pairs.txt"
                anchored.write_pairs_file(bp, order, pairs)
                r = colmap(CMD_MATCHES_IMPORTER, "--database_path", dbs, OPT_MATCH_LIST, bp, OPT_MATCH_TYPE, "pairs",
                           *[str(x) for x in rc.match_args])
                if not r.ok:
                    return StageResult(False, f"{CMD_MATCHES_IMPORTER} failed (code {r.code}). rerun to resume")
                dbd = anchored.read_db(dbs)
                want = {frozenset((order[i], order[j])) for i, j in pairs}
                matches = [(dbd.names[i1], dbd.names[i2], g["m"]) for (i1, i2), g in dbd.geoms.items()
                           if frozenset((dbd.names.get(i1), dbd.names.get(i2))) in want]
                poses, jinfo = self_join.join_pieces(order, pieces, max_gap=gap, models=models, matches=matches)
                jinfo["bridge_pairs"], jinfo["bridge_pairs_matched"] = len(pairs), len(matches)
        n = len(poses)
        base = models[jinfo["base_model"]] if jinfo.get("base_model") is not None else cmodel.read_model(best)
        # level and scale from the base model's images that kept their own pose only: a cut-off tail (wrong scale,
        # turned) is left out even when it was joined again with a corrected pose (review 12-17)
        bp = pieces[jinfo["base_model"]] if jinfo.get("base_model") is not None else {}
        keep = {i: im for i, im in base.images.items() if im.name in poses
                and (not bp or (im.name in bp and np.allclose(poses[im.name][1], bp[im.name][1], atol=1e-9)))}
        pts = {k: q for k, q in base.points.items() if any(int(t[0]) in keep for t in q.track)}
        F, frec = auto_place.section_frame(cmodel.Model(base.cameras, keep, pts), rc.route_free_camera_height)
        sQ = F[:3, :3]
        s = float(np.cbrt(np.linalg.det(sQ)))
        Q = sQ / s
        if frec.get("scale_from") != "camera height":
            ctx.log(f"warning: self pass: no floor found ({frec.get('scale_from')}) -> pose units are COLMAP units, "
                    "pair distance thresholds may be off (register.external_scale sets metres per unit)")
        poses = {nm: (Q @ Rw, sQ @ C + F[:3, 3]) for nm, (Rw, C) in poses.items()}
        joins = jinfo["joins"]
        ctx.log(f"self pass: {len(models)} model(s) -> {sum(len(q['parts']) for q in jinfo['pieces'])} part(s) "
                f"(capture gaps > {gap} frames, scale breaks {sum(len(q['scale_breaks']) for q in jinfo['pieces'])}); "
                f"joined {len(joins)} ({sum(x['by'] == '3D points' for x in joins)} through 3D points), "
                f"{n} images in the joined group"
                + (f", left out parts of {jinfo['groups_left']} images" if jinfo["groups_left"] else ""))
        poses.update(pair_verify.interpolate_gaps(poses, order, max_gap=2 * max(1, rc.self_stride)))
        m = models[jinfo["base_model"]] if jinfo.get("base_model") is not None else base
        cams = {im.name: mm.cameras[im.camera_id] for mm in models for im in mm.images.values()}
        cam0 = next(iter(m.cameras.values()))
        K0, _ = pair_verify.camera_to_cv(cam0)
        c2w, K = {}, {}
        for nm, (Rwc, C) in poses.items():
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = Rwc, C
            c2w[nm] = T
            K[nm] = pair_verify.camera_to_cv(cams[nm])[0] if nm in cams else K0
        ep = xp.ExternalPoses("self", [nm for nm in order if nm in c2w], c2w, K, (int(cam0.width), int(cam0.height)),
                              {"models": len(models), "registered": n, "interpolated": len(c2w) - n,
                               "frame": frec, "join": {k: v for k, v in jinfo.items() if k != "group_names"}})
        xp.write_pose_json(ep, pj)
        schemas.write_json(sd / "frame.json", frec)
        schemas.write_json(sd / "join.json", {k: v for k, v in jinfo.items() if k != "group_names"})
        ctx.log(f"self pass: {n} images registered, {len(c2w) - n} interpolated -> {SELF_DIR}/{xp.POSE_JSON} "
                f"(scale from {frec.get('scale_from')})")
        dbs.unlink(missing_ok=True)          # its matches live on in join.json; db.db keeps every pair
        try:
            ep = xp.read_external(sd)
        except xp.ExternalPoseError as e:
            return StageResult(False, f"self pass wrote unreadable poses: {e}")
        # cached even when coverage is too low: the check runs again on the cached poses, so lowering
        # register.external_min_frac does not redo the mapper
        mk[SELF_DONE].write_text(tag, encoding="utf-8")
        return self._self_coverage(rc, len(c2w), len(names)) or ep

    @staticmethod
    def _self_coverage(rc, have: int, total: int):
        if have < rc.external_min_frac * total:
            return StageResult(False, f"self pass covers {have}/{total} images (< external_min_frac "
                                      f"{rc.external_min_frac}): the neighbor-pair model broke into pieces that could "
                                      "not be joined. Use register.mode two_pass, or a route/floor plan")
        return None

    def _depth_step(self, ctx, info: dict, best: Path, ep) -> dict:
        """register.lingbot_depth (12-05): LingBot depth -> model-space points (colmap/depth_points.npz) + floor·ceiling
        (register.json depth_planes, colmap/depth_planes.json). Failures only warn (registration result kept)."""
        rc, p = ctx.project.cfg.register, ctx.paths
        if not rc.lingbot_depth:
            return info
        col = p.colmap
        if ep is None or ep.source != "lingbot":
            ctx.log("note: register.lingbot_depth needs mode external + LingBot output (depth floor·ceiling skipped)")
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
            ctx.log(f"warning: LingBot depth floor·ceiling failed ({e})")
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
        ctx.log(f"LingBot depth {rec['frames']} frames -> {rec['points']:,} points: {sr.get('message', '')}")
        ctx.log(f"depth floor z {rec.get('floor_z_model')}, ceiling z {rec.get('ceiling_z_model')}, "
                f"ceiling height {rec.get('ceiling_height_model')}, camera height {rec.get('camera_height_model')} (model)")
        return info

    # ---------------------------------------------------------------- two-pass registration + pair verification
    def _map_verified(self, ctx, colmap, mk: dict, frames: list) -> dict | StageResult:
        """Steps 2)~6) of the pair_verify flow. Returns the dict for register.json, or StageResult(False) on failure."""
        p, rc = ctx.paths, ctx.project.cfg.register
        MA = [str(a) for a in rc.match_args]
        col, db, sparse = p.colmap, p.db, p.sparse
        pass1_dir, dbv = col / SPARSE_PASS1, col / DB_VERIFIED
        priors = _read_priors(p.priors)

        # 2) pass 1: neighbor pairs only + position priors
        if not mk[PASS1_DONE].exists():
            try:
                n, missing = database.write_pose_priors(db, priors)
                ctx.log(f"position priors written: {n} images" + (f", {len(missing)} not in DB" if missing else ""))
            except Exception as e:  # noqa: BLE001
                n = 0
                ctx.log(f"warning: writing position priors failed: {e}")
            ok = False
            if n:
                pass1_dir.mkdir(parents=True, exist_ok=True)
                extra = []
                if rc.pass1_stride > 1:
                    sub = pass1_image_list([f.name for f in frames], rc.pass1_stride)
                    (col / PASS1_LIST).write_text("\n".join(sub) + "\n", encoding="utf-8")
                    extra = [OPT_MAPPER_IMAGE_LIST, col / PASS1_LIST]
                    ctx.log(f"pass 1 every {rc.pass1_stride} images: {len(sub)}/{len(frames)} ({PASS1_LIST})")
                r = colmap(CMD_PRIOR_MAPPER, "--database_path", db, "--image_path", p.frames,
                           "--output_path", pass1_dir, *PRIOR_MAPPER_EXTRA, *extra)
                ok = r.ok and _has_models(pass1_dir)
            if not ok:
                old = move_aside(pass1_dir)
                ctx.log(f"warning: pass 1 failed -> {CMD_MAPPER} on db.db, no pair verification"
                        f"{kept_note(old)}")
                sparse.mkdir(parents=True, exist_ok=True)
                r = colmap(CMD_MAPPER, "--database_path", db, "--image_path", p.frames, "--output_path", sparse,
                           *map(str, rc.mapper_args))
                if not (r.ok and _has_models(sparse)):
                    old = move_aside(sparse)
                    return StageResult(False, f"COLMAP could not build a model{kept_note(old)}. "
                                              f"{NO_MODEL_NEXT}")
                return {"mapper": CMD_MAPPER, "pair_verify": {"skipped": "pass 1 failed"}, "aligned": False,
                        **self._pass2_tags(rc)}
            mk[PASS1_DONE].write_text(_pass1_tag(p.priors, rc), encoding="utf-8")
            ctx.log(f"pass 1 done: largest model in {SPARSE_PASS1} has {best_model(pass1_dir)[1]} images")

        # 3) add candidate pairs (same db.db; COLMAP skips already matched pairs)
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
                ctx.log(f"candidate pairs (distance bands): {len(pairs)} ({STRATA_PAIRS}, per band {sst['per_band']})")
                r = runner.ToolResult(0)
                if pairs:
                    r = colmap(CMD_MATCHES_IMPORTER, "--database_path", db, OPT_MATCH_LIST, col / STRATA_PAIRS,
                               OPT_MATCH_TYPE, "pairs", *MA)
            else:
                r = colmap(CMD_SPATIAL, "--database_path", db, OPT_SPA_MAX_DIST, str(rc.verify_max_distance),
                           OPT_SPA_MAX_NN, str(rc.verify_max_neighbors), OPT_SPA_IGNORE_Z, "1", *MA)
            if not r.ok:
                return StageResult(False, f"candidate pair matching failed (code {r.code}). rerun to resume")
            cinfo["seconds"] = round(time.time() - t0, 1)
            schemas.write_json(col / CAND_INFO, cinfo)
            mk[CAND_DONE].write_text(_cand_tag(rc), encoding="utf-8")

        # 4) verify pairs on the copy (verify.done written atomically; an unreadable one is redone, not skipped)
        stats = None
        if mk[VERIFY_DONE].exists():
            try:
                stats = json.loads(mk[VERIFY_DONE].read_text(encoding="utf-8"))
                if not isinstance(stats, dict):
                    raise ValueError("not a JSON object")
            except (ValueError, OSError) as e:
                ctx.log(f"warning: {VERIFY_DONE} unreadable ({e}) -> redo pair verification")
                mk[VERIFY_DONE].unlink(missing_ok=True)
                stats = None
        if stats is None:
            stats = self._verify(ctx, priors, [f.name for f in frames])
            stats["settings"] = _verify_settings(rc)
            _write_text_atomic(mk[VERIFY_DONE], json.dumps(stats, ensure_ascii=False))

        # 5) pass 2 (on the verified copy; skipped when the pass-1 result is
        # used as-is) + 6) leveling·prior fit + fold check·retry
        if stats.get("skipped"):
            if rc.pass1_stride > 1:
                # pass 1 saw only every pass1_stride-th image: its model is no final result. Map all images on
                # db.db (no pair verification), like the "pass 1 failed" branch
                return self._map_unverified(ctx, colmap, priors, stats, pass1_dir)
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

    def _map_unverified(self, ctx, colmap, priors: dict, stats: dict, pass1_dir: Path) -> dict | StageResult:
        """Pair verification skipped after a strided pass 1: map every image on db.db (pose_prior_mapper, then
        mapper), no verification. Only if both fail is the pass-1 model (every pass1_stride-th image) used, with a
        warning."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col, db, sparse = p.colmap, p.db, p.sparse
        ctx.log(f"warning: pair verification skipped ({stats.get('skipped')}); pass 1 used every {rc.pass1_stride} "
                f"images -> mapping all images on db.db without pair verification")
        for cmd, extra in ((CMD_PRIOR_MAPPER, PRIOR_MAPPER_EXTRA), (CMD_MAPPER, [])):
            if sparse.exists():
                move_aside(sparse)
            sparse.mkdir(parents=True, exist_ok=True)
            r = colmap(cmd, "--database_path", db, "--image_path", p.frames, "--output_path", sparse,
                       *extra, *map(str, rc.mapper_args))
            best, n = best_model(sparse)
            if r.ok and best is not None:
                out = {"mapper": cmd, "pair_verify": stats, "aligned": False,
                       "model": str(best.relative_to(col).as_posix()), **self._pass2_tags(rc)}
                return self._align(ctx, best, priors, cmd, out)
            ctx.log(f"warning: {cmd} on all images failed (code {r.code})")
        old = move_aside(sparse)
        best, n = best_model(pass1_dir)
        if best is None:
            return StageResult(False, f"COLMAP could not build a model{kept_note(old)}. {NO_MODEL_NEXT}")
        ctx.log(f"warning: using the pass-1 model ({n} images, every {rc.pass1_stride}th image only)")
        out = {"mapper": CMD_PRIOR_MAPPER, "pair_verify": stats, "aligned": False,
               "model": str(best.relative_to(col).as_posix()), **self._pass2_tags(rc)}
        return self._align(ctx, best, priors, CMD_PRIOR_MAPPER, out)

    @staticmethod
    def _pass2_tags(rc) -> dict:
        """Pass-2 settings written to register.json (change -> redo from pass 2)."""
        return {"pass1_stride": rc.pass1_stride, "pass2_mapper": rc.pass2_mapper, "pass2_priors": rc.pass2_priors,
                "mapper_args": list(map(str, rc.mapper_args))}

    def _pass2_chain(self, ctx) -> list[str]:
        """Pass-2 incremental order (next on failure). With gimbal_level off, plain mapper results have unknown up
        direction, so priors first."""
        rc = ctx.project.cfg.register
        if rc.pass2_priors or not rc.gimbal_level:
            return [CMD_PRIOR_MAPPER, CMD_MAPPER]
        return [CMD_MAPPER, CMD_PRIOR_MAPPER]

    def _pass2_once(self, ctx, colmap, seed: int | None) -> str | StageResult:
        """One run db_verified.db -> colmap/sparse (global -> incremental order, next on failure). Returns the command
        used or a failure."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col, sparse, dbv = p.colmap, p.sparse, p.colmap / DB_VERIFIED
        sparse.mkdir(parents=True, exist_ok=True)
        if rc.pass2_mapper == "global":
            if rc.mapper_args:
                ctx.log(f"note: register.mapper_args are for the incremental mappers, not {CMD_GLOBAL} (used only if "
                        "it fails and the incremental mapper runs)")
            # view_graph_calibrator modifies the DB, so use a copy (on failure incremental uses db_verified.db as-is)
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
            ctx.log(f"warning: pass 2 {CMD_GLOBAL} failed (code {r.code}) -> retry with {self._pass2_chain(ctx)[0]}"
                    f"{kept_note(old)}")
        chain = self._pass2_chain(ctx)
        seed_arg = [] if seed is None else [OPT_MAPPER_SEED, str(seed)]
        for k, cmd in enumerate(chain):
            extra = PRIOR_MAPPER_EXTRA if cmd == CMD_PRIOR_MAPPER else []
            extra = [*extra, *map(str, rc.mapper_args)]          # register.mapper_args (default none)
            r = colmap(cmd, "--database_path", dbv, "--image_path", p.frames, "--output_path", sparse, *extra, *seed_arg)
            if r.ok and _has_models(sparse):
                return cmd
            tag = "prior_failed" if cmd == CMD_PRIOR_MAPPER else "mapper_failed"
            old = move_aside(sparse, tag) if k + 1 < len(chain) else move_aside(sparse)
            if k + 1 < len(chain):
                sparse.mkdir(parents=True, exist_ok=True)
                ctx.log(f"warning: pass 2 {cmd} failed (code {r.code}) -> retry with {chain[k + 1]}"
                        f"{kept_note(old)}")
            else:
                return StageResult(False, f"pass 2: COLMAP could not build a model{kept_note(old)}. {NO_MODEL_NEXT}")
        return StageResult(False, "pass 2 failed")      # unreachable

    def _fold_reference(self, ctx, priors: dict) -> pair_verify.Reference | None:
        """Pass-1 reference poses for fold-check rotation comparison (same load_reference as pair verification, with
        piece group). None if unreadable."""
        p, rc = ctx.paths, ctx.project.cfg.register
        kw = {}
        if rc.pass1_stride > 1:
            kw = {"order": sorted(f.name for f in p.frames.glob("f_*.jpg")), "interp_max_gap": 2 * rc.pass1_stride}
        try:
            return pair_verify.load_reference(p.colmap / SPARSE_PASS1, priors, max_far_m=rc.verify_max_far_m,
                                              level=rc.gimbal_level, **kw)
        except Exception as e:  # noqa: BLE001
            ctx.log(f"fold check: cannot read pass-1 reference poses ({e}) -> no rotation comparison")
            return None

    def _pass2_with_retries(self, ctx, colmap, priors: dict, stats: dict) -> dict | StageResult:
        """Pass 2 -> leveling·prior fit -> fold check. If folded, up to fold_retries more with other seeds.
        Folded attempts are moved aside to sparse_fold<k>_<time>·sparse_aligned_fold<k>_<time> (never deleted).
        If all fold, the best attempt (fold.score) is restored to colmap/sparse·sparse_aligned."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col, sparse, aligned_dir = p.colmap, p.sparse, p.colmap / SPARSE_ALIGNED
        ref = None
        attempts: list[dict] = []
        outs: list[dict] = []
        nret = fold_retries(rc)
        for k in range(1 + nret):
            seed = None if k == 0 else k            # first attempt uses COLMAP's default seed, retries 1, 2, ...
            t0 = time.time()
            used = self._pass2_once(ctx, colmap, seed)
            if isinstance(used, StageResult):
                if not outs:
                    return used
                attempts.append({"seed": seed, "failed": used.message, "seconds": round(time.time() - t0, 1)})
                ctx.log(f"warning: pass 2 retry failed -> using best previous attempt ({used.message})")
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
                att.update({"fold": None, "folded": None, "why": ["not fitted to priors, fold check skipped"]})
            attempts.append(att)
            outs.append(out)
            fm = att.get("fold") or {}
            loc = fold.where(fm)
            if fm.get("far_m"):
                ctx.log(f"fold check: >{fm['far_m']:.2f} m from priors {fm.get('far_n')}/{fm.get('n_priors')} "
                        f"(route error {fm.get('sigma_eff')} m), median residual {fm.get('resid_median_m')} m, "
                        f"teleports {fm.get('teleports')}, "
                        f"rotation off {fm.get('rot_bad', '-')}/{fm.get('rot_checked', '-')}")
            if att["folded"]:
                ctx.log(f"warning: pass 2 result looks folded ({'; '.join(att['why'])})"
                        + (f". problem spans: {loc}" if loc else ""))
            elif loc:
                ctx.log(f"note: spans far from priors (not folded): {loc}")
            if not att["folded"]:
                break                                   # not folded (or undecidable: a retry gives the same)
            if k >= 1 and fold.same_result(attempts[k - 1].get("fold"), fm):
                att["same_as_previous"] = True
                ctx.log("pass 2 retry same as previous attempt -> no more retries (not a seed issue; "
                        "likely route or pairs: check route and video at the problem spans)")
                break
            if k < nret:
                att["moved"] = self._move_attempt(ctx, k + 1)
                ctx.log(f"retrying pass 2 with seed {k + 1} ({k + 1}/{nret}). folded result {att['moved']}")
        # pick the best attempt (the last attempt not moved aside is in colmap/sparse)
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
            ctx.log(f"pass 2: of {len(attempts)} attempts, using attempt {bi + 1} (smallest fit residual)"
                    + (" (all folded)" if all(attempts[i].get("folded") for i in done) else ""))
        out = outs[bi]
        attempts[bi]["chosen"] = True
        out["pass2_attempts"] = attempts
        out["folded"] = attempts[bi].get("folded")
        return out

    def _move_attempt(self, ctx, k: int) -> dict:
        """Move a folded pass-2 attempt aside: sparse -> sparse_fold<k>_<time>, sparse_aligned ->
        sparse_aligned_fold<k>_<time>."""
        col = ctx.paths.colmap
        a = move_aside(ctx.paths.sparse, f"fold{k}")
        b = move_aside(col / SPARSE_ALIGNED, f"fold{k}")
        return {"sparse": a.name if a else None, "aligned": b.name if b else None}

    def _align(self, ctx, best: Path, priors: dict, used: str, out: dict) -> dict:
        """Level the best model, refit to priors, write sparse_aligned/0. Returns out with results added (unchanged on
        failure)."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col = p.colmap
        try:
            if used not in (CMD_PRIOR_MAPPER, "external") and not rc.gimbal_level:
                # plain mapper·global_mapper results have arbitrary coords, up direction unknown. Can't fit with
                # vertical-axis rotation alone without leveling
                raise ValueError(f"{used} result with gimbal_level off: up direction unknown")
            new, ast = pair_verify.align_model_to_priors(cmodel.read_model(best), priors, level=rc.gimbal_level)
            tgt = col / SPARSE_ALIGNED / "0"
            tmp = col / SPARSE_ALIGNED / "0_tmp"
            cmodel.write_model(new, tmp)
            tmp.rename(tgt)
            out.update({"aligned": True, "align": ast, "model": f"{SPARSE_ALIGNED}/0"})
            ctx.log(f"fitted to priors: level {ast['leveled_deg']}°, scale {ast['scale']:.3f}, "
                    f"median error {ast['resid_median_m']:.2f} m, images over 1 m {ast['far_1m']}")
        except Exception as e:  # noqa: BLE001
            old = move_aside(col / SPARSE_ALIGNED)
            ctx.log(f"warning: fitting to priors failed: {e} -> using {best.relative_to(col)} as-is"
                    + kept_note(old))
        return out

    def _floor_scale(self, ctx, info: dict) -> dict:
        """Camera height cue (colmap/scale_cue.py). Measures floor and camera height on the fitted (aligned) model into
        info["scale_cue"]. If the floor plan scale is estimated (plan.json source.scale) and scale.auto, shifts the
        model in z only so floor = 0 (xy stays in floor plan coords) -> writes colmap/sparse_floor/0 and updates
        info["model"]. Final size is fixed by merge (from all sections' cues).
        Measured floor plans: record only (as before)."""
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
            ctx.log(f"warning: camera height measurement failed: {e}")
            info["scale_cue"] = {"ok": False, "reason": str(e)}
            return info
        cue = scale_cue.camera_cue(meas, h, sc.camera_height_sigma)
        if cue and meas.get("n_floor", 0) < sc.min_floor_points:
            meas["reason"] = f"floor points {meas['n_floor']} < {sc.min_floor_points}"
            cue = None
        rec = {**{k: (round(v, 4) if isinstance(v, float) else v) for k, v in meas.items()},
               "plan_scale": pinfo["source"], "h_assumed": round(h, 4),
               "cue": {k: round(v, 4) for k, v in cue.items()} if cue else None, "z_shift_m": 0.0, "applied": False}
        if cue:
            ctx.log(f"camera height: {meas['cam_height']:.2f} above floor (plan), assumed {h:.2f} m "
                    f"-> plan/real {cue['k']:.3f}"
                    + (f", to ceiling {meas['room_height']:.2f}" if meas.get("room_height") else ""))
        else:
            ctx.log(f"camera height not measured: {meas.get('reason', '')}")
        if pinfo["source"] != "measured" and sc.auto and cue:
            dz = -float(meas["floor_z"])
            tgt, tmp = col / SPARSE_FLOOR / "0", col / SPARSE_FLOOR / "0_tmp"
            cmodel.write_model(pair_verify.transform_model(model, 1.0, np.eye(3), np.array([0.0, 0.0, dz])), tmp)
            tmp.rename(tgt)
            rec.update(z_shift_m=round(dz, 4), applied=True, source_model=info["model"])
            info["model"] = f"{SPARSE_FLOOR}/0"
            ctx.log(f"estimated floor plan scale: floor moved to z = 0 ({dz:+.2f}), final size fixed in merge")
        elif pinfo["source"] == "measured" and cue and abs(math.log(cue["k"])) > 0.15:
            ctx.log(f"note: camera height suggests plan scale x{cue['k']:.2f} (measured plan, not changed; "
                    f"check plan dimensions·path.json camera_height)")
        info["scale_cue"] = rec
        return info

    # ----------------------------------------------------------------
    # revisit refinement (step 7) of the pair_verify flow)
    def _refine_step(self, ctx, colmap, info: dict, mk: dict, verify: bool) -> dict:
        """After mapper.done: decide whether to (re)run revisit refinement and run it. Returns info with register.json
        model·refine updated. refine.done = settings JSON. If settings change or it is turned off, revert to the
        pre-refinement model (refine.input) and, if off, stop."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col = p.colmap
        done = mk[REFINE_DONE]
        sett = _refine_settings(rc)
        rf = info.get("refine") or {}
        base = rf.get("input") or info.get("model")
        pv = info.get("pair_verify") or {}
        # External-pose registration has no route, so runs even without aligned
        # (refine_max_offset_m in model units = m via external_scale)
        want = bool(verify and rc.refine_revisits and base and not pv.get("skipped")
                    and (info.get("aligned") or info.get("mapper") == "external"))
        if want and done.exists():
            try:
                old = json.loads(done.read_text(encoding="utf-8"))
            except ValueError:
                old = None
            if old == sett and rf:
                return info
            ctx.log("revisit refinement settings changed -> redo refinement only")
        done.unlink(missing_ok=True)
        if rf:
            info = {**info, "model": base}
            info.pop("refine", None)
        if not want:
            if rf:
                ctx.log(f"revisit refinement off -> pre-refinement model {base}")
                schemas.write_json(col / INFO, info)
            return info
        for nm in (REFINE_DIR, DB_REFINE, SPARSE_REFINED):
            if (col / nm).exists():
                ctx.log(f"previous {nm} -> {move_aside(col / nm).name}")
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
            ctx.log(f"warning: revisit refinement failed ({res['failed']}) -> using pre-refinement model {base}. "
                    "rerun redoes refinement only")
            return info
        done.write_text(json.dumps(sett), encoding="utf-8")
        return info

    def _refine(self, ctx, colmap, base_dir: Path) -> dict:
        """Re-select far pairs of db.db with the base_dir model into db_refine.db -> (point_triangulator ->
        bundle_adjuster) x refine_schedule -> back to original coords -> sparse_refined/0, unless revisit-pair
        epipolar error got worse. Returns register.json refine."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col = p.colmap
        base = cmodel.read_model(base_dir)
        cam = next(iter(base.cameras.values()))
        t0 = time.time()
        pd = revisit.read_pairs(p.db, cam, min_gap=rc.verify_seq_keep, cameras=base.cameras)
        recs = revisit.assess(base, pd, rc.refine_max_offset_m)
        drop, same, sst = revisit.select(recs, rc.refine_epi_keep_px)
        before = revisit.summarize(recs)
        dc = ctx.project.cfg.diagnose
        bl0 = revisit.blocks(recs, pd.names, warn_px=dc.revisit_warn_px, warn_m=dc.revisit_warn_m)
        ctx.log(f"revisit refinement: far pairs {sst['far_pairs']}, kept same place {sst.get('kept_same_place', 0)}, "
                f"pose-consistent {sst.get('kept_epipolar', 0)} / dropped lookalike {sst.get('drop_lookalike', 0)}, "
                f"not in model {sst.get('drop_not_registered', 0)}, unchecked {sst.get('drop_unchecked', 0)}. "
                f"same-place epipolar median {before.get('median_px')} px, >10 px "
                f"{before.get('over_10px_frac', 0):.0%}, 3D offset median {before.get('off_median_m')} "
                f"({time.time() - t0:.0f}s)")
        if bl0:
            ctx.log("  offsets (before): " + ", ".join(f"{b['a']} <-> {b['b']} {b['off_median_m'] * 100:.0f} cm·"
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
            ctx.log(f"revisit refinement start tolerance widened: worst offset {worst} px -> "
                    f"{' -> '.join(f'{v:g}' for v in schedule)} px (offsets above tolerance can't be merged)")
        for k, e in enumerate(schedule, 1):
            tri, ba = work / f"it{k}_tri", work / f"it{k}_ba"
            tri.mkdir()
            ba.mkdir()
            # triangulation angle error (deg): as in a team member's script
            ang = 4 if e >= 60 else 3 if e >= 30 else 2
            ev = f"{e:g}"
            r = colmap(CMD_TRIANGULATOR, "--database_path", dbr, "--image_path", p.frames, "--input_path", cur,
                       "--output_path", tri, OPT_TRI_CLEAR, "1", OPT_TRI_REFINE_INTR, "0",
                       OPT_FILTER_REPROJ, ev, OPT_TRI_MERGE_REPROJ, ev, OPT_TRI_COMPLETE_REPROJ, ev,
                       OPT_TRI_CREATE_ANG, str(ang), OPT_TRI_CONT_ANG, str(ang),
                       OPT_MAPPER_REFINE_F, "0", OPT_MAPPER_REFINE_EXTRA, "0", *gpu_m)
            if not (r.ok and (tri / "images.bin").exists()):
                raise RuntimeError(f"{CMD_TRIANGULATOR} failed (iteration {k}, code {r.code})")
            r = colmap(CMD_BA, "--input_path", tri, "--output_path", ba, OPT_BA_REFINE_F, "0", OPT_BA_REFINE_EXTRA, "0",
                       OPT_BA_REFINE_PP, "0", OPT_BA_ITERS, "100", OPT_BA_SPARSE_MAX, "2000", *gpu_b)
            if not (r.ok and (ba / "images.bin").exists()):
                raise RuntimeError(f"{CMD_BA} failed (iteration {k}, code {r.code})")
            cur = ba
            ctx.log(f"revisit refinement {k}/{len(schedule)} (tolerance {ev} px) done")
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
            why.append(f"revisit pair error increased ({b0['median_px']} -> {b1['median_px']} px)")
        if len(ali.images) < len(base.images):
            why.append(f"fewer images ({len(base.images)} -> {len(ali.images)})")
        if why:
            out.update({"applied": False, "rejected": "; ".join(why)})
            ctx.log(f"warning: revisit refinement result rejected ({out['rejected']}) -> pre-refinement model")
            return out
        tgt, tmp = col / SPARSE_REFINED / "0", col / SPARSE_REFINED / "0_tmp"
        cmodel.write_model(ali, tmp)
        tmp.rename(tgt)
        out["applied"] = True
        ctx.log(f"revisit refinement applied: {b1.get('pairs', 0)} same-place pairs, "
                f"error median {b0.get('median_px')} -> {b1.get('median_px')} px, "
                f"3D offset median {b0.get('off_median_m')} -> {b1.get('off_median_m')}, "
                f"pairs over 10 px {b0.get('over_10px_frac', 0):.0%} -> {b1.get('over_10px_frac', 0):.0%}, "
                f"camera shift median {ast['moved_median']:.3f} max {ast['moved_max']:.2f} (model units)")
        return out

    # ---------------------------------------------------------------- neighbor-frame re-registration (8))
    @staticmethod
    def _model_db(paths, info: dict) -> Path:
        """DB holding the pairs that built the current model (for re-triangulation·re-attaching). Picks the copy without
        lookalike pairs."""
        col = paths.colmap
        mode = str(info.get("mode", "plain")).split("|")[0]
        cand = []
        if (info.get("refine") or {}).get("applied"):
            cand.append(col / DB_REFINE)
        cand += {"pair_verify": [col / DB_VERIFIED], "anchored": [col / DB_ANCHORED],
                 "external": [col / DB_EXTERNAL], "self": [col / DB_EXTERNAL]}.get(mode, [])
        return next((d for d in cand if d.exists()), paths.db)

    def _period_repair_step(self, ctx, colmap, info: dict, best: Path) -> Path:
        """register.period_repair: move a block registered one look-alike stretch off back (colmap/period_repair.py).
        Result in colmap/sparse_period_fix/0 (redone every run, 1-2 min); register.json period_repair. The model
        chosen before stays as it is; returns the model to undistort."""
        p = ctx.paths
        try:
            dbs = p.colmap / DB_VERIFIED if (p.colmap / DB_VERIFIED).exists() else p.db   # the mapper's pairs
            res = period_repair.repair(colmap, dbs, p.frames, best, p.colmap / SPARSE_PERIOD_FIX, ctx.log)
        except Exception as e:  # noqa: BLE001
            res = {"applied": False, "reason": f"{type(e).__name__}: {e}"}
        if not res.get("applied"):
            ctx.log(f"period repair not used: {res.get('reason')}")
        out = res.pop("output", None)
        info["period_repair"] = {**res, "input": best.relative_to(p.colmap).as_posix(),
                                 **({"output": f"{SPARSE_PERIOD_FIX}/0"} if out else {})}
        try:
            schemas.write_json(p.colmap / INFO, {**schemas.read_json(p.colmap / INFO), "period_repair":
                                                 info["period_repair"]})
        except Exception:  # noqa: BLE001
            pass
        return out if out else best

    def _recover_step(self, ctx, colmap, info: dict, mk: dict, old: dict | None) -> dict:
        """After revisit refinement: decide whether to (re)run neighbor re-registration and run it. Returns info with
        register.json model·recover updated. recover.done = {settings, input model, input fingerprint}.
        Same -> reuse previous result, different -> redo, off -> input model as-is."""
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
            ctx.log("neighbor re-registration: settings or input model changed -> redo re-registration only")
        done.unlink(missing_ok=True)
        if not want:
            if old:
                ctx.log(f"neighbor re-registration off -> pre-re-registration model {base}")
            elif rc.recover_neighbors and not plan_coords(info):
                ctx.log("neighbor re-registration skipped: model not in floor plan coords (tolerances are in m)")
            schemas.write_json(col / INFO, info)
            return info
        for nm in (RECOVER_DIR, DB_RECOVER, SPARSE_RECOVERED):
            if (col / nm).exists():
                ctx.log(f"previous {nm} -> {move_aside(col / nm).name}")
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
            ctx.log(f"warning: neighbor re-registration failed ({res['failed']}) -> using pre-re-registration model "
                    f"{base}. rerun redoes re-registration only"
                    + kept_note(old_dir))
            return info
        done.write_text(json.dumps(tag), encoding="utf-8")
        return info

    def _recover(self, ctx, colmap, info: dict) -> dict:
        """Re-attach missing and wrong-pose images, only near predictions from good neighbor frames (header step 8)).
        Returns register.json recover."""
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
            out |= find_excursion_images(nm, [im.R for im in ims], C)     # out-and-back spans (12-04)
            return out

        sus = suspects_of(base)
        # images far from external poses after finish (external, 12-04 pass 2)
        guard = self._guard(ctx, info, base)
        gflag = set(guard.get("flagged") or []) if guard and not guard.get("warn_only") else set()
        sus |= gflag
        bad, ok_s, unk_s = rcv.split_suspects(base, order, sus, rc.recover_max_gap, rc.recover_extrap,
                                              rc.recover_pos_tol_m, rc.recover_rot_tol_deg)
        gpred = {n: p_ for n, p_ in (guard or {}).get("pred", {}).items() if n in gflag}
        cur_g = rcv.poses_of(base, gflag & unk_s)
        # good neighbors too far: judge against the external pose prediction
        for n in sorted(gflag & unk_s):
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
                ctx.log(f"warning: >{2 * rc.external_guard_pos_m:g} m from external poses overall: {guard['far_abs']} "
                        f"({rcv.ranges(guard['far_abs_names'])}): long block may have drifted "
                        f"(not re-registered, check in 3D)")
            out["guard"].update(flagged=len(guard.get("flagged") or []), where=rcv.ranges(guard.get("flagged") or []),
                                bad=len(bad & gflag), ok=len(ok_s & gflag),
                                predicted_external=sum(1 for n in bad & gflag if preds.get(n, {}).get("how") == "external"),
                                worst=(guard.get("worst") or [])[:5])
        no_pred = {t: "no_prediction" for t in targets if t not in preds}
        ctx.log(f"neighbor re-registration: unregistered {len(unreg)}, teleport·rotation jump {len(sus)}, "
                f"inconsistent {len(bad)} (consistent {len(ok_s)}, undecided {len(unk_s)}) "
                f"-> targets {len(targets)}, predicted {len(preds)}"
                + (f" ({rcv.ranges(no_pred)}: good neighbors too far)" if no_pred else ""))
        if not preds:
            out["rejected"] = rcv.count_reasons(no_pred)
            out["skipped"] = "no targets" if not targets else "no predictable targets"
            out["removed_bad"] = 0
            ctx.log(f"neighbor re-registration: {out['skipped']} -> model unchanged")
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
                raise RuntimeError(f"{CMD_REGISTRATOR} failed (round {k + 1}, code {r.code})")
            m = cmodel.read_model(reg)
            have = {im.name for im in cmodel.read_images(cur).values()}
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
            ctx.log(f"neighbor re-registration {k + 1}/{rc.recover_rounds}: attached {len(new)}, accepted {len(acc)}"
                    + (f", dropped {len(rej)} ({rcv.reason_text(rcv.count_reasons(rej))})" if rej else ""))
            if not acc:
                break
            cmodel.write_model(m, work / f"r{k}_acc")
            tri = work / f"r{k}_tri"
            tri.mkdir()
            r = colmap(CMD_TRIANGULATOR, "--database_path", dbr, "--image_path", p.frames, "--input_path",
                       work / f"r{k}_acc", "--output_path", tri, OPT_TRI_CLEAR, "0", OPT_TRI_REFINE_INTR, "0",
                       OPT_MAPPER_REFINE_F, "0", OPT_MAPPER_REFINE_EXTRA, "0", *gpu_m)
            if not (r.ok and (tri / "images.bin").exists()):
                raise RuntimeError(f"{CMD_TRIANGULATOR} failed (round {k + 1}, code {r.code})")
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
            ctx.log(f"neighbor re-registration: nothing recovered ({rcv.reason_text(out['rejected'])})"
                    + (f" -> model with {len(bad)} wrong-pose images removed" if bad else " -> model unchanged"))
            if bad:                                 # remove wrong-pose images (same as diagnose used to)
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
            raise RuntimeError(f"{CMD_BA} failed (code {r.code})")
        ali, ast = revisit.align_back(cmodel.read_model(ba), good_m)
        out["moved"] = ast
        # re-check after refinement: drop recovered images that left the prediction or hit teleport·rotation jumps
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
            out["rejected_all"] = (f"refinement moved original images (median {moved_good['median']:.3f}, limit "
                                   f"{0.25 * rc.recover_pos_tol_m:.3f}) -> rejected")
            ctx.log(f"warning: neighbor re-registration result rejected ({out['rejected_all']})")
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
        ctx.log(f"neighbor re-registration applied: {len(base.images)} -> {len(final.images)} images "
                f"(recovered {out['recovered_unregistered']} missing"
                f" + {out['recovered_bad']} wrong-pose, removed {out['removed_bad']} wrong-pose)"
                + (f", not recovered {len(rejected)} ({rcv.reason_text(out['rejected'])})" if rejected else "")
                + (f", original shift median {moved_good['median']:.3f} max {moved_good['max']:.2f}" if moved_good else ""))
        return out

    def _guard(self, ctx, info: dict, base: cmodel.Model) -> dict | None:
        """register.mode external: compare the current model with the initial external poses
        (external/external_plan.json, excursion.drift_guard).
        Corridor 1 #612~618: LingBot and COLMAP pass 2 were right, only the external final was wrong -> flagged
        images become neighbor re-registration targets. If flagged images exceed GUARD_MAX_FRAC, the external poses
        don't fit as a whole -> warn_only. None if not applicable."""
        from ..colmap import excursion as xc, pose_compare as pc
        from ..colmap.recover import ranges
        rc = ctx.project.cfg.register
        if not rc.external_guard or str(info.get("mode", "")).split("|")[0] not in ("external", "self"):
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
            ctx.log(f"warning: external pose comparison failed ({type(e).__name__}: {e}) -> not used")
            return None
        fl = g.get("flagged") or []
        if fl and len(fl) > xc.GUARD_MAX_FRAC * max(1, g.get("checked", 0)):
            g["warn_only"] = True
            ctx.log(f"warning: {len(fl)}/{g['checked']} images far from external poses (too many: poses don't fit overall) "
                    f"-> not added to re-registration targets ({ranges(fl)})")
        elif fl:
            ctx.log(f"external pose check: >{rc.external_guard_pos_m:g} m·{rc.external_guard_rot_deg:g}° beyond neighbors: "
                    f"{len(fl)} ({ranges(fl)}) -> neighbor re-registration targets")
        return g

    # ---------------------------------------------------------------- route-anchored registration (experimental)
    def _map_anchored(self, ctx, colmap, mk: dict, frames: list) -> dict | StageResult:
        """Steps 2)~5) of register.mode anchored + leveling·prior fit. Returns the dict for register.json, or
        StageResult(False) on failure."""
        p, rc = ctx.paths, ctx.project.cfg.register
        MA = [str(a) for a in rc.match_args]
        col, db, sparse = p.colmap, p.db, p.sparse
        priors = _read_priors(p.priors)
        names = [f.name for f in frames]
        secs: dict[str, float] = {}
        try:
            # for the pose_prior_mapper finish (other finishes don't use it)
            n_pri, _ = database.write_pose_priors(db, priors)
        except Exception as e:  # noqa: BLE001
            n_pri = 0
            ctx.log(f"warning: writing position priors failed: {e}")

        # 2) pair candidates near the route (+ opposite-direction candidates) -> matches_importer
        pst: dict = {}
        if not mk[CAND_DONE].exists():
            t0 = time.time()
            order, P, _, _ = anchored.route_order(priors, names)
            try:
                g0 = anchored.solve_graph(db, priors, names, anchored.GraphParams(focal=rc.anchored_focal))
                yaw, src = anchored.graph_yaw(g0), "graph"
            except Exception as e:  # noqa: BLE001
                ctx.log(f"warning: cannot solve rotations from neighbor pairs: {e} -> using route heading as yaw")
                yaw, src = anchored.route_headings(P, anchored.route_order(priors, names)[2])["yaw"], "route"
            pairs = [(i, j) for i, j in anchored.select_pairs(P, yaw, seq_window=rc.seq_overlap,
                                                                 max_dist_m=rc.anchored_max_dist_m,
                                                                 max_yaw_deg=rc.anchored_max_yaw_deg,
                                                                 max_per_image=rc.anchored_pairs_per_image)
                     if j - i > rc.seq_overlap]                 # seq_overlap neighbors already matched by sequential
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
            ctx.log(f"route pair candidates {len(pairs)} + opposite-direction {len(cross)} ({ANCH_PAIRS}, yaw {src})")
            if pairs or cross:
                r = colmap(CMD_MATCHES_IMPORTER, "--database_path", db, OPT_MATCH_LIST, col / ANCH_PAIRS,
                           OPT_MATCH_TYPE, "pairs", *MA)
                if not r.ok:
                    return StageResult(False, f"{CMD_MATCHES_IMPORTER} failed (code {r.code}). rerun to resume")
            mk[CAND_DONE].write_text(_anch_cand_tag(rc), encoding="utf-8")
        cross_names = _read_pair_names(col / ANCH_CROSS)
        prm = anchored.GraphParams(focal=rc.anchored_focal, exclude=frozenset(frozenset(c) for c in cross_names))

        # 3)~4) pose graph -> triangulation -> finish (without opposite-direction pairs)
        work = col / ANCH_DIR
        if work.exists():
            move_aside(work)
        work.mkdir(parents=True)
        res = self._anchored_pass(ctx, colmap, priors, names, prm, work, col / DB_ANCHORED, n_pri, cross_names, None, secs)
        if isinstance(res, StageResult):
            return res
        st = {**res.pop("anchored"), "pairs": pst or None, "python_seconds": secs}
        out = self._align(ctx, sparse / "0", priors, res["mapper"], {**res, "anchored_settings": _anch_settings(rc)})

        # 5) route timing check (+ on warning, once more with the re-split route)
        tc = None
        if rc.anchored_timing_warn > 0:
            t0 = time.time()
            tc, crosses = self._anchored_timing(ctx, col / out["model"], priors, names, cross_names)
            secs["timing_check"] = round(time.time() - t0, 2)
            if tc.get("warn"):
                ctx.log("warning: " + tc["message"])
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

    # ---------------------------------------------------------------- external-pose registration (experimental)
    def _map_external(self, ctx, colmap, mk: dict, frames: list, ep) -> dict | StageResult:
        """Steps 2)~3) of register.mode external + route fit. ep: external_poses.ExternalPoses (read beforehand by run).
        Returns the dict for register.json, or StageResult(False) on failure."""
        from ..colmap import excursion as xc, pose_compare as pc
        from ..colmap.recover import ranges
        p, rc = ctx.paths, ctx.project.cfg.register
        MA = [str(a) for a in rc.match_args]
        col, db, sparse = p.colmap, p.db, p.sparse
        secs: dict[str, float] = {}
        order = [f.name for f in frames if f.name in ep.c2w]          # name order = time order
        E = pc.from_external(ep)
        priors = _read_priors(p.priors) if (rc.use_floorplan_prior and p.priors.exists()) else None
        tp = pc.teleports(E)
        src = external_path(ctx)
        st: dict = {"source": ep.source, "path": str(src), "poses": len(order), "frames": len(frames),
                    "input": {k: v for k, v in ep.info.items() if k in ("status", "input_wh", "image_wh", "aspect_cropped",
                                                                     "keyframe_interval", "scene_scale", "license",
                                                                     "lingbot_version", "nonfinite_dropped", "invalid_dropped",
                                                                     "bad_K_dropped")},
                    "teleports_in": tp["teleports"], "rot_jumps_in": tp["rot_jumps"],
                    # what the finished register was built from: is_done redoes it when these poses change
                    "fingerprint": ep.fingerprint(), "source_id": ext_source_id(src)}
        dbd = anchored.read_db(db)
        _, _, w, h, _ = dbd.camera
        ep.scale_K_to((int(w), int(h)))
        focal = rc.anchored_focal or ep.focal()
        # 1.5) external pose fixes (colmap/excursion.py): out-and-back
        # jump spans -> interpolate if short, uncertain if long
        unc: set[str] = set()
        fixed: set[str] = set()
        if rc.external_clean:
            t0 = time.time()
            extra, err = None, None
            K, dist = anchored.camera_K(dbd, focal)
            # check each span with the DB (12-04 pass 2). On failure, trajectory only
            try:
                err = xc.db_pair_errors(dbd, order, {n: E[n][0] for n in order}, K, dist, C={n: E[n][1] for n in order})
                st["db_check"] = xc.db_bad_summary(err)
            except Exception as e:  # noqa: BLE001
                ctx.log(f"warning: external pose DB check failed ({type(e).__name__}: {e}) -> trajectory only")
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
                ctx.log(f"external pose fixes: {cst['short'] + cst['long']} jump spans -> interpolated {len(fixed)}"
                        + (f" ({ranges(fixed)})" if fixed else "") + f", uncertain {len(unc)}"
                        + (f" ({ranges(unc)}, left out of initial model, registered later)" if unc else "")
                        + (f", kept {cst['kept_db_ok']} (DB agrees)" if cst.get("kept_db_ok") else "")
                        + (f"; DB neighbor pairs {dc['pairs']}, rotation off {dc['bad']} (>{dc['tol_deg']:g}°)"
                           if dc.get("pairs") else ""))
            for sg in cst["segments"]:
                if sg["action"] == "warn":
                    ctx.log(f"warning: long external pose jump {sg['first']} ~ {sg['last']} ({sg['n']} images, "
                            f"{sg['enter_deg']}°/{sg['leave_deg']}°) -> kept, no strong DB evidence "
                            f"(DB {sg['db']}, external_clean_long "
                            f"{rc.external_clean_long})")
        trust = [n for n in order if n not in unc]
        # 2) to floor plan coords: fit to the route if present, else level only + external_scale
        s = A = b = None
        if priors:
            try:
                s, A, b, fit = pc.align_to_priors({n: E[n] for n in trust}, priors, level=rc.gimbal_level)
                st["to_plan"] = {"how": "priors", **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in fit.items()}}
                ctx.log(f"external poses -> route fit: scale {s:.4f}, median residual {fit['resid_median_m']:.2f} m, "
                        f">1 m {fit['far_1m']}")
            except ValueError as e:
                ctx.log(f"warning: cannot fit external poses to route ({e}) -> level only")
        if s is None:
            R0 = np.array([E[n][0] for n in trust])
            C0 = np.array([E[n][1] for n in trust])
            A = pair_verify.level_rotation(R0, C0) if rc.gimbal_level else np.eye(3)
            s, b = float(rc.external_scale or 1.0), np.zeros(3)
            st["to_plan"] = {"how": "level_only", "scale": s}
            if not rc.external_scale and ep.source != "self":
                ctx.log("note: no route, external pose scale unknown -> 1 unit = 1 m (pair·revisit thresholds). "
                        "set register.external_scale to override")
        Ew = pc.apply_sim({n: E[n] for n in order}, s, A, b)
        st["transform"] = {"scale": float(s), "rotation": np.asarray(A).tolist(), "translation": np.asarray(b).tolist()}
        R2 = np.array([Ew[n][0] for n in order])
        C2 = np.array([Ew[n][1] for n in order])
        if tp["teleports"] or tp["rot_jumps"]:
            ctx.log(f"note: external poses have {tp['teleports']} teleports·{tp['rot_jumps']} rotation jumps "
                    + ", ".join(f"{x['a']}->{x['b']}" for x in tp["list"][:3]))

        # pair candidates -> matches_importer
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
            ctx.log(f"external pose pair candidates {len(pairs)} ({EXT_PAIRS})")
            if pairs:
                r = colmap(CMD_MATCHES_IMPORTER, "--database_path", db, OPT_MATCH_LIST, col / EXT_PAIRS,
                           OPT_MATCH_TYPE, "pairs", *MA)
                if not r.ok:
                    return StageResult(False, f"{CMD_MATCHES_IMPORTER} failed (code {r.code}). rerun to resume")
            mk[CAND_DONE].write_text(_ext_cand_tag(rc, ep.fingerprint()), encoding="utf-8")
        st["pairs"] = len(_read_pair_names(col / EXT_PAIRS))

        # 3) pair cleanup on copy -> initial model -> triangulation -> finish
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
                # external poses already near the route: loose, only to stop drift (same as anchored)
                k = float(rc.anchored_prior_sigma_scale)
                loose = {**priors, "frames": [{**f, "sigma": [k * float(v) for v in f.get("sigma", [1.0, 1.0, 1.0])]}
                                              for f in priors["frames"]]}
                try:
                    n_pri, _ = database.write_pose_priors(dbx, loose)
                except Exception as e:  # noqa: BLE001
                    ctx.log(f"warning: writing position priors failed: {e}")
            if not n_pri:
                ctx.log("warning: external_finish prior_mapper needs a route (priors.json) -> ba")
                fin = "ba"
        if rc.anchored_verify_rot_deg > 0:
            t0 = time.time()
            K, dist = anchored.camera_K(dbd, focal)
            # fixed (interpolated)·uncertain images excluded from the reference (drop_unknown False = their pairs kept)
            ref = pair_verify.Reference({n: (R2[k], C2[k]) for k, n in enumerate(order) if n not in unc and n not in fixed},
                                        K, dist,
                                        {"poses": len(order), "source": "external"})
            vst = pair_verify.verify_pairs(dbx, ref, seq_keep=5, rot_tol_deg=rc.anchored_verify_rot_deg, dir_tol_deg=180.0,
                                           drop_unknown=False)
            secs["pair_check"] = round(time.time() - t0, 2)
            st["pair_check"] = vst
            ctx.log(f"pair cleanup (external rotation): pairs {vst['pairs']}, deleted {vst['dropped']} "
                    f"(rotation {vst['drop_rot']}, "
                    f"no pose {vst['drop_no_pose']})")
        init = anchored.initial_model(dbd, order, R2, C2, np.array([n not in unc for n in order], bool), focal)
        if len(init.images) < 2:
            return StageResult(False, f"external-pose registration: {len(init.images)} initial poses "
                                      f"(DB image names don't match)")
        t0 = time.time()
        fst = self._tri_finish(ctx, colmap, init, dbx, work, fin, n_pri, "external-pose registration",
                               pre_register=bool(unc or fixed),
                              free=unc)
        if isinstance(fst, StageResult):
            return fst
        weak = fst.pop("_weak", set())
        secs["finish"] = round(time.time() - t0, 2)
        # post-finish poses vs. initial external poses (recorded; the
        # actual fix is in neighbor re-registration _recover)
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
                    ctx.log(f"warning: after finish, >{2 * rc.external_guard_pos_m:g} m from external poses overall: "
                            f"{g['far_abs']} ({ranges(g['far_abs_names'])}): long block may have drifted "
                            f"(missed by neighbor check, rechecked after revisit refinement)")
                st["guard_finish"].update(flagged=len(g["flagged"]), where=ranges(g["flagged"]), worst=g.get("worst", [])[:5],
                                          weak_flagged=len(set(g["flagged"]) & weak))
                if g["flagged"]:
                    wk = set(g["flagged"]) & weak
                    ctx.log(f"after finish: {len(g['flagged'])} images off external poses ({ranges(g['flagged'])}, "
                            f">{rc.external_guard_pos_m:g} m·{rc.external_guard_rot_deg:g}° beyond neighbors) "
                            f"-> neighbor re-registration targets"
                            + (f"; {len(wk)} were re-attached after too few observations"
                               + (" (finish_guard on, accepted near prediction)" if fst.get("final_register") else
                                  " (finish_guard off, final image_registrator without external poses)") if wk else ""))
            except Exception as e:  # noqa: BLE001
                ctx.log(f"warning: post-finish external pose comparison failed ({type(e).__name__}: {e})")
        if unc:
            got = {im.name for im in cmodel.read_images(sparse / "0").values()} & unc
            st["uncertain"]["registered"] = len(got)
            ctx.log(f"uncertain: {len(unc)}, attached in finish {len(got)} (rest -> neighbor re-registration)")
        st.update({**fst, "finish": fin, "python_seconds": secs})
        schemas.write_json(work / "external.json", st)
        out = {"mapper": "external", "pair_verify": None, "aligned": False, "model": f"{sparse.name}/0"}
        if priors:
            out = self._align(ctx, sparse / "0", priors, "external", out)
        out.update({"external": st, "external_finish": fin, "external_settings": _ext_settings(rc)})
        return out

    def _anchored_pass(self, ctx, colmap, priors: dict, names: list[str], prm, work: Path, dbx: Path, n_pri: int,
                       cross_names: list, keep_cross: set | None, secs: dict) -> dict | StageResult:
        """Pose graph -> dbx copy (prior sigma multiplier, pair cleanup, keep only keep_cross of opposite-direction
        pairs) -> triangulation -> finish -> sparse/0.
        Returns {"mapper", "pair_verify", "aligned", "model", "anchored": stats} or StageResult(False)."""
        p, rc = ctx.paths, ctx.project.cfg.register
        db = p.db
        t0 = time.time()
        try:
            g = anchored.solve_graph(db, priors, names, prm)
        except Exception as e:  # noqa: BLE001
            return StageResult(False, f"route-anchored registration: pose graph failed: {e}")
        secs["graph" if keep_cross is None else "graph2"] = round(time.time() - t0, 2)
        gst = g["stats"]
        ctx.log(f"pose graph: {gst['used']}/{gst['frames']} images (connected {gst['connected']}, "
                f"far from route {gst['dropped_far']}), "
                f"focal {gst['focal']}, rel. rotation residual median {gst['rotation'].get('rel_res_median_deg')}°, "
                f"route flags (stops·sharp turns) {gst['route_flagged']}")
        if dbx.exists():
            move_aside(dbx)
        shutil.copy2(db, dbx)
        if rc.anchored_finish == "prior_mapper" and n_pri:
            # graph·triangulation already put cameras near the route, priors only need to stop drift. With the original
            # sigma (0.5 m) straight corridors tilt all cameras 2~3° around the
            # corridor axis to match the route (v4, RESULTS.md section 3)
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
            ctx.log(f"pair cleanup: pairs {vst['pairs']}, deleted {vst['dropped']} "
                    f"(rotation {vst['drop_rot']}, no pose {vst['drop_no_pose']})"
                    + (f", added {len(keep_ids)} opposite-direction pairs" if keep_ids else ""))
        init = anchored.initial_model(g["dbd"], g["order"], g["R"], g["C"], g["use"], g["focal"])
        if len(init.images) < 2:
            return StageResult(False, f"route-anchored registration: {len(init.images)} initial poses")
        fst = self._tri_finish(ctx, colmap, init, dbx, work, rc.anchored_finish, n_pri, "route-anchored registration")
        if isinstance(fst, StageResult):
            return fst
        fst.pop("_weak", None)
        fin = rc.anchored_finish
        used = CMD_PRIOR_MAPPER if fin == "prior_mapper" else "anchored"
        st = {"graph": gst, "pair_check": vst, **fst, "cross_kept": len(keep_ids)}
        return {"mapper": used, "pair_verify": None, "aligned": False, "model": f"{p.sparse.name}/0", "anchored": st}

    def _tri_finish(self, ctx, colmap, init: cmodel.Model, dbx: Path, work: Path, fin: str, n_pri: int,
                    label: str, pre_register: bool = False, free=()) -> dict | StageResult:
        """Point-free initial model init -> point_triangulator (fixed poses, dbx pairs) -> remove images with fewer than
        anchored_min_obs observations -> finish fin (prior_mapper | ba | windowed | none) -> sparse/0.
        Shared by anchored and external.
        pre_register: before BA, attach missing images (external uncertain·interpolated) first via image_registrator
        -> point_triangulator (synthetic: running BA right after removing 27 uncertain images left the piece before
        them linked on one side only and it drifted 1 m, RESULTS_fix.md).
        finish_guard (ba | windowed | none, 12-04 pass 3): missing images are attached via db_<step>.db keeping only
        pairs near the prediction (init poses fitted to the current model, else neighbor interpolation); images far
        from it are dropped (_guarded_register). Also done before BA to fill gaps. A BA round is discarded if the
        block moves far from init. free: images attached as before even without a prediction (external uncertain).
        Returns {"weak_removed", "thin", "windows", "final_register"} or StageResult(False)."""
        from ..colmap import excursion as xc, pose_compare as pc
        from ..colmap.recover import ranges
        p, rc = ctx.paths, ctx.project.cfg.register
        sparse = p.sparse
        gpu_m = [OPT_MAPPER_GPU, "1"] if rc.ba_use_gpu else []
        gpu_b = [OPT_BA_GPU, "1"] if rc.ba_use_gpu else []
        cmodel.write_model(init, work / "init")
        guard = bool(rc.finish_guard) and fin in ("ba", "windowed", "none")
        # initial poses (external poses·pose graph, floor plan coords)
        prior = pc.from_model(init)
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
            return StageResult(False, f"{CMD_TRIANGULATOR} failed ({len(init.images)} initial poses)")
        m = cmodel.read_model(work / "tri")
        weak = anchored.weak_images(m, rc.anchored_min_obs)
        m, _ = cmodel.remove_images(m, weak)
        thin = None
        if rc.anchored_max_points_per_image > 0:
            m, thin = anchored.thin_points(m, rc.anchored_max_points_per_image)
        cmodel.write_model(m, work / "kept")
        ctx.log(f"fixed-pose triangulation: {len(m.points)} points, removed (<{rc.anchored_min_obs} obs) {len(weak)}"
                + (f", points thinned {thin}" if thin else ""))

        # 4) finish
        out0 = sparse / "0"
        sparse.mkdir(parents=True, exist_ok=True)
        ok, wst = False, None
        if fin == "prior_mapper":
            if not n_pri:
                return StageResult(False, f"{label}: cannot write position priors to DB, no pose_prior_mapper finish")
            out0.mkdir(parents=True, exist_ok=True)
            r = colmap(CMD_PRIOR_MAPPER, "--database_path", dbx, "--image_path", p.frames, "--input_path", work / "kept",
                       "--output_path", out0, *PRIOR_MAPPER_EXTRA, *gpu_m)
            ok = r.ok and (out0 / "images.bin").exists()
        else:
            cur = work / "kept"
            pre_acc: list[str] = []
            if fin in ("ba", "windowed") and (pre_register or guard):
                n0 = len(m.images)
                # under-observed images also attached near prediction first (fill gaps = stop block drift)
                if guard:
                    res = self._guarded_register(ctx, colmap, cur, work / "kept_reg", dbx, work, prior, set(free), "pre",
                                                 tri, label)
                    if isinstance(res, StageResult):
                        return res
                    pre_acc = res.pop("_accepted", [])
                    fg["pre"] = res
                elif not register_rest(cur, work / "kept_reg", "pre_registered"):
                    return StageResult(False, f"{CMD_REGISTRATOR}/{CMD_TRIANGULATOR} failed (pre-BA attach)")
                ctx.log(f"pre-BA attach: {n0} -> {cmodel.count_images(work / 'kept_reg')} images")
                cur = work / "kept_reg"
            if fin == "ba":
                lim_pos = rc.external_guard_pos_m
                far_prev = len(xc.chunk_far(pc.from_model(cmodel.read_model(cur)), prior, lim_pos)) if guard else 0
                for k in range(max(1, rc.anchored_ba_rounds)):
                    if not ba(cur, work / f"ba{k}") or not tri(work / f"ba{k}", work / f"ba{k}_tri"):
                        return StageResult(False, f"{CMD_BA}/{CMD_TRIANGULATOR} failed (round {k + 1})")
                    # each BA round: discard it if the block moved from initial poses
                    if guard:
                        mk_ = cmodel.read_model(work / f"ba{k}_tri")
                        far = xc.chunk_far(pc.from_model(mk_), prior, lim_pos)
                        lim = far_prev + max(3, int(0.01 * len(mk_.images)))
                        chk = {"round": k + 1, "far": len(far), "before": far_prev, "used": len(far) <= lim}
                        if far:
                            chk["where"] = ranges(far)
                        fg["ba_check"].append(chk)
                        if len(far) > lim:
                            ctx.log(f"warning: BA round {k + 1}: block moved >{2 * lim_pos:g} m from initial poses: "
                                    f"{len(far)} ({ranges(far)}, before {far_prev}) -> this BA result discarded "
                                    f"(finishing with {cur.name})")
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
                        return StageResult(False, f"{CMD_BA} failed (window {w})")
                    res.append((core, cmodel.read_model(wd / "out")))
                merged, wst = anchored.merge_windows(base, res)
                cmodel.write_model(merged, work / "win_merged")
                if not tri(work / "win_merged", work / "win_tri"):
                    return StageResult(False, f"{CMD_TRIANGULATOR} failed (after window BA)")
                cur = work / "win_tri"
            # re-check after BA: drop pre-attached images that left the prediction, retry at the end
            if guard and pre_acc:
                late = self._finish_recheck(cmodel.read_model(cur), prior, pre_acc, rc)
                fg["pre"]["after_ba_removed"] = len(late)
                if late:
                    mm, _ = cmodel.remove_images(cmodel.read_model(cur), set(late))
                    cmodel.write_model(mm, work / "ba_checked")
                    cur = work / "ba_checked"
                    fg["pre"]["after_ba_where"] = ranges(late)
                    ctx.log(f"post-BA recheck: {len(late)} pre-attached images ({ranges(late)}) off prediction "
                            f"-> removed, retried at the end")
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
            return StageResult(False, f"{label} finish ({fin}) did not complete{kept_note(old)}")
        return {"weak_removed": len(weak), "thin": thin, "windows": wst, "final_register": fg, "_weak": set(weak)}

    @staticmethod
    def _finish_preds(model: dict, prior: dict, names: list[str], targets, rc) -> tuple[dict, dict]:
        """Two predictions for finish registration targets: (initial poses fitted to the current model, good-neighbor
        interpolation). recover.predict form."""
        from ..colmap import excursion as xc, recover as rcv
        pp = xc.prior_predict(model, prior, targets)
        ip = rcv.predict(names, model, targets, rc.recover_max_gap, rc.recover_extrap)
        return pp, ip

    @staticmethod
    def _finish_judge(R: np.ndarray, C: np.ndarray, preds: list[dict], rc) -> tuple[str, float, float] | None:
        """None (accepted) if the attached pose is within recover_pos_tol_m·recover_rot_tol_deg (+ half the rotation
        used for the prediction) of any prediction.
        Else (reason far | rotation, position·rotation difference to the nearest prediction)."""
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
        """After BA: images in names (pre-attached) that left the prediction (recomputed without them)."""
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
        """Attach DB images missing from the src model, only near predictions -> dst (the final point_triangulator
        uses all dbx pairs).
        Suspected cause of corridor 1 external #612~618 (README section 9): image_registrator re-attached images
        dropped for too few observations without external poses, and lookalike pairs placed them 1.3~1.5 m to the
        side. So (same approach as recover):
          prediction  initial poses (prior) fitted to the current model (excursion.prior_predict)
                      + good-neighbor interpolation (recover.predict)
          pairs       in dbx copy db_<tag>.db, target image pairs limited to recover_window neighbors + images
                      within recover_near_m of the prediction (recover.restrict_db).
                      No prediction -> all pairs deleted (free = external uncertain, kept as before)
          judgment    accept if the attached pose is within recover_pos_tol_m·recover_rot_tol_deg (+ half rotation)
                      of a prediction, else remove it from the model and delete its pairs
          rounds      FINISH_ROUNDS times: triangulate accepted images only (point_triangulator, db_<tag>.db) before
                      the next round (dropped images make no points = can't anchor the next registration;
                      image_registrator makes no points within one run)
        Returns register.json external/anchored .final_register.<tag> (+ "_accepted" name list) or
        StageResult(False)."""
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
                return StageResult(False, f"{CMD_TRIANGULATOR} failed ({label} finish {tag})")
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
            # pair selection basis: initial pose prediction, else interpolation
            for t in left:
                a = pp.get(t)
                if a is not None and ip.get(t) is not None:
                    # rotation tolerance = 10° + half the neighbor rotation (same as recover)
                    a = {**a, "turn": ip[t]["turn"]}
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
                return StageResult(False, f"{CMD_REGISTRATOR} failed ({label} finish {tag} "
                                          f"round {k + 1}, code {r.code})")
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
                return StageResult(False, f"{CMD_TRIANGULATOR} failed ({label} finish {tag} round {k + 1})")
            cur = work / f"{tag}_r{k}_tri"
        if not tri(cur, dst):
            return StageResult(False, f"{CMD_TRIANGULATOR} failed ({label} finish {tag})")
        left = [t for t in targets if t not in how and t not in rejected]
        reasons = rcv.count_reasons({n: v["reason"] for n, v in rejected.items()})
        st.update(accepted=len(accepted), rejected=len(rejected), reasons=reasons, not_registered=len(left),
                  accepted_how={h: sum(1 for v in how.values() if v == h) for h in ("prior", "interp", "free")},
                  accepted_where=rcv.ranges(accepted), rejected_where=rcv.ranges(rejected),
                  rejected_list=sorted(rejected.values(), key=lambda v: -(v.get("pos") or 0))[:20])
        st["_accepted"] = accepted
        what = "pre-BA attach" if tag == "pre" else "final registration"
        ctx.log(f"{label} {what} (near prediction only): {len(targets)} targets -> accepted {len(accepted)}"
                + (f", dropped {len(rejected)} ({rcv.reason_text(reasons)}: {rcv.ranges(rejected)})"
                   if rejected else "")
                + (f", not attached {len(left)}" if left else "")
                + (" -> dropped images go to neighbor re-registration·diagnosis" if rejected else ""))
        for v in st["rejected_list"][:5]:
            if v.get("pos") is not None:
                ctx.log(f"  dropped {v['image']}: {v['pos']:.2f} m·{v['rot']:.0f}° from prediction "
                        f"({REASONS_FINISH.get(v['reason'], v['reason'])})")
        return st

    def _anchored_timing(self, ctx, model_dir: Path, priors: dict, names: list[str], cross_names: list,
                         knots_s: list[float] | None = None):
        """5) Route timing check (anchored.timing_check). knots_s: check with changed along-line anchor distances
        (re-split route). Returns (dict for register.json, opposite-direction pairs that passed)."""
        p, rc = ctx.paths, ctx.project.cfg.register
        if not p.path_json.exists():
            return {"skipped": "no path.json (anchor times unknown)"}, []
        try:
            from ..pathing import PathModel
            from .prior import section_path
            pm = PathModel(section_path(p)[0])      # same route as priors.json (auto end = video length)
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
            ctx.log(f"warning: route timing check failed: {e}")
            return {"skipped": f"check failed: {e}"}, []
        tc["cross_candidates"], tc["cross_verified"] = len(cross_names), len(crosses)
        for q in tc["parts"]:
            q["w"] = round(float(q["w"]), 3)
        ks = [iv["k"] for iv in tc["intervals"]]
        if tc["compared_intervals"] >= 2:
            ns = anchored.retime_knots(pm.ts, pm.ss, ks)
            tc["retime_s"] = [round(x, 3) for x in ns]
            tc["anchor_shift_s"] = anchored.anchor_time_shifts(pm.ts, pm.ss, ns)
        tc["message"] = _timing_message(tc, pm.ts)
        ctx.log(f"route timing check: {len(tc['segments'])} pieces, "
                f"opposite-direction pairs {len(crosses)}/{len(cross_names)} passed, "
                f"span k " + ", ".join(f"{iv['t0']:g}~{iv['t1']:g}s {iv['k'] if iv['k'] is not None else '-'}"
                                      for iv in tc["intervals"]) + f", spread {tc['spread']:.1%}")
        return tc, crosses

    def _anchored_retime(self, ctx, colmap, tc: dict, crosses: list, names: list[str], prm, work: Path,
                         cross_names: list, secs: dict) -> dict | None:
        """After a warning: route with along-line anchor distances set to tc["retime_s"] -> priors_retimed.json -> once
        more from the graph (adding verified opposite-direction pairs to link pieces with 3D points). Pass-1 results
        are moved to work/pass1_*. On failure, revert to pass 1 and return None."""
        p, rc = ctx.paths, ctx.project.cfg.register
        col, sparse = p.colmap, p.sparse
        from ..pathing import build_priors, done_times
        from ..schemas import Anchor, CameraPath
        t0 = time.time()
        from .prior import section_path
        path = section_path(p)[0]                   # same route as priors.json (auto end = video length)
        anc = sorted(path.anchors, key=lambda a: a.t)
        new = CameraPath([Anchor(a.t, a.point, s) for a, s in zip(anc, tc["retime_s"])], path.stroke,
                         path.camera_height, path.sigma_xy, path.sigma_z)
        done = schemas.read_json(p.frames_done)
        pri2, _ = build_priors(new, names, float(done["fps"]), done_times(done))
        schemas.write_json(col / PRIORS_RETIMED, pri2)
        # db_anchored.db is written by _anchored_pass (db.db priors keep the original route)
        n2 = len(pri2["frames"])
        moved = {}
        for nm, dst in ((p.sparse.name, "pass1_sparse"), (SPARSE_ALIGNED, "pass1_aligned"), (DB_ANCHORED, "pass1_db_anchored.db")):
            if (col / nm).exists():
                (col / nm).rename(work / dst)
                moved[nm] = work / dst
        order = anchored.route_order(pri2, names)[0]
        keep = {frozenset((order[c["i"]], order[c["j"]])) for c in crosses}
        ctx.log("route re-split (anchor time errors " + ", ".join(f"{s:+.1f}s" for s in tc.get("anchor_shift_s", []))
                + f") -> {PRIORS_RETIMED}, redo from graph with {len(keep)} opposite-direction pairs")
        w2 = work / "retime"
        w2.mkdir(parents=True, exist_ok=True)
        res = self._anchored_pass(ctx, colmap, pri2, names, prm, w2, col / DB_ANCHORED, n2, cross_names, keep, secs)
        if isinstance(res, StageResult):
            ctx.log(f"warning: registration with re-split route failed ({res.message}) -> using pass-1 result")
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
        """load_reference + copy to db_verified.db + verify_pairs. If impossible, {"skipped": reason, ...}.
        names: all image names (time order). With pass1_stride > 1, images skipped in pass 1 are interpolated
        (gap <= 2 x stride)."""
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
            ctx.log(f"warning: reading pass-1 reference poses failed: {e} -> using pass-1 result as-is")
            return {"skipped": f"reference poses failed: {e}"}
        ri = {k: ref.info[k] for k in ("models", "poses", "far_dropped", "unfit_models", "leveled_deg",
                                       "interpolated", "interp_far_dropped") if k in ref.info}
        if len(ref.poses) < MIN_REF_FRAC * n_frames:
            ctx.log(f"warning: pass-1 reference poses {len(ref.poses)}/{n_frames} (under half) "
                    f"-> no pair verification, using pass-1 result")
            return {"skipped": "reference poses under half", "reference": ri}
        ref_loose = None
        if rc.verify_unknown == "loose":
            try:
                ref_loose = pair_verify.load_reference(col / SPARSE_PASS1, priors, max_far_m=rc.verify_max_far_m,
                                                       level=rc.gimbal_level, order=sorted(names),
                                                       interp_max_gap=max(rc.verify_loose_gap, 2 * rc.pass1_stride))
                ri["loose_poses"] = len(ref_loose.poses)
            except Exception as e:  # noqa: BLE001
                ctx.log(f"warning: loose reference poses failed: {e} -> pairs without reference are deleted")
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
            ctx.log(f"warning: pair verification failed: {e} -> using pass-1 result (copy {old.name if old else '-'})")
            return {"skipped": f"pair verification failed: {e}", "reference": ri}
        st["reference"] = ri
        ctx.log(f"pair verification: pairs {st['pairs']}, deleted {st['dropped']} "
                f"(rotation {st['drop_rot']}, direction {st['drop_dir']}, "
                f"no reference {st['drop_unknown']}, no pose {st['drop_no_pose']}"
                + (f", deleted by loose reference {st['drop_loose']}" if "drop_loose" in st else "")
                + f"), reference poses {len(ref.poses)}"
                + (f" (interpolated {ref.info['interpolated']})" if ref.info.get("interpolated") else "")
                + (f", kept by loose reference {st['kept_loose']}" if "kept_loose" in st else "")
                + (f", no reference: within {rc.verify_unknown_max_m:g} m of route kept {st['kept_prior']}"
                   f"·too far {st['drop_prior_far']}·heading off {st['drop_prior_yaw']}" if "kept_prior" in st else "")
                + (f", kept unchecked (no reference) {st.get('kept_unknown', 0)}"
                   if rc.verify_unknown == "keep" else ""))
        return st

    # ---------------------------------------------------------------- single-pass registration (old flow)
    def _map(self, ctx, exe, colmap, db: Path, sparse: Path) -> str | None:
        """Run registration and return the method name used. None on failure."""
        p, rc = ctx.paths, ctx.project.cfg.register
        if p.priors.exists() and rc.use_floorplan_prior:
            try:
                n, missing = database.write_pose_priors(db, schemas.read_json(p.priors))
                ctx.log(f"position priors written: {n} images" + (f", {len(missing)} not in DB" if missing else ""))
            except Exception as e:  # noqa: BLE001
                n = 0
                ctx.log(f"warning: writing position priors failed: {e} -> mapper")
            if n:
                r = colmap(CMD_PRIOR_MAPPER, "--database_path", db, "--image_path", p.frames,
                           "--output_path", sparse, *PRIOR_MAPPER_EXTRA, *map(str, rc.mapper_args))
                if r.ok and _has_models(sparse):
                    return CMD_PRIOR_MAPPER
                old = move_aside(sparse, "prior_failed")
                sparse.mkdir(parents=True, exist_ok=True)
                ctx.log(f"warning: {CMD_PRIOR_MAPPER} failed (code {r.code}) -> retry with mapper"
                        f"{kept_note(old)}")
        if rc.mapper == "global":
            if rc.mapper_args:
                ctx.log("note: register.mapper_args are incremental-mapper options, not passed to the global mapper")
            # GLOMAP needs focal length estimation (video frames have no EXIF) -> view_graph_calibrator.
            # It modifies the DB directly, so use a copy (falling back to incremental uses the original DB as-is)
            dbg = db.with_name("db_global.db")
            shutil.copy2(db, dbg)
            r = colmap(CMD_VGC, "--database_path", dbg)
            if r.ok:
                r = colmap(CMD_GLOBAL, "--database_path", dbg, "--image_path", p.frames, "--output_path", sparse)
            if r.ok and _has_models(sparse):
                return CMD_GLOBAL
            old = move_aside(sparse, "global_failed")
            sparse.mkdir(parents=True, exist_ok=True)
            ctx.log(f"warning: global registration failed -> retry with incremental"
                    f"{kept_note(old)}")

        r = colmap(CMD_MAPPER, "--database_path", db, "--image_path", p.frames, "--output_path", sparse,
                   *map(str, rc.mapper_args))
        if r.ok and _has_models(sparse):
            return CMD_MAPPER
        return None
