"""Read and validate project.yaml. This file is the reference for fields and defaults (CONTRACT.md section 4)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any

import re
import yaml


class ConfigError(ValueError):
    pass


@dataclass
class Tools:
    colmap: str | None = None       # COLMAP 4.x (COLMAP.bat of the Windows CUDA build)
    brush: str | None = None        # brush_app.exe (default trainer)
    lichtfeld: str | None = None    # LichtFeld-Studio.exe (high-quality option if present)
    python: str = "python"            # Python used for helper scripts
    # LingBot-Map 2.0 (CC BY-NC 4.0 non-commercial, poses stage of register.mode external. src/indoorgs/lingbot.py).
    # With python·repo·checkpoint set, external poses are made automatically.
    # indoorgs init finds and fills them (e.g. C:/tools/lingbot, ~/lingbot)
    # python of the LingBot-only venv (e.g. C:/3DGS/lingbot/.venv/Scripts/python.exe)
    lingbot_python: str | None = None
    lingbot_repo: str | None = None        # lingbot-map-v2 clone (folder containing infer.py)
    lingbot_checkpoint: str | None = None  # weights folder (model_weights.pt + config.json) or model_weights.pt
    lingbot_config: str | None = None      # config.json (default: config.json next to the weights)
    # LingBot-Map 1.0 (Apache-2.0 code and weights, docs/LINGBOT_V1.md): the fallback when 2.0 is not installed.
    # Its own clone, venv and weights (never mixed with the 2.0 keys above); indoorgs init finds them too
    lingbot1_python: str | None = None     # python of the LingBot-Map 1.0 venv (pip install -e ".[vis]" in the clone)
    lingbot1_repo: str | None = None       # lingbot-map clone (folder containing demo_render/batch_demo.py)
    lingbot1_checkpoint: str | None = None  # lingbot-map.pt (robbyant/lingbot-map) or the folder holding it
    # which LingBot the poses stage runs: auto = 2.0 if its files are there, else 1.0, else none (poses stage fails;
    # use register.mode two_pass for COLMAP only). 2 or 1 = only that version. `indoorgs check` shows the choice
    lingbot_version: str | int = "auto"


@dataclass
class Section:
    name: str                         # section name: letters, digits, _ and - (becomes a folder name)
    video: str = ""                   # video file of this capture (or use images:). Relative = project folder
    # Capture scope: plan.json room ids this video covers. Empty = automatic (rooms containing the cameras). The GUI
    # writes sections/<name>/scope.json (error if both are set and differ, scope.py). Rooms walls builds planes for,
    # merge's crop scope
    rooms: list[str] = field(default_factory=list)
    # Import an old registration (12-05, colmap/import_model.py): an already registered COLMAP folder (data = images +
    # sparse/0, or just sparse/0). If set, extract·prior·poses are skipped and register imports that model into data/
    # (no re-registration). video may be empty. Relative paths are project-relative, {section} = section name. Layout is
    # merged/layout.json (layout_v4 format + section_keys)
    import_model: str | None = None
    # A folder of photos instead of a video (12-15): jpg/jpeg/png, taken in walking order (file name order). The
    # extract stage copies them to frames/ (thinned evenly to extract.max_photos, default all); photos whose size or
    # orientation differs from the majority are left out (one camera per section). Unordered photos: register.matcher
    # exhaustive
    images: str | None = None


@dataclass
class ExtractCfg:
    min_diff: float = 4.0             # keep a frame only if it differs this much (mean 0-255) from the last kept
    sharp_ratio: float = 0.8          # drop frames below this x the local (~2 s) median sharpness
    # Max frame count (0 = no limit). Above it, thin evenly by time and motion (rotation)
    # (stages/extract.thin_candidates). 1100: the old 4th-scan corridor 1 registration worked well with 1,100 frames
    # (1,084 registered), matching 25 min. 2,878 frames stalled matching for 10+ hours on the 3060 Ti, and the
    # 1,380-frame room took ~9 h per registration (experiments/e2e_v4/SPEED.md). Registration time grows superlinearly
    # with frame count
    max_frames: int = 1100
    # photo folders (sections[].images): limit on photos kept (0 = all). Separate from max_frames: a photo set is already
    # a selection, and 3,000 photos silently cut to 1,100 surprised (P14-5)
    max_photos: int = 0
    # photo folder mixing cameras/lenses (EXIF model + focal length): "largest" keeps the largest group, "all" keeps them
    # all. Whenever 2+ groups are kept (also a zoom lens with no dominant focal length), register gives each group its
    # own COLMAP camera (colmap/database.split_cameras, P14-4)
    mixed_cameras: str = "largest"


@dataclass
class RegisterCfg:
    matcher: str = "sequential"      # sequential | exhaustive
    mapper: str = "incremental"      # incremental | global  (corridor 1 test: global is unusable)
    use_floorplan_prior: bool = True  # only meaningful when plan.json + path.json exist
    # below this share of frames in the model used (or with 2+ models of >= 10 images) the register log, report and qa
    # say the section is only partly registered (white walls / unordered photos can split the model)
    min_registered_frac: float = 0.7
    # below this share of frames in the model used, register fails (a model of a small part of the section is no
    # usable result); 0 = never fail. Applies to new registrations, a finished one is not re-judged
    min_registered: float = 0.3
    camera_model: str = "OPENCV"
    # Extra COLMAP options appended as-is for features·matching (e.g. testing learned features ALIKED·LightGlue; only
    # names confirmed with -h on the PC). extract_args -> feature_extractor, match_args -> all *_matcher and
    # matches_importer. Changing them redoes features from scratch (db.db is moved aside)
    extract_args: list[str] = field(default_factory=list)
    match_args: list[str] = field(default_factory=list)
    # Extra options for the pass-2 incremental mapper (mapper / pose_prior_mapper only, not global_mapper), e.g.
    # ["--Mapper.ba_global_frames_ratio", 1.3] to run fewer global BAs. Empty = COLMAP defaults (as before)
    mapper_args: list[str] = field(default_factory=list)
    seq_overlap: int = 20             # sequential: match with this many frames before/after
    loop_detection: bool = True       # sequential: link when passing the same place again (needs a vocabulary tree)
    # vocabulary tree file (if missing COLMAP downloads it; offline -> retry without loop detection)
    vocab_tree: str | None = None
    # Two-pass registration + pair verification with walking-route poses (only with position priors.
    # experiments/prior_matching/RESULTS.md). Pass 1: seq_overlap pairs before/after + pose_prior_mapper -> add
    # candidate pairs (spatial; exhaustive if matcher=exhaustive) -> delete pairs inconsistent with pass-1 poses in a DB
    # copy -> pass 2 -> level and refit to priors. Off = old single pass
    pair_verify: bool = True
    # candidate pairs: within this distance (m) of prior position (6 m·80 frames too few, 8 m works)
    verify_max_distance: float = 12.0
    verify_max_neighbors: int = 300    # candidate pairs: max nearest frames per image (COLMAP does not accept 0)
    # Candidate pair selection (ignored if matcher=exhaustive). spatial = spatial_matcher, verify_max_neighbors nearest.
    # strata = all within strata_near_m by position prior + beyond that, up to verify_max_distance, 1 in strata_every
    # per strata_band_m band -> matches_importer (colmap/strata.py, SPEED.md section 5)
    candidates: str = "spatial"
    strata_near_m: float = 3.0
    strata_band_m: float = 3.0
    strata_every: int = 6
    verify_seq_keep: int = 10          # pairs within this many frames in name order are kept unchecked
    verify_rot_tol_deg: float = 30.0   # delete if relative rotation differs from pass-1 poses by more than this
    verify_dir_tol_deg: float = 45.0   # delete if travel direction differs from pass-1 poses by more than this
    # frames farther than this from the prior in pass 1 are dropped from the reference
    verify_max_far_m: float = 1.5
    # Far pairs of frames with no pass-1 reference pose (corridor 1: deleting 20,491 of 43,859 broke revisit links ->
    # double image, RESULT_5070 3-4). drop = old behavior (delete all). loose = same check against a reference
    # interpolated up to verify_loose_gap frames, delete if still none (default). keep = keep unchecked (risk: fake
    # pairs from similar-looking other places, like evacuation maps, enter pass 2). Deleted pairs are restored by
    # refine_revisits using the pass-2 model
    verify_unknown: str = "loose"
    # loose: interpolate if neighbor order gap in the same pass-1 model is <= this (strict: 2 x pass1_stride)
    verify_loose_gap: int = 12
    # loose (experimental): with no interpolated reference either, keep only pairs whose walking-route positions
    # (priors) are within this horizontal distance and whose match relative rotation vs. route heading differs by under
    # 90°. 0 (default) = not used -> delete. Synthetic revisit scene (experiments/real_fixes/RESULTS_register.md section
    # 1, pass-1 hole, 2 seeds): at 3 m seed 0 got 276/276 with 0 wrong but seed 1 folded 91 frames; distance only (no
    # heading) and keep folded 84~87 -> off by default. Double images from deleted pairs are fixed by revisit refinement
    # (seed 1 old method 20 cm -> 0.2 cm)
    verify_unknown_max_m: float = 0.0
    # Revisit refinement (pair_verify flow, after pass 2. colmap/revisit.py, a team member's
    # experiments/real_corridor12/1_refine_poses.py). Re-select far pairs of db.db with the pass-2 model (same-feature
    # 3D offset < refine_max_offset_m means same place; above it, a similar-looking other place, dropped) ->
    # db_refine.db -> repeat point_triangulator + bundle_adjuster at tolerances refine_schedule px (intrinsics fixed) ->
    # similarity transform to original coordinates -> colmap/sparse_refined/0. Not used if revisit-pair epipolar error
    # gets worse. Corridor 1: 25~59 px -> 0.8~0.9 px, about 25 min
    refine_revisits: bool = True
    # floor plan m. corridor 1's similar-looking other places (evac maps·signs) were over 1 m apart
    refine_max_offset_m: float = 0.6
    # far pairs lacking 3D points kept only if current-pose epipolar error is below this
    refine_epi_keep_px: float = 8.0
    # tolerance per iteration (px)
    refine_schedule: list[float] = field(default_factory=lambda: [80.0, 40.0, 20.0, 10.0, 4.0])
    # Automatic start tolerance: if the worst same-place group offset (median epipolar px) x 1.25 exceeds the first
    # schedule value, prepend steps starting from it and halving (max refine_start_max_px). Two visits offset more than
    # the tolerance can't be tied into one point by triangulation, so BA can't pull them together -> RTX 5090 test PC
    # corridor 2: 411 px·88 px groups stayed as they were with an 80 px start (12-03)
    refine_auto_start: bool = True
    refine_start_max_px: float = 640.0
    # level the model assuming the horizon is kept level (gimbal). Off for hand-tilted videos
    gimbal_level: bool = True
    # Speed (experiments/e2e_v4/SPEED.md). Pass 1 only needs reference poses for pair verification, so register every
    # Nth frame and interpolate between
    # pass-1 pose_prior_mapper every N frames (1 = all, old). In-between
    # frames interpolated within the same model (gap <= 2N only)
    pass1_stride: int = 3
    # incremental | global (experimental·risky: pass 2 with global_mapper, fast but folds depending on seed)
    pass2_mapper: str = "incremental"
    # Whether pass-2 incremental uses pose_prior_mapper (position priors, old flow). false = plain mapper then
    # leveling·prior fit (2.6~3x faster). Default true: at normal v4 density plain mapper 8/9·pose_prior 7/9 correct,
    # but at 3x density (781 frames) plain mapper 1/3·pose_prior 3/3 (SPEED.md sections 4·5). Real videos (1,380 frames)
    # are on the dense side. With gimbal_level off, priors go first even if false
    pass2_priors: bool = True
    # Fold check + retry (colmap/fold.py, SPEED.md section 4). If the pass-2 result looks folded, retry with another
    # seed (--Mapper.random_seed). Max retries (0 = check·report only). If all fold, the attempt with the smallest fit
    # residual. Stops if numbers are effectively identical to the previous attempt. null (default) = auto: 0 if pass 2
    # is pose_prior_mapper (pass2_priors true, pass2_mapper incremental), 1 for plain mapper·global. Basis: on synthetic
    # v4 the default flow (pass 1 every 3 frames + pose_prior_mapper) never folded in 9 seeds; folds appear only with
    # plain mapper·global·stride 1 depending on seed (SPEED.md sections 2·4). Real corridors 1·2 gave the same numbers
    # on retry, 2~3 hours each (RESULT_5070 3-2·3-3)
    fold_retries: int | None = None
    # fold: fraction of frames over far_m from the prior exceeds this (v4 good 7~10%, folded 14~91%)
    fold_far_frac: float = 0.2
    # far_m = max(1 m, this x route error). route error =
    # max(sigma_xy, median residual/1.18) (max 1 m) (colmap/fold.py)
    fold_far_sigma: float = 3.0
    fold_resid_m: float = 1.0          # fold: median prior-fit residual (m) exceeds max(this, 2.5 x sigma_xy)
    # fold: teleports at least this many (v4 good incremental 0·global 0~6, folded mostly 9~15. 0 = off)
    fold_teleports: int = 5
    # fold: fraction of frames rotated over 30° from pass-1 reference poses exceeds this
    fold_rot_frac: float = 0.2
    # Route-anchored registration (experimental, experiments/anchored/RESULTS.md, colmap/anchored.py). Only with
    # position priors. two_pass = flow above as-is (default). anchored = fix poses first from route position + route
    # heading (yaw) + gimbal level, match only pairs near the route -> fixed-pose triangulation -> finish
    # (anchored_finish). No incremental SfM
    # self (experimental, no floor plan or route needed): a COLMAP pass on neighbor pairs only gives the poses
    # the external flow below uses (far pairs checked against them), see stages/register.py _self_poses
    mode: str = "two_pass"             # two_pass | anchored | external (external poses, below) | self
    # mode self: far pairs matched between parts of the neighbor-pair pass that share no image (joined via 3D points)
    self_bridge_pairs: int = 1500
    # mode self: every Nth image in the neighbor-pair pass (1 = all; on the synthetic corridor 3 left pieces too small
    # to join)
    self_stride: int = 1
    # pair candidates: route-position horizontal distance within this
    # (seq_overlap neighbors already matched sequentially)
    anchored_max_dist_m: float = 6.0
    anchored_max_yaw_deg: float = 60.0  # pair candidates: yaw (view direction) difference within this
    anchored_pairs_per_image: int = 30  # pair candidates: max nearest per image
    # before triangulation, delete pairs in a DB copy whose relative
    # rotation differs from the graph's by more (0 = off)
    anchored_verify_rot_deg: float = 10.0
    # after triangulation, frames with fewer 3D point observations are removed and re-registered in finish
    anchored_min_obs: int = 30
    # prior_mapper (pose_prior_mapper --input_path: register the rest + prior BA) | ba | windowed | none
    anchored_finish: str = "prior_mapper"
    # finish=prior_mapper: position prior sigma multiplier in db_anchored.db (v4: x1 camera tilt 2.7~3.1°, x4 0.1~0.7°,
    # x10 1.5~4°. RESULTS.md section 3)
    anchored_prior_sigma_scale: float = 4.0
    anchored_ba_rounds: int = 2        # finish=ba: how many times bundle_adjuster -> re-triangulate
    # finish=ba/windowed: bundle_adjuster iterations (BundleAdjustmentCeres.max_num_iterations)
    anchored_ba_iters: int = 100
    anchored_window: int = 40          # finish=windowed: window size (frames, half overlap)
    # before finish, keep only this many long-track points per frame (0 = no reduction)
    anchored_max_points_per_image: int = 0
    anchored_focal: float | None = None  # focal length px (default: estimated from F matrices)
    # Section scale linking·route timing check (RESULTS.md section 7). If the model splits into pieces (e.g. at
    # turnarounds), piece scale is taken from the route; wrong anchor times freeze wrong piece scales -> link pieces
    # with opposite-direction pairs (same wall seen from opposite sides) and check
    # also match opposite-direction candidates (yaw diff over anchored_max_yaw_deg and lines of sight meet ahead). Not
    # used for the graph·pass-1 finish
    anchored_cross_pairs: bool = True
    anchored_cross_max_dist_m: float = 6.0  # opposite-direction candidates: route horizontal distance within this
    anchored_cross_per_image: int = 30  # opposite-direction candidates: max nearest per image
    # route timing warning if anchor section scales (k) differ by more than this ratio (0 = no check)
    anchored_timing_warn: float = 0.08
    # on warning, redo once from the graph with the route re-split by
    # along-line anchor distance (with opposite-direction pairs)
    anchored_retime: bool = True
    # External-pose registration (experimental, mode: external. colmap/external_poses.py,
    # experiments/lingbot/README.md). External poses like LingBot-Map 2.0 as initial poses: pair candidates
    # (anchored_max_dist_m·anchored_max_yaw_deg·anchored_pairs_per_image) -> pair cleanup (anchored_verify_rot_deg) ->
    # fixed-pose triangulation (anchored_min_obs) -> finish external_finish -> fit to route -> revisit refinement
    # LingBot output folder or poses.json. {section} = section name.
    # Relative to project folder. Default sections/<s>/external
    external_poses: str | None = None
    # ba (bundle_adjuster <-> point_triangulator, anchored_ba_rounds
    # times) | prior_mapper (route prior BA, needs route) | none
    external_finish: str = "ba"
    # without a route, meters per external pose unit (default 1; ignored with a route, fitted to it)
    external_scale: float | None = None
    # Proceed without a route (12-05, old registration import·mode external without route): handheld capture height (m).
    # merge room-hint placement measures scale from camera height
    # old registration import: hard-link images (saves disk). Default copy = protects originals
    import_hardlink: bool = False
    route_free_camera_height: float = 1.4
    external_min_frac: float = 0.5     # fail if the fraction of frames with external poses is below this
    # 12-04 external pose fixes (colmap/excursion.py, experiments/lingbot/RESULTS_fix.md): corridor 1 #612~618 froze
    # 1.3 m·40° wrong at a LingBot jump. Spans where out-and-back jumps cancel -> <= 12 frames interpolated from neighbors,
    # longer ones (up to 30% of frames) uncertain (left out of the initial model, registered later). 12-04 pass 2 (pass 1
    # got worse on real corridor 1: registered 1042 -> 910, 155 correct frames #252~406 false positives): each span
    # checked with db.db neighbor-pair matches. short: kept as-is if the DB agrees with the external pose steps (real
    # look-around). long: per external_clean_long. Corridor 2 (README section 8): interpolating 67 frames at 12 quick
    # head turns was 25~46° wrong -> off by default. Even when on, rotation-only jumps are not fixed
    external_clean: bool = False
    # db (uncertain only if both boundaries have strong DB evidence, else
    # warn only) | warn (always warn only) | always (12-04 pass 1)
    external_clean_long: str = "db"
    # (pass 1, off by default) add steps whose DB relative rotation differs by over 10° to trajectory jumps. Real: 220
    # bad of 2,582 pairs -> false positives
    external_clean_db: bool = False
    # Post-finish poses vs. initial external poses (excursion.drift_guard): frames deviating beyond the neighborhood
    # difference by position external_guard_pos_m (floor plan m)·rotation external_guard_rot_deg -> neighbor-frame
    # re-registration targets (prediction = good neighbors, else external pose + neighborhood difference); dropped if
    # they can't be attached. Fix for #612~618
    external_guard: bool = True
    external_guard_pos_m: float = 0.5
    external_guard_rot_deg: float = 15.0
    # When re-attaching frames dropped in finish (after fixed-pose triangulation) for too few observations, only near
    # the prediction (12-04 pass 3, external·anchored ba/windowed/none): prediction = initial poses (external poses·pose
    # graph) fitted to the current model, else neighbor interpolation. Pairs only within recover_window neighbors +
    # within recover_near_m of the prediction (db_final.db); if the attached pose is over
    # recover_pos_tol_m·recover_rot_tol_deg (+ half the neighbor rotation) from the prediction, drop it and pass to
    # neighbor-frame re-registration·diagnosis. Also attached this way before BA (filling gaps); a BA round is discarded
    # if the block moves over 1 m from initial poses
    finish_guard: bool = True
    # poses stage (automatic LingBot run, register.mode external without user-given external poses. stages/poses.py)
    # torch.compile. null = auto (off on Windows -> --no-compile, same as the 12-03 test PC)
    lingbot_compile: bool | None = None
    # appended to infer.py as-is (only names confirmed with --help)
    lingbot_args: list[str] = field(default_factory=list)
    lingbot_timeout_min: float = 180.0   # stop if it takes longer than this (5090: 1,100 frames 3~5 min)
    # LingBot depth (12-05, depth_cues.py, experiments/lingbot/RESULTS_depth.md). When on, poses runs without --no-depth
    # and keeps float16 depth every lingbot_depth_stride frames -> at the end of register, model-space points with
    # per-frame scale (from registered points) (colmap/depth_points.npz) + floor·ceiling planes (register.json
    # depth_planes, colmap/depth_planes.json). Not yet used for merge scale (record only)
    lingbot_depth: bool = False
    lingbot_depth_stride: int = 4      # depth keep interval (1,100 frames -> 275, about 160 MB)
    # only pixels at or above this in-frame confidence quantile (LingBot conf has no absolute scale, so percentile)
    depth_conf_q: float = 0.5
    depth_px_step: int = 4             # one point every this many depth pixels
    depth_max_dist: float = 8.0        # drop depth points farther than this (model units) from the camera
    # anchored BA on Ceres GPU (--Mapper.ba_use_gpu / --BundleAdjustmentCeres.use_gpu). Needs a CUDA COLMAP build (not verified on one yet)
    ba_use_gpu: bool = False
    # Re-register from neighbor frames (12-03, colmap/recover.py, experiments/real_fixes/RESULTS_recover.md). After
    # pass 2·revisit refinement: unregistered frames + frames with wrong poses from teleports·rotation jumps are predicted
    # from good neighbor poses (slerp·linear), pairs limited to recover_window neighbors + within recover_near_m of the
    # predicted position in a DB copy, image_registrator -> accepted only if within recover_pos_tol_m·
    # recover_rot_tol_deg of the prediction with acceptable observations·reprojection error -> point_triangulator ->
    # bundle_adjuster. Floor-plan-coordinate models only
    recover_neighbors: bool = True
    # interpolate only if the index gap of good neighbors on both sides is <= this (same as verify_loose_gap)
    recover_max_gap: int = 12
    recover_extrap: int = 3            # with only one side, extrapolate within this many frames
    # accepted position difference (floor plan m). Similar-looking places·teleports are over 1 m off
    recover_pos_tol_m: float = 0.3
    recover_rot_tol_deg: float = 10.0  # accepted rotation difference (deg)
    recover_window: int = 10           # target frame pairs: within this many neighbors (same as verify_seq_keep)
    # target frame pairs: good frames within this distance of the predicted position (revisited places)
    recover_near_m: float = 1.5
    # how many image_registrator -> point_triangulator rounds (frames in the middle of long gaps)
    recover_rounds: int = 2
    # Move a block registered one look-alike stretch off back (12-18, colmap/period_repair.py,
    # experiments/period_shift/RESULTS.md). Repeating corridors only; kept only if better on every check. Off
    period_repair: bool = False


@dataclass
class DiagnoseCfg:
    """Diagnosis (stages/diagnose.py). Revisit consistency: pairs more than revisit_min_gap frames apart with many
    matches (re-captured places) are measured with the final model (epipolar error, same-point 3D offset); 50-frame
    blocks over revisit_warn_px·revisit_warn_m get a warning (images are not removed).
    Catches double images that pass PSNR and other checks (corridor 1 hydrant, 25~59 px before refinement). Pairs
    with 3D offset over register.refine_max_offset_m are treated as lookalike places and not counted.
    Floor-plan-coordinate models only."""
    revisit_check: bool = True        # warn about two visits of one place that do not line up (double image)
    revisit_min_gap: int = 30         # pairs at least this many images apart count as a revisit
    revisit_warn_px: float = 5.0      # warn above this median epipolar error (px) of a block
    # warn if the median two-visit 3D offset of a 50-frame block exceeds this (floor plan m. connected model 0,
    # synthetic double image 0.39~0.53 m)
    revisit_warn_m: float = 0.08
    # 12-03: distance from a roughly drawn route·floor plan is not evidence a frame is wrong (corridor 1: 75 frames "far
    # from route" were removed) -> warn only. Frames far from the route (far_from_prior)·outside floor plan rooms
    # (outside_space): "auto" = removed only when register judged the model folded (folded pieces agree frame-to-frame
    # so teleport·reprojection checks miss them: 34 of synthetic A1's 44 folded frames entered training), true = always
    # remove (old), false = never. Frames with their own evidence (high reprojection error·teleport·rotation jump·too
    # few observations) are still removed
    exclude_by_position: bool | str = "auto"


@dataclass
class TrainCfg:
    trainer: str = "brush"           # brush | lichtfeld
    preset: str = "default"          # trainer preset (trainers/*.py presets(): brush default / fast, lichtfeld default / quick / fast)
    # true = hold out 1 of every 8 frames from training for evaluation (Brush --eval-split-every 8 / LichtFeld --eval
    # --test-every 8): for comparing settings·measuring PSNR. 12-03 default false (final = training feeding merge uses
    # all frames, no PSNR). On corridor 1 evaluation removed 118 frames (11%) from training, leaving holes. Training
    # twice (score + final) doubles LichtFeld's 46~90 min, so not by default.
    # Use true for baseline PSNR comparisons (same command as before)
    eval_split: bool = False
    # Fixed evaluation frames (12-04 N5, trainers/evalsplit.py, only with eval_split: true). null = old (every 8th
    # registered frame -> when the registered count changes evaluation frames shift, so PSNR can't be compared directly
    # across runs). "auto" = frames whose frame index (f_<index>_..) is a multiple of 8. A list = image names, or
    # "eval.txt" (relative to the project folder, one per line). Trains from
    # data_eval/ (renamed image links) to match the trainer's every-8th rule
    eval_list: str | list | None = None
    # Options appended as-is to the end of the trainer command (only names confirmed with --help). E.g. LichtFeld
    # ["--bg-mode=random"] (12-04 see-through test).
    # If an option of the same name (--x=... form) is in the base command, the base one is removed and this is used
    extra_args: list[str] = field(default_factory=list)
    # Training settings changed via LichtFeld --config (12-05, e.g. {opacity_decay: 0}). Empty (default) = old command
    # as-is. Base = lichtfeld_template (training_config.json or its folder, project-relative) > most recent LichtFeld
    # run of this section (else another section) training_config.json (only created by runs with evaluation on). Known
    # keys only; keys set by command options (iterations etc.) are not allowed. run folder lichtfeld_config.json ->
    # --config=. trainers/lichtfeld.py build_config
    lichtfeld_overrides: dict = field(default_factory=dict)
    lichtfeld_template: str | None = None
    # Training input changes (12-16, trainers/prep.py, docs/RELATED_WORK.md). Off = trains on the data folder as before.
    # On -> data_prep/ (images + model) is built from the chosen folder and trained on instead.
    # exposure: per-image per-channel gain from SfM tracks (auto exposure / white balance drift between frames)
    exposure: bool = False
    # luma: one gain per image (brightness only; default) | rgb: one per color channel (also white balance, but a
    # clipped channel tinted corridor12's walls yellow, docs/RESULT_PREP.md)
    exposure_mode: str = "luma"
    # sor: drop SfM points far from their K neighbours (mean distance > mean + sor_beta std); wall seeds are kept
    sor: bool = False
    sor_k: int = 5
    sor_beta: float = 1.3
    # flat_seed: wall seed points (data_seed) start as flat, nearly opaque Gaussians in init.ply (Brush reads it,
    # docs/BRUSH_INIT_CHECK.md). Only when training on data_seed; other points start as Brush would start them
    # Brush only (LichtFeld does not read init.ply: off with a log line).
    # flat_seed_opacity null = by path: 0.9 on plan planes, 0.6 on walls.detect planes (RESULT_PREP v11, P12)
    # Default on since 12-17 (P16: no-seed A/B on corridor + 2 rooms, fake-plane test, end-to-end run, RESULT_PREP).
    # No seed points in a section -> off for that section (stages/walls.seed_usable)
    flat_seed: bool = True
    flat_seed_opacity: float | None = None
    # seed thickness along the wall normal in metres (null = 0.005, flat). Set = seed_spacing (0.08) for a round,
    # not-flat control (same opacity) to tell shape from opacity
    flat_seed_thin: float | None = None


@dataclass
class FillCfg:
    # lay a backdrop layer behind places training didn't cover so nothing shows through (off = training result as-is)
    enabled: bool = True
    # skip the old wall backdrop (floor plan boundary), floor·ceiling
    # holes only (corridor 1 conclusion). walls wins if set
    holes_only: bool = True
    # wall backdrop: off | fitted | legacy. Unset (null) follows holes_only (True -> fitted, False -> legacy)
    walls: str | None = None
    #   default = fitted (11-30 experiments/wall_backdrop: test PSNR change -0.06~0.00 dB (within noise),
    #   see-through render 0.94 -> 0.64%, scene with wall holes +6.0 dB). Without fitted planes (not floor plan coords,
    #   no planes.json·other model) it is off automatically. Old default was walls: off
    #   fitted = behind fitted wall planes in walls/planes.json, only on cells seen by training cameras but not covered
    #   by training splats, discs with projected photo color (fillcore/wall_backdrop.py, floor-plan-coordinate sections
    #   only, else off). legacy = old floor plan boundary·point-estimated walls (corridor 1: 80% off by over 5 cm)
    wall_behind: float = 0.015       # fitted: push distance behind the plane (outside the room) (m)
    wall_spacing: float = 0.025      # fitted: disc spacing (m) = texture resolution
    # fitted: only cells with coverage below this (same criterion as wall see-through %)
    wall_min_cover: float = 0.5
    # 12-04 experiments/seethrough: with training-view rays only, overlapping semi-transparent splats look opaque
    # (corridor 1·2 'wall see-through 0.0%') so few discs were placed
    # fitted backdrop judgment: novel (training views + novel views with training cameras shifted sideways·up/down and
    # rotated) | train (training views only, old)
    wall_judge: str = "novel"
    # novel: place if at least this fraction of novel-view rays (max 3) seeing the cell have coverage < wall_min_cover
    # (0.33 = any, 0.5 = two or more)
    wall_novel_frac: float = 0.33
    # Refit walls left at their floor plan position (too few SfM points to fit) from training splats and include them as
    # backdrop targets (12-07 J2 fill09: only 3 fitted planes,
    # 0 discs even at threshold 0.9). Peak of normal-direction distance of small splats within ±wall_refit_band m of the
    # floor plan plane = real plane. Off by default (experimental)
    wall_refit_splats: bool = False
    wall_refit_band: float = 0.5
    # fitted: same discs on fitted floor·ceiling planes too (floor·ceiling hole backdrop (floor plan height) kept)
    wall_floor_ceiling: bool = True


FILL_WALLS = ("off", "fitted", "legacy")


def fill_walls_mode(fc: "FillCfg") -> str:
    """If fill.walls is empty, decide by holes_only (holes_only: false is legacy, as before)."""
    if fc.walls is None:
        return "fitted" if fc.holes_only else "legacy"
    return fc.walls


@dataclass
class WallsCfg:
    """Wall flattening (only when registered in floor plan coords, = pose_prior_mapper). stages/walls.py, stages/snap.py"""
    enabled: bool = True             # refit floor plan plane positions with registered points (walls/planes.json)
    seed: bool = True                # plant initial points on planes -> train from data_seed/ (white wall holes·fog)
    seed_spacing: float = 0.08       # planted point spacing (m)
    # detected planes only: do not plant a seed within this distance (m) of an existing SfM point (0 = plant all).
    # 12-17: room6 floor/ceiling seeds duplicate a dense SfM floor (PSNR −0.08 dB with seeds)
    seed_skip_near: float = 0.0
    # after training snap splats near walls onto planes -> splat_walls.ply. Off by default (weak evidence: +0.24 dB
    # with seed+retraining, mini3dgs 1 run = noise level. Snapping without retraining −4.4 dB)
    snap: bool = False
    # snap only splats within this distance (m) of the plane (protects depth of frames etc., removed opinion ±3 cm)
    band: float = 0.03
    # don't snap if max channel difference from the local wall color exceeds this (0..1, protects objects on walls)
    color_tol: float = 0.12
    # also flatten along the normal on snap (False = move only). Off by default
    # (same reason as snap. When on, use with snap·finetune, RESULTS2 E)
    flatten: bool = False
    # on snap remove floaters behind walls (not at door openings) (RESULTS2: removed parts of trained walls causing
    # see-through -> off by default)
    remove_behind: bool = False
    # find the real plane from registered points within this distance (m) of the floor plan plane.
    # None = by plan trust (space/plan_scale.plan_trust): exact CAD (dxf with known units) 0.30, any other plan (photo,
    # clicked boxes, svg, dxf with guessed units) is weak information -> 1.0 (12-08: photo plan corridor walls were
    # 56~60 cm off, 0.30 missed them all)
    search: float | None = None
    # trust tape-measured floor plan dimensions: estimate walls lacking
    # points from a fitted parallel wall + floor plan width ("infer"). Only used with an exact CAD plan (ignored and
    # logged for weak plans)
    trust_plan_dims: bool = False
    # move unfitted far planes (end walls) by fitted plane scale, then search
    # again with a distance-proportional wider band ("fit_scaled", e2e_v4)
    scale_search: bool = True
    # plant initial points on "fit_scaled" planes too (wider search risks catching another plane -> off by default)
    seed_scaled: bool = False
    # after snap fill see-through or empty cells on planes by copying
    # surrounding splats -> splat_repaired.ply (needs snap, off by default)
    repair: bool = False
    repair_min_cover: float = 0.5    # fill cells with coverage (0..1) below this
    repair_max_hole_m2: float = 4.0  # holes larger than this are not filled (don't invent large unseen surfaces)
    # VR-view see-through (12-04 N1, walls/vrview.py): after training, stats.json wall_seethrough.vr. From eye-height
    # 1.6·1.2 m grids, wall fronts·below the floor, only opacity within plane ±vr_band (m) counts as 'blocked'. 3M-splat
    # sections take 1~2 more CPU minutes -> false to disable
    vr_seethrough: bool = True
    vr_band: float = 0.05
    # fill color from plane textures: real photo projection > PatchMatch fill (walls/tex/*.png, may be edited)
    texture: bool = True
    # refit model->floor plan similarity (scale·level) from facing fitted plane pairs, applied in merge (planes.json
    # plan_align, no effect on training. synthetic v4: camera floor plan error median 0.31 -> 0.08 m)
    plan_align: bool = True
    # Initial points from LingBot depth (12-05, depth_cues.seed_from_depth, needs colmap/depth_points.npz from
    # register.lingbot_depth). Only depth points within depth_seed_plane_tol of fitted planes (fit·infer·fit_scaled) or
    # depth floor·ceiling; one per depth_seed_cell cell with fewer than depth_seed_min_sfm SfM·plane seed points and
    # depth from at least depth_seed_min_frames frames. Cap: SfM points x max_frac
    depth_seed: bool = False
    depth_seed_cell: float = 0.10
    depth_seed_min_sfm: int = 2
    depth_seed_max_frac: float = 0.2
    depth_seed_plane_tol: float = 0.04
    depth_seed_min_frames: int = 2
    # Plan-free planes (12-16, walls/detect.py): "auto" = sections without a floor plan or plan coords detect walls,
    # floor and ceiling from the model (level + camera-height scale, Manhattan walls) and get planes.json, data_seed
    # and see-through % like plan sections (snap/repair stay plan-only). Default "auto" since 12-17 (P16, measured on one
    # building: 3 rooms + corridor, gimbal video). "off" = no planes without a floor plan. Plan sections ignore it
    detect: str = "auto"
    # detection thresholds, e.g. {top_cam: 1.15, min_len: 0.8}: any field of walls/detect.py DetectOpts (names and
    # defaults are listed there); unknown names are an error
    detect_opts: dict = field(default_factory=dict)


WALLS_DETECT = ("off", "auto")
CLEANUP_STEPS = ("floaters", "huge", "needles", "sh")   # same names as walls/cleanup.STEPS


@dataclass
class CleanupCfg:
    """Automatic post-training cleanup (all sections, after snap, before repair). stages/snap.Cleanup, walls/cleanup.py.
    Needle splitting increases the splat count (defaults: 1 needle -> usually 7~8 pieces). The increase is only
    recorded in clean.json and the report."""
    # Writes splat_clean.ply, used by repair·fill·merge. auto (default) = on only when the trainer is in
    # CLEANUP_AUTO_TRAINERS (12-01 real video: floaters on LichtFeld results also removed splats forming wall color,
    # smearing walls -> off for LichtFeld.
    #  Brush stays on per 11-28 RESULTS2). If set to true/false, used as-is regardless of trainer
    enabled: bool | str = "auto"
    # in order (from CLEANUP_STEPS). RESULTS2: only floaters helps, the rest no effect
    steps: list[str] = field(default_factory=lambda: ["floaters"])


CLEANUP_AUTO_TRAINERS = ("brush",)   # trainers that turn cleanup on when cleanup.enabled: auto


def cleanup_on(cfg: "ProjectConfig") -> bool:
    """Whether cleanup actually runs: cleanup.enabled true/false as-is, auto by trainer (CLEANUP_AUTO_TRAINERS)."""
    e = cfg.cleanup.enabled
    if isinstance(e, bool):
        return e
    return cfg.train.trainer in CLEANUP_AUTO_TRAINERS


FINETUNE_TRAINERS = ("brush",)   # trainers that support finetune (trainers/*.finetune_unsupported == "")


@dataclass
class FinetuneCfg:
    """Short retraining after post-processing (snap·cleanup·repair·fill). stages/finetune.py. Brush only (LichtFeld
    is skipped). The processed PLY is used as init.ply and training continues iters iterations from the original
    iteration number, no densification, position·scale learning rates fixed.
    wall_ab RESULTS2 E: post-processing + 1000 iterations > raw + same retraining (at 600+ iterations)."""
    enabled: bool = True             # when on, merge uses train/<run>/finetune/splat_ft.ply (when valid)
    iters: int = 1000                # 300 doesn't fully recover the post-processing loss (RESULTS2 E)
    # position learning rate (start = end = this). End value of Brush's default schedule (--lr-mean-end default)
    lr_mean: float = 1e-6
    # scale learning rate (start = end). End value of Brush's default schedule (--lr-scale-end default)
    lr_scale: float = 6e-3
    # if True, keep pruning dead splats and resampling (Brush refine). No growth either way
    refine: bool = False


@dataclass
class MergeCfg:
    """Merge (stages/merge.py, seams.py). Defaults changed after the 12-01 real videos (corridors 1·2,
    docs/RESULT_5070_CORRIDOR12.md): per-room cropping off -> split by capture position; floor-plan-coordinate
    sections aligned by floor level, wall direction and seam walls; door ICP horizontal only."""
    # trajectory: each splat kept only by the section whose camera centers are
    # horizontally closer (2+ sections, sections with cameras) | off
    split: str = "trajectory"
    # seams where the distance difference to the nearest section is within
    # this (m) go to the section with more cameras seeing that spot
    split_band: float = 0.5
    # {section: m} added to that section's distance (negative = that section gets more, manual tweak)
    split_bias: dict = field(default_factory=dict)
    # Splats judged to belong to another section are still kept if that section kept no splats within this distance (m)
    # (protects backdrops behind walls, 12-05). 0 = old (drop all)
    split_cover: float = 0.15
    # The keeping above applies only to splats farther than this (m) in 3D from all section camera centers (walked path)
    # = backdrops behind walls·below the floor (v5 horizontal distance removed even below the floor). Floating blobs in
    # the air near the path are dropped as before
    split_cover_cam_m: float = 0.8
    # 12-09 floor ownership (final_v3 merge9: from inside room4 the corridor end wall showed through fog because the
    # trajectory split gave room4's own west wall to the corridor, whose cameras are closer). Each section gets a
    # floor mask (opaque floor splats per merge.split_floor_cell m cell); a section owns a cell where its floor is 4x denser than every other section.
    # A splat over its own floor is kept; over another section's floor it goes to
    # them; over no floor (walls between spaces) it is kept, so both faces of a shared wall stay. Overlaps (a room
    # video's corridor part) keep the trajectory rule. Off = old behaviour.
    split_floor: bool = False
    split_floor_cell: float = 0.1
    # 12-09 exclusive partition (final_v3 merge16: a room's teal wall showed through the corridor wall, ghosts at doors).
    # Replaces the trajectory split, split_cover rescue and split_floor: a 2D owner map gives every cell exactly one
    # section. Footprints from each section's opaque floor (trained splats only: fill backdrops follow the floor plan
    # and reach into rooms), cut at door necks (opening), kept where the section's own cameras stand, conflicts to the
    # denser floor, then grown up to the section's own walls; the rest (wall cores, outside) goes to the nearest claim.
    # A splat is kept only if its center and both ends of its widest horizontal axis (split_partition_sigma) are in
    # its own cells, so big translucent splats cannot reach across a wall.
    split_partition: bool = False
    split_partition_cell: float = 0.05
    split_partition_sigma: float = 2.0
    # 12-09 fixed wall boundaries (user idea after merge19: decide each room's walls before merging). A json file
    # (path relative to the project) gives each room a rectangle [x0, x1, y0, y1] in placed building coordinates on its
    # wall center lines, plus the hub section (corridor) that owns everything outside the rooms. A splat whose center
    # is outside its own region is cut; one whose extent (split_bounds_sigma) reaches across the boundary is squashed
    # along that axis to end at the boundary. Replaces the trajectory split / split_partition. Redraft the file
    # (experiments/room_place/draft_bounds.py) whenever placement changes. "" = off.
    split_bounds: str = ""
    split_bounds_sigma: float = 2.0
    # 12-09 (merge22) curtain: along every room boundary where both sides have opaque wall (0-2 m, per 5 cm cell),
    # two opaque flat splat layers 1 cm either side of the line, each colored like its own side's wall there, so a
    # translucent wall face can never show the other space through it (doorways have no wall: no curtain)
    split_bounds_curtain: bool = False
    # 12-09 (merge24) after the wall-bounds cut, retrain each section's cut PLY this many iterations with its own
    # images (Brush, no growth/prune, fixed small lr = finetune.lr_*), so faces that lost their backing splats re-fit
    # opaque. 0 = off. The corridor alone went from see-through to clean with 2000 (ft_cor_m21)
    split_bounds_finetune: int = 0
    split_bounds_finetune_growth: bool = False   # keep densification on in the bounds finetune, then cut again
    split_bounds_inset: dict | None = None        # {width, shift} m: push room splats near hub-shared walls inward
    split_bounds_flatten: dict | None = None      # {band, normal, inplane} m: thin + split wall faces at hub walls
    split_bounds_recut: bool = False             # cut/squash again after the bounds finetune (splats that grew across walls)
    # old method: drop splats outside the section's capture scope rooms. Off by default since 12-01 (also discarded
    # splats forming wall color -> black holes)
    crop_to_scope: bool = False
    # crop_to_scope: keep this much (m) outside the room polygon (wall thickness·floor plan error)
    crop_margin: float = 0.3
    # crop_to_scope: always keep within door width/2 + this distance (m) of scope room door centers (door seams)
    crop_door: float = 1.0
    # floor-plan-coordinate sections: splat floor plane to the floor plan
    # floor_z horizontal plane (up to 3° tilt·0.3 m height)
    level_floor: bool = True
    # floor-plan-coordinate sections: main wall direction to floor plan wall direction (horizontal rotation), later
    # section shifted horizontally to the earlier one by seam wall cross-section
    seam_align: bool = True
    # Horizontal rotation limit (deg). Not rotated beyond it. 12-01 (before checkpoints) corridor 1 needed 4.9° so it
    # was 8. 12-03 5th scan: with route priors alone walls already match the floor plan axes (pre-merge view) but the
    # wall direction estimate wobbled per run 0.6 / 3.2 / 5.4 / over 8, twisting sections -> 2
    seam_max_yaw: float = 2.0
    # Seam horizontal shift limit (m). 12-01 (before checkpoints) corridor 1 was about 1.8 m off, so 2.5. 12-03 5th scan
    # (turn checkpoints required): section position error from the route alone about 0.2 m; with a 2.5 m limit it
    # wrongly snapped to the side wall by a corridor width (1.98 m) -> 0.5
    seam_max_shift: float = 0.5
    # If any section's floor-plan-wall transform (walls/planes.json plan_align) scale differs from 1 by more than this,
    # it's not used for any section (a rough floor plan like an evacuation map photo has corridor widths differing from
    # reality, stretching and moving sections. 12-03 5th scan: corridor 2 x1.119 -> 2 m seam offset)
    # 5th scan: corridor 1 1.021 (used), corridor 2 1.119 (not used). Synthetic test 1.05
    plan_align_max_scale: float = 0.08
    # Remove splats floating far away (12-01 real corridors 1·2: floating far outside captured places). Done even with
    # one section.
    # Floor-plan-coordinate sections: remove splats outside captured rooms' floor (union of section capture scopes, else
    # all floor plan rooms) + far_margin (m), or outside floor - far_z ~ ceiling + far_z, or horizontally more than
    # far_cam_m from all section cameras (including ones floating where uncaptured rooms are).
    # Sections without a floor plan: remove if horizontally more than far_cam_m from cameras, or outside camera height
    # range ± far_cam_z.
    far_crop: bool = True
    # 12-05 merge_v4: 1 m removed even backdrops behind walls; only 2,410 floating beyond 3 m
    far_margin: float = 3.0
    # Crop by height (m, null = no crop = default). 12-06 J2: removing 82k large backdrop splats 2 m below the floor·3 m
    # above the ceiling left square holes in ceiling·walls. VR is viewed only inside the building, so things above/below
    # only serve as background beyond semi-transparent floors·ceilings
    far_z: float | None = None
    far_cam_m: float = 8.0
    # remove outside camera height range ± this (null = no crop, same reason as far_z above)
    far_cam_z: float | None = None
    # Also crop by floor plan room polygons + far_margin / height far_z. 12-05 hole diagnosis (corridor 2): removing
    # large 'backdrop' splats behind walls·floor made semi-transparent surfaces see-through (floor plan scale is a few %
    # off from reality, so a 1 m margin isn't enough). Off = camera distance only (far_cam_m·far_cam_z)
    # What to do with splats judged 'far' above (12-06 J2: they are a background shell made by training = from inside
    # they hide what's behind semi-transparent surfaces):
    #   keep (default, A) = leave as-is (cleanest inside VR, floating far away seen from outside)
    #   pull (B) = pull toward the nearest camera along the same direction to far_pull_behind (m) outside the floor
    #              plan room, shrinking size by the same ratio
    #              (looks the same place·size from that camera; without a floor plan, far_pull_m from the camera)
    #   drop = remove (old, square holes in ceiling·walls)
    far_action: str = "keep"
    far_pull_behind: float = 0.5
    far_pull_m: float = 4.0
    # merge_v4 (off): floaters within 8 m around came back -> on but with wider margins (far_margin 3, far_z 2)
    far_plan: bool = True
    # When the input layout.json is in layout_v4 format (old Unity·Brush layout, "_convention" y-down) (12-05,
    # placement.py):
    # layout_axes: auto = with a floor plan (plan.json) convert y-down -> z-up (floor plan coords: x=X, y=Z, z=-Y),
    #              else unchanged (as before) | z_up = always convert | keep = never convert
    # layout_to_plan: auto = if the input has no to_plan_4x4·to_plan, estimate horizontal rotation·translation from
    #                 layout section camera centers with captured rooms (scope.json) -> room centers
    #                 (2+ rooms; translation only with 1) | off = don't (if to_plan is given, only that)
    layout_axes: str = "auto"
    layout_to_plan: str = "auto"
    # If a section without placement (not floor plan coords·not in layout.json) picks a captured room, roughly place it
    # in that room (placement.room_hint): level (gimbal) + scale from camera height + room center + best of 4
    # wall-aligned orientations. Seam image alignment refines it afterward
    room_hint: bool = True
    # camera height used for the room_hint scale, in plan units. None = measured from the plan-coordinate sections
    # (same person, same gimbal height: rooms get the corridor's scale), else register.route_free_camera_height.
    # 12-08: corridor camera at 1.00 plan units vs assumed 1.4 m made every room ~1.4x too big next to the corridor
    room_hint_cam_height: float | None = None
    # 12-09: after room_hint, measure camera height above the floor on the trained splats (dense floor) in every
    # section and rescale each room_hint room about its floor so it matches the plan sections (corridor).
    # The sparse-point measurement above takes the lowest floor peak, which floor reflections push down: corridor12
    # 1.209 vs 1.01 on splats, and rooms came out 0.98~1.25 (room3·4 ~20% too big -> rooms overlapped).
    room_scale_splats: bool = True
    # also write per-section results to merged/parts/<section>.ply (same cropping·building coords, about 2x disk)
    write_parts: bool = True
    # ICP fine alignment near doors. Only horizontal rotation·translation used
    # from the result (once shifted height by 12 cm with little overlap)
    door_icp: bool = True
    # Seam image alignment (12-04, colmap/seam_register.py): attach seam images of the later section (B) to the earlier
    # section (A) model, for two sections with nearby cameras, via image_registrator, solve a similarity transform and
    # use M_B = M_A S (instead of floor plan transform·wall lines·door ICP; falls back to those if it fails). Synthetic:
    # rough floor plan (scale 1.1·1.5°·15 cm) seam error 65 cm -> 2 cm (wall lines can't fix scale). Needs tools.colmap
    seam_image_align: bool = True
    # seam images: horizontal distance to the other section's cameras in the starting layout (m)
    seam_image_dist: float = 3.0
    seam_image_max: int = 40         # max seam images per section
    seam_image_min: int = 6          # min B images (inliers) for alignment
    seam_image_max_resid: float = 0.05     # pose residual RMS limit (m). Not used beyond it
    # seam position change limit vs. starting layout (m). Beyond it, treated as wrongly attached and not used
    seam_image_max_change: float = 3.0
    # No floor plan (colmap/auto_place.py): place sections from images alone. Each section is levelled and scaled
    # from camera height (register.route_free_camera_height), then attached to an earlier section by matching images
    # near the ends of both videos. Sections that attach to nothing are put beside the others with a warning
    auto_place: bool = True
    auto_place_images: int = 60      # images sampled per section (a third at each end of the video)


@dataclass
class LinkCfg:
    """SfM-level link + whole-building bundle adjustment (stages/link.py, colmap/sfm_link.py). Runs after merge with
    merge's placement as the start (2+ sections, tools.colmap). 5th scan (5 sections, 7,192 images): found every room
    placement without manual offsets (a room auto-placed 90 deg wrong included), +0.36 dB held-out PSNR over the
    hand-tuned layout (3 seeds; +0.49 dB from an SfM-point start). Slow: bundle adjustment ran on the CPU (COLMAP 4.2.1 Windows build, no CUDA Ceres): the whole link took
    ~8 h for 7,200 images."""
    enabled: bool = True                # link step on (2+ sections, needs COLMAP)
    ref: str | None = None            # reference section (gauge); null = the section touching most others
    contact_m: float = 2.5            # sections touch where their cameras come this close (start placement)
    door_radius: float = 2.5          # cross pairs: images of the already placed side within this of a contact
    room_radius: float = 4.5          # cross pairs: images of the side being placed within this (start may be off)
    max_cross_a: int = 150            # cross pairs: at most this many images of the placed side per contact
    max_cross_b: int = 250            # cross pairs: at most this many images of the side being placed
    covis_k: int = 12                 # pairs within a section: each image with its top-k co-visible images
    fixed_radius: float = 8.0         # placed-section images within this of the contacts are kept fixed at first
    max_image_size: int = 2000        # feature extraction image size (px, long side)
    min_reg: int = 10                 # a section needs this many inlier images to be placed
    broad_fallback: bool = True       # too few images attach near the contacts -> retry with all-image sample pairs
    # plan.json doors as contacts, only between sections whose cameras are in the door's two rooms (12-13: before
    # this check, final_v3's plan rooms were not where the sections were -> every pair got the 4 corridor doors,
    # room3 -46 deg). false: camera contacts only
    plan_doors: bool = True
    ba_gpu: bool = False              # COLMAP 4.2.1 Windows build: Ceres without CUDA, no effect
    # ceres | caspar. caspar: GPU bundle adjustment in COLMAP 4.1+ builds made with CASPAR_ENABLED (not the official
    # Windows zip). The docs report 10-100x faster than Ceres CUDA on large problems; not yet measured here. A COLMAP
    # without it, non-PINHOLE cameras or a worse reprojection error fall back to Ceres for that step. Not part of the
    # result: switching does not redo a finished link (`indoorgs run <project> --rerun link` does)
    ba_backend: str = "ceres"
    # warn (report, qa) when a section moved more than this from the start placement
    warn_shift_m: float = 1.0
    warn_yaw_deg: float = 5.0
    warn_scale: float = 0.05
    min_tracks: int = 50              # a section needs one contact with this many shared 3D points (qa link gate)
    keep_work: bool = False           # keep per-round alignment models / BA intermediates (5th: 46 GB filled C:)


@dataclass
class JointCfg:
    """Whole-building training (stages/joint.py) after link: every image in building coordinates, initial splats
    = merge's per-section results (merged/parts) moved by each section's link correction. 5th scan: SfM points alone
    as the start gave 98.7% semi-transparent splats and a dark smear (r6); starting from the section splats fixed it
    (joint10b 26.48 vs 26.11 dB held-out, joint10c 29.19 all images). Splat budget follows the GPU (gpu.joint_budget:
    32 GB 15M, measured on a 5090 in 26 min; smaller GPUs get less)."""
    enabled: bool = True                # whole-building training on (2+ sections, needs Brush)
    layout: str = "link"              # link (link/layout.json, falls back to merge if link is off/failed) | merge
    init: str = "parts"               # parts (merged/parts moved) | points (link model points; not recommended)
    # null = GPU budget (gpu.joint_budget). Raised to the initial count if lower (Brush crashes when cap < initial)
    max_splats: int | None = None
    iters: int = 30_000
    width: int = 1920
    sh: int = 2
    # initial splats above this: least opaque dropped (Brush dies above 16.77M). null = same as the splat budget
    max_init: int | None = None
    max_opacity_logit: float = 15.0   # clamp saturated initial opacity (joint7: NaN/inf from logits > 15)
    # held-out check (qa): train once more without contiguous trajectory chunks (frac of images) and score them.
    # 0 = off (one final training on all images). Every-8th frames overstate quality (neighbours nearly identical).
    holdout_frac: float = 0.0
    holdout_chunks: int = 3
    extra_args: list[str] = field(default_factory=list)
    # per-image exposure gains from the joint model's tracks (trainers/prep.py); with the link model the tracks cross
    # sections, so brightness differences between captures are evened out too. Corrected images are written at
    # joint.width (longer side; Brush trains at that size anyway), so the copy is ~1/4 of 4K on disk
    exposure: bool = False
    exposure_mode: str = "luma"       # luma | rgb (see train.exposure_mode)


@dataclass
class QaCfg:
    """Quality gates on the final PLY (stages/qa.py). Warnings only; the result is still written."""
    enabled: bool = True                # write qa.json checks of the final PLY
    max_splats: int = 15_000_000      # VR budget (warn above)
    max_translucent: float = 0.92     # fraction with opacity < 0.5 (warn above)
    door_fog_radius: float = 0.6      # plan doors: count opacity < 0.5 splats within this of the door centre
    min_holdout_psnr: float | None = None   # gate: held-out PSNR (joint.holdout_frac) at least this; null = off


MERGE_SPLITS = ("trajectory", "off")


@dataclass
class ScaleCfg:
    """Automatic real-world scale (colmap/scale_cue.py, space/plan_scale.py). Only when the floor plan scale is
    estimated (plan.json source.scale.source is estimated·default): register moves the floor to z = 0, merge fixes
    the final size from camera height. Measured floor plans (including unrecorded) are unchanged (camera height is
    recorded for checking only)."""
    auto: bool = True                 # fix the final size from camera height when the plan scale is a guess
    # uncertainty of handheld camera height (path.json camera_height) (m). 1.2~1.6 depending on person·pose
    camera_height_sigma: float = 0.12
    min_floor_points: int = 150         # not used as a cue if floor peak points are fewer than this
    # Tape measurements (12-04 N5, colmap/known_length.py). If present, merge size uses only these (first priority,
    # regardless of floor plan source·auto). [{kind: corridor_width|ceiling_height|door_height|points, value_m,
    # section?, where?, model_m?, building_factor?}]
    known_length: list = field(default_factory=list)
    # after merge, warn if ceiling height·corridor width differ between sections by more than this ratio
    consistency_tol: float = 0.02


@dataclass
class ProjectConfig:
    sections: list[Section]
    tools: Tools = field(default_factory=Tools)
    gpu_profile: str = "auto"        # auto (nvidia-smi) | 4gb | 6gb | 8gb | 12gb | 16gb | 24gb | 32gb (gpu.py; 4gb/6gb: untested)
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
    link: LinkCfg = field(default_factory=LinkCfg)
    joint: JointCfg = field(default_factory=JointCfg)
    qa: QaCfg = field(default_factory=QaCfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ENUMS = {
    ("gpu_profile",): {"auto", "4gb", "6gb", "8gb", "12gb", "16gb", "24gb", "32gb"},
    ("tools", "lingbot_version"): {"auto", "1", "2"},
    ("register", "matcher"): {"sequential", "exhaustive"},
    ("register", "mapper"): {"incremental", "global"},
    ("register", "pass2_mapper"): {"incremental", "global"},
    ("register", "candidates"): {"spatial", "strata"},
    ("register", "mode"): {"two_pass", "anchored", "external", "self"},
    ("merge", "layout_axes"): {"auto", "z_up", "keep"},
    ("merge", "layout_to_plan"): {"auto", "off"},
    ("register", "external_finish"): {"ba", "prior_mapper", "none"},
    ("register", "external_clean_long"): {"db", "warn", "always"},
    ("register", "anchored_finish"): {"prior_mapper", "ba", "windowed", "none"},
    ("train", "trainer"): {"brush", "lichtfeld"},
    ("fill", "walls"): {None, *FILL_WALLS},
    ("fill", "wall_judge"): {"novel", "train"},
    ("joint", "layout"): {"link", "merge"},
    ("link", "ba_backend"): {"ceres", "caspar"},
    ("joint", "init"): {"parts", "points"},
}


_TYPE_OK = {
    "bool": lambda v: isinstance(v, bool),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "str": lambda v: isinstance(v, str),
    "list": lambda v: isinstance(v, list),
    "dict": lambda v: isinstance(v, dict),
    "None": lambda v: v is None,
}


def _type_error(f, v) -> str | None:
    """Check a value against the field's annotation ("int", "float | None", "list[str]" ...).
    Returns the expected-type text when it does not fit, else None. Annotations naming
    other classes are left to the per-field checks."""
    names = [t.strip().split("[", 1)[0] for t in str(f.type).split("|")]
    if not all(n in _TYPE_OK for n in names):
        return None
    if any(_TYPE_OK[n](v) for n in names):
        return None
    return " or ".join("number" if n == "float" else "integer" if n == "int" else
                       "true/false" if n == "bool" else "null" if n == "None" else n for n in names)


TOP_LEVEL_KEYS = ("sections", "tools", "gpu_profile", "extract", "register", "diagnose", "train", "fill", "walls",
                  "cleanup", "finetune", "merge", "scale", "link", "joint", "qa")


def unknown_keys_message(where: str, unknown, known) -> str:
    """'unknown setting "extrat" (did you mean "extract"?)'; where = '' for top level, else e.g. 'extract'."""
    import difflib
    parts = []
    for k in sorted(map(str, unknown)):
        name = f"{where}.{k}" if where else k
        close = difflib.get_close_matches(k, [str(x) for x in known], n=1)
        parts.append(f'unknown setting "{name}"' + (f' (did you mean "{where + "." if where else ""}{close[0]}"?)' if close else ""))
    msg = "; ".join(parts)
    if not any("did you mean" in x for x in parts):
        msg += f" (allowed{' under ' + where if where else ''}: {', '.join(sorted(map(str, known)))})"
    return msg


def _build(cls, data: dict | None, where: str):
    if data is not None and not isinstance(data, dict):
        raise ConfigError(f"{where}: must be a table (key: value lines), got {type(data).__name__}")
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(unknown_keys_message(where, unknown, known))
    for f in fields(cls):
        if f.name not in data:
            continue
        v, kinds = data[f.name], [t.strip() for t in str(f.type).split("|")]
        if v is None and "None" not in kinds:
            del data[f.name]                      # `key:` left empty = the default
            continue
        if isinstance(v, str) and "e" in v.lower() and ("float" in kinds or "int" in kinds) and "str" not in kinds:
            try:                                  # PyYAML reads 1e-6 (no dot) as text
                v = data[f.name] = float(v)
            except ValueError:
                pass
        # 1920.0 or 3e4 for an integer (review 12-17). 1/0 for true/false stays an error, as the per-field checks
        # always had it
        if "int" in kinds and isinstance(v, float) and v.is_integer() and "float" not in kinds:
            v = data[f.name] = int(v)
        if isinstance(v, bool) and "str" in kinds:
            continue                              # bare on/off/yes/no: each field maps it later
        if type(v) is int and kinds == ["str"] and f.name == "name":
            v = data[f.name] = str(v)             # section names like 1, 2 (folder names)
        want = _type_error(f, v)
        if want:
            raise ConfigError(f"{where}.{f.name} = {v!r}: expected {want}")
    from dataclasses import MISSING
    missing = [f.name for f in fields(cls) if f.name not in data
               and f.default is MISSING and f.default_factory is MISSING]
    if missing:
        raise ConfigError(f"{where}: {', '.join(missing)} missing")
    return cls(**data)


# device names Windows refuses as file/folder names (any case, also with an extension)
WINDOWS_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                              *(f"LPT{i}" for i in range(1, 10))})


def parse(data: dict) -> ProjectConfig:
    if not isinstance(data, dict):
        raise ConfigError("project.yaml top level must be a table (mapping)")
    extra = set(data) - set(TOP_LEVEL_KEYS)     # before "sections is empty": `section:` is a typo, not an empty list
    if extra:
        raise ConfigError(unknown_keys_message("", extra, TOP_LEVEL_KEYS))
    raw_sections = data.get("sections") or []
    if not raw_sections:
        raise ConfigError("sections is empty: list at least one section")
    sections, names = [], set()
    for i, s in enumerate(raw_sections):
        sec = _build(Section, s, f"sections[{i}]")
        if sec.rooms is None:
            sec.rooms = []
        if not isinstance(sec.rooms, list) or not all(isinstance(r, str) and r for r in sec.rooms) \
                or len(set(sec.rooms)) != len(sec.rooms):
            raise ConfigError(f"sections[{i}].rooms = {sec.rooms!r}: plan.json room id list (unique, empty = auto)")
        if not sec.name.replace("_", "").replace("-", "").isalnum() or not sec.name.isascii():
            raise ConfigError(f"sections[{i}].name '{sec.name}': ASCII letters, digits, _ and - only (becomes a folder name)")
        if sec.name.split(".")[0].upper() in WINDOWS_RESERVED:
            raise ConfigError(f"sections[{i}].name '{sec.name}': reserved device name on Windows (CON, NUL, COM1...); "
                              "pick another name (it becomes a folder name)")
        if sec.name.lower() in names:
            raise ConfigError(f"duplicate section name: {sec.name} (names that differ only in upper/lower case are "
                              "the same folder on Windows and macOS)")
        if sec.video is None:
            sec.video = ""
        if not isinstance(sec.video, str):
            raise ConfigError(f"sections[{i}].video: video path (string, empty = placeholder section)")
        if sec.images is not None and (not isinstance(sec.images, str) or not sec.images.strip()):
            raise ConfigError(f"sections[{i}].images: photo folder path (string)")
        if sec.images and sec.video:
            raise ConfigError(f"sections[{i}]: set video or images, not both (one section = one capture)")
        if sec.import_model is not None and (not isinstance(sec.import_model, str) or not sec.import_model.strip()):
            raise ConfigError(f"sections[{i}].import_model: registration folder path (string)")
        names.add(sec.name.lower())
        sections.append(sec)
    if len(sections) > 1:   # link/joint image names are <section>__<image>, split at the first '__' (review 13)
        for i, sec in enumerate(sections):
            if "__" in sec.name or sec.name.endswith("_"):
                raise ConfigError(f"sections[{i}].name '{sec.name}': no '__' and no trailing '_' with 2+ sections "
                                  f"(e.g. '{re.sub('_+', '_', sec.name).strip('_')}')")
    cfg = ProjectConfig(
        sections=sections,
        tools=_build(Tools, data.get("tools"), "tools"),
        gpu_profile=data.get("gpu_profile", "auto"),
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
        link=_build(LinkCfg, data.get("link"), "link"),
        joint=_build(JointCfg, data.get("joint"), "joint"),
        qa=_build(QaCfg, data.get("qa"), "qa"),
    )
    if isinstance(cfg.tools.lingbot_version, (int, float)) and not isinstance(cfg.tools.lingbot_version, bool) \
            and cfg.tools.lingbot_version in (1, 2):
        cfg.tools.lingbot_version = str(int(cfg.tools.lingbot_version))   # YAML reads `lingbot_version: 2` as int
    for k in ("colmap", "brush", "lichtfeld"):   # bare name on PATH -> its absolute path (review 12-17: `colmap`
        v = getattr(cfg.tools, k)                 # on PATH counted as missing; never the current folder)
        if isinstance(v, str) and v and "/" not in v and "\\" not in v:
            from .colmap.runner import which_on_path
            found = which_on_path(v)
            if found:
                setattr(cfg.tools, k, found)
    ft = cfg.finetune
    for k in ("lr_mean", "lr_scale"):          # PyYAML reads 1e-6 (no dot) as a string
        v = getattr(ft, k)
        if isinstance(v, str):
            try:
                setattr(ft, k, float(v))
            except ValueError:
                pass
    if not isinstance(ft.iters, int) or ft.iters < 1 or not all(
            isinstance(v, (int, float)) and v > 0 for v in (ft.lr_mean, ft.lr_scale)):
        raise ConfigError(f"finetune: iters is an integer >= 1, lr_mean, lr_scale are numbers > 0 ({ft})")
    # walls.snap·flatten are used as written, off by default (11-29: previously auto-on with finetune (Brush)+seed, but
    # the evidence was only mini3dgs 256px 1 run +0.24 dB (noise level), so off. To enable: snap: true, flatten: true in
    # project.yaml. docs/USAGE.md ladder step 3)
    st = cfg.cleanup.steps
    if not isinstance(st, list) or any(x not in CLEANUP_STEPS for x in st) or len(set(st)) != len(st):
        raise ConfigError(f"cleanup.steps = {st!r}: from {list(CLEANUP_STEPS)}, no duplicates (list)")
    if cfg.fill.walls is False:                # YAML 1.1: off -> False
        cfg.fill.walls = "off"
    for path, allowed in _ENUMS.items():
        v, owner = cfg, None
        for p in path:
            owner, v = v, getattr(v, p)
        if v is False and "off" in allowed:   # YAML 1.1 reads a bare off as false ("layout_to_plan: off")
            setattr(owner, path[-1], "off")
            v = "off"
        if v not in allowed:
            raise ConfigError(f"{'.'.join(path)} = {v!r}: one of {sorted(allowed, key=str)}")
    jc = cfg.joint
    if not (isinstance(jc.holdout_frac, (int, float)) and 0 <= jc.holdout_frac < 0.5) or not isinstance(
            jc.holdout_chunks, int) or jc.holdout_chunks < 1 or not isinstance(jc.extra_args, list):
        raise ConfigError("joint: holdout_frac in [0, 0.5), holdout_chunks integer >= 1, extra_args a list")
    for k in ("extract_args", "match_args", "mapper_args"):
        v = getattr(cfg.register, k)
        if not isinstance(v, list) or not all(isinstance(a, (str, int, float)) for a in v):
            raise ConfigError(f"register.{k}: list of options and values in order (e.g. [\"--option\", \"value\"])")
    lb = cfg.register
    if not isinstance(lb.lingbot_args, list) or not all(isinstance(a, (str, int, float)) for a in lb.lingbot_args) \
            or not (lb.lingbot_compile is None or isinstance(lb.lingbot_compile, bool)) \
            or isinstance(lb.lingbot_timeout_min, bool) or not isinstance(lb.lingbot_timeout_min, (int, float)) \
            or lb.lingbot_timeout_min <= 0:
        raise ConfigError("register.lingbot_*: lingbot_args is a list, lingbot_compile is true/false/null (auto), "
                          "lingbot_timeout_min is a number > 0")
    if not isinstance(lb.lingbot_depth, bool) or isinstance(lb.lingbot_depth_stride, bool) \
            or not isinstance(lb.lingbot_depth_stride, int) or lb.lingbot_depth_stride < 1 \
            or isinstance(lb.depth_px_step, bool) or not isinstance(lb.depth_px_step, int) or lb.depth_px_step < 1 \
            or isinstance(lb.depth_conf_q, bool) or not isinstance(lb.depth_conf_q, (int, float)) \
            or not 0 <= lb.depth_conf_q < 1 or isinstance(lb.depth_max_dist, bool) \
            or not isinstance(lb.depth_max_dist, (int, float)) or lb.depth_max_dist <= 0:
        raise ConfigError("register: lingbot_depth true/false, lingbot_depth_stride, depth_px_step integers >= 1, "
                          "depth_conf_q is >= 0 and < 1, depth_max_dist is a number > 0")
    wd = cfg.walls
    if not isinstance(wd.depth_seed, bool) or any(isinstance(v, bool) or not isinstance(v, int) or v < lo for v, lo in (
            (wd.depth_seed_min_sfm, 1), (wd.depth_seed_min_frames, 1))) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0
            for v in (wd.depth_seed_cell, wd.depth_seed_max_frac, wd.depth_seed_plane_tol)):
        raise ConfigError("walls.depth_seed*: depth_seed is true/false, min_sfm, min_frames are integers >= 1, "
                          "cell, max_frac, plane_tol are numbers > 0")
    for k, hi in (("seed_spacing", 1.0), ("seed_skip_near", 0.5)):
        v = getattr(wd, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0 <= v <= hi) or (k == "seed_spacing" and v == 0):
            raise ConfigError(f"walls.{k} = {v!r}: a number in metres, {'> 0' if k == 'seed_spacing' else '>= 0'} and <= {hi}")
        setattr(wd, k, float(v))
    if wd.detect is False or wd.detect is True:     # YAML reads bare off/on as booleans ("detect: off")
        wd.detect = "auto" if wd.detect else "off"
    if wd.detect not in WALLS_DETECT:
        raise ConfigError(f"walls.detect = {wd.detect!r}: one of {list(WALLS_DETECT)}")
    if not isinstance(wd.detect_opts, dict):
        raise ConfigError(f"walls.detect_opts = {wd.detect_opts!r}: a mapping of DetectOpts names to values")
    if wd.detect_opts:
        from .walls.detect import DetectOpts
        known = {f.name: f.default for f in fields(DetectOpts)}
        for k, v in wd.detect_opts.items():
            if k not in known:
                raise ConfigError(f"walls.detect_opts.{k}: unknown (one of {sorted(known)})")
            want = type(known[k])
            if isinstance(v, bool) or not isinstance(v, (int, float)) or (want is int and not isinstance(v, int)) \
                    or v < 0:
                raise ConfigError(f"walls.detect_opts.{k} = {v!r}: a number >= 0"
                                  + (" (integer)" if want is int else ""))
    mp = cfg.extract.max_photos
    if isinstance(mp, bool) or not isinstance(mp, int) or mp < 0 or 0 < mp < 50:
        raise ConfigError(f"extract.max_photos = {mp!r}: 0 (all) or an integer >= 50")
    if cfg.extract.mixed_cameras not in ("largest", "all"):
        raise ConfigError(f"extract.mixed_cameras = {cfg.extract.mixed_cameras!r}: largest | all")
    mf = cfg.extract.max_frames
    if isinstance(mf, bool) or not isinstance(mf, int) or mf < 0 or 0 < mf < 50:
        raise ConfigError(f"extract.max_frames = {mf!r}: 0 (no limit) or an integer >= 50")
    for key in ("pass1_stride", "self_stride"):
        st = getattr(cfg.register, key)
        if isinstance(st, bool) or not isinstance(st, int) or st < 1:
            raise ConfigError(f"register.{key} = {st!r}: integer >= 1")
    bp = cfg.register.self_bridge_pairs
    if isinstance(bp, bool) or not isinstance(bp, int) or bp < 0:
        raise ConfigError(f"register.self_bridge_pairs = {bp!r}: integer >= 0 (0 = no bridging)")
    rg = cfg.register
    if rg.mode == "self" and isinstance(rg.seq_overlap, int) and 2 * rg.self_stride > rg.seq_overlap:
        raise ConfigError(f"register.self_stride {rg.self_stride} needs register.seq_overlap >= {2 * rg.self_stride} "
                          f"(now {rg.seq_overlap}): the self pass keeps neighbor pairs only, so every used image "
                          "needs matched neighbors among the used ones")
    mrf = cfg.register.min_registered_frac
    if isinstance(mrf, bool) or not isinstance(mrf, (int, float)) or not 0 <= mrf <= 1:
        raise ConfigError(f"register.min_registered_frac = {mrf!r}: number 0..1 (0 = never warn)")
    mr = cfg.register.min_registered
    if isinstance(mr, bool) or not isinstance(mr, (int, float)) or not 0 <= mr <= 1:
        raise ConfigError(f"register.min_registered = {mr!r}: number 0..1 (0 = never fail)")
    fr = cfg.register.fold_retries
    if fr is not None and (isinstance(fr, bool) or not isinstance(fr, int) or fr < 0):
        raise ConfigError(f"register.fold_retries = {fr!r}: integer >= 0 or null (auto)")
    dg = cfg.diagnose
    if not isinstance(dg.revisit_check, bool) or isinstance(dg.revisit_min_gap, bool) \
            or not isinstance(dg.revisit_min_gap, int) or dg.revisit_min_gap < 1 \
            or isinstance(dg.revisit_warn_px, bool) or not isinstance(dg.revisit_warn_px, (int, float)) \
            or dg.revisit_warn_px <= 0 or isinstance(dg.revisit_warn_m, bool) \
            or not isinstance(dg.revisit_warn_m, (int, float)) or dg.revisit_warn_m <= 0:
        raise ConfigError(f"diagnose: revisit_check is true/false, revisit_min_gap is an integer >= 1, "
                          f"revisit_warn_px, revisit_warn_m are numbers > 0 ({dg})")
    if not (isinstance(dg.exclude_by_position, bool) or dg.exclude_by_position == "auto"):
        raise ConfigError(f"diagnose.exclude_by_position = {dg.exclude_by_position!r}: auto | true | false")
    rg = cfg.register
    if not isinstance(rg.recover_neighbors, bool) or any(
            isinstance(v, bool) or not isinstance(v, int) or v < lo for v, lo in (
                (rg.recover_max_gap, 2), (rg.recover_extrap, 0), (rg.recover_window, 1), (rg.recover_rounds, 1))) \
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 for v in (
                rg.recover_pos_tol_m, rg.recover_rot_tol_deg, rg.recover_near_m)):
        raise ConfigError("register.recover_*: recover_neighbors true/false, integers recover_max_gap >= 2, "
                          "recover_extrap >= 0, recover_window, recover_rounds >= 1, "
                          "recover_pos_tol_m, recover_rot_tol_deg, recover_near_m numbers > 0")
    if not isinstance(rg.period_repair, bool):
        raise ConfigError(f"register.period_repair = {rg.period_repair!r}: true | false")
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
        raise ConfigError("register: verify_loose_gap is an integer >= 2, verify_unknown_max_m is a number >= 0, "
                          "refine_schedule is a list of numbers > 0, "
                          "refine_max_offset_m, refine_epi_keep_px, fold_far_sigma are numbers > 0 "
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
        raise ConfigError(f"register: external_scale is a number > 0 or null, external_min_frac is 0~1, "
                          f"external_poses is a path string, "
                          f"external_clean, external_clean_db, external_guard, finish_guard are true/false, "
                          f"external_guard_pos_m, external_guard_rot_deg are numbers > 0 "
                          f"({es!r}, {ef!r}, {rg.external_poses!r}, {rg.external_clean!r}, {rg.external_clean_db!r}, "
                          f"{rg.external_guard!r}, {rg.external_guard_pos_m!r}, {rg.external_guard_rot_deg!r})")
    ev = cfg.register.strata_every
    if isinstance(ev, bool) or not isinstance(ev, int) or ev < 1 or not (
            cfg.register.strata_band_m > 0 and cfg.register.strata_near_m >= 0):
        raise ConfigError(f"register.strata_*: every is an integer >= 1, band_m > 0, near_m >= 0 "
                          f"({ev!r}, {cfg.register.strata_band_m!r}, {cfg.register.strata_near_m!r})")
    if cfg.cleanup.enabled is None:
        cfg.cleanup.enabled = "auto"
    if not (isinstance(cfg.cleanup.enabled, bool) or cfg.cleanup.enabled == "auto"):
        raise ConfigError(f"cleanup.enabled = {cfg.cleanup.enabled!r}: one of auto, true, false")
    mg = cfg.merge
    if mg.split is False:                      # YAML 1.1: off -> False
        mg.split = "off"
    if not all(isinstance(getattr(mg, k), bool) for k in ("crop_to_scope", "level_floor", "seam_align", "door_icp")) \
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                       for v in (mg.crop_margin, mg.crop_door, mg.split_band, mg.seam_max_yaw, mg.seam_max_shift,
                                 mg.plan_align_max_scale)):
        raise ConfigError(f"merge: crop_to_scope, level_floor, seam_align, door_icp true/false, "
                          f"distances, angles numbers >= 0 ({mg})")
    if not isinstance(mg.seam_image_align, bool) or not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 2 for v in (mg.seam_image_max, mg.seam_image_min)) \
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
                       for v in (mg.seam_image_dist, mg.seam_image_max_resid, mg.seam_image_max_change)):
        raise ConfigError("merge: seam_image_align is true/false, seam_image_max, seam_image_min are integers >= 2, "
                          "seam_image_dist, max_resid, max_change are numbers > 0")
    if mg.split not in MERGE_SPLITS:
        raise ConfigError(f"merge.split = {mg.split!r}: one of {list(MERGE_SPLITS)}")
    if mg.room_hint_cam_height is not None and (isinstance(mg.room_hint_cam_height, bool) or not isinstance(
            mg.room_hint_cam_height, (int, float)) or not mg.room_hint_cam_height > 0):
        raise ConfigError(f"merge.room_hint_cam_height = {mg.room_hint_cam_height!r}: null (measured) or a number > 0")
    if not isinstance(mg.room_scale_splats, bool):
        raise ConfigError(f"merge.room_scale_splats = {mg.room_scale_splats!r}: true/false")
    if mg.far_action not in ("keep", "pull", "drop"):
        raise ConfigError(f"merge.far_action = {mg.far_action!r}: keep | pull | drop")
    if isinstance(mg.split_cover, bool) or not isinstance(mg.split_cover, (int, float)) or mg.split_cover < 0:
        raise ConfigError(f"merge.split_cover = {mg.split_cover!r}: m >= 0 (0 = drop everything owned by others)")
    if not isinstance(mg.split_bounds, str):
        raise ConfigError(f"merge.split_bounds = {mg.split_bounds!r}: path of a bounds json (relative to project) or \"\"")
    if isinstance(mg.split_bounds_finetune, bool) or not isinstance(mg.split_bounds_finetune, int)             or not 0 <= mg.split_bounds_finetune <= 30000:
        raise ConfigError(f"merge.split_bounds_finetune = {mg.split_bounds_finetune!r}: iterations 0-30000 (0 = off)")
    if not isinstance(mg.split_bounds_finetune_growth, bool):
        raise ConfigError(f"merge.split_bounds_finetune_growth = {mg.split_bounds_finetune_growth!r}: true/false")
    if mg.split_bounds_inset is not None:
        si = mg.split_bounds_inset
        if not isinstance(si, dict) or set(si) - {"width", "shift"}                 or not 0 < float(si.get("shift", 0.1)) < float(si.get("width", 0.3)) <= 1.0:
            raise ConfigError(f"merge.split_bounds_inset = {si!r}: {{width, shift}} with 0 < shift < width <= 1 m")
    if mg.split_bounds_flatten is not None:
        sf = mg.split_bounds_flatten
        if not isinstance(sf, dict) or set(sf) - {"band", "normal", "inplane"} \
                or not 0 < float(sf.get("band", 0.25)) <= 1.0 or not 0 < float(sf.get("normal", 0.005)) < 0.1 \
                or not 0 < float(sf.get("inplane", 0.08)) <= 1.0:
            raise ConfigError(f"merge.split_bounds_flatten = {sf!r}: {{band, normal, inplane}} in metres")
    if not isinstance(mg.split_bounds_recut, bool):
        raise ConfigError(f"merge.split_bounds_recut = {mg.split_bounds_recut!r}: true/false")
    if not isinstance(mg.split_bounds_curtain, bool):
        raise ConfigError(f"merge.split_bounds_curtain = {mg.split_bounds_curtain!r}: true/false")
    if isinstance(mg.split_bounds_sigma, bool) or not isinstance(mg.split_bounds_sigma, (int, float)) or not 0.0 <= mg.split_bounds_sigma <= 4.0:
        raise ConfigError(f"merge.split_bounds_sigma = {mg.split_bounds_sigma!r}: in [0, 4] (0 = no squashing)")
    if not isinstance(mg.split_partition, bool):
        raise ConfigError(f"merge.split_partition = {mg.split_partition!r}: true/false")
    if isinstance(mg.split_partition_cell, bool) or not isinstance(mg.split_partition_cell, (int, float)) or not 0.02 <= mg.split_partition_cell <= 0.2:
        raise ConfigError(f"merge.split_partition_cell = {mg.split_partition_cell!r}: m in [0.02, 0.2]")
    if isinstance(mg.split_partition_sigma, bool) or not isinstance(mg.split_partition_sigma, (int, float)) or not 0.0 <= mg.split_partition_sigma <= 4.0:
        raise ConfigError(f"merge.split_partition_sigma = {mg.split_partition_sigma!r}: in [0, 4] (0 = centers only)")
    if not isinstance(mg.split_floor, bool):
        raise ConfigError(f"merge.split_floor = {mg.split_floor!r}: true/false")
    if isinstance(mg.split_floor_cell, bool) or not isinstance(mg.split_floor_cell, (int, float)) or not 0.02 <= mg.split_floor_cell <= 0.5:
        raise ConfigError(f"merge.split_floor_cell = {mg.split_floor_cell!r}: m in [0.02, 0.5]")
    if not isinstance(mg.split_bias, dict) or not all(
            isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) for k, v in mg.split_bias.items()):
        raise ConfigError(f"merge.split_bias = {mg.split_bias!r}: {{section name: m}} (negative = section gets more)")
    unknown = set(mg.split_bias) - {s.name for s in cfg.sections}
    if unknown:
        raise ConfigError(f"merge.split_bias: unknown section {sorted(unknown)}")
    sc = cfg.scale
    if not isinstance(sc.auto, bool) or not isinstance(sc.camera_height_sigma, (int, float)) \
            or isinstance(sc.camera_height_sigma, bool) or sc.camera_height_sigma <= 0 \
            or not isinstance(sc.min_floor_points, int) or sc.min_floor_points < 1:
        raise ConfigError(f"scale: auto true/false, camera_height_sigma number > 0, min_floor_points integer >= 1 ({sc})")
    _check_n1_n5(cfg)
    return cfg


def _check_n1_n5(cfg: ProjectConfig) -> None:
    """12-04 N1·N5 checks (walls.vr_*, train.eval_list, scale.known_length·consistency_tol)."""
    wc = cfg.walls
    if not isinstance(wc.vr_seethrough, bool) or isinstance(wc.vr_band, bool) \
            or not isinstance(wc.vr_band, (int, float)) or not 0 < wc.vr_band <= 0.3:
        raise ConfigError(f"walls: vr_seethrough true/false, vr_band > 0 and <= 0.3 m ({wc.vr_seethrough}, {wc.vr_band})")

    el = cfg.train.eval_list
    if not (el is None or el == "auto" or (isinstance(el, str) and el.strip())
            or (isinstance(el, list) and el and all(isinstance(x, str) and x for x in el))):
        raise ConfigError(f"train.eval_list = {el!r}: null, \"auto\", a list of image names, or a list file path")
    tc = cfg.train
    if not all(isinstance(v, bool) for v in (tc.exposure, tc.sor, tc.flat_seed, cfg.joint.exposure)):
        raise ConfigError("train.exposure / sor / flat_seed and joint.exposure: true or false")
    for k, v in (("train.exposure_mode", tc.exposure_mode), ("joint.exposure_mode", cfg.joint.exposure_mode)):
        if v not in ("luma", "rgb"):
            raise ConfigError(f"{k}: luma or rgb")
    if isinstance(tc.sor_k, bool) or not isinstance(tc.sor_k, int) or tc.sor_k < 1 \
            or isinstance(tc.sor_beta, bool) or not isinstance(tc.sor_beta, (int, float)) or tc.sor_beta <= 0:
        raise ConfigError(f"train.sor_k = {tc.sor_k!r} (integer >= 1), sor_beta = {tc.sor_beta!r} (> 0)")
    fo = tc.flat_seed_opacity
    if fo is not None and (isinstance(fo, bool) or not isinstance(fo, (int, float)) or not 0.05 <= fo <= 0.99):
        raise ConfigError(f"train.flat_seed_opacity = {fo!r}: null (by path) or 0.05 ~ 0.99")
    ft = tc.flat_seed_thin
    if ft is not None and (isinstance(ft, bool) or not isinstance(ft, (int, float)) or not 0.0005 <= ft <= 0.5):
        raise ConfigError(f"train.flat_seed_thin = {ft!r}: null or 0.0005 ~ 0.5 (m)")
    lo, lt = cfg.train.lichtfeld_overrides, cfg.train.lichtfeld_template
    if not isinstance(lo, dict) or not all(isinstance(k, str) and k and not isinstance(v, dict) for k, v in lo.items()):
        raise ConfigError(f"train.lichtfeld_overrides = {lo!r}: {{key: value}} table (e.g. {{opacity_decay: 0}})")
    if lo and cfg.train.trainer != "lichtfeld":
        raise ConfigError("train.lichtfeld_overrides only with trainer: lichtfeld")
    if not (lt is None or (isinstance(lt, str) and lt.strip())):
        raise ConfigError(f"train.lichtfeld_template = {lt!r}: null or path to training_config.json (folder)")
    sc = cfg.scale
    from .colmap import known_length
    errs = known_length.validate(sc.known_length, {s.name for s in cfg.sections})
    if errs:
        raise ConfigError("; ".join(errs))
    if isinstance(sc.consistency_tol, bool) or not isinstance(sc.consistency_tol, (int, float)) \
            or not 0 < sc.consistency_tol < 0.5:
        raise ConfigError(f"scale.consistency_tol = {sc.consistency_tol!r}: > 0 and < 0.5")


def load(path: str | Path) -> ProjectConfig:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        try:
            data = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:          # review 12-17: was "unexpected error ... report an issue"
            mark = getattr(e, "problem_mark", None)
            where = f" line {mark.line + 1}" if mark is not None else ""
            raise ConfigError(f"{path}{where}: not valid YAML ({getattr(e, 'problem', None) or e}). Write paths with "
                              "forward slashes or in single quotes ('D:/videos/1.mp4'), and indent with spaces, "
                              "not tabs") from None
    return parse(data)
