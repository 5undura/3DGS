# project.yaml settings

Generated from `src/indoorgs/config.py` by `scripts/settings_reference.py`; do not edit by hand. Every key is
optional except `sections`: leave a key out to get the default. Start with [QUICKSTART.md](QUICKSTART.md); most
projects only list their sections and tool paths. Changing a setting of a finished stage: the run warns, and
`indoorgs run <project> --rerun <stage>` applies it (earlier results are moved aside, never deleted).

Example:
```yaml
sections:
  - {name: corridor, video: D:/capture/corridor.mp4}
  - {name: lobby, images: D:/capture/lobby_photos}
train: {trainer: brush, preset: default}
walls: {detect: auto}
```

The notes below are the developers' comments from the code. Dates (12-05) and names (corridor 1, 4th scan) refer to
the test building the defaults were measured on. Paths they cite under `experiments/`, `docs/RESULT_*.md` and similar
are the development repository's measurement notes; they are not in the public repo.

## `sections[]`

| key | default | values | notes |
|---|---|---|---|
| `name` | `required` |  | section name: letters, digits, _ and - (becomes a folder name) |
| `video` | `''` |  | video file of this capture (or use images:). Relative = project folder |
| `rooms` | `[]` |  | Capture scope: plan.json room ids this video covers. Empty = automatic (rooms containing the cameras). The GUI writes sections/<name>/scope.json (error if both are set and differ, scope.py). Rooms walls builds planes for, merge's crop scope |
| `import_model` | `null` |  | Import an old registration (12-05, colmap/import_model.py): an already registered COLMAP folder (data = images + sparse/0, or just sparse/0). If set, extract·prior·poses are skipped and register imports that model into data/ (no re-registration). video may be empty. Relative paths are project-relative, {section} = section name. Layout is merged/layout.json (layout_v4 format + section_keys) |
| `images` | `null` |  | A folder of photos instead of a video (12-15): jpg/jpeg/png, taken in walking order (file name order). The extract stage copies them to frames/ (thinned evenly to extract.max_photos, default all); photos whose size or orientation differs from the majority are left out (one camera per section). Unordered photos: register.matcher exhaustive |

## `tools`

| key | default | values | notes |
|---|---|---|---|
| `colmap` | `null` |  | COLMAP 4.x (COLMAP.bat of the Windows CUDA build) |
| `brush` | `null` |  | brush_app.exe (default trainer) |
| `lichtfeld` | `null` |  | LichtFeld-Studio.exe (high-quality option if present) |
| `python` | `python` |  | Python used for helper scripts |
| `lingbot_python` | `null` |  | LingBot-Map 2.0 (CC BY-NC 4.0 non-commercial, poses stage of register.mode external. src/indoorgs/lingbot.py). With python·repo·checkpoint set, external poses are made automatically. indoorgs init finds and fills them (e.g. C:/tools/lingbot, ~/lingbot) python of the LingBot-only venv (e.g. C:/3DGS/lingbot/.venv/Scripts/python.exe) |
| `lingbot_repo` | `null` |  | lingbot-map-v2 clone (folder containing infer.py) |
| `lingbot_checkpoint` | `null` |  | weights folder (model_weights.pt + config.json) or model_weights.pt |
| `lingbot_config` | `null` |  | config.json (default: config.json next to the weights) |
| `lingbot1_python` | `null` |  | LingBot-Map 1.0 (Apache-2.0 code and weights, docs/LINGBOT_V1.md): the fallback when 2.0 is not installed. Its own clone, venv and weights (never mixed with the 2.0 keys above); indoorgs init finds them too python of the LingBot-Map 1.0 venv (pip install -e ".[vis]" in the clone) |
| `lingbot1_repo` | `null` |  | lingbot-map clone (folder containing demo_render/batch_demo.py) |
| `lingbot1_checkpoint` | `null` |  | lingbot-map.pt (robbyant/lingbot-map) or the folder holding it |
| `lingbot_version` | `auto` | 1 / 2 / auto | which LingBot the poses stage runs: auto = 2.0 if its files are there, else 1.0, else none (poses stage fails; use register.mode two_pass for COLMAP only). 2 or 1 = only that version. `indoorgs check` shows the choice |

## `gpu_profile`

Default `auto`. Values: 12gb / 16gb / 24gb / 32gb / 4gb / 6gb / 8gb / auto. auto (nvidia-smi) \| 4gb \| 6gb \| 8gb \| 12gb \| 16gb \| 24gb \| 32gb (gpu.py; 4gb/6gb: untested)

## `extract`

| key | default | values | notes |
|---|---|---|---|
| `min_diff` | `4.0` |  | keep a frame only if it differs this much (mean 0-255) from the last kept |
| `sharp_ratio` | `0.8` |  | drop frames below this x the local (~2 s) median sharpness |
| `max_frames` | `1100` |  | Max frame count (0 = no limit). Above it, thin evenly by time and motion (rotation) (stages/extract.thin_candidates). 1100: the old 4th-scan corridor 1 registration worked well with 1,100 frames (1,084 registered), matching 25 min. 2,878 frames stalled matching for 10+ hours on the 3060 Ti, and the 1,380-frame room took ~9 h per registration (experiments/e2e_v4/SPEED.md). Registration time grows superlinearly with frame count |
| `max_photos` | `0` |  | photo folders (sections[].images): limit on photos kept (0 = all). Separate from max_frames: a photo set is already a selection, and 3,000 photos silently cut to 1,100 surprised (P14-5) |
| `mixed_cameras` | `largest` |  | photo folder mixing cameras/lenses (EXIF model + focal length): "largest" keeps the largest group, "all" keeps them all. Whenever 2+ groups are kept (also a zoom lens with no dominant focal length), register gives each group its own COLMAP camera (colmap/database.split_cameras, P14-4) |

## `register`

| key | default | values | notes |
|---|---|---|---|
| `matcher` | `sequential` | exhaustive / sequential | sequential \| exhaustive |
| `mapper` | `incremental` | global / incremental | incremental \| global  (corridor 1 test: global is unusable) |
| `use_floorplan_prior` | `true` |  | only meaningful when plan.json + path.json exist |
| `min_registered_frac` | `0.7` |  | below this share of frames in the model used (or with 2+ models of >= 10 images) the register log, report and qa say the section is only partly registered (white walls / unordered photos can split the model) |
| `min_registered` | `0.3` |  | below this share of frames in the model used, register fails (a model of a small part of the section is no usable result); 0 = never fail. Applies to new registrations, a finished one is not re-judged |
| `camera_model` | `OPENCV` |  | see `min_registered` |
| `extract_args` | `[]` |  | Extra COLMAP options appended as-is for features·matching (e.g. testing learned features ALIKED·LightGlue; only names confirmed with -h on the PC). extract_args -> feature_extractor, match_args -> all *_matcher and matches_importer. Changing them redoes features from scratch (db.db is moved aside) |
| `match_args` | `[]` |  | see `extract_args` |
| `mapper_args` | `[]` |  | Extra options for the pass-2 incremental mapper (mapper / pose_prior_mapper only, not global_mapper), e.g. ["--Mapper.ba_global_frames_ratio", 1.3] to run fewer global BAs. Empty = COLMAP defaults (as before) |
| `seq_overlap` | `20` |  | sequential: match with this many frames before/after |
| `loop_detection` | `true` |  | sequential: link when passing the same place again (needs a vocabulary tree) |
| `vocab_tree` | `null` |  | vocabulary tree file (if missing COLMAP downloads it; offline -> retry without loop detection) |
| `pair_verify` | `true` |  | Two-pass registration + pair verification with walking-route poses (only with position priors. experiments/prior_matching/RESULTS.md). Pass 1: seq_overlap pairs before/after + pose_prior_mapper -> add candidate pairs (spatial; exhaustive if matcher=exhaustive) -> delete pairs inconsistent with pass-1 poses in a DB copy -> pass 2 -> level and refit to priors. Off = old single pass |
| `verify_max_distance` | `12.0` |  | candidate pairs: within this distance (m) of prior position (6 m·80 frames too few, 8 m works) |
| `verify_max_neighbors` | `300` |  | candidate pairs: max nearest frames per image (COLMAP does not accept 0) |
| `candidates` | `spatial` | spatial / strata | Candidate pair selection (ignored if matcher=exhaustive). spatial = spatial_matcher, verify_max_neighbors nearest. strata = all within strata_near_m by position prior + beyond that, up to verify_max_distance, 1 in strata_every per strata_band_m band -> matches_importer (colmap/strata.py, SPEED.md section 5) |
| `strata_near_m` | `3.0` |  | see `candidates` |
| `strata_band_m` | `3.0` |  | see `candidates` |
| `strata_every` | `6` |  | see `candidates` |
| `verify_seq_keep` | `10` |  | pairs within this many frames in name order are kept unchecked |
| `verify_rot_tol_deg` | `30.0` |  | delete if relative rotation differs from pass-1 poses by more than this |
| `verify_dir_tol_deg` | `45.0` |  | delete if travel direction differs from pass-1 poses by more than this |
| `verify_max_far_m` | `1.5` |  | frames farther than this from the prior in pass 1 are dropped from the reference |
| `verify_unknown` | `loose` |  | Far pairs of frames with no pass-1 reference pose (corridor 1: deleting 20,491 of 43,859 broke revisit links -> double image, RESULT_5070 3-4). drop = old behavior (delete all). loose = same check against a reference interpolated up to verify_loose_gap frames, delete if still none (default). keep = keep unchecked (risk: fake pairs from similar-looking other places, like evacuation maps, enter pass 2). Deleted pairs are restored by refine_revisits using the pass-2 model |
| `verify_loose_gap` | `12` |  | loose: interpolate if neighbor order gap in the same pass-1 model is <= this (strict: 2 x pass1_stride) |
| `verify_unknown_max_m` | `0.0` |  | loose (experimental): with no interpolated reference either, keep only pairs whose walking-route positions (priors) are within this horizontal distance and whose match relative rotation vs. route heading differs by under 90°. 0 (default) = not used -> delete. Synthetic revisit scene (experiments/real_fixes/RESULTS_register.md section 1, pass-1 hole, 2 seeds): at 3 m seed 0 got 276/276 with 0 wrong but seed 1 folded 91 frames; distance only (no heading) and keep folded 84~87 -> off by default. Double images from deleted pairs are fixed by revisit refinement (seed 1 old method 20 cm -> 0.2 cm) |
| `refine_revisits` | `true` |  | Revisit refinement (pair_verify flow, after pass 2. colmap/revisit.py, a team member's experiments/real_corridor12/1_refine_poses.py). Re-select far pairs of db.db with the pass-2 model (same-feature 3D offset < refine_max_offset_m means same place; above it, a similar-looking other place, dropped) -> db_refine.db -> repeat point_triangulator + bundle_adjuster at tolerances refine_schedule px (intrinsics fixed) -> similarity transform to original coordinates -> colmap/sparse_refined/0. Not used if revisit-pair epipolar error gets worse. Corridor 1: 25~59 px -> 0.8~0.9 px, about 25 min |
| `refine_max_offset_m` | `0.6` |  | floor plan m. corridor 1's similar-looking other places (evac maps·signs) were over 1 m apart |
| `refine_epi_keep_px` | `8.0` |  | far pairs lacking 3D points kept only if current-pose epipolar error is below this |
| `refine_schedule` | `[80.0, 40.0, 20.0, 10.0, 4.0]` |  | tolerance per iteration (px) |
| `refine_auto_start` | `true` |  | Automatic start tolerance: if the worst same-place group offset (median epipolar px) x 1.25 exceeds the first schedule value, prepend steps starting from it and halving (max refine_start_max_px). Two visits offset more than the tolerance can't be tied into one point by triangulation, so BA can't pull them together -> RTX 5090 test PC corridor 2: 411 px·88 px groups stayed as they were with an 80 px start (12-03) |
| `refine_start_max_px` | `640.0` |  | see `refine_auto_start` |
| `gimbal_level` | `true` |  | level the model assuming the horizon is kept level (gimbal). Off for hand-tilted videos |
| `pass1_stride` | `3` |  | Speed (experiments/e2e_v4/SPEED.md). Pass 1 only needs reference poses for pair verification, so register every Nth frame and interpolate between pass-1 pose_prior_mapper every N frames (1 = all, old). In-between frames interpolated within the same model (gap <= 2N only) |
| `pass2_mapper` | `incremental` | global / incremental | incremental \| global (experimental·risky: pass 2 with global_mapper, fast but folds depending on seed) |
| `pass2_priors` | `true` |  | Whether pass-2 incremental uses pose_prior_mapper (position priors, old flow). false = plain mapper then leveling·prior fit (2.6~3x faster). Default true: at normal v4 density plain mapper 8/9·pose_prior 7/9 correct, but at 3x density (781 frames) plain mapper 1/3·pose_prior 3/3 (SPEED.md sections 4·5). Real videos (1,380 frames) are on the dense side. With gimbal_level off, priors go first even if false |
| `fold_retries` | `null` |  | Fold check + retry (colmap/fold.py, SPEED.md section 4). If the pass-2 result looks folded, retry with another seed (--Mapper.random_seed). Max retries (0 = check·report only). If all fold, the attempt with the smallest fit residual. Stops if numbers are effectively identical to the previous attempt. null (default) = auto: 0 if pass 2 is pose_prior_mapper (pass2_priors true, pass2_mapper incremental), 1 for plain mapper·global. Basis: on synthetic v4 the default flow (pass 1 every 3 frames + pose_prior_mapper) never folded in 9 seeds; folds appear only with plain mapper·global·stride 1 depending on seed (SPEED.md sections 2·4). Real corridors 1·2 gave the same numbers on retry, 2~3 hours each (RESULT_5070 3-2·3-3) |
| `fold_far_frac` | `0.2` |  | fold: fraction of frames over far_m from the prior exceeds this (v4 good 7~10%, folded 14~91%) |
| `fold_far_sigma` | `3.0` |  | far_m = max(1 m, this x route error). route error = max(sigma_xy, median residual/1.18) (max 1 m) (colmap/fold.py) |
| `fold_resid_m` | `1.0` |  | fold: median prior-fit residual (m) exceeds max(this, 2.5 x sigma_xy) |
| `fold_teleports` | `5` |  | fold: teleports at least this many (v4 good incremental 0·global 0~6, folded mostly 9~15. 0 = off) |
| `fold_rot_frac` | `0.2` |  | fold: fraction of frames rotated over 30° from pass-1 reference poses exceeds this |
| `mode` | `two_pass` | anchored / external / self / two_pass | Route-anchored registration (experimental, experiments/anchored/RESULTS.md, colmap/anchored.py). Only with position priors. two_pass = flow above as-is (default). anchored = fix poses first from route position + route heading (yaw) + gimbal level, match only pairs near the route -> fixed-pose triangulation -> finish (anchored_finish). No incremental SfM self (experimental, no floor plan or route needed): a COLMAP pass on neighbor pairs only gives the poses the external flow below uses (far pairs checked against them), see stages/register.py _self_poses two_pass \| anchored \| external (external poses, below) \| self |
| `self_bridge_pairs` | `1500` |  | mode self: far pairs matched between parts of the neighbor-pair pass that share no image (joined via 3D points) |
| `self_stride` | `1` |  | mode self: every Nth image in the neighbor-pair pass (1 = all; on the synthetic corridor 3 left pieces too small to join) |
| `anchored_max_dist_m` | `6.0` |  | pair candidates: route-position horizontal distance within this (seq_overlap neighbors already matched sequentially) |
| `anchored_max_yaw_deg` | `60.0` |  | pair candidates: yaw (view direction) difference within this |
| `anchored_pairs_per_image` | `30` |  | pair candidates: max nearest per image |
| `anchored_verify_rot_deg` | `10.0` |  | before triangulation, delete pairs in a DB copy whose relative rotation differs from the graph's by more (0 = off) |
| `anchored_min_obs` | `30` |  | after triangulation, frames with fewer 3D point observations are removed and re-registered in finish |
| `anchored_finish` | `prior_mapper` | ba / none / prior_mapper / windowed | prior_mapper (pose_prior_mapper --input_path: register the rest + prior BA) \| ba \| windowed \| none |
| `anchored_prior_sigma_scale` | `4.0` |  | finish=prior_mapper: position prior sigma multiplier in db_anchored.db (v4: x1 camera tilt 2.7~3.1°, x4 0.1~0.7°, x10 1.5~4°. RESULTS.md section 3) |
| `anchored_ba_rounds` | `2` |  | finish=ba: how many times bundle_adjuster -> re-triangulate |
| `anchored_ba_iters` | `100` |  | finish=ba/windowed: bundle_adjuster iterations (BundleAdjustmentCeres.max_num_iterations) |
| `anchored_window` | `40` |  | finish=windowed: window size (frames, half overlap) |
| `anchored_max_points_per_image` | `0` |  | before finish, keep only this many long-track points per frame (0 = no reduction) |
| `anchored_focal` | `null` |  | focal length px (default: estimated from F matrices) |
| `anchored_cross_pairs` | `true` |  | Section scale linking·route timing check (RESULTS.md section 7). If the model splits into pieces (e.g. at turnarounds), piece scale is taken from the route; wrong anchor times freeze wrong piece scales -> link pieces with opposite-direction pairs (same wall seen from opposite sides) and check also match opposite-direction candidates (yaw diff over anchored_max_yaw_deg and lines of sight meet ahead). Not used for the graph·pass-1 finish |
| `anchored_cross_max_dist_m` | `6.0` |  | opposite-direction candidates: route horizontal distance within this |
| `anchored_cross_per_image` | `30` |  | opposite-direction candidates: max nearest per image |
| `anchored_timing_warn` | `0.08` |  | route timing warning if anchor section scales (k) differ by more than this ratio (0 = no check) |
| `anchored_retime` | `true` |  | on warning, redo once from the graph with the route re-split by along-line anchor distance (with opposite-direction pairs) |
| `external_poses` | `null` |  | External-pose registration (experimental, mode: external. colmap/external_poses.py, experiments/lingbot/README.md). External poses like LingBot-Map 2.0 as initial poses: pair candidates (anchored_max_dist_m·anchored_max_yaw_deg·anchored_pairs_per_image) -> pair cleanup (anchored_verify_rot_deg) -> fixed-pose triangulation (anchored_min_obs) -> finish external_finish -> fit to route -> revisit refinement LingBot output folder or poses.json. {section} = section name. Relative to project folder. Default sections/<s>/external |
| `external_finish` | `ba` | ba / none / prior_mapper | ba (bundle_adjuster <-> point_triangulator, anchored_ba_rounds times) \| prior_mapper (route prior BA, needs route) \| none |
| `external_scale` | `null` |  | without a route, meters per external pose unit (default 1; ignored with a route, fitted to it) |
| `import_hardlink` | `false` |  | Proceed without a route (12-05, old registration import·mode external without route): handheld capture height (m). merge room-hint placement measures scale from camera height old registration import: hard-link images (saves disk). Default copy = protects originals |
| `route_free_camera_height` | `1.4` |  | see `import_hardlink` |
| `external_min_frac` | `0.5` |  | fail if the fraction of frames with external poses is below this |
| `external_clean` | `false` |  | 12-04 external pose fixes (colmap/excursion.py, experiments/lingbot/RESULTS_fix.md): corridor 1 #612~618 froze 1.3 m·40° wrong at a LingBot jump. Spans where out-and-back jumps cancel -> <= 12 frames interpolated from neighbors, longer ones (up to 30% of frames) uncertain (left out of the initial model, registered later). 12-04 pass 2 (pass 1 got worse on real corridor 1: registered 1042 -> 910, 155 correct frames #252~406 false positives): each span checked with db.db neighbor-pair matches. short: kept as-is if the DB agrees with the external pose steps (real look-around). long: per external_clean_long. Corridor 2 (README section 8): interpolating 67 frames at 12 quick head turns was 25~46° wrong -> off by default. Even when on, rotation-only jumps are not fixed |
| `external_clean_long` | `db` | always / db / warn | db (uncertain only if both boundaries have strong DB evidence, else warn only) \| warn (always warn only) \| always (12-04 pass 1) |
| `external_clean_db` | `false` |  | (pass 1, off by default) add steps whose DB relative rotation differs by over 10° to trajectory jumps. Real: 220 bad of 2,582 pairs -> false positives |
| `external_guard` | `true` |  | Post-finish poses vs. initial external poses (excursion.drift_guard): frames deviating beyond the neighborhood difference by position external_guard_pos_m (floor plan m)·rotation external_guard_rot_deg -> neighbor-frame re-registration targets (prediction = good neighbors, else external pose + neighborhood difference); dropped if they can't be attached. Fix for #612~618 |
| `external_guard_pos_m` | `0.5` |  | see `external_guard` |
| `external_guard_rot_deg` | `15.0` |  | see `external_guard` |
| `finish_guard` | `true` |  | When re-attaching frames dropped in finish (after fixed-pose triangulation) for too few observations, only near the prediction (12-04 pass 3, external·anchored ba/windowed/none): prediction = initial poses (external poses·pose graph) fitted to the current model, else neighbor interpolation. Pairs only within recover_window neighbors + within recover_near_m of the prediction (db_final.db); if the attached pose is over recover_pos_tol_m·recover_rot_tol_deg (+ half the neighbor rotation) from the prediction, drop it and pass to neighbor-frame re-registration·diagnosis. Also attached this way before BA (filling gaps); a BA round is discarded if the block moves over 1 m from initial poses |
| `lingbot_compile` | `null` |  | poses stage (automatic LingBot run, register.mode external without user-given external poses. stages/poses.py) torch.compile. null = auto (off on Windows -> --no-compile, same as the 12-03 test PC) |
| `lingbot_args` | `[]` |  | appended to infer.py as-is (only names confirmed with --help) |
| `lingbot_timeout_min` | `180.0` |  | stop if it takes longer than this (5090: 1,100 frames 3~5 min) |
| `lingbot_depth` | `false` |  | LingBot depth (12-05, depth_cues.py, experiments/lingbot/RESULTS_depth.md). When on, poses runs without --no-depth and keeps float16 depth every lingbot_depth_stride frames -> at the end of register, model-space points with per-frame scale (from registered points) (colmap/depth_points.npz) + floor·ceiling planes (register.json depth_planes, colmap/depth_planes.json). Not yet used for merge scale (record only) |
| `lingbot_depth_stride` | `4` |  | depth keep interval (1,100 frames -> 275, about 160 MB) |
| `depth_conf_q` | `0.5` |  | only pixels at or above this in-frame confidence quantile (LingBot conf has no absolute scale, so percentile) |
| `depth_px_step` | `4` |  | one point every this many depth pixels |
| `depth_max_dist` | `8.0` |  | drop depth points farther than this (model units) from the camera |
| `ba_use_gpu` | `false` |  | anchored BA on Ceres GPU (--Mapper.ba_use_gpu / --BundleAdjustmentCeres.use_gpu). Needs a CUDA COLMAP build (not verified on one yet) |
| `recover_neighbors` | `true` |  | Re-register from neighbor frames (12-03, colmap/recover.py, experiments/real_fixes/RESULTS_recover.md). After pass 2·revisit refinement: unregistered frames + frames with wrong poses from teleports·rotation jumps are predicted from good neighbor poses (slerp·linear), pairs limited to recover_window neighbors + within recover_near_m of the predicted position in a DB copy, image_registrator -> accepted only if within recover_pos_tol_m· recover_rot_tol_deg of the prediction with acceptable observations·reprojection error -> point_triangulator -> bundle_adjuster. Floor-plan-coordinate models only |
| `recover_max_gap` | `12` |  | interpolate only if the index gap of good neighbors on both sides is <= this (same as verify_loose_gap) |
| `recover_extrap` | `3` |  | with only one side, extrapolate within this many frames |
| `recover_pos_tol_m` | `0.3` |  | accepted position difference (floor plan m). Similar-looking places·teleports are over 1 m off |
| `recover_rot_tol_deg` | `10.0` |  | accepted rotation difference (deg) |
| `recover_window` | `10` |  | target frame pairs: within this many neighbors (same as verify_seq_keep) |
| `recover_near_m` | `1.5` |  | target frame pairs: good frames within this distance of the predicted position (revisited places) |
| `recover_rounds` | `2` |  | how many image_registrator -> point_triangulator rounds (frames in the middle of long gaps) |
| `period_repair` | `false` |  | Move a block registered one look-alike stretch off back (12-18, colmap/period_repair.py, experiments/period_shift/RESULTS.md). Repeating corridors only; kept only if better on every check. Off |

## `diagnose`

Diagnosis (stages/diagnose.py). Revisit consistency: pairs more than revisit_min_gap frames apart with many matches (re-captured places) are measured with the final model (epipolar error, same-point 3D offset); 50-frame blocks over revisit_warn_px·revisit_warn_m get a warning (images are not removed). Catches double images that pass PSNR and other checks (corridor 1 hydrant, 25~59 px before refinement). Pairs with 3D offset over register.refine_max_offset_m are treated as lookalike places and not counted. Floor-plan-coordinate models only.

| key | default | values | notes |
|---|---|---|---|
| `revisit_check` | `true` |  | warn about two visits of one place that do not line up (double image) |
| `revisit_min_gap` | `30` |  | pairs at least this many images apart count as a revisit |
| `revisit_warn_px` | `5.0` |  | warn above this median epipolar error (px) of a block |
| `revisit_warn_m` | `0.08` |  | warn if the median two-visit 3D offset of a 50-frame block exceeds this (floor plan m. connected model 0, synthetic double image 0.39~0.53 m) |
| `exclude_by_position` | `auto` |  | 12-03: distance from a roughly drawn route·floor plan is not evidence a frame is wrong (corridor 1: 75 frames "far from route" were removed) -> warn only. Frames far from the route (far_from_prior)·outside floor plan rooms (outside_space): "auto" = removed only when register judged the model folded (folded pieces agree frame-to-frame so teleport·reprojection checks miss them: 34 of synthetic A1's 44 folded frames entered training), true = always remove (old), false = never. Frames with their own evidence (high reprojection error·teleport·rotation jump·too few observations) are still removed |

## `walls`

Wall flattening (only when registered in floor plan coords, = pose_prior_mapper). stages/walls.py, stages/snap.py

| key | default | values | notes |
|---|---|---|---|
| `enabled` | `true` |  | refit floor plan plane positions with registered points (walls/planes.json) |
| `seed` | `true` |  | plant initial points on planes -> train from data_seed/ (white wall holes·fog) |
| `seed_spacing` | `0.08` |  | planted point spacing (m) |
| `seed_skip_near` | `0.0` |  | detected planes only: do not plant a seed within this distance (m) of an existing SfM point (0 = plant all). 12-17: room6 floor/ceiling seeds duplicate a dense SfM floor (PSNR −0.08 dB with seeds) |
| `snap` | `false` |  | after training snap splats near walls onto planes -> splat_walls.ply. Off by default (weak evidence: +0.24 dB with seed+retraining, mini3dgs 1 run = noise level. Snapping without retraining −4.4 dB) |
| `band` | `0.03` |  | snap only splats within this distance (m) of the plane (protects depth of frames etc., removed opinion ±3 cm) |
| `color_tol` | `0.12` |  | don't snap if max channel difference from the local wall color exceeds this (0..1, protects objects on walls) |
| `flatten` | `false` |  | also flatten along the normal on snap (False = move only). Off by default (same reason as snap. When on, use with snap·finetune, RESULTS2 E) |
| `remove_behind` | `false` |  | on snap remove floaters behind walls (not at door openings) (RESULTS2: removed parts of trained walls causing see-through -> off by default) |
| `search` | `null` |  | find the real plane from registered points within this distance (m) of the floor plan plane. None = by plan trust (space/plan_scale.plan_trust): exact CAD (dxf with known units) 0.30, any other plan (photo, clicked boxes, svg, dxf with guessed units) is weak information -> 1.0 (12-08: photo plan corridor walls were 56~60 cm off, 0.30 missed them all) |
| `trust_plan_dims` | `false` |  | trust tape-measured floor plan dimensions: estimate walls lacking points from a fitted parallel wall + floor plan width ("infer"). Only used with an exact CAD plan (ignored and logged for weak plans) |
| `scale_search` | `true` |  | move unfitted far planes (end walls) by fitted plane scale, then search again with a distance-proportional wider band ("fit_scaled", e2e_v4) |
| `seed_scaled` | `false` |  | plant initial points on "fit_scaled" planes too (wider search risks catching another plane -> off by default) |
| `repair` | `false` |  | after snap fill see-through or empty cells on planes by copying surrounding splats -> splat_repaired.ply (needs snap, off by default) |
| `repair_min_cover` | `0.5` |  | fill cells with coverage (0..1) below this |
| `repair_max_hole_m2` | `4.0` |  | holes larger than this are not filled (don't invent large unseen surfaces) |
| `vr_seethrough` | `true` |  | VR-view see-through (12-04 N1, walls/vrview.py): after training, stats.json wall_seethrough.vr. From eye-height 1.6·1.2 m grids, wall fronts·below the floor, only opacity within plane ±vr_band (m) counts as 'blocked'. 3M-splat sections take 1~2 more CPU minutes -> false to disable |
| `vr_band` | `0.05` |  | see `vr_seethrough` |
| `texture` | `true` |  | fill color from plane textures: real photo projection > PatchMatch fill (walls/tex/*.png, may be edited) |
| `plan_align` | `true` |  | refit model->floor plan similarity (scale·level) from facing fitted plane pairs, applied in merge (planes.json plan_align, no effect on training. synthetic v4: camera floor plan error median 0.31 -> 0.08 m) |
| `depth_seed` | `false` |  | Initial points from LingBot depth (12-05, depth_cues.seed_from_depth, needs colmap/depth_points.npz from register.lingbot_depth). Only depth points within depth_seed_plane_tol of fitted planes (fit·infer·fit_scaled) or depth floor·ceiling; one per depth_seed_cell cell with fewer than depth_seed_min_sfm SfM·plane seed points and depth from at least depth_seed_min_frames frames. Cap: SfM points x max_frac |
| `depth_seed_cell` | `0.1` |  | see `depth_seed` |
| `depth_seed_min_sfm` | `2` |  | see `depth_seed` |
| `depth_seed_max_frac` | `0.2` |  | see `depth_seed` |
| `depth_seed_plane_tol` | `0.04` |  | see `depth_seed` |
| `depth_seed_min_frames` | `2` |  | see `depth_seed` |
| `detect` | `auto` |  | Plan-free planes (12-16, walls/detect.py): "auto" = sections without a floor plan or plan coords detect walls, floor and ceiling from the model (level + camera-height scale, Manhattan walls) and get planes.json, data_seed and see-through % like plan sections (snap/repair stay plan-only). Default "auto" since 12-17 (P16, measured on one building: 3 rooms + corridor, gimbal video). "off" = no planes without a floor plan. Plan sections ignore it |
| `detect_opts` | `{}` |  | detection thresholds, e.g. {top_cam: 1.15, min_len: 0.8}: any field of walls/detect.py DetectOpts (names and defaults are listed there); unknown names are an error |

## `train`

| key | default | values | notes |
|---|---|---|---|
| `trainer` | `brush` | brush / lichtfeld | brush \| lichtfeld |
| `preset` | `default` |  | trainer preset (trainers/*.py presets(): brush default / fast, lichtfeld default / quick / fast) |
| `eval_split` | `false` |  | true = hold out 1 of every 8 frames from training for evaluation (Brush --eval-split-every 8 / LichtFeld --eval --test-every 8): for comparing settings·measuring PSNR. 12-03 default false (final = training feeding merge uses all frames, no PSNR). On corridor 1 evaluation removed 118 frames (11%) from training, leaving holes. Training twice (score + final) doubles LichtFeld's 46~90 min, so not by default. Use true for baseline PSNR comparisons (same command as before) |
| `eval_list` | `null` |  | Fixed evaluation frames (12-04 N5, trainers/evalsplit.py, only with eval_split: true). null = old (every 8th registered frame -> when the registered count changes evaluation frames shift, so PSNR can't be compared directly across runs). "auto" = frames whose frame index (f_<index>_..) is a multiple of 8. A list = image names, or "eval.txt" (relative to the project folder, one per line). Trains from data_eval/ (renamed image links) to match the trainer's every-8th rule |
| `extra_args` | `[]` |  | Options appended as-is to the end of the trainer command (only names confirmed with --help). E.g. LichtFeld ["--bg-mode=random"] (12-04 see-through test). If an option of the same name (--x=... form) is in the base command, the base one is removed and this is used |
| `lichtfeld_overrides` | `{}` |  | Training settings changed via LichtFeld --config (12-05, e.g. {opacity_decay: 0}). Empty (default) = old command as-is. Base = lichtfeld_template (training_config.json or its folder, project-relative) > most recent LichtFeld run of this section (else another section) training_config.json (only created by runs with evaluation on). Known keys only; keys set by command options (iterations etc.) are not allowed. run folder lichtfeld_config.json -> --config=. trainers/lichtfeld.py build_config |
| `lichtfeld_template` | `null` |  | see `lichtfeld_overrides` |
| `exposure` | `false` |  | Training input changes (12-16, trainers/prep.py, docs/RELATED_WORK.md). Off = trains on the data folder as before. On -> data_prep/ (images + model) is built from the chosen folder and trained on instead. exposure: per-image per-channel gain from SfM tracks (auto exposure / white balance drift between frames) |
| `exposure_mode` | `luma` |  | luma: one gain per image (brightness only; default) \| rgb: one per color channel (also white balance, but a clipped channel tinted corridor12's walls yellow, docs/RESULT_PREP.md) |
| `sor` | `false` |  | sor: drop SfM points far from their K neighbours (mean distance > mean + sor_beta std); wall seeds are kept |
| `sor_k` | `5` |  | see `sor` |
| `sor_beta` | `1.3` |  | see `sor` |
| `flat_seed` | `true` |  | flat_seed: wall seed points (data_seed) start as flat, nearly opaque Gaussians in init.ply (Brush reads it, docs/BRUSH_INIT_CHECK.md). Only when training on data_seed; other points start as Brush would start them Brush only (LichtFeld does not read init.ply: off with a log line). flat_seed_opacity null = by path: 0.9 on plan planes, 0.6 on walls.detect planes (RESULT_PREP v11, P12) Default on since 12-17 (P16: no-seed A/B on corridor + 2 rooms, fake-plane test, end-to-end run, RESULT_PREP). No seed points in a section -> off for that section (stages/walls.seed_usable) |
| `flat_seed_opacity` | `null` |  | see `flat_seed` |
| `flat_seed_thin` | `null` |  | seed thickness along the wall normal in metres (null = 0.005, flat). Set = seed_spacing (0.08) for a round, not-flat control (same opacity) to tell shape from opacity |

## `cleanup`

Automatic post-training cleanup (all sections, after snap, before repair). stages/snap.Cleanup, walls/cleanup.py. Needle splitting increases the splat count (defaults: 1 needle -> usually 7~8 pieces). The increase is only recorded in clean.json and the report.

| key | default | values | notes |
|---|---|---|---|
| `enabled` | `auto` |  | Writes splat_clean.ply, used by repair·fill·merge. auto (default) = on only when the trainer is in CLEANUP_AUTO_TRAINERS (12-01 real video: floaters on LichtFeld results also removed splats forming wall color, smearing walls -> off for LichtFeld. Brush stays on per 11-28 RESULTS2). If set to true/false, used as-is regardless of trainer |
| `steps` | `[floaters]` |  | in order (from CLEANUP_STEPS). RESULTS2: only floaters helps, the rest no effect |

## `fill`

| key | default | values | notes |
|---|---|---|---|
| `enabled` | `true` |  | lay a backdrop layer behind places training didn't cover so nothing shows through (off = training result as-is) |
| `holes_only` | `true` |  | skip the old wall backdrop (floor plan boundary), floor·ceiling holes only (corridor 1 conclusion). walls wins if set |
| `walls` | `null` | fitted / legacy / null / off | wall backdrop: off \| fitted \| legacy. Unset (null) follows holes_only (True -> fitted, False -> legacy) |
| `wall_behind` | `0.015` |  | default = fitted (11-30 experiments/wall_backdrop: test PSNR change -0.06~0.00 dB (within noise), see-through render 0.94 -> 0.64%, scene with wall holes +6.0 dB). Without fitted planes (not floor plan coords, no planes.json·other model) it is off automatically. Old default was walls: off fitted = behind fitted wall planes in walls/planes.json, only on cells seen by training cameras but not covered by training splats, discs with projected photo color (fillcore/wall_backdrop.py, floor-plan-coordinate sections only, else off). legacy = old floor plan boundary·point-estimated walls (corridor 1: 80% off by over 5 cm) fitted: push distance behind the plane (outside the room) (m) |
| `wall_spacing` | `0.025` |  | fitted: disc spacing (m) = texture resolution |
| `wall_min_cover` | `0.5` |  | fitted: only cells with coverage below this (same criterion as wall see-through %) |
| `wall_judge` | `novel` | novel / train | 12-04 experiments/seethrough: with training-view rays only, overlapping semi-transparent splats look opaque (corridor 1·2 'wall see-through 0.0%') so few discs were placed fitted backdrop judgment: novel (training views + novel views with training cameras shifted sideways·up/down and rotated) \| train (training views only, old) |
| `wall_novel_frac` | `0.33` |  | novel: place if at least this fraction of novel-view rays (max 3) seeing the cell have coverage < wall_min_cover (0.33 = any, 0.5 = two or more) |
| `wall_refit_splats` | `false` |  | Refit walls left at their floor plan position (too few SfM points to fit) from training splats and include them as backdrop targets (12-07 J2 fill09: only 3 fitted planes, 0 discs even at threshold 0.9). Peak of normal-direction distance of small splats within ±wall_refit_band m of the floor plan plane = real plane. Off by default (experimental) |
| `wall_refit_band` | `0.5` |  | see `wall_refit_splats` |
| `wall_floor_ceiling` | `true` |  | fitted: same discs on fitted floor·ceiling planes too (floor·ceiling hole backdrop (floor plan height) kept) |

## `finetune`

Short retraining after post-processing (snap·cleanup·repair·fill). stages/finetune.py. Brush only (LichtFeld is skipped). The processed PLY is used as init.ply and training continues iters iterations from the original iteration number, no densification, position·scale learning rates fixed. wall_ab RESULTS2 E: post-processing + 1000 iterations > raw + same retraining (at 600+ iterations).

| key | default | values | notes |
|---|---|---|---|
| `enabled` | `true` |  | when on, merge uses train/<run>/finetune/splat_ft.ply (when valid) |
| `iters` | `1000` |  | 300 doesn't fully recover the post-processing loss (RESULTS2 E) |
| `lr_mean` | `1e-06` |  | position learning rate (start = end = this). End value of Brush's default schedule (--lr-mean-end default) |
| `lr_scale` | `0.006` |  | scale learning rate (start = end). End value of Brush's default schedule (--lr-scale-end default) |
| `refine` | `false` |  | if True, keep pruning dead splats and resampling (Brush refine). No growth either way |

## `merge`

Merge (stages/merge.py, seams.py). Defaults changed after the 12-01 real videos (corridors 1·2, docs/RESULT_5070_CORRIDOR12.md): per-room cropping off -> split by capture position; floor-plan-coordinate sections aligned by floor level, wall direction and seam walls; door ICP horizontal only.

| key | default | values | notes |
|---|---|---|---|
| `split` | `trajectory` |  | trajectory: each splat kept only by the section whose camera centers are horizontally closer (2+ sections, sections with cameras) \| off |
| `split_band` | `0.5` |  | seams where the distance difference to the nearest section is within this (m) go to the section with more cameras seeing that spot |
| `split_bias` | `{}` |  | {section: m} added to that section's distance (negative = that section gets more, manual tweak) |
| `split_cover` | `0.15` |  | Splats judged to belong to another section are still kept if that section kept no splats within this distance (m) (protects backdrops behind walls, 12-05). 0 = old (drop all) |
| `split_cover_cam_m` | `0.8` |  | The keeping above applies only to splats farther than this (m) in 3D from all section camera centers (walked path) = backdrops behind walls·below the floor (v5 horizontal distance removed even below the floor). Floating blobs in the air near the path are dropped as before |
| `split_floor` | `false` |  | 12-09 floor ownership (final_v3 merge9: from inside room4 the corridor end wall showed through fog because the trajectory split gave room4's own west wall to the corridor, whose cameras are closer). Each section gets a floor mask (opaque floor splats per merge.split_floor_cell m cell); a section owns a cell where its floor is 4x denser than every other section. A splat over its own floor is kept; over another section's floor it goes to them; over no floor (walls between spaces) it is kept, so both faces of a shared wall stay. Overlaps (a room video's corridor part) keep the trajectory rule. Off = old behaviour. |
| `split_floor_cell` | `0.1` |  | see `split_floor` |
| `split_partition` | `false` |  | 12-09 exclusive partition (final_v3 merge16: a room's teal wall showed through the corridor wall, ghosts at doors). Replaces the trajectory split, split_cover rescue and split_floor: a 2D owner map gives every cell exactly one section. Footprints from each section's opaque floor (trained splats only: fill backdrops follow the floor plan and reach into rooms), cut at door necks (opening), kept where the section's own cameras stand, conflicts to the denser floor, then grown up to the section's own walls; the rest (wall cores, outside) goes to the nearest claim. A splat is kept only if its center and both ends of its widest horizontal axis (split_partition_sigma) are in its own cells, so big translucent splats cannot reach across a wall. |
| `split_partition_cell` | `0.05` |  | see `split_partition` |
| `split_partition_sigma` | `2.0` |  | see `split_partition` |
| `split_bounds` | `''` |  | 12-09 fixed wall boundaries (user idea after merge19: decide each room's walls before merging). A json file (path relative to the project) gives each room a rectangle [x0, x1, y0, y1] in placed building coordinates on its wall center lines, plus the hub section (corridor) that owns everything outside the rooms. A splat whose center is outside its own region is cut; one whose extent (split_bounds_sigma) reaches across the boundary is squashed along that axis to end at the boundary. Replaces the trajectory split / split_partition. Redraft the file (experiments/room_place/draft_bounds.py) whenever placement changes. "" = off. |
| `split_bounds_sigma` | `2.0` |  | see `split_bounds` |
| `split_bounds_curtain` | `false` |  | 12-09 (merge22) curtain: along every room boundary where both sides have opaque wall (0-2 m, per 5 cm cell), two opaque flat splat layers 1 cm either side of the line, each colored like its own side's wall there, so a translucent wall face can never show the other space through it (doorways have no wall: no curtain) |
| `split_bounds_finetune` | `0` |  | 12-09 (merge24) after the wall-bounds cut, retrain each section's cut PLY this many iterations with its own images (Brush, no growth/prune, fixed small lr = finetune.lr_*), so faces that lost their backing splats re-fit opaque. 0 = off. The corridor alone went from see-through to clean with 2000 (ft_cor_m21) |
| `split_bounds_finetune_growth` | `false` |  | keep densification on in the bounds finetune, then cut again |
| `split_bounds_inset` | `null` |  | {width, shift} m: push room splats near hub-shared walls inward |
| `split_bounds_flatten` | `null` |  | {band, normal, inplane} m: thin + split wall faces at hub walls |
| `split_bounds_recut` | `false` |  | cut/squash again after the bounds finetune (splats that grew across walls) |
| `crop_to_scope` | `false` |  | old method: drop splats outside the section's capture scope rooms. Off by default since 12-01 (also discarded splats forming wall color -> black holes) |
| `crop_margin` | `0.3` |  | crop_to_scope: keep this much (m) outside the room polygon (wall thickness·floor plan error) |
| `crop_door` | `1.0` |  | crop_to_scope: always keep within door width/2 + this distance (m) of scope room door centers (door seams) |
| `level_floor` | `true` |  | floor-plan-coordinate sections: splat floor plane to the floor plan floor_z horizontal plane (up to 3° tilt·0.3 m height) |
| `seam_align` | `true` |  | floor-plan-coordinate sections: main wall direction to floor plan wall direction (horizontal rotation), later section shifted horizontally to the earlier one by seam wall cross-section |
| `seam_max_yaw` | `2.0` |  | Horizontal rotation limit (deg). Not rotated beyond it. 12-01 (before checkpoints) corridor 1 needed 4.9° so it was 8. 12-03 5th scan: with route priors alone walls already match the floor plan axes (pre-merge view) but the wall direction estimate wobbled per run 0.6 / 3.2 / 5.4 / over 8, twisting sections -> 2 |
| `seam_max_shift` | `0.5` |  | Seam horizontal shift limit (m). 12-01 (before checkpoints) corridor 1 was about 1.8 m off, so 2.5. 12-03 5th scan (turn checkpoints required): section position error from the route alone about 0.2 m; with a 2.5 m limit it wrongly snapped to the side wall by a corridor width (1.98 m) -> 0.5 |
| `plan_align_max_scale` | `0.08` |  | If any section's floor-plan-wall transform (walls/planes.json plan_align) scale differs from 1 by more than this, it's not used for any section (a rough floor plan like an evacuation map photo has corridor widths differing from reality, stretching and moving sections. 12-03 5th scan: corridor 2 x1.119 -> 2 m seam offset) 5th scan: corridor 1 1.021 (used), corridor 2 1.119 (not used). Synthetic test 1.05 |
| `far_crop` | `true` |  | Remove splats floating far away (12-01 real corridors 1·2: floating far outside captured places). Done even with one section. Floor-plan-coordinate sections: remove splats outside captured rooms' floor (union of section capture scopes, else all floor plan rooms) + far_margin (m), or outside floor - far_z ~ ceiling + far_z, or horizontally more than far_cam_m from all section cameras (including ones floating where uncaptured rooms are). Sections without a floor plan: remove if horizontally more than far_cam_m from cameras, or outside camera height range ± far_cam_z. |
| `far_margin` | `3.0` |  | 12-05 merge_v4: 1 m removed even backdrops behind walls; only 2,410 floating beyond 3 m |
| `far_z` | `null` |  | Crop by height (m, null = no crop = default). 12-06 J2: removing 82k large backdrop splats 2 m below the floor·3 m above the ceiling left square holes in ceiling·walls. VR is viewed only inside the building, so things above/below only serve as background beyond semi-transparent floors·ceilings |
| `far_cam_m` | `8.0` |  | see `far_z` |
| `far_cam_z` | `null` |  | remove outside camera height range ± this (null = no crop, same reason as far_z above) |
| `far_action` | `keep` |  | Also crop by floor plan room polygons + far_margin / height far_z. 12-05 hole diagnosis (corridor 2): removing large 'backdrop' splats behind walls·floor made semi-transparent surfaces see-through (floor plan scale is a few % off from reality, so a 1 m margin isn't enough). Off = camera distance only (far_cam_m·far_cam_z) What to do with splats judged 'far' above (12-06 J2: they are a background shell made by training = from inside they hide what's behind semi-transparent surfaces): keep (default, A) = leave as-is (cleanest inside VR, floating far away seen from outside) pull (B) = pull toward the nearest camera along the same direction to far_pull_behind (m) outside the floor plan room, shrinking size by the same ratio (looks the same place·size from that camera; without a floor plan, far_pull_m from the camera) drop = remove (old, square holes in ceiling·walls) |
| `far_pull_behind` | `0.5` |  | see `far_action` |
| `far_pull_m` | `4.0` |  | see `far_action` |
| `far_plan` | `true` |  | merge_v4 (off): floaters within 8 m around came back -> on but with wider margins (far_margin 3, far_z 2) |
| `layout_axes` | `auto` | auto / keep / z_up | When the input layout.json is in layout_v4 format (old Unity·Brush layout, "_convention" y-down) (12-05, placement.py): layout_axes: auto = with a floor plan (plan.json) convert y-down -> z-up (floor plan coords: x=X, y=Z, z=-Y), else unchanged (as before) \| z_up = always convert \| keep = never convert layout_to_plan: auto = if the input has no to_plan_4x4·to_plan, estimate horizontal rotation·translation from layout section camera centers with captured rooms (scope.json) -> room centers (2+ rooms; translation only with 1) \| off = don't (if to_plan is given, only that) |
| `layout_to_plan` | `auto` | auto / off | see `layout_axes` |
| `room_hint` | `true` |  | If a section without placement (not floor plan coords·not in layout.json) picks a captured room, roughly place it in that room (placement.room_hint): level (gimbal) + scale from camera height + room center + best of 4 wall-aligned orientations. Seam image alignment refines it afterward |
| `room_hint_cam_height` | `null` |  | camera height used for the room_hint scale, in plan units. None = measured from the plan-coordinate sections (same person, same gimbal height: rooms get the corridor's scale), else register.route_free_camera_height. 12-08: corridor camera at 1.00 plan units vs assumed 1.4 m made every room ~1.4x too big next to the corridor |
| `room_scale_splats` | `true` |  | 12-09: after room_hint, measure camera height above the floor on the trained splats (dense floor) in every section and rescale each room_hint room about its floor so it matches the plan sections (corridor). The sparse-point measurement above takes the lowest floor peak, which floor reflections push down: corridor12 1.209 vs 1.01 on splats, and rooms came out 0.98~1.25 (room3·4 ~20% too big -> rooms overlapped). |
| `write_parts` | `true` |  | also write per-section results to merged/parts/<section>.ply (same cropping·building coords, about 2x disk) |
| `door_icp` | `true` |  | ICP fine alignment near doors. Only horizontal rotation·translation used from the result (once shifted height by 12 cm with little overlap) |
| `seam_image_align` | `true` |  | Seam image alignment (12-04, colmap/seam_register.py): attach seam images of the later section (B) to the earlier section (A) model, for two sections with nearby cameras, via image_registrator, solve a similarity transform and use M_B = M_A S (instead of floor plan transform·wall lines·door ICP; falls back to those if it fails). Synthetic: rough floor plan (scale 1.1·1.5°·15 cm) seam error 65 cm -> 2 cm (wall lines can't fix scale). Needs tools.colmap |
| `seam_image_dist` | `3.0` |  | seam images: horizontal distance to the other section's cameras in the starting layout (m) |
| `seam_image_max` | `40` |  | max seam images per section |
| `seam_image_min` | `6` |  | min B images (inliers) for alignment |
| `seam_image_max_resid` | `0.05` |  | pose residual RMS limit (m). Not used beyond it |
| `seam_image_max_change` | `3.0` |  | seam position change limit vs. starting layout (m). Beyond it, treated as wrongly attached and not used |
| `auto_place` | `true` |  | No floor plan (colmap/auto_place.py): place sections from images alone. Each section is levelled and scaled from camera height (register.route_free_camera_height), then attached to an earlier section by matching images near the ends of both videos. Sections that attach to nothing are put beside the others with a warning |
| `auto_place_images` | `60` |  | images sampled per section (a third at each end of the video) |

## `scale`

Automatic real-world scale (colmap/scale_cue.py, space/plan_scale.py). Only when the floor plan scale is estimated (plan.json source.scale.source is estimated·default): register moves the floor to z = 0, merge fixes the final size from camera height. Measured floor plans (including unrecorded) are unchanged (camera height is recorded for checking only).

| key | default | values | notes |
|---|---|---|---|
| `auto` | `true` |  | fix the final size from camera height when the plan scale is a guess |
| `camera_height_sigma` | `0.12` |  | uncertainty of handheld camera height (path.json camera_height) (m). 1.2~1.6 depending on person·pose |
| `min_floor_points` | `150` |  | not used as a cue if floor peak points are fewer than this |
| `known_length` | `[]` |  | Tape measurements (12-04 N5, colmap/known_length.py). If present, merge size uses only these (first priority, regardless of floor plan source·auto). [{kind: corridor_width\|ceiling_height\|door_height\|points, value_m, section?, where?, model_m?, building_factor?}] |
| `consistency_tol` | `0.02` |  | after merge, warn if ceiling height·corridor width differ between sections by more than this ratio |

## `link`

SfM-level link + whole-building bundle adjustment (stages/link.py, colmap/sfm_link.py). Runs after merge with merge's placement as the start (2+ sections, tools.colmap). 5th scan (5 sections, 7,192 images): found every room placement without manual offsets (a room auto-placed 90 deg wrong included), +0.36 dB held-out PSNR over the hand-tuned layout (3 seeds; +0.49 dB from an SfM-point start). Slow: bundle adjustment ran on the CPU (COLMAP 4.2.1 Windows build, no CUDA Ceres): the whole link took ~8 h for 7,200 images.

| key | default | values | notes |
|---|---|---|---|
| `enabled` | `true` |  | link step on (2+ sections, needs COLMAP) |
| `ref` | `null` |  | reference section (gauge); null = the section touching most others |
| `contact_m` | `2.5` |  | sections touch where their cameras come this close (start placement) |
| `door_radius` | `2.5` |  | cross pairs: images of the already placed side within this of a contact |
| `room_radius` | `4.5` |  | cross pairs: images of the side being placed within this (start may be off) |
| `max_cross_a` | `150` |  | cross pairs: at most this many images of the placed side per contact |
| `max_cross_b` | `250` |  | cross pairs: at most this many images of the side being placed |
| `covis_k` | `12` |  | pairs within a section: each image with its top-k co-visible images |
| `fixed_radius` | `8.0` |  | placed-section images within this of the contacts are kept fixed at first |
| `max_image_size` | `2000` |  | feature extraction image size (px, long side) |
| `min_reg` | `10` |  | a section needs this many inlier images to be placed |
| `broad_fallback` | `true` |  | too few images attach near the contacts -> retry with all-image sample pairs |
| `plan_doors` | `true` |  | plan.json doors as contacts, only between sections whose cameras are in the door's two rooms (12-13: before this check, final_v3's plan rooms were not where the sections were -> every pair got the 4 corridor doors, room3 -46 deg). false: camera contacts only |
| `ba_gpu` | `false` |  | COLMAP 4.2.1 Windows build: Ceres without CUDA, no effect |
| `ba_backend` | `ceres` | caspar / ceres | ceres \| caspar. caspar: GPU bundle adjustment in COLMAP 4.1+ builds made with CASPAR_ENABLED (not the official Windows zip). The docs report 10-100x faster than Ceres CUDA on large problems; not yet measured here. A COLMAP without it, non-PINHOLE cameras or a worse reprojection error fall back to Ceres for that step. Not part of the result: switching does not redo a finished link (`indoorgs run <project> --rerun link` does) |
| `warn_shift_m` | `1.0` |  | warn (report, qa) when a section moved more than this from the start placement |
| `warn_yaw_deg` | `5.0` |  | see `warn_shift_m` |
| `warn_scale` | `0.05` |  | see `warn_shift_m` |
| `min_tracks` | `50` |  | a section needs one contact with this many shared 3D points (qa link gate) |
| `keep_work` | `false` |  | keep per-round alignment models / BA intermediates (5th: 46 GB filled C:) |

## `joint`

Whole-building training (stages/joint.py) after link: every image in building coordinates, initial splats = merge's per-section results (merged/parts) moved by each section's link correction. 5th scan: SfM points alone as the start gave 98.7% semi-transparent splats and a dark smear (r6); starting from the section splats fixed it (joint10b 26.48 vs 26.11 dB held-out, joint10c 29.19 all images). Splat budget follows the GPU (gpu.joint_budget: 32 GB 15M, measured on a 5090 in 26 min; smaller GPUs get less).

| key | default | values | notes |
|---|---|---|---|
| `enabled` | `true` |  | whole-building training on (2+ sections, needs Brush) |
| `layout` | `link` | link / merge | link (link/layout.json, falls back to merge if link is off/failed) \| merge |
| `init` | `parts` | parts / points | parts (merged/parts moved) \| points (link model points; not recommended) |
| `max_splats` | `null` |  | null = GPU budget (gpu.joint_budget). Raised to the initial count if lower (Brush crashes when cap < initial) |
| `iters` | `30000` |  | see `max_splats` |
| `width` | `1920` |  | see `max_splats` |
| `sh` | `2` |  | see `max_splats` |
| `max_init` | `null` |  | initial splats above this: least opaque dropped (Brush dies above 16.77M). null = same as the splat budget |
| `max_opacity_logit` | `15.0` |  | clamp saturated initial opacity (joint7: NaN/inf from logits > 15) |
| `holdout_frac` | `0.0` |  | held-out check (qa): train once more without contiguous trajectory chunks (frac of images) and score them. 0 = off (one final training on all images). Every-8th frames overstate quality (neighbours nearly identical). |
| `holdout_chunks` | `3` |  | see `holdout_frac` |
| `extra_args` | `[]` |  | see `holdout_frac` |
| `exposure` | `false` |  | per-image exposure gains from the joint model's tracks (trainers/prep.py); with the link model the tracks cross sections, so brightness differences between captures are evened out too. Corrected images are written at joint.width (longer side; Brush trains at that size anyway), so the copy is ~1/4 of 4K on disk |
| `exposure_mode` | `luma` |  | luma \| rgb (see train.exposure_mode) |

## `qa`

Quality gates on the final PLY (stages/qa.py). Warnings only; the result is still written.

| key | default | values | notes |
|---|---|---|---|
| `enabled` | `true` |  | write qa.json checks of the final PLY |
| `max_splats` | `15000000` |  | VR budget (warn above) |
| `max_translucent` | `0.92` |  | fraction with opacity < 0.5 (warn above) |
| `door_fog_radius` | `0.6` |  | plan doors: count opacity < 0.5 splats within this of the door centre |
| `min_holdout_psnr` | `null` |  | gate: held-out PSNR (joint.holdout_frac) at least this; null = off |
