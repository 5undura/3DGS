# IndoorGS contract (design stage 0)

English version of [CONTRACT.md](CONTRACT.md) (Korean). Where they differ, the code is right.

This is the contract between the pipeline's parts. As long as every part keeps the **folder layout, file formats and function shapes** written here, modules do not need to know each other's code. If something has to change, edit this document first and tell every contributor. For the overall picture, see [README.md](README.md) and [docs/TECH_REPORT_EN.md](docs/TECH_REPORT_EN.md).

## 1. Code location

The `experiments/` and `tools/` paths cited here are research notes, not in the public repo.

```
indoorgs/                      package root (the repository root in the public copy)
  pyproject.toml
  CONTRACT.md                  this document
  src/indoorgs/
    config.py                  read and check project.yaml          (shared)
    project.py                 project and section paths            (shared)
    schemas.py                 plan.json · path.json · priors.json · diagnose.json formats  (shared)
    pathing.py                 route -> per-frame position (implemented)    (B)
    scope.py                   section capture scope (scope.json · project.yaml rooms, auto = rooms the cameras are in)  (shared)
    realign.py                 re-align just this section (pairs checked via the register done marker, from the second pass on, GUI)  (D)
    stages/base.py             Stage spec, run order            (shared)
    stages/extract.py          (A)    stages/register.py    (A)    stages/diagnose.py   (A)
    stages/prior.py            (B)    stages/train.py       (A)
    stages/fill.py             (C)    stages/merge.py       (C)    stages/report.py     (D)
    colmap/external_poses.py   read external poses (LingBot-Map 2.0 output, poses.json)   colmap/pose_compare.py  compare pose sources (A, for experiments)
    colmap/excursion.py        find out-and-back pose stretches, fix external poses (A, register external·recover·diagnose)
    colmap/seam_register.py    merge seam image alignment (C, merge.seam_image_align)
    colmap/period_repair.py    move back a block registered one period off (A, register.period_repair, off by default)
    lingbot.py                 find, check and build run commands for LingBot-Map 2.0 (A, poses stage·check·init·GUI)   stages/poses.py  (A)
    depth_cues.py              LingBot depth -> model-coordinate points, floor/ceiling planes, depth seed points (A, register depth_step·walls depth_seed)
    colmap/import_model.py     import an older registration (sections[].import_model -> data/, register mode import)
    placement.py               layout_v4 y-down -> z-up, old building -> floor plan (centers of the captured rooms), room-hint placement (merge)
    coverage.py                coverage map: per surface cell, images and view cells that saw it; new coverage from extra images (A)
    trainers/base.py, brush.py, lichtfeld.py                 (A)
    space/                     box editing, floor plan import          (B, new)
    gui/                       local web UI                      (D, new)
    cli.py                     indoorgs init / status / run     (A)
  tests/
  examples/demo/               format examples (no video)
```

Owners in parentheses: **A core·CLI, B space tools, C fill·merge, D GUI**. Before changing a shared file, edit this document first.

## 2. Project folder (user data)

```
<project>/
  project.yaml
  floorplan/plan.json          space (rooms, doors). Without it, space features are off
  floorplan/plan.png           floor plan image (optional)
  sections/<name>/
    path.json                  route (optional. Not needed when importing an older registration or with mode external = run without a route)
    manual_offset.json         manual position (optional, GUI "adjust position", merge applies it before auto alignment)
    scope.json                 capture scope (optional, written by the GUI): the rooms this video covered
    frames/  frames/done.json  extract
    colmap/priors.json         prior
    colmap/db.db  colmap/sparse/<n>/   register
    colmap/sparse_pass1/ db_verified.db sparse_aligned/0   register (with position constraints + pair_verify: pass 1, DB copy with pairs removed, model fitted to the constraints)
    colmap/sparse_floor/0      register (when the floor plan scale is estimated: the fitted model with its floor at z = 0)
    colmap/db_refine.db refine/ sparse_refined/0   register (revisit correction: DB copy with re-selected pairs, iteration intermediates, corrected model)
    colmap/db_recover.db recover/ sparse_recovered/0   register (neighbor-frame re-registration: DB copy with target pairs reduced to neighbors·nearby places, in·r<k>_reg·r<k>_acc·r<k>_tri·ba, result model)
    colmap/sparse_period_fix/{init,0}   register (register.period_repair: init with moved-back poses and no points, point_triangulator result. Redone every time)
    colmap/external_pairs.txt db_external.db external/   register (mode external: external-pose pair candidates, DB copy with cleaned pairs, init·tri·kept·ba*·external.json)
    external/                  (optional, user) default location of external poses for mode external (LingBot-Map 2.0 output folder or poses.json). If present, the poses stage does not run
    external/lingbot/          poses (output of the automatic LingBot run when mode external and neither of the above exists, done marker indoorgs_poses.json. A rerun moves it to lingbot_prev_<time>, an interrupted one to lingbot_failed_<time>)
    external/lingbot/indoorgs_depth.npz   poses (register.lingbot_depth: every k-th frame's depth·confidence, float16 downsampled)
    colmap/depth_points.npz depth_planes.json   register (register.lingbot_depth: depth points in model coordinates, floor·ceiling = register.json depth_planes)
    data/images  data/sparse/0         register (undistorted images, training input)
    diagnose.json  data_clean/         diagnose
    walls/planes.json  data_seed/      walls (floor plan coordinates only: refit planes + plant seed points)
    train/<trainer>_<preset>/splat.ply  eval.json  stats.json   train
    train/<trainer>_<preset>/splat_walls.ply  walls.json      snap (snap to walls, original splat.ply untouched)
    train/<trainer>_<preset>/splat_clean.ply  clean.json  removed_clean.ply   cleanup (post-training cleanup, all sections)
    train/<trainer>_<preset>/splat_repaired.ply  repair.json  repair (surface filling)
    fill/holes_backdrop.ply            fill
    train/<trainer>_<preset>/finetune/splat_ft.ply  finetune.json  eval.json  stats.json  train_log.txt   finetune (short retraining after post-processing, Brush)
  merged/building.ply  merged/layout.json   merge
  merged/seam_work/<B>__<A>/   merge seam image alignment scratch (img_a·img_b·img_all image links, db.db, pairs.txt, init·tri·reg<k>·ba<k>, colmap.log, result.json)
  report.html                               report
  logs/<section>_<stage>.log
```

- English paths are recommended. Non-ASCII (e.g. Korean) paths have failed silently in OpenCV `imwrite`/`imread` and COLMAP. Read and write images with `cv2.imdecode`/`imencode`.
- Originals (video, earlier stage results) are never deleted or overwritten. A rerun makes a new folder such as `train/brush_default_2`.
  - Stages rerun only through `indoorgs run <proj> --rerun <stage>` (`run_all(rerun=)`). train makes a new folder `_2`, `_3`… if the latest one finished;
    other stages move the previous result (`Stage.prev_targets`) to `<name>_prev_<time>` and then run again.
  - fill·finetune·merge·report use `SectionPaths.latest_train_run(trainer, preset)` = the highest-numbered folder that has splat.ply.
  - Cancel: `run_all(cancel=threading.Event)` stops between stages and ends the external program `runner.run` is running (GUI `POST /api/run/cancel`).
  - Re-aligning just this section and manual position: section 4 "Manual fixes", section 3 "merge manual position".
  - Check before building: GUI `GET /api/run/plan?section=&until=` = `gui.workspace.run_plan` -> `{"sections": [{"section", "stages": [{"stage", "label",
    "again", "minutes": [lo, hi]}], "minutes", "text"}], "minutes", "long", "text"}`. Stages = the todo of `stages.base.status`; `again` = that stage has a log
    (`logs/<section>_<stage>.log`) but did not finish = starts over from scratch (registration does not resume). Times are rough `STAGE_MINUTES` values. The build button starts after a confirm with this text.
  - `runner.run(timeout=seconds)`: even if output keeps coming, once the time is up the process and its children are ended with code -9 (POSIX new process group → killpg, Windows `taskkill /T /F`). Cancel works the same way.
- A failed stage's output folder is moved aside to `<name>_failed_<time>`.

## 3. Coordinates

- Units are meters. With a space, **floor plan coordinates**: x right, y up (floor plan seen from above), z up, floor z = 0.
- Without a space, COLMAP and trainer coordinates are each their own. merge writes a 4x4 transform per section to `merged/layout.json`.
- merge seam alignment (`seams.py`, floor-plan-coordinate sections, in section order, after plan_align): `merge.level_floor` (on by default) splat floor plane -> horizontal plane at
  the floor plan floor_z there (tilt ≤ 3 degrees, height ≤ 0.3 m, otherwise skipped), `merge.seam_align` (on by default) dominant wall direction -> nearest floor plan wall direction (≤ `seam_max_yaw`, default 2 degrees),
  from the second section on, horizontal shift by cross-correlating 2 cm occupancy images of wall slices (floor + 0.4–1.9 m) overlapping earlier sections (≤ `seam_max_shift`, default 0.5 m, per wall-direction axis only when the peak is
  distinct, peaks at the search edge are not trusted, skipped if the rotation exceeded its limit). The door ICP after that (`merge.door_icp`) uses **only horizontal rotation and horizontal shift** from its result.
  `layout.json sections.<section>`: `level` `{"applied", "cells", "tilt_deg", "dz_m", "rms_m", "one_line", "reason"}`, `seam` `{"yaw": {"applied", "wall_deg",
  "plan_deg", "yaw_deg", "pivot", "reason"}, "shift": {"applied", "shift_m", "shift_uv", "ratio_uv", "used_uv", "at_limit_uv", "near_5cm", "reason"}}`,
  `seam_correction_4x4`, for ICP `icp_planar`, `icp_dropped_z_m`. source gets `+seam`·`+icp`.
- Legacy layout input (`placement.py`): if the user-supplied `merged/layout.json` is in layout_v4 format (per-section matrices + `section_keys`),
  the matrix = model -> old building coordinates (Brush y-down, floor y = 0, up = -y, 1 = 1 m, `_convention` or top-level `up_axis` "-y"|"y"|"z").
  With `merge.layout_axes` auto (only with a floor plan) or z_up, AX = [x=X, y=Z, z=-Y] (determinant +1) is applied first, and old building -> floor plan G is taken from
  top-level `to_plan_4x4` or `to_plan: {yaw_deg, shift: [x, y(, z)], scale}`; if neither exists and `merge.layout_to_plan: auto`, then for each layout section with captured rooms (scope.json·project.yaml
  rooms, manual only) the mean camera center (moved by AX M_v4) -> room floor area centroid gives a 2D rotation and shift (2 or more rooms; with 1, shift only;
  scale 1; with 3 or more, drop the one with residual > max(2.5 x median, 1 m) and refit; height = mean of the rooms' floor_z). Start placement M = G AX M_v4.
  `layout.json layout_input`: `{"format", "up_axis", "axes_mode", "axes_applied", "axes_note"?, "to_plan": {"how": given|rooms|rooms_shift_only|none,
  "applied", "n", "yaw_deg", "scale", "shift", "resid_m": {section: m}, "dropped", "rms_m", "matrix_4x4", "reason"?}}`. Projects without a floor plan stay as before (y-down) with auto.
  Seam image alignment then refines by attaching to an earlier section (corridor etc.) (if within 3 m·20° of the start placement). Section order in project.yaml = corridor first.
  In the layout.json merge writes (IndoorGS format), sections whose source is layout.json keep `input_matrix_4x4` (start placement before manual position and auto alignment), and the next merge
  reads that as its start placement (manual position is not applied twice; if absent, matrix_4x4 as before). If `matrix_4x4` differs from what merge wrote there (`written_sha1.matrix`), the edited `matrix_4x4` is the start placement instead (the real-scale factor taken out) and `input_matrix_4x4` is ignored.
  What is read back (12-20): entries with `"source": "manual"…` (placed by hand, written back as `manual`), entries without `source` (user-written), layout_v4 tables and older merges' `layout.json…` entries. Entries whose source starts with `auto_`, `room_hint`, `floorplan` or `single` are always recomputed (registration, walls frame or scale may have changed), also when other sections are placed by hand (before 12-20 one manual entry froze every entry as `layout.json`).
  merge also writes per entry (all optional when read): `model_identity` (`walls.model_identity` of the section's data_clean, else data, sparse/0), `written_sha1` `{"entry", "matrix"}` (hash of source, pin, matrix_4x4, input_matrix_4x4 / of matrix_4x4, numbers rounded to 1e-6) and, for hand placements, `pinned` (true unless the entry has `"pin": false`).
  An entry whose `model_identity` differs from the current model: a `layout.json…`/user entry is dropped and placed again automatically (note); a `manual` one fails merge until the user checks it (any edit of the entry, e.g. `source` set back to `manual`, or deleting its `model_identity`). Entries without them (older merges) are read as before.
  An entry edited since merge wrote it (`written_sha1.entry` differs) makes merge not done (`Merge._inputs_changed` "merged/layout.json edited by hand"), so merge, link and joint rerun on the next run.
  Pinned (hand-placed) sections: no seam image alignment (`seam_image_align.reason` "placed by hand"), link keeps them at the start placement (`sfm_link.SectionInput.pinned`, init_align `pinned`, link.json `sections.<s>.pinned`, their images in `link/building` put at the start poses); still references for the other sections. `"pin": false` = refined like any layout.json entry.
- Room-hint placement (`merge.room_hint` on by default, `placement.room_hint`): when a section that is not in floor plan coordinates and not in layout.json either has captured rooms chosen (manual),
  gimbal leveling (`pair_verify.level_rotation`) -> scale from camera height (`scale_cue.measure_floor`, `register.route_free_camera_height` 1.4 m), floor = room floor_z
  -> the horizontal dominant direction of wall-band points (floor + 0.4–1.9 m) (1°·0.1° histogram peakedness) aligned to the direction of the room's longest edge; for each of 4 directions, start with the camera mean = room center,
  refine with shift only, points -> room wall segments -> score = fraction of points within 0.15 m of a wall - fraction of cameras outside the room + 0.15 x exp(-m to the door) (mean of the first and last 5% of the video's cameras near the room door).
  If it cannot be measured, 1 unit = 1 m. `layout.json sections.<section>`: source `room_hint`, `room_hint` `{"applied", "rooms", "level", "scale_from", "scale", "wall_points",
  "model_wall_deg", "room_edge_deg", "yaw_deg", "fit", "cameras_outside", "ambiguous" (second-best score within 0.05), "candidates": [{yaw_deg, fit, cameras_outside,
  door_bonus, score, shift}], "register_mode"}`. Then seam image alignment. With no captured rooms, it fails with "section without placement" as before.
  If scope.json is newer than building.ply, merge is not done (same as manual position).
- Automatic placement without a floor plan (`merge.auto_place` on by default, `colmap/auto_place.py`): if there is no plan.json, for each section not read from layout.json (12-20: also next to hand-placed ones, which are then references to attach to, `auto_place.place(placed=, anchor=)`; only the project's first section gets its own `auto_frame`, the frame hand placements were made in):
  leveling (`pair_verify.level_rotation`) + camera-height scale (`scale_cue.measure_floor`, `register.route_free_camera_height`; if the floor is not visible, roughly from consecutive camera
  spacing = 0.08 m) + floor z = 0 + camera median x = y = 0 (`section_frame`). If walls.detect `planes.json` built from the same model has a `frame`, that is used (`auto_place.walls_frame`: scale refit to the detected floor plane; previously 14–17% too small). Applied even with a single section (source `auto_frame`, `single` if there is no model).
  From the second section on, in project.yaml order, attach to already placed sections (most recent first) with seam image alignment in "ends" mode (`seam_register.Opts(select="ends")`: does not trust the start placement,
  a third each from the first and last 15% of each video + evenly spread, `merge.auto_place_images` images, all A x B pairs, no comparison with the start placement, camera spread floor 0.25 m) -> M = M_ref S
  (source `auto_images`; this section skips the later seam image alignment). If it attaches nowhere, it is placed beside another section (2 m apart in x) with source `auto_beside` + `warning`
  (layout.json notes, report). Working folder `merged/auto_place/<B>__<A>/`. `layout.json sections.<section>`: `frame` `{"images", "scale_from", "scale",
  "cam_height_model"?}`, `ref`, `seam` (align_pair record), `tried`.
  Fixing an `auto_beside` section by hand without a plan (the GUI "Adjust position in the building" needs a plan): in `merged/layout.json` change that section's `matrix_4x4`
  (section -> building, 4x4, z up; the last column is the x, y, z shift; an edited matrix_4x4 wins over `input_matrix_4x4`), set `"source": "manual"`, then
  `indoorgs run <project>` (12-20: merge sees the edit; `--rerun merge` also works; link and later stages rerun after it). The section is kept exactly there (not refined by seam images or link): place it accurately, or add `"pin": false` to let seam image alignment refine a rough placement (within 3 m·20°).
  Sections without a placement fail with the cause and the fix (`merge.unplaced_reason`); a failed merge puts the previous building.ply back (`base.restore_prev`).
- merge manual position (GUI "Adjust position in the building", shown only with a floor plan): `sections/<section>/manual_offset.json` `{"version": 1, "dx", "dy", "yaw_deg", "pivot": [x, y]}`
  (floor plan coordinates, the GUI writes it rounded to 0.1 m·1°), if present, applies x' = R(yaw)(x - pivot) + pivot + (dx, dy) **after** the section transform (plan_align·layout.json) and **before**
  floor leveling and seam alignment (`merge.manual_matrix`). Not applied if all are 0. `layout.json sections.<section>.manual`, source gets `+manual`.
  If manual_offset.json is newer than building.ply, merge is not done (`Merge.is_done`); on rerun the previous building.ply becomes `building_prev_<time>.ply`.
- merge seam image alignment (`merge.seam_image_align` on by default, `colmap/seam_register.py`, needs `tools.colmap`): in the **start placement** with manual position applied,
  a later section B whose cameras are within `seam_image_dist` (3 m) of an earlier section (or both near the same floor plan door) is aligned to up to two earlier sections A, starting with the one with the most nearby cameras:
  seam images (one per 25 cm x 8-direction cell, up to `seam_image_max` 40 per section) are copied to `merged/seam_work/<B>__<A>/` → per section `feature_extractor`
  (`--ImageReader.single_camera 1`, camera values edited in the DB to the section model's values + prior_focal_length 1) → `matches_importer` (A x B, A x A, B x B) →
  model with A poses fixed → `point_triangulator` → `image_registrator` (up to 3 times, triangulating with the attached B) → `bundle_adjuster`·`point_triangulator`·`bundle_adjuster`
  (intrinsics fixed) → from the adjusted model, a similarity transform to the original A-side and B-side poses each → S = T_A T_B^-1 (B model → A model). Only when B-side inliers ≥ `seam_image_min` (6) and ratio ≥ 0.5,
  pose residual RMS on both sides ≤ `seam_image_max_resid` (5 cm), camera spread ≥ 0.5 m, and the seam differs from the start placement by ≤ `seam_image_max_change` (3 m)·20 degrees·scale 1.4x,
  **M_B = M_A S** (joined to A's final placement). If it works, B skips plan_align·floor leveling·wall direction·seam shift·door ICP (`seam.skipped`, reason in `icp`).
  Otherwise the older method. With the same input (both models' images.bin, chosen images, settings), `seam_work/<B>__<A>/result.json` is reused. Section outputs are read only.
  `layout.json sections.<B>.seam_image_align`: `{"applied", "ref", "how", "images_a", "images_b", "pairs", "points_a", "registered_rounds", "registered_b",
  "inliers", "inlier_frac", "resid_cm": {"rms", "median", "max"}, "resid_deg", "spread_m", "a_side", "b_side", "direct", "scale_b_to_a", "outliers",
  "b_to_a_4x4", "vs_start": {"shift_m", "dz_m", "rot_deg", "yaw_deg", "scale_ratio"}, "seconds", "cached", "reason", "tried"}`. source gets `+seamimg`.
- merge split (`merge.split` = `trajectory` default | `off`, two or more sections): after applying placements, each splat keeps only the section whose registered camera centers (data_clean, else data)
  are horizontally nearest. If within `split_band` (0.5 m) of the nearest section's distance, the section with more views of that spot (horizontal 4 m, field of view ±45 degrees, one per 25 cm x 45 degree cell)
  wins; on a tie, the nearer one. `split_bias` `{section: m}` is added to that section's distance. Sections without a registered model keep everything and never own splats.
  `layout.json sections.<section>.split`: `{"applied", "kept", "dropped", "cameras", "bias_m", "band_m", "seam_points", "seam_by_views"}`, `count` = number kept.
- merge room crop (older method, `merge.crop_to_scope` **off by default**·`crop_margin` 0.3·`crop_door` 1.0, only with two or more floor-plan-coordinate sections): after applying the section transform,
  splats outside the capture-scope rooms (manual > walls/planes.json auto rooms > cameras) floor + margin are removed; within door width/2 + crop_door horizontally of scope room door centers they are kept; height is not checked.
  If on, split runs after the crop. `layout.json sections.<section>.crop`: `{"applied", "rooms", "rooms_source", "doors_kept", "margin_m", "door_m", "kept", "dropped"}`, one line in `notes`.
- True scale (`merge.scale_correction`): if plan.json `source.scale` is estimated and `scale.auto`, per section `register.json scale_cue.cue.k` x section transform scale
  (plan_align·ICP) = plan/real is combined with the floor plan estimate prior (`rel_sigma`) by log inverse-variance weighting (`colmap/scale_cue.combine`, the prior is dropped if it disagrees by more than 2.5σ), and
  all section transforms are pre-multiplied by `factor` = 1/k about the origin (after the crop, floor z = 0 kept). `layout.json scale`: `{"applied", "factor", "k", "rel_sigma",
  "prior_dropped", "used", "k_cues", "plan_scale", "sections": {<section>: {"used", "k_model", "section_scale", "k_plan", ...}}, "message", "reason", "warn"}`.
  With a measured floor plan, `applied: false`; `warn` if camera height differs by more than 15%.
- Tape measurements (`scale.known_length`, `colmap/known_length.py`): if present, applied **first**, and scale comes from it alone regardless of floor plan source or `scale.auto`.
  Per item, reconstructed length before correction (corridor width = the pair of fitted walls facing each other across that spot, ceiling height = fitted floor-ceiling planes; planes are planes.json
  source `fit`·`fit_scaled` x section placement; `points`·`model_m` = value measured in building.ply / `building_factor`) / measured = k_i, k = exp(mean log k_i).
  `layout.json scale`: `{"applied": true, "source": "known_length", "factor", "k", "message", "known_length": {"items": [{item + "model_m", "how",
  "k", "after_m", "resid_m", "resid_pct", "error"?, "warn"?}], "used", "max_resid_pct"}}`. If none can be measured, the older method + `known_warn`.
- Scale consistency between sections (always): from the planes fitted in the final placement, ceiling height per section, and corridor width for sections whose name contains `corr` or `복도` (Korean "corridor") or starts with `hall` (at the camera median spot).
  `layout.json scale.consistency`: `{"ceiling_height": {section: m}, "corridor_width": {..}, "spread_pct", "tol_pct", "warn" | null, "message"?}`.
  `warn` if largest / smallest - 1 > `scale.consistency_tol` (0.02) (red text in notes and the report).

## 4. File formats

All JSON is UTF-8, with `"version": 1` at the top level.

### project.yaml

See [`examples/demo/project.yaml`](examples/demo/project.yaml). The dataclasses in `config.py` are authoritative for fields and defaults.
Multi-section project example: [`examples/first_run/project.yaml`](examples/first_run/project.yaml).
`scale: {auto: true, camera_height_sigma: 0.12, min_floor_points: 150}`: when the floor plan size is a guess, the final size is corrected from the video (camera height).
`scale.known_length: []` (tape measurements `{kind: corridor_width|ceiling_height|door_height|points, value_m, section?, where?, model_m?,
building_factor?}`; empty = unchanged behaviour), `scale.consistency_tol: 0.02`, `train.eval_list: null` (`"auto"` | list of names | list file),
`walls.vr_seethrough: true`, `walls.vr_band: 0.05`.
`train.exposure: false`, `train.sor: false` (`sor_k: 5`, `sor_beta: 1.3`), `train.flat_seed: true` (`flat_seed_opacity: null` = 0.9 on plan planes / 0.6 on detected planes),
`joint.exposure: false`. `walls.detect: "auto"` (`"auto"` = sections without a floor plan or not in plan coordinates find walls, floor and ceiling in the model
(`walls/detect.py`) and get planes.json, data_seed and see-through % like plan sections; snap, repair and fill walls stay plan-only; `"off"` = no planes without a floor plan). If any of these is on, training reads `sections/<s>/data_prep/` (images + sparse/0 + optional init.ply + `prep.json`
`{version, source, options, source_model, resized?: {camera id: [w, h]}, exposure?: {applied, mode, observations, points, images, corrected, clipped, stops, gains},
sor?: {k, beta, tracked, removed}, flat_seed?: {points, seeds, spacing, thin, opacity}}`), and stats.json gets `prep` (summary without gains).
joint.exposure: `joint/data_raw` → `joint/data` (same prep.json, long side reduced to joint.width: cameras and 2D points scaled by the same ratio), joint.json `prep`.
`train.exposure_mode` / `joint.exposure_mode`: `luma` (default, one gain per image) | `rgb` (per channel). prep.json version 2.
`register` (fixes for real corridor videos): `verify_unknown: loose`, `verify_loose_gap: 12`, `verify_unknown_max_m: 0`, `refine_revisits: true`, `refine_max_offset_m: 0.6`,
`refine_epi_keep_px: 8`, `refine_schedule: [80, 40, 20, 10, 4]`, `fold_retries: null` (auto; older versions used 2), `fold_far_sigma: 3`.
`diagnose: {revisit_check: true, revisit_min_gap: 30, revisit_warn_px: 5, revisit_warn_m: 0.08}` (`DiagnoseCfg`).
Neighbor-frame re-registration (on a real corridor, raised training images from about 820 to 1,100): `register.recover_neighbors: true`, `recover_max_gap: 12`,
`recover_extrap: 3`, `recover_pos_tol_m: 0.3`, `recover_rot_tol_deg: 10`, `recover_window: 10`, `recover_near_m: 1.5`, `recover_rounds: 2`;
`diagnose.exclude_by_position: auto` (drop by route/plan distance only when register judged the model folded; true = always drop = old behaviour, false = never); **`train.eval_split` defaults to false** (formerly true. Final training uses all images;
set true only to measure PSNR).
Automatic LingBot run (`stages/poses.py`, `lingbot.py`): `tools.lingbot_python`, `lingbot_repo`, `lingbot_checkpoint` (weights folder or model_weights.pt), `lingbot_config` (default: config.json next to the weights),
`register.lingbot_compile: null` (auto: off on Windows = `--no-compile`), `lingbot_args: []`, `lingbot_timeout_min: 180`. **The default `register.mode` stays `two_pass`** (CC BY-NC; validation pending).
LingBot depth (`depth_cues.py`, all off by default): `register.lingbot_depth: false`, `lingbot_depth_stride: 4`, `depth_conf_q: 0.5` (per-frame confidence quantile),
`depth_px_step: 4`, `depth_max_dist: 8.0`; `walls.depth_seed: false`, `depth_seed_cell: 0.10`, `depth_seed_min_sfm: 2`, `depth_seed_max_frac: 0.2`,
`depth_seed_plane_tol: 0.04`, `depth_seed_min_frames: 2`.
Running without a route: `sections[].import_model` (an existing registration folder; with it, video may be empty; `{section}` substitution, relative paths are relative to the project),
`register.route_free_camera_height: 1.4`, `merge.layout_axes: auto` (auto|z_up|keep), `merge.layout_to_plan: auto` (auto|off), `merge.room_hint: true`.

### poses: sections/<s>/external/lingbot/ (written by poses, read by register)
Runs only when `register.mode: external`, `register.external_poses` is empty, and `sections/<s>/external/` has no `manifest.json` or `poses.json`.
`<lingbot_python> <repo>/infer.py --checkpoint <weights> --config <config.json> --images frames/ --output external/lingbot --no-depth [--no-compile] [lingbot_args]`
(with `register.lingbot_depth`, `--no-depth` is dropped (LingBot `--depth` is on by default, BooleanOptionalAction); afterwards, every `lingbot_depth_stride`-th frame (0, k, 2k, …, last) of depth [N,h,w,1] and
depth_conf [N,h,w] is condensed as float16 into `indoorgs_depth.npz` `{names, depth (M,h,w), conf (M,h,w), input_wh, image_wh, info (json: stride, order, depth_wh)}`.
The original npz is kept; failure only warns. If `settings.no_depth` changes, it only notifies.)
(cwd = repo, runner.run: `lingbot_timeout_min`, `logs/<s>_poses_lingbot.log`, cancel also ends child processes). On Windows, or when that python cannot load the real flashinfer,
`experiments/lingbot/flashinfer_shim` is prepended to `PYTHONPATH`. Inference downloads nothing (truststore only for install and weight download).
Output is LingBot's own format (`manifest.json` + npz, `colmap/external_poses.py`). When done it is read back, input order = image name order (natural order of f_<index>_…) is checked, then the completion marker is written:
`indoorgs_poses.json`: `{version, source: "lingbot", frames, frames_fp (sha1 of name:size), settings {weights, config, compile, args, no_depth}, poses, input_wh, seconds, license, adopted?}`.
Skipped when finished; if images or settings changed it only notifies (`--rerun poses`). A leftover folder without a marker is adopted as-is if complete and names match (adopted), else moved to `_failed_`.
Default external pose path for register = `sections/<s>/external` (placed manually), else this folder.

### frames/done.json (written by extract)

```json
{"version": 1, "video": "capture/5.MP4", "fps": 23.976, "total_frames": 6488,
 "count": 1540, "args": {"min_diff": 4, "sharp_ratio": 0.8}}
```

Frame file name: `f_<5-digit index>_<6-digit source frame number>.jpg`. Time (s) = source frame number / fps.

Image folder (`sections[].images`; using it together with video is a config error): jpg/jpeg/png in file name order are read with EXIF orientation and saved again as jpg
(`f_<index>_<6-digit image number>.jpg`); images whose size differs from the most common size, and unreadable images, are left out; beyond max_frames, images are picked evenly in name order.
`{"version": 1, "source": "images", "folder", "fps": 1.0, "total_frames": <usable image count>, "count", "size": [w, h],
"left_out": {"unreadable", "other_size"}, "names": [...], "args": {"max_frames"}}`. Relative paths in `video` and `images` are relative to the project folder.

Frame limit (`extract.max_frames`, default 1100, 0 = no limit = the example above): the video is read twice (1st pass: candidates and inter-frame motion only; 2nd pass: saves only the chosen frames, indices continuous).
Along with `args.max_frames`, `"candidates"` (candidate count), `"forced_candidates"`, `"forced"` (forced frames kept) and `"thin"` are added:
`{"method": "time_motion_bins", "applied", "budget", "candidates", "kept", "forced_candidates", "forced_kept", "bins", "time_weight",
"gap_limit_s", "max_gap_s", "cand_max_gap_s", "filled", "removed", "over_budget", "motion", "read_seconds"}` (with `applied: false`, only the first five and `forced_kept`).
A changed max_frames applies only with `--rerun extract` (previous frames go to `frames_prev_<time>`). If a finished extraction has more frames than max_frames, the log only notes it.

### floorplan/plan.json (written by B)

```json
{"version": 1, "units": "m",
 "rooms": [
   {"id": "corridor1", "name": "Corridor 1", "box": {"center": [0, 0], "size": [30, 2.4], "yaw_deg": 0}, "floor_z": 0, "ceiling_z": 2.7},
   {"id": "r101", "floor": [[-1.2, 2], [-1.2, 9], [-6, 9], [-6, 2]], "floor_z": 0, "ceiling_z": 2.6}],
 "doors": [{"id": "r101_s", "rooms": ["corridor1", "r101"], "center": [-1.2, 3.97], "width": 1.0, "height": 2.1}],
 "source": {"kind": "boxes"}}
```

- A room has either `box` (center, size, rotation) or `floor` (floor polygon, counter-clockwise). On read, `floor` is computed from `box`, and the box is kept in `Room.box` so it is saved back as `box`.
- `source.kind`: `boxes` | `dxf` | `svg` | `image`. For an image, `px_per_m`, the four perspective-correction points (`corners`) and `size_m` are also stored.
- `source.scale` (optional): whether the plan size was measured. `{"source": "measured" | "estimated" | "default", "basis", "rel_sigma", ...}`.
  If an image is given no real size or px/m, `space/plan_scale.py` estimates it from door and corridor widths (`estimated`, `basis` `doors`/`corridors`, `rel_sigma`,
  `range` (scale ±2σ: the true size is lo~hi times the estimate), `n_doors`, `n_corridors`, `iters`, with four points also `aspect` `focal`|`sides`); if nothing is found, `default`. `size_m` and `px_per_m` are then estimates.
  **Absent = treated as measured** (older plans, boxes, DXF, unchanged). If estimated, register moves the floor to z = 0 and merge corrects the final size from camera height (see register.json `scale_cue` and layout.json `scale` below).
- `source.image_align` (optional): alignment of the plan background (`plan.png`) `{"px_per_m": 50, "origin_px": [x, y], "flip_y": true}`. `origin_px` is the image pixel where plan (0, 0) lies; with `flip_y`, image y down = plan y up. Read and written by the GUI. The imported original plan is kept in `floorplan/source/`.
- Edit/import API: `indoorgs.space` (`SpaceModel`, `import_dxf/svg/image`).

### sections/<name>/path.json (written by B)

```json
{"version": 1, "camera_height": 1.4, "sigma_xy": 0.5, "sigma_z": 0.3,
 "stroke": [[0, 0], [10, 0], [10, 5]],
 "anchors": [{"t": 0.0, "point": [0, 0]}, {"t": 42.5, "point": [10, 0]}, {"t": 60.0, "s": 15.0}]}
```

- `stroke`: the line drawn with the brush (in walking order). Absent = straight lines joining the anchors.
- `anchors`: fixed points. `point` (plan coordinates) snaps to the nearest place on the line; `s` is distance (m) from the line start. `t` is video time (s).
  If both are given, `point` is used and one line goes to the prior warnings (`priors_warnings.json`) (older versions raised an error). If neither (or null), error.
- Between anchors, constant speed along the line. Before the first and after the last anchor, the camera is taken as standing still. A stop = two anchors at the same position.

### sections/<name>/scope.json (written by the GUI, optional)

```json
{"version": 1, "rooms": ["corridor1"]}
```

- plan.json room ids that this section's video covers. Empty list / no file = automatic (rooms containing cameras, `walls/planes.rooms_for_cameras`).
- Can also be set with `project.yaml` `sections[].rooms`. If both are set and differ, error (`scope.ScopeError`); there is no override rule.
- Ids not in the plan are warned about and dropped; if none remain, error. Reading and resolution: `indoorgs.scope` (`manual_rooms`, `resolve`).
- GUI `GET/PUT /api/sections/{name}/scope`. Used by: walls (rooms to build planes for), merge (room cropping, only with `merge.crop_to_scope`).

### Manual fixes (GUI, `gui/workspace.fix_items`, `realign.py`)

- When a `GET /api/notices` item has `fix`, a bar appears at the bottom of the screen: `{"kind": "fold"|"revisit", "section", "range": "#a~#b", "first", "last", "t0", "t1",
  "path_changed"}` (fold = first 3 of `fold.segments` of the chosen pass-2 attempt in register.json, when the chosen attempt is folded / the top-level `fold` if present.
  revisit = first 2 `blocks[].b` when diagnose.json `revisit.warn`, `other` = a). Time t = source number in the frame name / done.json fps
  (names `from`/`to`; if absent, looked up by number in frames/). `path_changed` = path.json is newer than register.json.
  `{"kind": "seam", "section", "reason"}` = layout.json `seam.shift` could not be done (excluding within 2 cm; not shown once manual_offset.json has been saved after it).
- Re-align this section only (`realign.run`, `POST /api/run/realign {section}`, check with `GET /api/run/plan?section=&realign=1` = run_plan shape + `ok`, `reason`, `realign`):
  only when register.json mode is pair_verify (verification not skipped), `matching/pass1/candidates.done`, `db.db` and `sparse_pass1` exist, the prior was applied, and path.json is newer than priors.json.
  run_all(section, until=prior, rerun=prior) → new priors written to db.db `pose_priors` → `pass1.done` = new priors fingerprint (pass-1 result and candidate pairs stay those of the old route)
  → `verify/mapper/refine/recover.done` removed, `data` → `data_prev_<time>` → run_all(section, rerun=diagnose) (register from pair verification and pass 2, later stages rerun)
  → if all other sections are finished, run_all(rerun=merge). register.py is not changed (only completion markers are written). Rough time `realign.REGISTER_MINUTES` 60~240 min.

### colmap/priors_warnings.json (written by prior, read by GUI and report)

```json
{"version": 1, "warnings": ["..."], "outside_frames": ["f_..."], "outside_segments": [{"s0": 3.1, "s1": 4.0, "start": [x, y], "end": [x, y], "length": 0.9}], "video_duration": 120.0}
```

### colmap/priors.json (written by prior, read by register)

```json
{"version": 1, "coordinate_system": "CARTESIAN",
 "frames": [{"image": "f_00001_000000.jpg", "t": 0.0, "xyz": [0, 0, 1.4], "sigma": [0.5, 0.5, 0.3]}]}
```

register puts this into the COLMAP DB `pose_priors` table and runs `pose_prior_mapper`. The table schema and option names are checked with `-h` on the installed COLMAP and noted in the comment at the top of `stages/register.py`.

With `register.pair_verify` (on by default), registration runs twice (`colmap/pair_verify.py`):
sequential (`seq_overlap` neighbors, `quadratic_overlap 0`, no loop detection) → `pose_prior_mapper` → `colmap/sparse_pass1`
→ candidate pairs added to the same `db.db` (`spatial_matcher` `verify_max_distance` 12 m, `verify_max_neighbors` 300, `ignore_z 1`; with `matcher: exhaustive`, exhaustive;
with `register.candidates: strata`, by position prior: everything within `strata_near_m` + beyond that, up to `verify_max_distance`, 1 in `strata_every` images per `strata_band_m` band, excluding those within `seq_overlap` neighbors
→ `colmap/strata_pairs.txt` → `matches_importer --match_type pairs`. Candidate stats in `colmap/candidates.json`, settings in the `candidates.done` fingerprint)
→ `db.db` copied to `db_verified.db`, and pairs whose relative rotation differs from the pass-1 poses (leveled + refit to the priors) by more than 30°, or translation direction by more than 45°, are deleted from `two_view_geometries`
(pairs where at least one image has no reference pose: `verify_unknown` `loose` (default) = same check against a reference interpolated over gaps up to `verify_loose_gap` (12) images; if that is also unavailable,
kept only if the horizontal route-position distance is within `verify_unknown_max_m` (experimental, default 0 = not used) and the difference between the matches' relative rotation angle and the two images' route heading is within 90°
(heading = route position difference over 5 neighbors each side; under 0.3 m of movement = unknown = deleted), else deleted / `drop` = old behaviour, delete all / `keep` = keep without checking.
Stats `kept_loose`, `drop_loose`, `kept_prior`, `drop_prior_far`, `drop_prior_yaw`, `kept_unknown`)
→ pass-2 `pose_prior_mapper` on `db_verified.db` (on failure, `mapper`; with `register.pass2_priors: false`, `mapper` first, except with `gimbal_level: false`, still `pose_prior_mapper` first)
→ the largest model is leveled and fitted to the priors by a similarity transform → `colmap/sparse_aligned/0` → fold check (`colmap/fold.py`) → revisit refinement → undistort.
Folded = any of: fraction of images farther than `far_m` from the prior > `fold_far_frac`; median fit residual > max(`fold_resid_m`, 2.5 x sigma_xy); teleports >= `fold_teleports`;
fraction of rotations differing by more than 30° from the pass-1 reference pose (after subtracting the median yaw difference per pass-1 piece) > `fold_rot_frac`.
`far_m` = max(1 m, `fold_far_sigma` (3) x s), s = max(priors sigma_xy, residual median/1.177, residual 75th percentile/1.665), with the measured terms capped at 1 m (avoids false alarms on real videos).
If folded, pass 2 is redone with `--Mapper.random_seed 1, 2, …` (global: `--GlobalMapper.random_seed`), at most `fold_retries` times
(default null = auto: 0 if pass 2 is incremental with priors first (pose_prior_mapper), 1 for plain mapper or global). If the numbers are practically the same as the previous attempt
(residual within 10%, far fraction within 3 percentage points, teleports within 2), no more attempts (`same_as_previous`). Folded attempts are moved aside to `sparse_fold<k>_<time>` and `sparse_aligned_fold<k>_<time>`;
if all are folded, the best attempt (fit succeeded > not folded > smaller residual > more registered) is restored to `sparse` and `sparse_aligned`.
Revisit refinement (`register.refine_revisits`, on by default; in the pair_verify flow, when aligned and verification was not skipped; `colmap/revisit.py`):
distant pairs in `db.db` (more than `verify_seq_keep` apart in name order) are re-selected with the pass-2 model (register.json `model`, after the floor shift) — if at least 10 matches have 3D points in both images,
kept when the median 3D point distance < `refine_max_offset_m` (0.6) (same place), else deleted (a look-alike place); with too few 3D points, kept only if epipolar error < `refine_epi_keep_px` (8); pairs with an image not in the model are deleted
→ `colmap/db_refine.db` → for each `refine_schedule` step (80, 40, 20, 10, 4 px) `point_triangulator` (`--clear_points 1 --refine_intrinsics 0`, `Mapper.filter_max_reproj_error`, `tri_merge/complete_max_reproj_error` = allowed px,
`tri_create/continue_max_angle_error` 4, 3, 2°, `Mapper.ba_refine_focal_length/extra_params 0`) → `bundle_adjuster` (`BundleAdjustment.refine_focal_length/extra_params/principal_point 0`,
`max_num_iterations 100`, `max_num_images_direct_sparse_cpu_solver 2000`) (`colmap/refine/it<k>_tri|ba`; options are the values validated on real video)
→ similarity transform back to the pre-refinement model coordinates (6 rounds, dropping cameras that moved a lot) → not used if the median epipolar error of same-place pairs grows by more than 1.05x + 0.1 px or images are lost,
otherwise `colmap/sparse_refined/0` becomes `model`. Completion marker `refine.done` (content = settings JSON). If settings change (or it is turned off), the pre-refinement model is restored and only refinement is redone (or skipped); on failure, no marker and
the pre-refinement model (only refinement is redone on the next run). If `mapper.done` disappears, `refine.done` is invalid too.

Neighbor-frame re-registration (`register.recover_neighbors`, on by default, `colmap/recover.py`): only when the model after revisit refinement (register.json `model`) is in plan coordinates (`aligned` or
`pose_prior_mapper`) (otherwise skipped, since tolerances are in m). In every flow (pair_verify, anchored, external, single registration).
1) Targets = images in frames/ not in the model + images caught by teleports, rotation jumps or out-and-back spans (diagnose's `find_teleports`, `find_rotation_jumps`, `find_excursion_images`) that differ from the prediction from good neighbors
by more than `recover_pos_tol_m` or `recover_rot_tol_deg` (kept as-is if they match the prediction, or if no prediction is possible → diagnose decides).
2) Prediction: if the index gap between the two nearest good images before and after in name order (= time order) is at most `recover_max_gap`, rotation slerp and linear position (ratio by source frame number);
otherwise extrapolate from two good images on one side within `recover_extrap` images. Targets without prediction: `no_prediction`.
3) Model DB (`db_refine.db` if revisit refinement was used, else the flow's `db_verified.db`, `db_anchored.db` or `db_external.db`, else `db.db`) → copy `db_recover.db`:
pairs (two_view_geometries) of all non-good images are deleted, and only pairs of predicted targets are re-inserted from the original `db.db` — with good images or other targets within `recover_window` in name order or
within `recover_near_m` of the predicted position.
4) `image_registrator` (input = model without wrong-pose images, `recover/in`) → each newly attached image is judged by position/rotation difference from the prediction and `quality_flags` (too few observations, large reprojection error)
(`far`, `rotation`, `few_points`, `reprojection`; rejected images have their `db_recover.db` pairs deleted) → if any were accepted, `point_triangulator` (`--clear_points 0 --refine_intrinsics 0`,
`Mapper.ba_refine_focal_length/extra_params 0`) → repeat while targets remain (`recover_rounds`, default 2) → `bundle_adjuster` (same options as revisit refinement) →
similarity transform to the coordinates of the model without wrong-pose images → recovered images judged again + dropped if caught by new teleports or rotation jumps (`after_ba`) → if the median movement of original images exceeds `0.25 x recover_pos_tol_m`,
nothing is used → `colmap/sparse_recovered/0` becomes `model`. Even with no recovered images, if there are wrong-pose images, the model without just those is used.
Completion marker `recover.done` = `{"settings", "input" (model before re-registration), "input_tag" (images.bin size and time)}`: same and result present = reused; different (including a new model at the same path after revisit refinement reran)
= only re-registration is redone; off = input model. On failure, no marker and the input model (intermediate result `recover_failed_<time>`); only re-registration is redone on the next run.
When register.json is read and `recover` is present, `model` is reset to `recover.input` before the revisit refinement decision (keeps the refine → recover order).
The matcher is never rerun on `db_verified.db` (deleted pairs would come back). If fewer than half of the images have reference poses, the pass-1 result is used as-is.
Completion markers: `matching.done` (content = method) `pass1.done` (content = priors.json fingerprint; if it changes, redo from matching) `candidates.done` `verify.done` (stats) `mapper.done` `refine.done` `recover.done`. Sequential matching is always `quadratic_overlap 0`.
`verify.done` settings include `unknown`, `loose_gap`, `unknown_max_m` (when verify_unknown is not drop).
Speed options: `register.pass1_stride` (default 3): if N > 1, pass 1 runs on every N-th image only (`--Mapper.image_list_path colmap/pass1_images.txt`),
and reference poses of skipped images are interpolated from neighbors in the same pass-1 model (rotation slerp, linear center, only for index gaps up to 2N; `reference.interpolated`).
`pass1.done` content gets `|stride=N` (with 1, unchanged); if it changes, redo from pass 1 before candidate pairs, or from matching after. `verify.done` settings also get `pass1_stride` (when not 1).
With `register.pass2_mapper: global` (experimental, default incremental), pass 2 runs `view_graph_calibrator` → `global_mapper` on `db_global.db`, a copy of `db_verified.db` (no position priors → leveling + fitting to priors is mandatory;
with `gimbal_level: false`, `aligned: false`). On failure, the incremental order above. register.json records `pass1_stride`, `pass2_mapper`, `pass2_priors`; if `pass2_mapper` or `pass2_priors` changes, redo from pass 2
(older register.json without `pass2_priors` is read as `true` (= default) → not rerun).
With `register.mode: anchored` (experimental, default `two_pass` = the flow above; `colmap/anchored.py`), route-anchored registration instead of incremental:
sequential (as above) → yaw from neighbor-pair rotations → list of pairs within route distance `anchored_max_dist_m` and yaw difference `anchored_max_yaw_deg`, `colmap/anchored_pairs.txt` → `matches_importer --match_type pairs`
→ pose graph (relative rotation averaging + gimbal roll 0 + weak route yaw, translation directions + route positions) → `colmap/anchored/init` (no points)
→ in the copy `db_anchored.db`, pairs differing from the graph rotation by more than `anchored_verify_rot_deg` deleted → `point_triangulator` (poses fixed) → images with fewer than `anchored_min_obs` observations removed
→ finish `anchored_finish`: `prior_mapper` (default: `pose_prior_mapper --input_path`, prior sigma in the copy x `anchored_prior_sigma_scale`) | `ba` (`bundle_adjuster`↔`point_triangulator` loop) | `windowed` | `none`;
the last three register the rest with `image_registrator` → `point_triangulator` → `colmap/sparse/0` → leveled and fitted to priors `sparse_aligned/0`. Completion markers `matching.done` (= `anchored`) `candidates.done` (pair settings fingerprint) `mapper.done`.
register.json: `mode: anchored`, `mapper` (`pose_prior_mapper` or `anchored`), `anchored` (graph and pair stats, Python stage seconds), `anchored_finish`, `anchored_settings` (if changed, redo from the graph). Without position priors, the default flow.
Route timing check (`anchored_timing_warn` > 0, needs `path.json`): at pair-candidate time, opposite-direction pairs (`anchored_cross_pairs`, yaw difference over `anchored_max_yaw_deg` and sight lines meeting ahead, `colmap/anchored_cross.txt`) are also matched (left out of the graph and of the first `db_anchored.db`)
→ after finishing, these pairs are checked with the model rotations (translation direction only, RANSAC, inlier ratio 0.7), and per-interval k is found from scale ratios between pieces (models split where points do not connect) + route distance/model distance per anchor interval inside a piece
→ if k differs by more than `anchored_timing_warn` (8%), a warning + with `anchored_retime`, one more run from the graph with `colmap/priors_retimed.json`, which redistributes anchor distances along the line (opposite-direction pairs included; first run in `colmap/anchored/pass1_*`).
register.json `anchored_timing`: `intervals` (interval `t0 t1 k`), `segments`, `links`, `spread`, `warn`, `message` (text), `anchor_shift_s` (estimated time error per anchor), `retime_s`, `retimed`, `priors`, `after`.
diagnose.json `route_timing` (same summary) + into `warnings` if warned; if `retimed`, `far_from_prior` is compared against `priors_retimed.json`. Shown in the report's diagnosis line.

Importing an existing registration (`sections[].import_model`, `colmap/import_model.py`): instead of the other flows, the model in that folder (images + sparse/0, or a model folder +
nearby images) is brought into data/. If all cameras are PINHOLE or SIMPLE_PINHOLE, the model files are copied (rewritten as bin if txt or if images are missing), and only images in the model are
copied (`register.import_hardlink: true` = hard links, falling back to copy); with distorted cameras, COLMAP `image_undistorter` (fails if unavailable). Fails if fewer than 90% of the model's images exist; missing images are removed from the model.
register.json `{"mode": "import", "mapper": "import", "pair_verify": null, "aligned": false, "model": null, "import": {"source", "model_dir", "image_dir",
"images", "missing", "missing_examples", "points", "camera_models", "cameras", "undistorted", "linked", "copied", "registered", "seconds"}}`.
Not plan coordinates -> walls, snap, repair skipped; fill takes floor and ceiling from points (axis-independent); merge uses the layout.json placement or the room hint.

With `register.mode: external` (experimental, `colmap/external_poses.py`, `colmap/pose_compare.py`), external poses are the initial poses (position priors not required):
`register.external_poses` (a LingBot-Map 2.0 `infer.py --output` folder = `manifest.json` + `<start>_<end>.npz`, or a generic `poses.json`
`{"frames": [{"image", "c2w" 4x4, "K"?}], "image_wh"?}`; `{section}` substitution, relative paths relative to the project; if empty, `sections/<s>/external` (when it has manifest.json or poses.json) or the poses stage output `sections/<s>/external/lingbot`) is read **before** feature extraction;
fails if unreadable or covering less than `external_min_frac` (0.5) of the images → feature_extractor → sequential (as above)
→ **external pose cleanup** (`register.external_clean`, off by default, `colmap/excursion.py`): spans where an index-neighbor step jumps out by more than 6 x the local median step (position) or max(20°, 5 x local rotation rate) (rotation)
and then comes back (position e + l ≈ 0 or rotation Q_l Q_e ≈ I, shortest pairs first). With `external_clean_db` (off by default), steps where the relative rotation of db.db neighbor-pair matches (within 3 indices, at least 30 inliers) and
the external relative rotation differ by more than 10°, for at least 75% of the pairs crossing that boundary, also count as rotation jumps. Spans of 12 images or fewer → interpolated from the good poses before and after (`recover.predict`, by source frame number ratio);
longer spans (up to 30% of images, entering and leaving jumps over 40° and 12x the local step; handled per `register.external_clean_long`: `db` (default) | `warn` | `always`) → uncertain: left out of the route fit, pair candidates, pair-cleanup reference and initial model; if there are interpolated or uncertain images, they are attached first with `image_registrator` → `point_triangulator` (`external/pre_registered`, `kept_reg`) before the finishing (ba, windowed) BA (the rest go to neighbor-frame re-registration).
Interpolated images are also left out of the pair-cleanup reference (their pairs are kept) → external poses fitted to the route (`pose_compare.align_to_priors` =
gimbal level + yaw, scale, translation; without a route, leveling only x `external_scale` (default 1)) → `anchored.select_pairs` with those positions and yaws (anchored pair settings as-is) → `colmap/external_pairs.txt`
→ `matches_importer --match_type pairs` → in the copy `db_external.db`, pairs differing from the external rotation by more than `anchored_verify_rot_deg` deleted → `colmap/external/init`
(DB image_id and cameras; focal = median of external K scaled back to the DB camera size, or `anchored_focal`; distortion 0) → same triangulation and finishing as anchored (`external_finish`:
`ba` (default) | `prior_mapper` (route sigma x `anchored_prior_sigma_scale`; without a route, ba) | `none`) → `colmap/sparse/0` → with a route, leveled and fitted to priors `sparse_aligned/0`
→ floor (scale_cue) → revisit refinement (done even without a fit; thresholds in model units). Completion markers `matching.done` (= `external`) `candidates.done` (pair settings + external pose fingerprint; if changed, redo from matching)
`mapper.done`. register.json: `mode: external`, `mapper: external`, `external` (`source`, `path`, `poses`, `frames`, `input`, `teleports_in`, `rot_jumps_in`,
`cleaned` (`short`, `long`, `interpolated`, `uncertain`, `unpaired_jumps`, `jumps`, `segments`: [{`first`, `last`, `n`, `kind` (pos|rot|both), `enter_ratio`, `leave_ratio`, `enter_deg`, `leave_deg`, `offset`, `offset_deg`, `action` (interpolated|uncertain)}], `where`),
`uncertain` (`images`, `where`, `registered` (count attached during finishing)), `db_check` (`pairs`, `bad`, `tol_deg`, `median_deg`, `bad_steps`) — all three absent when cleanup is off,
`to_plan` (`how`: priors|level_only, fit stats), `transform`, `pairs`, `focal`, `pair_check`, `weak_removed`, `finish`, `python_seconds`), `external_finish` (what was actually used),
`external_settings` (if changed, redo from the initial model; includes `external_clean` and `external_clean_db`; cleanup settings are not in the pair-candidate fingerprint = matching is not redone). Plan coordinates are judged by `aligned` only. LingBot-Map 2.0 is CC BY-NC 4.0 (non-commercial).
`register.lingbot_depth` (only with mode external + LingBot output): `depth_step` after undistort — depth pixels (condensed, or every k-th frame of the npz) → original image coordinates (padding and cropping undone,
pixel center = u + 0.5) → final model (`model`, camera with distortion) ray x z depth x per-frame scale s_f (model z of that image's registered points / median LingBot depth; with fewer than 20 points, external poses of 8 neighbors each side
→ model scale x point/pose scale ratio, else neighbor values) → `colmap/depth_points.npz` `{xyz f32, nrm f16, conf f16 (relative to the frame threshold), frame i32, rgb u8, names, cam_C, scale, meta}`
→ RANSAC floor and ceiling on points with vertical normals → register.json and `colmap/depth_planes.json` `depth_planes`. Failure only warns (`{"ok": false, "reason"}`); the registration result is unchanged. On rerun both are moved aside.

### diagnose.json (written by diagnose)

```json
{"version": 1, "registered": 1072, "total": 1084, "reproj_error_px": 0.96,
 "teleports": [{"from": "f_00779_...", "to": "f_00795_...", "speed_x_median": 14.2}],
 "outside_space": ["f_00412_..."], "far_from_prior": [], "excluded": ["..."]}
```

Images in `excluded` are left out of `data_clean/` (the original `data/` is unchanged).
`excluded` = only images with evidence that the image itself is wrong (teleports, rotation_jumps, excursions, low_observations, high_reproj_error). `outside_space` and `far_from_prior` are
dropped only when `diagnose.exclude_by_position` is true (old behaviour), or auto (default) and register.json `folded` (folded pieces agree among their own images and are not caught by other checks);
otherwise only a line in `warnings` naming the N images far from the route/plan (#a~#b ...). Fields `exclude_by_position` (setting), `excluded_position` (whether dropped this time), `excluded_by: {"teleports": n, "rotation_jumps": n, "low_observations": n, "high_reproj_error": n, ("outside_space", "far_from_prior")}`
(count per reason; overlaps counted in each), `position_warnings` (count warned about but not dropped).
- `paired_jumps` (report only): `{"jumps", "shift": [x, y, z] | null, "shift_steps", "blocks": [{"first", "last", "n", "state"}], "unsure": [...], "net", "reject": null | reason}`.
  If all capture-order position jumps (over 20 x the median step) are integer multiples of one vector, the blocks shifted by that much (attached to a look-alike place in a repetitive corridor). `state` = how many multiples shifted,
  `unsure` = images going back and forth at a boundary, `net` = a tail shifted until the end. A block of 20 or more images adds one line to `warnings`. Images are neither dropped nor moved.
  The fix is in the register stage, `register.period_repair: true` (off by default, `colmap/period_repair.py`): after the mapper model is chosen, before undistort.
  Block camera centers are moved back (rotation kept, unsure excluded) and point_triangulator runs on a DB copy (intrinsics fixed) →
  used only if the registered count is kept, points increase, reprojection grows by at most +0.1 px, and points spanning two layers (look-alike places merged into one point) drop at least 5x from 50 or more; otherwise the original model.
  register.json `period_repair`: `{"applied", "reason"?, "shift", "moved", "unsure", "blocks", "before"/"after": {"images", "points", "reproj", "spanning"}, "input", "output"?}`.
- `rotation_jumps`: `{"spikes": [{"image", "deg_prev", "deg_next", "deg_skip"}], "jumps": [{"from", "to", "deg", "limit_deg", "frames"}]}`.
  Places where capture-order rotation jumps by more than max(15°, median local rotation rate over ±5 steps x 5 x frame gap). A spike (differs from both neighbors while the neighbors agree) drops that image; a jump drops both sides.
- `excursions` (`colmap/excursion.py`): `{"short": [{"first", "last", "n", "kind", "enter_ratio", "leave_ratio", "enter_deg", "leave_deg", "offset", "offset_deg"}], "long": [...], "images": [...]}`.
  Spans where an index-neighbor step jumps out by more than 6 x the local (±10 steps) median step (and 3 x the global median) or max(20°, 5 x local rotation rate) and comes back. Spans of 12 images or fewer (`short`) drop their images
  (`excluded_by.excursions`); longer ones only `warnings`. register's neighbor-frame re-registration re-attaches these first with the same check, so what remains here is what it could not fix.
- `low_observations` (3D point observations < min(30, median x 0.1)), `high_reproj_error` (per-image mean reprojection error > max(2 px, median x 3), computed for OPENCV-family models too),
  `quality_thresholds`. If either catches more than 15% of images, nothing is dropped, only `warnings`.
- `far_from_prior_threshold` (with priors): `{"m", "basis"}`. With `basis: "align_resid"`, `register.json` `align.resid_median_m` x 5 clipped to 1~2 m
  (with `resid_median_m`, `k`, `min_m`, `cap_m`), else `"default"` 1 m.
- `revisit` (in plan coordinates with `diagnose.revisit_check`, else null; images are not dropped): `{"model", "min_gap", "warn_px", "warn_m", "kinds": {"same", "lookalike", "unknown", "missing"},
  "pairs", "median_px", "p90_px", "over_10px_frac", "over_warn_frac", "off_median_m", "off_p90_m",
  "blocks": [{"a": "#250~299", "b": "#300~349", "pairs", "median_px", "off_median_m"}], "warn", "message"}` or `{"skipped"}`.
  db.db pairs more than `revisit_min_gap` (30) apart in name order are measured with register.json `model`: epipolar error (px) + distance between the 3D points the same feature points to in each image (m, 0 if connected)
  (3D distance ≥ `register.refine_max_offset_m` = a look-alike place, not counted). Between 50-image blocks with at least 3 pairs, if the epipolar median > `revisit_warn_px` (5) or
  the 3D distance median > `revisit_warn_m` (0.08), → `blocks` → `warnings`. Misalignment along the corridor direction is invisible to epipolar error, so the 3D distance is needed.
- If register.json `folded`, the chosen attempt's reasons and problem spans are copied into `warnings`.
- `orientation` (plan coordinates only, else null): `{"up_z_median", "up_down_frac", "flipped", "mirrored", "tilted", "message"}`. If the z median of camera up (-R second row) is
  below -0.5 (`flipped`) or the `align` rotation determinant < 0 (`mirrored`), `"failed": "<reason>"` is written and **the stage fails**: `data_clean/` is not built, and anything left is moved to `data_clean_failed_<time>`. Below 0.7, only `warnings`.

### walls/planes.json (written by walls), data_seed/

Only in plan coordinates (`register.json` mapper = `pose_prior_mapper`) with `project.yaml` `walls.enabled` (for the detected-plane case without a plan, see the last items below).

```json
{"version": 1, "rooms": ["corridor1"], "rooms_source": "auto", "origin": null, "rooms_auto": ["corridor1"], "source_model": "data_clean",
 "planes": [{"id": "corridor1:w1", "kind": "wall", "room": "corridor1", "n": [-1, 0, 0], "d": 1.17,
             "origin": [-1.17, -1, 0], "U": [0, 1, 0], "V": [0, 0, 1], "size": [30, 2.7], "holes": [[4.47, 5.47, 0, 2.1]]}],
 "plan_planes": [...], "fit": [{"id": "corridor1:w1", "source": "fit", "shift_m": 0.04, "tilt_deg": 0.3, "n_points": 812, "coverage": 0.6}],
 "points_flatness_before": {...}, "points_flatness_after": {...}, "seed": {"n_added": 182000}}
```

- Plane: `n·x = d`, n points into the room. A wall is one edge of the room polygon; floor and ceiling are one per room (`walls/planes.py`).
- `rooms`: rooms planes were built for = capture scope (if `scope.json` or `project.yaml` rooms exist, `rooms_source: "manual"` and `origin` is that file;
  otherwise `"auto"` = rooms containing cameras). `rooms_auto` is always the automatic result; when manual, `cameras_inside` (fraction of cameras inside those rooms, warning below 0.5); ids dropped as not in the plan go to `unknown`.
- `planes` are planes refit with registered points (plan as-is if too few points, `source: "plan"`); `plan_planes` are the plan as-is.
- `fit[].source`: `"fit"` (fitted to registered points; `relaxed`, `offset_only`, `n_front_excluded` = relaxed criteria, zero tilt, point count excluded as protruding objects),
  `"fit_scaled"` (`walls.scale_search`: a plane not fitted in the first pass is moved by the scale about the camera centers, then fitted with the same criteria within `search_m` = search + 0.05 x distance (max 1.5 m);
  `pred_shift_m`, `scale_used`, `shift_from_scaled_m`; discarded if cameras end up behind the fitted plane for more than 2 images and 1%),
  `"infer"` (only with `walls.trust_plan_dims`: shifted by as much as the fitted parallel plane `inferred_from` moved), `"plan"` (plan as-is, `reason`, second-pass failure reason `reason_scaled`).
- `search_m`: the refit search distance, always in metres. `plan_units_per_m`: plan units per real metre when the plan size is estimated (`scale_cue.plan_for_section`; ceiling/door heights and the search
  distance are multiplied by it to plan units, and snap/cleanup scale their metre thresholds the same way), `null` for a measured plan (1 unit = 1 m).
- `source_identity` must match the current `data_clean` (else `data`) model; otherwise snap, repair and cleanup stop with `walls is out of date: rerun walls (walls/planes.json is from another model than the current data_clean)` (`stages/walls.STALE_MSG`) → `indoorgs run <project> --rerun walls`.
- `scale_check`: for opposing plane pairs in the same room (wall-normal axis `x`, `y` or `<angle>deg`, floor-ceiling `z`) where both are `fit`/`fit_scaled`, `axes.<axis>.ratio` = fitted width/plan width,
  `scale` = Σ fit·plan / Σ plan², `warn` (more than 2% from 1), `message`, `used_for_search` (value measured from `fit` only = the scale used for the second-pass search). `scale_search`: second-pass attempt and adoption record.
- `plan_align` (`walls/plan_align.py`): similarity transform from fitted planes (`fit`/`fit_scaled`) -> plan planes, `x_plan = M x_model`. `{"apply", "enabled", "matrix_4x4", "scale", "rot_deg",
  "shift_m", "pivot", "tilt_before_deg", "tilt_after_deg", "planes_used", "dropped", "pairs", "resid_before_m", "resid_after_m", "rms_before_m", "rms_after_m", "message"}`.
  Rotation from the normals of planes whose tilt was actually fitted (not done above 3°); scale and translation by least squares on plane positions; planes whose leave-one-out predicted residual exceeds 0.15 m + 0.02 x distance are dropped.
  `apply` = an opposing pair of fitted planes remains, |scale-1| ≤ 15%, translation ≤ 1 m. merge multiplies it into that section's PLY when `walls.plan_align` (default on), `apply`, and `source_identity` matches the current model
  (layout.json `source: "floorplan+walls"`, reason in `plan_align`). Training, snap and repair stay in model coordinates.
- If the plan size is estimated (plan.json `source.scale`), `scale_check` leaves out the `z` axis and `plan_align` leaves out ceiling planes (the ceiling height is a guessed metre value while the model is in plan coordinates, so they cannot be compared).
- `data_seed/`: the same images as `data_clean/` (links) + a model whose `sparse/0` adds initial points on planes (color from images, no tracks). Initial points only on fitted planes (`fit[].source` `"fit"` or `"infer"`, plus `"fit_scaled"` with `walls.seed_scaled`).
  With `walls.depth_seed` (off by default), depth initial points from `colmap/depth_points.npz` are added too (`depth_cues.seed_from_depth`): for each fitted plane (`fit`, `infer`, `fit_scaled`) and each `colmap/depth_planes.json`
  floor/ceiling (room polygon), depth points within ±0.5 m (cameras within 4 m, only images left in data_clean, normals within 30°) are binned into `depth_seed_cell` cells on the plane; cells with at least 5 points, median signed distance ≤ `depth_seed_plane_tol` and
  at least `depth_seed_min_frames` frames → one point (cell center position and color) only if that 3D cell has fewer than `depth_seed_min_sfm` SfM + plane initial points → capped at SfM points x `depth_seed_max_frac`.
  planes.json `depth_seed` `{n_added, cap, cells_on_plane, cells_off_plane, cells_few_frames, cells_dense_skipped, capped_away, too_far, planes, horizontal, reason?}`.
  train reads `data_seed` > `data_clean` > `data` in that order, but uses `data_seed` only when walls applies to this section (`walls.enabled`, plan coordinates), one of `walls.seed` or `walls.depth_seed` is on, and
  `source_identity` (`{"n_images", "images_bin_sha1"}`, the source model it was built from) matches the current `data_clean` (else `data`) model.
- Detected planes (`walls.detect: auto`, no plan / not plan coordinates): planes.json `planes_source: "detected"`, `rooms: []`, `rooms_source: "detected"`,
  `frame` `{matrix_4x4 (model -> level metric coordinates, floor z=0, walls along x and y), m_per_unit, note}`, `detect` (detection record: walls kept, candidates dropped and why, floor and ceiling, tilt correction),
  `detected_planes` (before fitting), `fit` (`source` `fit` or `detected` = refit failed, not used), `plan_align.apply: false`. `planes` are in **model coordinates**
  (floor and ceiling as rectangles without `polygon`, plus empty cells as `holes`). Refitting and initial points are done inside the frame and transformed back. The train `flat_seed` size is converted to model units
  (`prep.json` options `seed_spacing`, `seed_thin`). See-through % is measured with the PLY moved into the frame (`wall_seethrough.frame: "detected"`).
  `walls.seed_skip_near` (m, default 0 = off): drops detected-plane seeds within this distance of existing SfM points (`planes.json seed.n_skipped_near_existing`). A 0.04 m test on one room gave no PSNR gain.
  depth_seed is not done yet. If the planes.json origin (plan/detected) differs from the current section, walls reruns and data_seed is not used.
- snap and repair use only fitted planes (`fit`/`infer`) (a plane taken as-is from the plan has no known real position). repair is off by default (`walls.repair`, needs snap).
  `walls.snap` and `walls.flatten` are off by default and taken as written (older versions turned them on automatically with finetune+brush+seed).
  When cameras are available, repair re-checks holes by training-camera ray coverage (up to 0.5 m behind the plane) (`repair.json` `faces[].covered_by_rays_m2`). If `--rerun` starts from an earlier stage, walls, snap and repair move previous results to `_prev_` even when not applied.
- "Is it in plan coordinates" is decided in every stage by one function, `stages.diagnose.model_in_plan_coords` (= `register.json` mapper is `pose_prior_mapper`, or `aligned`).

### train/<run>/splat_walls.ply, walls.json (written by snap)

Only when `walls.snap` is on (off by default). A PLY in which (with `walls.remove_behind`) floaters behind walls (outside door holes), below the floor and above the ceiling are removed, and splats within `walls.band` of a plane and
within `walls.color_tol` of the wall color there (area-weighted median per cell) are moved onto the plane (and flattened along the normal with `walls.flatten`). Attribute order is unchanged. `walls.json` holds counts attached and removed, wall flatness (RMS distance of opaque splats to the plane) before and after, planes used (`planes_used`), and warnings (`warnings`).
If more than half of the opaque splats are outside the plan rooms, no PLY is written and `walls.json` has only `"skipped": "<reason>"`.
fill and merge use the first of `splat_repaired.ply` > `splat_clean.ply` > `splat_walls.ply` > `splat.ply` whose setting is on and that is newer than its immediate input
(walls ≥ splat.ply, clean ≥ its input (valid walls, else splat.ply), repaired ≥ its input (valid clean, else walls)). If `"input"` (input file name) in `clean.json` or `repair.json`
differs from the input chosen now (e.g. snap or cleanup was turned off), that result is not used either (`stages/snap.best_ply`).

### train/<run>/finetune/ (written by finetune)

After fill, before merge; only with `finetune.enabled` (default on) and a trainer that supports it (Brush; LichtFeld has no confirmed way to turn off densification, so it is skipped with a log line).
Input = the PLY merge would use without finetune (`fill/holes_backdrop.ply` if present, else best_ply). A view folder `finetune/data/` is built by linking the top-level entries of `data_clean` (else `data`)
(symlink > junction > file hard link or copy) with the input as `init.ply`, and given to Brush (the original folder is untouched; afterwards only the folder links are removed).
`finetune.iters` iterations starting from the original iteration number N (`export_<N>.ply`), position and scale learning rates start = end (`finetune.lr_mean`, `lr_scale`), no growth;
with `finetune.refine` false, no pruning or resampling either. `finetune.json`: `input` (path relative to the section folder), `input_mtime`, `input_size`, `config`
(trainer, preset, iters, lr_mean, lr_scale, refine, eval_split — always written now; older records without it are read as true), `data`, `data_view`, `start_iter`, `end_iter`, `count_before`, `translucent_before`, `psnr_train`, `command`.
merge uses `splat_ft.ply` only when the setting is on, the trainer supports it, `input`/`input_mtime`/`input_size`/`config` match the current ones, and it is newer than the input
(`stages/finetune.finetune_valid`); otherwise it uses that input. On rerun, the previous `finetune/` becomes `finetune_prev_<time>`; on failure, `finetune_failed_<time>`.

### train/<run>/splat_clean.ply, clean.json, removed_clean.ply (written by cleanup)

`walls/cleanup.cleanup_file`: floaters, very large splats (huge), needle splitting (needles), SH spikes (sh), in `project.yaml` `cleanup.steps` order (default `[floaters]`). Runs even outside plan coordinates.
`cleanup.enabled`: `auto` (default) = only when `train.trainer` is in `config.CLEANUP_AUTO_TRAINERS` (`brush`); `true`/`false` regardless of trainer.
Decided by one function, `config.cleanup_on(cfg)` (Cleanup.applies, best_ply). Off for LichtFeld: on a real corridor, floaters removed splats that made up the wall color, causing smearing.
In plan coordinates, the planes.json planes (for protection, unfitted planes too, at plan positions) and the plan are passed in. `clean.json`: `input`, `plan_coords`, per-step info, `quality_before/after` (including count — needle splitting increases it).
`removed_clean.ply` holds only the removed splats (for human inspection).
Safeguards: a floaters rule (`camera`, `detached`, `faint`, `big`, `through`, `air`) that would remove more than 20% of all splats (`walls/cleanup.MAX_RULE_FRAC = 0.2`) is not applied;
the log says `warning: floaters: rule '<name>' would remove <n> of <N> splats (<p>% > 20%); not applied (wrong unit or settings?)`, and `clean.json` floaters info records it in
`skipped_rules` `{rule: n}` and `warnings`. `huge` (`fix_huge`) splits a splat into at most `max_total_pieces` (64) pieces over all axes, and if the split would add more than
`max_growth` (0.5) x the input count it halves the per-splat cap until it fits; `huge.growth_capped: true` and `huge.params` (`max_total_pieces`, `max_growth`) record it.

### train/<trainer>_<preset>/eval.json, stats.json (written by train)

```json
{"version": 1, "psnr": 26.79, "ssim": 0.885, "n_eval": 133, "eval_every": 8, "eval_split": true}
{"version": 1, "count": 3000000, "translucent_ratio": 0.494, "needle_ratio": 0.013,
 "wall_seethrough": {"walls_pct": 4.2, "all_pct": 3.1, "cell": 0.1, "min_cover": 0.5, "faces": {"<plane id>": {"kind", "seen_m2", "seethrough_m2", "pct"}},
   "novel": {"walls_pct": 18.0, "floor_pct": 25.1, "ceiling_pct": 3.0, "all_pct": 16.2, "walls_pct_strict": 55.0, "floor_pct_strict": 61.0,
             "ceiling_pct_strict": 9.0, "all_pct_strict": 48.0, "views": 192, "cell": 0.2, "min_cover": 0.5, "strict_cover": 0.9,
             "rays_per_cell": 3, "max_cells": 600, "faces": {"<plane id>": {"kind", "seen_m2", "seethrough_m2", "pct", "pct_strict", "rays"}}, "seconds"},
   "vr": {"walls_pct_5": 9.0, "walls_pct_9": 40.0, "walls_fog_9": 20.0, "walls_old_9": 25.0, "floor_pct_5": .., "floor_fog_9": .., "...": ..,
          "worst": {"wall": {"id", "pct_5", "pct_9", "rays"}, "floor": {..}}, "views", "cell", "band": 0.05, "behind": 0.5, "edge": 0.1,
          "recenter": 0.1, "thresholds": [0.5, 0.9], "old_window": [0.06, 0.5],
          "faces": {"<plane id>": {"kind", "seen_m2", "rays", "offset_m", "pct_5", "fog_5", "old_5", "pct_9", "fog_9", "old_9"}}, "seconds"}}}
```
With `train.lichtfeld_overrides`, eval.json and stats.json get `"lichtfeld_overrides": {"keys": {"opacity_decay": 0}, "template": "<base training_config.json>", "config": "lichtfeld_config.json"}`
(`lichtfeld_config.json` in the run folder = the optimization table passed with `--config`).
With `train.eval_list`, eval.json gets `"eval_list": {"spec", "stable": [original names], "extra": [..], "dropped": [..]}`; for Brush, `psnr` = the fixed list only,
`psnr_all`, `n_eval_all` = all evaluation images the trainer held out (`worst` uses original names). LichtFeld is a metrics.csv average, so a `note` (a few images outside the list mixed in).

`eval_split` = `train.eval_split` (**default false**: that option is omitted and all images are trained on, `psnr` null = for final outputs. true: Brush
`--eval-split-every 8 --eval-every <N> --eval-save-to-disk`, LichtFeld `--eval --test-every=8` = for comparing settings and measuring PSNR; the old default). finetune follows the same value.
With `eval_split: false` and no psnr, the report says "none (trained on all images)".
`wall_seethrough` (only for plan-coordinate sections when planes.json came from the current model): `walls/repair.wall_seethrough` — for each fitted plane, the area fraction % of 10 cm cells inside the plane visible to training cameras with
coverage < 0.5 (plane band 6 cm raster → ±0.3 m → training camera rays, same as repair's hole test). `walls_pct` is walls only, `all_pct` includes floor and ceiling. Also in finetune/stats.json.
`wall_seethrough.novel` (report "novel-view see-through (walls / floor)"; the values above are "wall see-through (training views)"): `walls/repair.novel_seethrough` —
for each of 48 training cameras (evenly chosen), 4 novel views moved and rotated by ±(0.2~0.5) m sideways, ±0.3 m up/down, ±30° left/right, −35~+15° up/down (`repair.novel_views`;
shrunk or discarded if crossing a plane or within 0.15 m of one; field of view 80x50°). Fitted planes in 20 cm cells (max 600 random cells per plane); for each cell seen by a novel view,
coverage of rays shot at the cell center from up to 3 views (same formula as training views: Gaussians from 6 cm in front to 50 cm behind the plane, 1 - Π(1 - α)).
`pct` = mean over cells of the fraction of rays with coverage < 0.5, %; `pct_strict` = < 0.9. `walls/floor/ceiling/all_pct` = weighted by seen area. Keys are absent if computation failed.
`wall_seethrough.vr` (`walls.vr_seethrough`, report "VR-view see-through (walls / floor)"): `walls/vrview.py`. Viewpoints = eye heights 1.6 and 1.2 m on a 1 m grid within 1.5 m horizontally of the camera route
(floor = fitted floor plane; discarded within 0.3 m of a plane or if the camera->eye segment crosses a plane; max 40 random places), looking at walls head-on (pitch 0 and -25°),
straight down at the floor and 4 directions at -50°, up at the ceiling, and 8 horizontal directions at -15°, field of view 90x90. Cell and ray selection as in novel (cells within 10 cm of edges and doors excluded).
Three coverage windows per ray: on-plane = plane ±`vr_band` (center moved up to ±10 cm to the opacity-weighted median of splats on the inner side of the plane = `offset_m`), behind = band ~ 50 cm,
old = 6 cm in front ~ 50 cm behind. `pct_<t>` = fraction of rays with on-plane coverage < t (t = 5: 0.5, 9: 0.9), `fog_<t>` = of those, on-plane + behind is >= t (fog behind; for the floor, a mirror image below the floor
hides it), `old_<t>` = old window < t for the same rays. `worst` = among planes with at least 30 rays, the one with the highest `pct_9`.

`translucent_ratio` = fraction with opacity below 0.5, `needle_ratio` = fraction with longest axis / **middle axis** > 10 (same definition as the `tools/ply_stats.py` code; earlier recorded values such as 16.3% on a corridor use this definition too).

### colmap/register.json (written by register)

Records which registration method was used: `pose_prior_mapper` (plan coordinates) / `mapper` / `global_mapper`, and the reason if it switched. diagnose does spatial checks (outside rooms, 1 m from the position prior) only in plan coordinates, because they mean nothing in other coordinates.

```json
{"version": 1, "mapper": "pose_prior_mapper", "mode": "pair_verify", "matcher": "sequential", "camera_model": "OPENCV",
 "pair_verify": {"pairs": 18059, "kept_sequential": 2358, "kept": 6756, "drop_rot": 7770, "drop_dir": 233, "drop_unknown": 942,
                 "drop_no_pose": 0, "dropped": 8945, "ref_poses": 248, "reference": {"models": [142, 133], "poses": 248, "...": 0}},
 "aligned": true, "align": {"scale": 1.04, "leveled_deg": 0.4, "resid_median_m": 0.28, "far_1m": 18, "transform": {}},
 "model": "sparse_aligned/0"}
```
- `scale_cue` (when fitted directly (aligned) and plan.json exists, `colmap/scale_cue.py`): floor and camera height measured in the fitted model.
  `{"ok", "floor_z", "cam_height" (camera height above the floor, plan coordinate units), "cam_height_chunks", "spread_rel", "n_floor", "ceiling_z", "room_height",
  "plan_scale", "h_assumed" (priors z median = path.json camera_height), "cue": {"k" (= plan coordinates/real), "rel_sigma", "h_model", "h_assumed"} | null,
  "z_shift_m", "applied", "source_model", "reason"}`. If the plan size is estimated and `scale.auto`, the fitted model is moved along z only so the floor = 0 →
  `colmap/sparse_floor/0`, and `model` points to it (xy stay in plan coordinates). diagnose `far_from_prior` compares against prior z plus `z_shift_m`.
  With a measured plan, recorded only (see the log if it differs by more than 15%).
- Plan coordinates = `mapper == "pose_prior_mapper"` or `aligned == true` (`stages.diagnose.paths_in_plan_coords`). With `aligned`, data/ comes from the fitted model, so far_from_prior is also measured in post-fit coordinates.
- `pair_verify`: verification stats; `{"skipped": reason}` if skipped; `null` for single registration (plain). `model`: the model used for undistort (relative to colmap/; if absent, the largest model in `sparse`).
- (pair_verify pass 2) `pass2_priors`, `folded` (true if the chosen attempt was judged folded, null if it could not be judged), `pass2_attempts`: per attempt
  `{"seed", "mapper", "images", "aligned", "seconds", "fold": {"far_1m", "far_frac", "far_n", "far_m", "sigma_xy", "sigma_eff", "n_priors", "resid_median_m", "teleports",
  "teleport_at", "rot_checked", "rot_bad", "rot_bad_raw", "rot_frac", "group_yaw_deg", "segments": [{"from", "to", "range": "#a~#b", "images", "bad", "resid_median_m", "rot_median_deg"}],
  "blocks": [[start #, end #, residual median m, problem fraction]], "images"}, "folded", "why": [reasons], "moved": {"sparse", "aligned"} (names of folders moved aside), "same_as_previous", "chosen": true}`;
  attempts where pass 2 failed are `{"seed", "failed", "seconds"}`. segments = capture-order spans of far or rotated images (gaps of 5 or fewer images are joined, spans under 5 images dropped, 8 largest).
- `refine` (revisit refinement): `{"pairs": {"far_pairs", "kept_same_place", "kept_epipolar", "drop_lookalike", "drop_not_registered", "drop_unchecked", "dropped"},
  "before"/"after": {"pairs", "median_px", "p90_px", "over_10px_frac", "off_median_m", ...} (epipolar error and 3D distance of same-place pairs), "blocks_before"/"blocks_after", "moved": {"scale", "common", "moved_median",
  "moved_p95", "moved_max"} (model units), "images", "points", "applied", "rejected"|"failed", "input" (model before refinement), "settings", "seconds"}`.
  `candidates`: candidate pair stats (`method` spatial|strata|exhaustive, `seconds`; for strata also `pairs`, `per_band`, `candidates_per_band`, settings).
- `depth_planes` (`register.lingbot_depth`, model units = plan coordinate units): `{"ok", "floor_z_model", "ceiling_z_model", "ceiling_height_model", "camera_height_model",
  "section"/"rooms": {<room id>: {"floor": {"z", "n_inliers", "frac", "tilt_deg", "rms", "normal", "d", "candidates": [{"z", "frac", "tilt_deg"}]}, "ceiling": {…},
  "floor_z", "ceiling_z", "ceiling_height", "camera_height", "camera_height_p10_p90", "camera_height_chunks", "points", "cameras"}},
  "scale": {"frames", "frames_with_scale", "sim3", "median", "frame_rel_mad", "frames_off_5pct", "within_frame_mad_median", "points_median", "depth_pose_ratio",
  "chunks_rel", "drift_rel", "pose_local_vs_points_rel_mad", "from_pose_local", "filled_frames", "message", "points"}, "frames", "stride", "points", "settings",
  "model", "vs_scale_cue": {"floor_z_diff", "camera_height_ratio", "ceiling_height_ratio"}?, "seconds", "note"}`. Rooms = rooms containing cameras with at least 200 points and 3 cameras.
  **`ceiling_height_model` is a size cue independent of the hand-height assumption. merge scaling (`scale_correction`) does not use it yet (recorded only)**.
- `recover` (neighbor-frame re-registration): `{"registered_before", "frames", "unregistered", "suspects", "bad_pose", "suspect_ok", "suspect_unknown", "targets",
  "predicted", "recovered", "recovered_unregistered", "recovered_bad", "removed_bad", "rejected": {reason: count} (no_prediction, not_registered, far, rotation,
  reprojection, few_points, after_ba), "pairs": {"deleted", "restored", "restored_temporal", "restored_spatial", "targets_without_pairs", "model_db"},
  "rounds": [{"registered", "accepted", "rejected", "stray"}], "moved": (align_back stats), "moved_good": {"median", "p95", "max"}, "images": [before, after],
  "recovered_where", "rejected_where" (index-range text), "applied", "output" (model used), "skipped"|"failed"|"rejected_all", "input", "settings", "seconds"}`.

### fill/fill.json (written by fill)

Source of the floor and ceiling planes (`plan.json` or estimated from points), number of backdrop layers added, thresholds (radius factor 3, coverage threshold 1.0).
If no backdrop can be built (too few points, floor not found, etc.), fill does not fail and writes the training result unchanged as holes_backdrop.ply:
`{"version", "source", "model", "added": 0, "train", "skipped": "<reason>"}`.
`walls`: `"off"` | `"fitted"` | `"legacy"` (the wall backdrop actually used; even with `fill.walls` fitted, off if there are no fitted planes).
`"source"` = input PLY path. `stages.fill.fill_valid`: fill, finetune and merge use fill_ply only if it exists, its source's (run folder, file name) matches the current best_ply, and it is newer
(if cleanup is turned off, an old fill built from the cleaned PLY is stale -> fill reruns and the old one goes to `_prev_`).
With fitted, `wall_backdrop`: `{"mode": "fitted", "behind_m", "spacing_m", "cell_m", "min_cover", "dilate", "judge" ("novel"|"train"),
"novel_frac", "judge_cell_m", "novel_edge_m", "novel_views" (when judge is novel), "planes_used": [plane id], "seethrough_train_m2",
"faces": {id: {"kind", "seen_m2", "seethrough_m2", "seethrough_train_m2", "backdrop_m2", "samples", "skipped"?}}, "added", "seen_m2", "seethrough_m2"}` (`added` is also added to the total).
Fitted discs: on fitted walls in `walls/planes.json` (same sources as seed), `fill.wall_behind` (1.5 cm) behind the plane, on cells seen by training cameras with `repair.seethrough_cells`
coverage < `fill.wall_min_cover` (+1 cell around), outside door holes, color = `walls/facetex` photo projection. Only when planes.json `source_identity` matches the fill model.
`fill.wall_judge: novel` (default): in addition to those cells, 10 cm cells where at least `fill.wall_novel_frac` of novel-view rays (`repair.novel_views`, same method as `wall_seethrough.novel` above)
have coverage < `wall_min_cover` (including cells seen only by novel views, colored from the nearest photo texel; plane edges and within 15 cm of door holes are excluded from the novel-view test). `train` = the older behaviour.
`fill.wall_floor_ceiling: true` (default): discs on fitted floor and ceiling planes too, with the same criteria (1.5 cm below/above the plane). The floor/ceiling hole backdrop (at plan height) is unchanged.

### link/ (written by link)
- `link/link.json`: `{"version":1, "ref", "order", "gauge_fit", "sections": {section: {"matrix_4x4" (section → building, final), "start_matrix_4x4" (merge's layout.json), "vs_start": {scale, yaw_deg, dxy}, "fit", "images", "weak_init", "is_ref", "pinned"?}}, "contacts": [{a, b, xy, z?, kind: door|cameras, n, tracks}], "reproj_px", "warnings" (qa link gate), "notes" (weak contacts etc., report only)}`. `init_align.json` has per section `attempts` [{tag: contacts|camera_contacts|broad, registered, fit, rejected}] and `used`
- `link/building/sparse/0`: images of all sections (`<section>__<image>`), building coordinates (the reference section refit to its start placement)
- The rest (`db.db`, `img_all/`, `align_*`, `full/`, `contacts.json`, `init_align.json`) are working files for resuming. If the merge placement changes, they are moved to `link_prev_<time>` and it starts over.
  `start.json` (12-20) `{"version": 2, "start": {section: matrix}, "models": {section: model_identity (image count + images.bin sha1)}, "pinned": [...]}`: a section registered again or pinned/unpinned also starts over (an older start.json, only matrices, is compared on the matrices).
- Contacts (12-20): camera contacts need cameras within `contact_m` horizontally and 1.5 m in height (`sfm_link.MAX_DZ`; another floor is no contact) and carry `z`; cross-pair images near a contact are taken on the same floor. A group of close cameras longer than 2 x contact_m is cut into 2 x contact_m cells along its principal axes, one contact per cell at the medoid of its cameras (cells with < 25% of the largest join the nearest); smaller groups are one contact at their mean as before. A section left weak (start placement) after the first pass is tried once more against the sections placed after it (`retried`). A section with no contact at all is a note, not a warning (qa link gate).

### joint/ (written by joint)
- `joint/data/`: `images/<section>__<image>` (hard links to section data_clean), `sparse/0` (link model; if absent, section models moved by the merge placement), `init.ply` (merged/parts moved per section by D = M_link·M_merge⁻¹, opacity logit ≤ joint.max_opacity_logit, Brush header)
- `joint/building.ply`: final PLY (if present, `Project.final_ply()` returns it, else merged/building.ply)
- `joint/joint.json`: layout (link|merge), images, init (count, parts, clamped_opacity, moves), max_splats, health (count, nan_rows, inf_rows, translucent_ratio, opacity_q10_50_90), holdout_psnr
- `joint/holdout.json` (joint.holdout_frac > 0): scores on held-out contiguous trajectory chunks (trainers/chunksplit.py)

### qa.json (written by qa)
- `{"version":1, "ply", "settings", "health", "gates": {health, budget, translucent, holdout?, registration?, placement?, link?}, "door_fog"?, "holdout"?, "partly_registered"?, "link_warnings"?, "warnings", "ok"}` — warnings only; results are left as they are
- `settings`: the `qa` settings used (without `enabled`); qa reruns when they change. `placement` is false when a section is only `auto_beside` (put beside the others); `registration` is false when a section is only partly registered.
- qa also reruns when the final PLY or `link/link.json`, `merged/layout.json`, `joint/holdout.json` or `floorplan/plan.json` is newer than qa.json (`stages/qa.qa_inputs`).

## 5. Function shapes

```python
class Stage:
    name: str                      # "extract" ...
    scope: "section" | "project"   # merge, report are project
    uses_gpu: bool                 # if True, the runner runs only one at a time
    def outputs(self, ctx) -> list[Path]   # files that decide whether it is done
    def is_done(self, ctx) -> bool         # default: True if all outputs exist
    def run(self, ctx) -> StageResult      # failure is StageResult(ok=False, message=...) instead of an exception

class TrainerAdapter:
    name: str
    def detect(self, exe) -> TrainerInfo           # version, whether --help has the needed options
    def presets(self) -> dict[str, Preset]
    def command(self, exe, data_dir, out_dir, preset, gpu, eval_split=True) -> list[str]
    required_options: list[str]                    # every long option used by command, presets and finetune (must appear exactly in --help; a prefix match counts as missing)
    def find_result(self, out_dir) -> Path | None  # final PLY
```

`ctx` is `StageContext(project, section, cfg, log)`. Stage order: extract → prior → poses → register → diagnose → walls → train → snap → cleanup → repair → fill → finetune → (after all sections) merge → link → joint → qa → report. `walls`·`snap`·`repair` run only in floor-plan-coordinate sections; `cleanup` runs in all sections (`config.cleanup_on`: by default Brush only).
`finetune` runs when `finetune.enabled` and the trainer supports it (`TrainerAdapter.finetune_unsupported == ""`, `finetune_options`·`finetune_command`). `prior` runs only when both `plan.json` and `path.json` exist. `poses` runs only with `register.mode: external` and no directly supplied external poses.
Running without a route (`stages.register.route_free` = "import" | "external" | None): with `sections[].import_model`, extract·prior·poses do not run (register imports);
with `register.mode: external` and path.json missing, unreadable or lacking checkpoints at 45° turns (`pathing.has_checkpoints`), prior does not run (external poses are only leveled; placement comes from the merge room hint).
GUI `/api/project` sections[] carry `route_free`·`import_model` (instead of a route, one click on "which room is this video?"; the 3-step to-do list does not ask for a route).

## 6. Working rules

- Never guess external tool option names. Check them with `--help`/`-h` and write the checked version in a code comment.
- Keep GPU checks during development short (5,000 training iterations). Long training runs go one at a time.
- Add new dependencies to `pyproject.toml` and give the reason in the commit message. Discuss system installs (CUDA, Visual Studio, etc.) with the maintainers first; contributors' machines are not changed silently.

## External poses and training runs (0.2.1)
- register.json `external` (register `mode: external`): `fingerprint` (poses digest), `source_id` (name/size/mtime of the
  pose files, cheap check), `input` counts (`nonfinite_dropped`, `invalid_dropped`, `bad_K_dropped`). A register.json written
  by 0.2.0 has no fingerprint: if every pose file is older than register.json it is filled in with
  `fingerprint_backfilled: true` (register stays done); if any is newer, register runs again. Different fingerprint = redo.
- train run.json `last_export`: the last export step the trainer will write when `--export-every N` does not divide the step
  count (floor(total/N)*N). Written only when it differs from the step count; the stopped-early check compares against it.

