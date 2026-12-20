# IndoorGS Technical Report

English version of [TECH_REPORT.md](TECH_REPORT.md) (Korean).

A pipeline that turns indoor video into one 3D Gaussian Splatting model (PLY) in a single building coordinate frame.

- Written: 2026-12-14
- Code covered: `indoorgs` branch (after 06e417b)
- Related documents:
  - Usage: [USAGE_EN.md](USAGE_EN.md)
  - Settings: [SETTINGS.md](SETTINGS.md)
  - Project overview: [../README.md](../README.md)
- Source of the numbers: internal measurement notes (not published)

---

## 0. Summary

| Item | Description |
|---|---|
| Input | One video per section (tested with Osmo Pocket 3 4K). Optional: photo of an evacuation map or a DXF/SVG floor plan, a rough walking route, tape-measure values |
| Output | `joint/building.ply` (one 3DGS for the whole building), `qa.json` (quality checks), `report.html` |
| Run | One line, `indoorgs run <project>`, or "Build" in the local web UI |
| Core structure | Per-section registration and training → merge → SfM-level linking and whole-building BA (link) → one training run over the whole building (joint) → quality checks (qa) |
| Headline result (second capture, 5 sections, 7,192 images) | link + joint stages PSNR 29.23 on 720 fixed views that were also used in training (best manual result joint10c: 29.19, cross-evaluation symmetric, i.e. the same quality; the previously adopted merge41: 23.31). This run (pipe3) ran only link, joint, qa and report on a copy of a hand-tuned project (LichtFeld section splats, non-default `link.plan_doors: false`, qa `ok: false`). True held-out (720 views left out of training): 26.45 (link placement) vs 26.09 (hand placement), see 4-1 |
| Generality | Preliminary, first capture (6 sections), experiment script: held-out +0.69 dB vs. hand placement, all of it in the door chunks (+2.43 dB); one seed, start PLYs trained on the held-out images, start = hand layout minus one correction (see 4-3) |
| Code size | About 42,000 lines of Python and about 1,250 tests (including fake COLMAP/Brush, Linux), counted 2026-12-20 |
| Commercial use | The default path uses only COLMAP (BSD) and Brush (Apache 2.0). Non-commercial tools (LingBot, Difix) and GPL (LichtFeld) are optional. No full real run on the default COLMAP + Brush path has been measured yet |

---

## 1. Goals

### 1-1. The problem
- The target is one basement floor of a university building (the validation building): white walls, dark corridors and rooms. The result is used as the backdrop of a Unity VR game.
- White walls have almost no feature points (texture). So registration tools that link photos through feature points (COLMAP, RealityScan, etc.) all fail in the same places.
  - **Camera teleporting / folding**: similar white corridors get linked to each other by mistake.
  - **See-through / semi-transparent walls**: a wall covered by another section is trained semi-transparent, so you can see through it.
  - **Section seams**: merging per-section PLYs leaves fog or curtains in doorways, and the placement has to be aligned by hand.
- Existing tools were not enough.
  - Phone apps / cloud services: limited to one room, or paid, and registration failures cannot be fixed.
  - Postshot: PLY export is paid.
  - LiDAR rigs: need separate hardware.

### 1-2. Goals
1. **Quality**: a sharp PLY with little see-through or semi-transparency, and natural seams (doors) between sections.
2. **Automation**: one button, no manual correction (translation, rotation, scale).
3. **Generality**: the same procedure for anyone's video, not just the developer's own captures. No capture rules are imposed.
4. **Commercially usable**: no non-commercial or GPL dependency on the default path.
5. **VR-ready**: splat budget (about 15 million), no NaN, walls that do not break up when seen up close.

---

## 2. System overview

### 2-1. Stages (in run order)

This is the order of `all_stages()` in `stages/base.py`. Finished stages are skipped. With `--rerun <stage>` the run restarts from that stage, and the old results are kept in a `_prev_<time>` folder.

| # | Stage | Scope | What it does | GPU |
|---|---|---|---|---|
| 1 | extract | section | Pick sharp frames from the video. Based on scene change, automatically thinned to at most 1,100 images | – |
| 2 | prior | section | If a floor plan / route exists, make a position hint (±0.5 m) for each image | – |
| 3 | poses | section | (Optional) initial poses from LingBot-Map | ○ |
| 4 | register | section | COLMAP registration: two-pass registration, pair verification, fold check, revisit refinement, recovery from neighbouring frames | ○ |
| 5 | diagnose | section | Check reprojection error, teleports, rotation jumps, revisit double images. Remove only images with evidence of being wrong | – |
| 6 | walls | section | Refit floor-plan wall planes to registered points, seed initial points on wall planes | – |
| 7 | train | section | Per-section training with Brush (default) or LichtFeld | ○ |
| 8 | snap / cleanup / repair | section | Post-training cleanup (floater cleanup on for Brush, the rest off by default) | – |
| 9 | fill | section | Photo-coloured backing layer only in wall/floor/ceiling cells training did not cover | – |
| 10 | finetune | section | Short retraining to recover post-processing loss (1,000 iterations) | ○ |
| 11 | merge | project | Merge section PLYs in floor-plan/layout coordinates, align seams, split overlaps, handle far-floating splats | – |
| 12 | **link** | project | Match images across section contact points → initial alignment → whole-building bundle adjustment | CPU |
| 13 | **joint** | project | Train the whole building with Brush in one run using all images | ○ |
| 14 | **qa** | project | Check NaN, budget, translucency, door fog, held-out, link warnings → `qa.json` | – |
| 15 | report | project | `report.html` (image count table, per-stage results, warnings) | – |

### 2-2. Project folder and settings
- All settings are in one file, `project.yaml`. It runs on defaults; harder options are hidden under "Advanced".
- `indoorgs init` finds COLMAP, Brush and LichtFeld automatically and writes them in.
- Folder layout:
  - `sections/<section>/` holds frames, register, train and fill.
  - `merged/`, `link/`, `joint/`, `qa.json`, `report.html` are project-wide results.
- Stages exchange data only through agreed files. So any stage can be rerun on its own or swapped out.

### 2-3. How to use it
- **CLI**:
  - `init`: create a project and find tools.
  - `check`: check tools and videos.
  - `status`: show a section × stage table.
  - `run [--section] [--until] [--rerun]`
  - `gui`
- **Local web UI** (FastAPI, 127.0.0.1): a single Photoshop-style screen.
  - Tools on the left (V R D P M H), plan / 3D / finished result in the middle, layers and properties on the right, video timeline at the bottom.
  - Drag in the evacuation-map photo and videos, roughly draw the path you walked, then press Build.
  - Autosaves; Ctrl+Z undoes. A run can be stopped midway.
- **Windows**: double-click `windows/install.bat` → `new_project.bat` → `IndoorGS.bat`.

---

## 3. Implemented features (capabilities)

Validation level of each feature is marked as:
- **[real]**: confirmed on real capture data
- **[synthetic]**: confirmed only on synthetic scenes / fake tools
- **[optional]**: off by default

### 3-1. Spatial input (floor plan, route)
- **Floor plan import**:
  - Converts DXF/SVG wall lines to room polygons [synthetic].
  - Finds the border of an evacuation-map photo automatically and drafts rooms, corridors and doors [real]. On a real evacuation map it found 1 corridor, 22 rooms and 9 doors; 16 of 19 numbered rooms got a correct box.
- **Box editing**: add, move, resize and rotate rooms, plus door openings. Moving a room moves the doors on its walls. A check list on the right reports problems.
- **Route**: roughly draw the path you walked. It is used only as a ±0.5 m hint per image, and designed so that drawing it 2.5 m off does not break the result [synthetic].
- **Automatic scale**:
  - Rough scale from the door width on the evacuation map, corrected with the "camera height above the floor" in the video (1.4 m assumed). In synthetic tests, with the plan scale off by 0.4–1.4×, the final scale error was −6.3% to −0.6% [synthetic].
  - If a tape-measure value (`scale.known_length`) is given, only that is used [optional].
- **Capture scope**: the rooms captured in each video are detected automatically. They can be corrected by clicking in the UI.
- Floor plan and route are both **optional**. Without them, the pipeline runs on COLMAP alone plus layout.

### 3-2. Registration (register)
| Feature | Description | Effect |
|---|---|---|
| Two-pass registration + pair verification | Delete image pairs inconsistent with the first-pass poses, then register again | Fake pairs 4,960 → 87, wrong images 178 → 0 [synthetic] |
| Plan-prior registration | With priors, COLMAP `pose_prior_mapper` | Corridor 1 PSNR 22.86 → 24.98 (with floor plan and route) [real]. Single run, different image sets (942 vs 1,086), registration flagged as folded: indicative only |
| Fold check + problem range report | Threshold matched to route error. Reports the image-number range | False alarms 22/22 → 0/22, real folds 21/21 caught [synthetic] |
| Levelling | Fix corridor axis tilt using the gimbal's level | Max 175° → within 0.1° [synthetic] |
| Revisit refinement | With the second-pass model, re-pick distant pairs, re-triangulate and refine 5 times | Double image 20 cm → 0.2 cm [synthetic] |
| Recovery from neighbouring frames | Predict dropped or jumped images from good neighbouring frames and register them again | Training images 214 → 265, 0 wrong images let in [synthetic] |
| Near-prediction re-registration guard | Images re-attached at the end are accepted only within 0.3 m / 10° of the prediction | Block drift 3.4 m → 2 cm [synthetic] |
| External initial poses (LingBot) | `register.mode: external` | On two corridor sections (1 and 2), registration was 3.5–4.7× faster with the same or better result [real, optional, non-commercial] |
| Avoiding COLMAP traps | sequential `quadratic_overlap 0`, thinning to 1,100 images | Fixed a 10-hour stall matching 3,333 images [real] |

### 3-3. Diagnosis (diagnose)
- Images are not removed just for being far from the route or plan; that only raises a warning.
- Images are removed only with evidence that the image itself is wrong: reprojection error, teleport, rotation jump, too few observations, fold verdict.
- Revisit check: warns about double images using the 3D distance of the same point at a revisited spot.
- Results appear in the report's image count table (extracted → registered → recovered → removed → trained) with reasons and ranges.

### 3-4. Walls (walls, fill)
- **Wall plane refit**: corrects floor-plan wall plane positions using registered points. 12/12 planes, 0.5 cm mean [synthetic].
- **Wall plane seed points**: seeds initial points on planes with no SfM points, such as white walls. +3.0 dB [synthetic].
- **Wall backing layer** (fill): 1.5 cm behind the fitted wall plane, photo-coloured discs are laid only in cells training did not cover.
  - Floors and ceilings work the same way.
  - Coverage is judged from novel viewpoints.
  - Walls with holes +6.0 dB, loss on normal scenes 0–0.06 dB [synthetic].
- **See-through metrics**:
  - Novel-view see-through (`walls/repair.novel_seethrough`)
  - VR-view see-through (`walls/vrview.py`, eye heights 1.6 and 1.2 m)
  - Pixel pink metric (`pixel_holes.py`). It reproduces the ranking from real visual inspection in SuperSplat and is used as the decision criterion [real].

### 3-5. Training (train)
- **Brush 0.3.0** (default, Apache 2.0)
  - Baseline: 1920, 3 million, SH2, 30,000 iterations. Kept as is.
- **LichtFeld** (optional, GPL)
  - On the same data, +0.9 dB over Brush, translucency 84 → 45% [real]. One section, one run; training took 46 vs 24 min.
- **Final training uses all images** (`eval_split: false`)
  - `eval_split: true` only when measuring PSNR separately.
- **Fixed evaluation images** (`eval_list: auto`)
  - Lets runs be compared even when the number of registered images differs. This is an option used with `eval_split: true`; the current default of `eval_list` is `null` (every 8th registered image).

### 3-6. Merge (merge)
- Merges directly in floor-plan coordinates. Without a floor plan, layout.json is used.
- Seam alignment:
  - Automatic alignment by floor level, wall direction and seam walls. 1.2 m offset → 0.3 cm [synthetic].
  - Alignment by matching seam images to each other (`seam_image_align`). 61 cm → 1.7 cm [synthetic].
  - If it snaps to a similar but different door and leaves the room, that alignment is discarded.
- Automatic room orientation: when there is no door, candidates where the start/end of the video enter the corridor are preferred. All 4 rooms in the second capture were correct [real].
- Overlap split: each splat is assigned to the section whose walking path is closer. Blurry overlap 11,000 → 0 [synthetic].
- Far-floating splats: only those outside floor-plan rooms + 3 m are handled.
  - The default `far_action: keep` leaves the background shell as is. This shell hides what is behind semi-transparent surfaces.
  - `pull` pulls them in and shrinks them; `drop` deletes them.
- GUI "adjust position": drag to move (0.1 m) and rotate (1°) → `manual_offset.json`.

### 3-7. Building link (link)
Per-section registration gives each section its own coordinates. link ties them into **one COLMAP model**.
1. **Find contacts** (`find_contacts`): in the starting placement (merge), find places where cameras of two sections come within 2.5 m.
   - Floor-plan doors are also used as contacts, but only between sections that actually have cameras in the rooms on both sides of that door (`door_sides`).
2. **Automatic reference section**: the section with the most contacts is the reference; the others are attached in BFS order.
3. **Features and pairs**: features are extracted per section and camera. Pairs come in three kinds.
   - Within a section: covisibility k=12 + 3 temporal neighbours
   - Between sections: around contacts
4. **Initial alignment** (`_align_one`): attach with `image_registrator`, then fit sim3 (rotation voting + least squares + outlier removal).
   - Acceptance (`judge_fit`): at least 10 inliers, inlier ratio at least 0.3, spread at least 0.5 m, scale 0.8–1.25.
   - On failure, retry with contacts → camera contacts → whole sample, in that order.
5. **Whole BA**: init → triangulation → BA → triangulation → BA.
6. **Gauge**: fixed to the starting placement of the reference section.
   - Results are `link/building/sparse/0` and `link.json`.
   - `link.json` holds per-section translation, rotation and scale, shared 3D point counts per contact, warnings and notes.
7. Other:
   - Intermediate results are cleaned up automatically (46 GB → 29 GB). Resuming is supported.
   - If the starting placement changes, the old work is moved aside.

Real results [real]:
- On the second capture, the placement of four rooms was recovered with no manual correction.
- room3, previously wrong at −46° / ×0.607, became +0.13° / ×0.988. The manual step2 is +0.06° / ×0.987.
- With the adopted start (section splats), the link placement is +0.36 dB held-out over hand placement (3 seeds, see 4-1). With an SfM-point start, changing only the placement gave +0.49 dB.

### 3-8. Whole-building training (joint)
- All section images are gathered into one folder as `<section>__<name>` hard links, and Brush is trained once with the link model.
- **Starting point**:
  - Per-section results (`merged/parts/<s>.ply`) are moved by D = M_link·M_merge⁻¹ and used.
  - Without parts, the layout's PLYs are used; failing that, the current results of this project's sections. In that case they are cut with the same bounds as merge (`merge.split_bounds`) before starting (`bounds_keep`).
  - Without the bounds cut, overlaps remained as semi-transparent layers: door fog +59%, qa failed (fifth run). Starting from the cut gave 29.46 and passed qa (sixth run) [real].
- **Stabilization**:
  - Initial opacity logit clamped to ≤ 15. NaN/inf in joint7 went to 0.
  - Splat cap ≥ starting count. Brush crashes if the cap < starting count.
  - If the starting count exceeds Brush's limit of 16,776,960, the most transparent splats are cut first to get to 16 million or fewer.
- **Held-out score** (optional, `holdout_frac: 0.1`):
  - Per section, 3 time-contiguous chunks (1 near a door + 2 along the path) are left out of training; a separate training run measures PSNR on them.
  - The common "1 in every 8 images" scheme overstates quality because neighbouring frames are nearly identical.
- Results: `joint/building.ply`, `joint.json` (source of the starting PLY, number cut, number of clamped opacities, health check).

### 3-9. Quality checks (qa)
| Gate | Criterion (default) |
|---|---|
| health | 0 NaN/inf rows |
| budget | splats ≤ 15 million (VR budget) |
| translucent | fraction with opacity < 0.5 ≤ 92% |
| door_fog | number of semi-transparent splats within 0.6 m of floor-plan door centres (reported) |
| holdout | at least `min_holdout_psnr`, if given |
| link | per section, at least one contact with 50 or more shared 3D points; no large shifts or weak initial alignments |

- The result is `qa.json`. It only warns and does not block the run.
- Weak contacts are written separately as notes, not warnings.

### 3-10. Development and operation features
- **Resume**: completion is judged per stage. Only the failed section stops; other sections keep running.
- **Preservation**: `--rerun` creates a new numbered folder and keeps the old result as `_prev_`. Source data is never overwritten.
- **Automatic tool discovery and checks** (`init --search`, `check`): also checks the LingBot install state.
- **Tests**: about 1,250 (counted 2026-12-20). Fake COLMAP/Brush test link recovery (true placement sim(1.05, 30°), starting 8° / 0.5 m off), joint starting-point move, the retry ladder, fallback paths, and more.

---

## 4. Performance and results

### 4-1. Fair comparison (second capture, 720 held-out images excluded from training)
| run | Placement | Starting point | held-out PSNR |
|---|---|---|---|
| joint10r | hand placement | SfM points | 25.88 |
| joint9h | hand placement | section splats | 26.09 (2 seeds) |
| joint10 | SfM link | SfM points | 26.37 (98.7% translucent) |
| **joint10b** | **SfM link** | **section splats** | **26.45** (3 seeds, 26.43–26.48) |

- Placement effect with the adopted start (section splats): joint10b − joint9h = +0.36 dB, 6–7× the seed noise (≤ 0.05). With an SfM-point start (joint10 − joint10r): +0.49 dB.

### 4-2. Final candidates (trained on all images)
PSNR here is on the same 720 fixed views, which were also used in training, so it is not a held-out score.

| run | PSNR | Fog at 7 doors | Translucent | Splats |
|---|---|---|---|---|
| merge41 (previously adopted) | 23.31 | 759,829 | 63.1% | 13.18M |
| merge51 (best of the merge line) | 27.99 | 465,078 | 82.7% | 10.76M |
| joint10c | 29.19 | 697,106 | 87.4% | 15.00M |
| joint10c_p | 28.60 | 407,453 | 82.5% | 10.78M |
| joint10c_gp | 28.43 | 467,851 | 82.3% | 10.90M |
| **pipe3 (link + joint stages)** | **29.23** | 642,607 | 88.1% | 15.00M |
| pipe3_p (pruned) | 28.63 | 377,424 | 83.3% | 10.67M |
| pipe6 (fallback path without parts) | 29.46 | 748,863 | 87.3% | 15.00M |

- pipe3 is the same quality as the best manual result (joint10c). Cross-evaluation is symmetric at 26.87 / 26.85.
- pipe3 was not a full run from video: only link, joint, qa and report ran, on a copy of a hand-tuned project whose section splats were trained with LichtFeld. It used `link.plan_doors: false` (the default is true), and qa reported `ok: false` (two weak contacts). No full real run on the default COLMAP + Brush path has been measured yet.
- pipe6 uses different link cameras (reference room5), so its +0.23 PSNR is weak evidence of being better. Door fog is +8–32% higher than pipe3 at all 7 doors. So pipe3 is kept, and pipe6 serves to validate the fallback path.

### 4-3. Generality (first capture, 6 sections, preliminary)
- Held-out +0.69 dB vs. hand placement, +2.43 dB near doors. Yaw difference from hand placement is within about 1°.
- Preliminary: one seed. The starting PLYs were trained on all images, held-out ones included. The whole gain is in the door chunks (path chunks −0.18 dB). The start was the hand layout with one hand correction removed. It was run with an experiment script, not the pipeline.

### 4-4. Time (RTX 5090)
| Stage | Time |
|---|---|
| Section registration (COLMAP two-pass, about 1,000 images) | 3–4 hours |
| Section registration (LingBot initial poses) | 40–67 min |
| Section training (Brush) | 17–23 min |
| link (7,200 images, BA on CPU) | about 8 hours |
| joint (30,000 iterations) | about 30 min |

---

## 5. Design decisions and rejected methods

| Method | Result | Decision |
|---|---|---|
| Refining merge rules (merge33–42: split, wall backing, door slab cleanup) | Diminishing gains with each experiment | Switched to joint |
| Training straight from SfM points (skipping section training) | 98–99% translucent, dark smears | Rejected. Section results used as the starting point |
| Difix3D post-processing | Does not fix see-through, paints things that are not there. Non-commercial | On hold |
| Depth loss (MoGe-2) | Better numbers, but white walls turn hazy | Not used |
| Depth seed points | 0.15% of points added, more floor see-through | Off by default |
| global mapper | Folds of up to 121 images | Not used |
| Route-anchored registration (anchored) | 3.5× faster but tilt wobbles 0.1–4° | Experimental |
| ALIKED / LightGlue | More images registered, but 40% fewer 3D points and the same teleports | Kept SIFT |
| LingBot poses alone | Same path shape but not enough revisit precision | Initial poses only |
| Imposing capture rules | Does not match user needs | Not done. The pipeline absorbs it instead |

---

## 6. Licenses

| Component | License | Where |
|---|---|---|
| COLMAP 4.2.1 | BSD | default |
| Brush 0.3.0 | Apache 2.0 | default |
| splat-repair (some code taken) | Apache 2.0 | `walls/repair.py`, `walls/cleanup.py` |
| LichtFeld Studio | GPL | optional (called as a separate executable) |
| LingBot-Map 2.0 | CC BY-NC | optional (non-commercial) |
| Difix3D | non-commercial | not used |

License files are in `licenses/` and `NOTICE`. Tool versions: [TOOLS_PIN.md](TOOLS_PIN.md).

---

## 7. Limitations

1. **Not yet checked on a VR headset**: fps of 15M splats and shimmer seen up close have not been checked. The final PLY will be chosen after a headset comparison.
2. **link is slow**: the Ceres in this COLMAP build has no CUDA, so BA runs on the CPU. 7,200 images take about 8 hours.
3. **Section training is still needed**: training straight from SfM points gives over 98% translucency. So total time is "section training + joint".
4. **Translucent fraction itself is high** (82–88%): visible see-through was reduced with the background shell and joint, but there is no way to raise surface opacity directly. Brush has no option that makes surfaces more opaque (its `--opac-loss-weight` only pushes opacity down).
5. **Recovery from a badly wrong starting placement**: both captures started from a roughly correct placement. A badly wrong start is covered only by the whole-sample retry and has not been confirmed on real data.
6. **Door fog on the fallback path**: starting without merged/parts (pipe6) gives equal quality but about 17% more door fog than pipe3. The cause (difference in cut bounds near doors) needs to be confirmed by a direct comparison with the same link cameras.
7. **No exposure correction**: brightness differences between sections are absorbed by training. (Since this was written, an optional per-image exposure gain was added: `train.exposure` / `joint.exposure`, off by default.)
8. **Scale**: without a tape-measure value, scale depends on the assumed 1.4 m camera height. A ±10 cm difference in handheld height changes scale by ±7%.
9. **Data coverage**: real validation is a single building (captured twice). Glass, mirrors, stairs and multiple floors have not been tested.
10. **Windows-centred**: real runs were done only on Windows: the full set on an RTX 5090, two sections on an RTX 5070. On Linux only the tests were run.

---

## 8. Future work

### 8-1. Before / right after submission (required)
1. **VR headset selection**: compare joint10c_gp / joint10c_p / pipe3_p against the merge51 baseline. If fps is short, use a pruned version (about 10.7 million).
2. **Door-fog comparison on the fallback path**: train the pipe6 settings with the third run's link (same cameras as pipe3) to settle the door-fog difference (optional).

- **Synthetic scene validation (InteriorGS, optional)**: on scenes from InteriorGS (a dataset of 1,000 indoor 3DGS scenes with floor plans and labels),
  generate walking paths and render several overlapping captures (`experiments/interiorgs/walk.py`). Run these captures through
  IndoorGS without a floor plan and compare automatic placement and scale errors against the ground-truth paths. The data is for non-commercial research and may not be redistributed,
  so the repository holds only the tools, not the scenes or renders. Cite the dataset when publishing results.

### 8-2. Speed
3. **GPU BA**: use COLMAP built with CUDA Ceres, or GLOMAP / another BA engine. The goal is to cut link from 8 hours to under 1 hour.
4. **Narrow the BA scope in link**: sections are already registered internally. So try a local BA that frees only images near contacts and fixes the rest.
5. **Review replacing the default registration engine**: the LingBot initial-pose approach was 3.5–4.7× faster on two corridor sections. But LingBot-Map 2.0 is non-commercial, so a commercially usable learned pose model is needed. LingBot-Map 1.0 (Apache-2.0, github.com/Robbyant/lingbot-map) is an untested candidate.
6. **Lighter revisit refinement**: it takes half of the external registration time.

### 8-3. Quality
7. **Surface opacity**: a way to lower the translucent fraction directly is needed. Options: a trainer that supports opacity regularization or background randomization, or contributing to Brush.
8. **Door-fog-specific handling**: today a global prune (opacity < 0.1) cuts fog by 40%. Handle only inside door boxes, or automate door-leaf transplanting (the joint10c_gp approach).
9. **Exposure and white-balance correction**: match brightness between sections and videos before training, or use a trainer with per-image exposure correction.
10. **joint without section training**: solving why the SfM-point start failed (initial translucency getting stuck) would cut total time a lot.

### 8-4. Generality and robustness
11. **Other buildings and cameras**: test phone video, 360 cameras, glass and mirrors, multi-floor buildings.
12. **Recovery from a badly wrong starting placement**: contacts must be found automatically without a floor plan or layout. Use image-retrieval-based place recognition to find contacts between sections.
13. **More scale cues**: cross-section consistency checks such as door width and ceiling height already exist. Feed them into scale estimation, and use a commercially usable depth model instead of LingBot depth.
14. **qa as a gate**: today it only warns. Add options to retry automatically (pruning, cap adjustment) or stop when a criterion is exceeded.

### 8-5. Productization
15. **Simpler install**: download COLMAP and Brush automatically and pin versions. Also pick per-GPU defaults (8 GB / 12 GB / 32 GB) automatically.
16. **VR export stage**: coordinate conversion for Unity, LOD / zone-split PLYs, compressed formats such as SPZ.
17. **Show link / joint results in the GUI**: contacts, shared point counts, per-section moves and qa warnings on the floor plan.
18. **Docs and licensing**: write the user guide in English as well, and warn about licenses when optional tools are turned on.

---

## 9. Reproduction

```
pip install -e ".[all,dev]"                 # or windows/install.bat
indoorgs init <project> --search <tool folder>
indoorgs check <project>
indoorgs run <project>                      # results: joint/building.ply, qa.json, report.html
indoorgs run <project> --rerun joint        # rerun from joint (old results kept)
PYTHONPATH=src python -m pytest -q           # tests
```

Key settings (`project.yaml`):
```yaml
link:  {enabled: true, plan_doors: true, keep_work: false}
joint: {enabled: true, layout: link, init: parts, max_splats: 15000000, holdout_frac: 0.0}
qa:    {max_splats: 15000000, max_translucent: 0.92}
```

Note: in the current code the default for `joint.max_splats` is `null`, meaning the GPU budget (`gpu.joint_budget`: 15 million on a 32 GB GPU, less on smaller GPUs). The value 15000000 above is what was used on the RTX 5090. See [SETTINGS.md](SETTINGS.md) for all defaults.

Module locations:

| Feature | File |
|---|---|
| Stage runner | `src/indoorgs/stages/base.py` |
| Registration | `stages/register.py`, `colmap/*.py` |
| Walls | `stages/walls.py`, `walls/*.py`, `stages/fill.py`, `fillcore/` |
| Merge | `stages/merge.py`, `seams.py`, `placement.py`, `colmap/seam_register.py` |
| Building link | `stages/link.py`, `colmap/sfm_link.py` |
| Whole-building training | `stages/joint.py`, `trainers/brush.py`, `trainers/chunksplit.py`, `trainers/evalsplit.py` |
| Quality checks | `stages/qa.py` |
| Floor plan | `space/*.py`, `gui/plan_import.py` |
| UI | `gui/server.py`, `gui/static/` |
