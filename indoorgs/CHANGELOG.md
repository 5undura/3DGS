# Changelog

All notable changes to IndoorGS. Versions follow [Semantic Versioning](https://semver.org/). Before 1.0 any release,
patch releases included, may change behaviour or the project.yaml format; what you have to do after updating is
listed under "Upgrading" in that release.

## [Unreleased]

### Added: LingBot-Map 1.0 fallback for fast registration
- With `register.mode: external`, the poses stage uses LingBot-Map 2.0 when it is installed and otherwise
  LingBot-Map 1.0, whose code and weights are Apache-2.0, so commercial users get learned poses too.
  `tools.lingbot_version: auto | 2 | 1` (default `auto`) picks the version. 1.0 has its own
  `tools.lingbot1_python`, `lingbot1_repo` and `lingbot1_checkpoint` keys. `indoorgs init` and the GUI's
  New Project find a 1.0 clone separately from a 2.0 clone and never mix their keys.
- 1.0 runs `demo_render/batch_demo.py --no_render --save_predictions`. Its per-frame predictions are converted to
  the 2.0 output layout, with 1.0's own resize and crop rule used for intrinsics and depth. Depth
  (`register.lingbot_depth`) works with 1.0 too. Its raw output is kept under `external/lingbot/raw`.
- `indoorgs check` and the GUI show which version will be used and its licence. A 2.0 run that fails is not
  retried with 1.0: the message says 1.0 is installed and how to select it.
- The pose fingerprint includes the version, so switching between 1.0 and 2.0 makes register run again. 2.0
  fingerprints are unchanged.
- The 1.0 path is tested with a fake `batch_demo.py` only; a real GPU run is still to be done. See
  `docs/LINGBOT_V1.md` for sources, licences and what to verify.

## [0.2.1] - 2026-12-20

### Upgrading from 0.2.0
- Trust each project once: run `indoorgs check <project> --trust` (or answer y in the GUI / at `indoorgs run`).
  Until then unattended runs (`indoorgs run` without a terminal, scripts, schedulers) stop with exit code 2.
- `plan.json` is checked more strictly (duplicate, missing or numeric door ids, door width 0, true/false as a
  number, an outline on one line). `check` and `run` then say "plan.json is invalid: <reason>. Fix it in the GUI
  editor (Floor plan) or by hand" and nothing runs until it is fixed.
- Hand placements made with 0.2.0: 0.2.0 wrote every `merged/layout.json` entry as `"source": "layout.json"`, so
  merge cannot tell a hand-placed section from the others and says so once. Set the hand-placed entry's `"source"`
  to `"manual"`, delete the other entries and run `indoorgs run <project> --rerun merge`.
- `qa.json` from 0.2.0 has no `settings`: status, the report and the GUI say "QA was written by an older version";
  the next `indoorgs run` re-checks it (only qa and report run). A `register.json` of `register.mode: external`
  without a pose fingerprint gets one on the next run when the pose files are older than it, else register runs
  again.
- New `register.min_registered` (default 0.3): a new registration whose model used holds fewer than 30% of the
  section's frames fails (with ways out) instead of going on; finished registrations are not re-judged. Set it to 0
  for the 0.2.0 behaviour.
- Training whose last export is below the requested step count now fails as "stopped early" (moved to
  `*_failed_*`) even with exit code 0. With `train.extra_args --export-every N`, the expected last export is the
  last multiple of N up to the step count (warned before training starts); use a divisor of the step count.

### Fixed: floor plan editor (12-20 review)
- Captured rooms follow the plan: renaming a room (or replacing the plan) moves the id in every section's
  `scope.json`, and a deleted room is dropped from it (the page says which sections lost captured rooms; rooms set in
  `project.yaml` are reported, not written). Build stops early when a section's captured rooms are all missing from
  the plan, instead of failing in the walls stage.
- Two tabs no longer overwrite each other silently: `GET /api/plan` and `GET /api/sections/<s>/path` answer an
  `X-IndoorGS-Rev` revision, the GUI sends it back on save, and a file changed elsewhere answers 409; the page stops
  saving and offers a reload. Callers that send no revision are not checked.
- Deleting every room now saves: `plan.json` is moved aside to `floorplan/plan_skip.json` (`plan_skip_2.json`, …; never
  deleted) through `POST /api/plan/clear`, and the project goes on without a floor plan.
- Undo / redo keep the route of the section the step belongs to (redo lost a route drawn in another section).
- Adjust position: `manual_offset.json` keeps keys it does not edit (e.g. `scale`) and its values (stored to 1 mm /
  0.001°, rounded only on screen); saving without a change does not rewrite the file.
- Doors relink to the rooms whose walls are within 0.3 m after a door drag and after rooms are added, moved, resized,
  turned or deleted; the checks warn about a door that joins one room while another room's wall is there too.
- Moving a room snaps the move to 0.1 m steps, not the room centre to the grid; hold Alt for no snap.
- Edits refused while a build ran (in the GUI or `indoorgs run` in a terminal) are saved when it ends.
- The example-project notice no longer covers the draft review's Replace / Add / Cancel buttons.
- Keyboard: rooms and doors are rows in the Layers list (Tab, Enter selects); arrow keys move the selected room or door
  (0.1 m, Shift 1 m), Delete removes it.
- Rejected property values and clicks on a handle without a drag add no undo step (they cleared redo). Room ids are
  letters, digits, `_` and `-` (as `SpaceModel`); ids already in a saved plan stay accepted. `plan.json` rejects
  duplicate, missing or non-string door ids, floor outlines without area and box sizes that are not positive.

### Fixed: LingBot path (fast registration, 12-20 review)
- A finished `register.mode: external` result is no longer kept on old poses: `register.json` `external` records
  the pose fingerprint (plus a cheap file id), and register runs again (old results moved aside) when the LingBot
  output or the `register.external_poses` folder now holds other poses — e.g. after a failed `--rerun poses`
  followed by a plain run. `stale_settings` reports it too.
- Relative `tools.lingbot_*` paths are made absolute against the project folder (current folder as fallback, as for
  section videos) before LingBot runs with its clone as working folder; `indoorgs check` and the GUI use the same.
- Damaged LingBot depth files (truncated npz, bad CRC, missing `raw_indices`) are a warning only; poses are still
  used, also when an existing output is adopted.
- `intrinsics` with a different count than `poses_c2w` is refused with a clear message; intrinsics with nan/inf or a
  focal ≤ 0 are ignored and the focal is the median of the rest (`bad_K_dropped`).
- A pose that is not a rotation is dropped like a nan pose (`invalid_dropped`) instead of failing the run; when every
  pose is invalid the message says the run diverged. Dropped counts are kept in `register.json`
  `external.input` and shown in `report.html`. Output without `poses_c2w` says it is not LingBot-Map 2.0 output.
- Timeout vs killed: `runner.ToolResult.timed_out` is set only when IndoorGS stopped the process; exit code -9
  without it is reported as "killed by the system (most likely out of memory)" with smaller-settings advice.
- `indoorgs init` / GUI LingBot discovery takes python, clone and weights from one install (venv inside or next to
  the clone) instead of mixing folders.
- Docs: the flashinfer shim is `indoorgs/_vendor/flashinfer_shim`; LingBot install steps in USAGE_EN.md and
  USAGE.md; a LingBot section in TROUBLESHOOTING.md.

### Fixed: floor plan import (DXF, SVG, photos, plan.json, 12-20)
- DXF: entity coordinates are converted from OCS to WCS (mirrored entities with extrusion 0,0,-1 no longer import
  mirrored); blocks (INSERT) are exploded recursively (depth 8); ARC, CIRCLE, ELLIPSE and SPLINE are approximated
  with short lines; ignored entities are counted by type in the warning.
- DXF units: the drawing extent is checked (2–2000 m). A missing, unitless or implausible `$INSUNITS` is guessed
  (mm / cm / m, or inch first when `$MEASUREMENT` is imperial) with a warning, and recorded as
  `source.scale = {"source": "default", "basis": "dxf_unit_guess"}`: `plan_trust` is then "weak" (wall search
  1.0 m, scale fitted from the video). Explicit plausible units or a scale the user gave stay "exact"; older dxf
  plan.json files (no scale record) keep "exact".
- DXF floors: entities more than 1.5 m apart in elevation are separate levels; the lowest is imported with a warning
  listing all levels, and the new `level` option (GUI: **Floor level** under Known size) picks another.
- DXF layers: frozen or switched-off layers are skipped (`include_hidden_layers` to keep them); the import result
  lists the layers (`layers`), and a `layers` option imports only the named ones.
- Door gaps: collinear gaps of 0.5–1.2 m between wall-line ends (`door_gap`, 0 = off) are bridged and recorded as
  doors, so a plan with door openings is no longer 0 rooms. Closed plans are unchanged.
- An outline containing exactly one room that fills it up to a wall thickness is dropped as the building outline.
- Speed: T-junction splitting uses a grid (same output; 4000 random segments 13.7 s → 0.1 s); more than 50,000
  loose segments are refused with a clear message; the GUI import runs in a worker thread so other requests keep
  answering.
- Photos: the size is read from the file header first; images over 400 MP are refused before decoding, images over
  16 MP are reduced for detection (corners, auto corners and px/m stay in file pixels; `source.image_scale`).
  Transparent backgrounds are composited on white, 16-bit images converted, light-on-dark plans inverted. A clearer
  message when no rooms are found.
- SVG: `translate()` without numbers and other malformed transforms are skipped with a warning; skewX/skewY are
  applied; `<use>` references are drawn; files are parsed from bytes (UTF-16 works); deeply nested groups no longer
  hit the recursion limit; XML errors give a plain message.
- Import options are validated: booleans must be true/false, `px_per_m` 2–2000, finite `snap_tol` / `min_area`,
  well-formed corners and scale points (no more 500s or silent garbage).
- plan.json: NaN/Inf, booleans as numbers, non-object rooms/doors and non-string ids are schema errors (400, not
  500); door width/height must be positive; checks report a self-intersecting floor outline (`self_intersect`,
  error); rooms on different floors (non-overlapping floor_z..ceiling_z) are not reported as overlapping.
- The import result has `size_m` / `size_note` and the draft bar and toast show "about W x H m" to sanity-check scale.

### Changed: result outputs (report, qa, status, GUI, 12-20)
- report.html starts with a result card: verdict (Good / Needs attention / Failed / Not finished / Not checked),
  final file (project-relative) and size, splat count, semi-transparent share against `qa.max_translucent`,
  held-out score, and a table of every quality check with its plain name, value, limit, meaning and fix.
- A qa.json older than the final PLY or its inputs (the qa stage's own `is_done` rule) is shown as
  "QA is out of date — run `indoorgs run <project>` to re-check", with the old checks greyed, not as current.
- qa.json stores the checked PLY project-relative (an older absolute path still compares correctly after the project
  is moved or unzipped) and adds `gate_info` (title, meaning, hint, value, limit); the `gates` keys are unchanged.
  qa warnings are reworded in plain words with the real fix command. The report header names the project folder
  only; no absolute paths.
- Per-section semi-transparent column reads "caution above 80%" and explains that the final-file check allows
  `qa.max_translucent` (92%); the two no longer contradict each other.
- Columns and units: "Registered (final)" / "Registered (first pass)", "Training run", "PSNR (dB)" with what it means
  and the 23–29 dB measured on real captures, reprojection error in px, "(1 in every N)" from `eval_every`. A stage
  turned off shows "off (project.yaml <key>)" instead of "not yet".
- Light and dark (prefers-color-scheme), print styles, tables scroll sideways on phones, map colours from CSS
  variables, room labels shortened with the full name as a tooltip, at most 300 camera dots per section (excluded
  ones first). Accessibility: `<main>`, captions, `th scope`, SVG `role="img"` with a title, ⚠ / ✓ / ✗ marks next
  to colour, muted text at 4.5:1 or more. Hand-edited json values are escaped / guarded.
- `indoorgs status` ends with a one-line qa verdict, the failed checks with their fix, and the report path.
- GUI: notices list failed quality checks in plain words (or that the check is out of date), the Done guide step
  repeats them, View result lists the final PLY first ("Final (whole building)", joint/building.ply when joint
  training applies). The dead dark-style injection into the sandboxed report frame is removed; the report follows the
  GUI's dark colour scheme by itself.

### Fixed: building assembly (merge / link, 12-20)
- merged/layout.json: only hand placements (`"source": "manual"`) and user-written / older `layout.json*` entries
  are read back. `auto_*`, `room_hint`, `floorplan*` and `single` entries are recomputed on every merge, also when
  another section is placed by hand (before, one manual entry froze every other section as `layout.json` and an
  `auto_beside` neighbour lost its warning and the qa placement gate). Hand-placed entries keep `"source": "manual"`.
- Automatic placement without a plan also runs next to hand-placed sections (they are references to attach to; the
  first section keeps its own frame): adding a section after a manual edit no longer fails with "need plan
  registration". When a section still cannot be placed, the message names the cause and the fix.
- A failed merge puts the previous `building.ply` back (it stayed in `building_prev_*`).
- Each entry records `model_identity` (the section's registration model) and `written_sha1`. After `--rerun
  register` an older `layout.json` entry is placed again automatically; a `manual` one fails until checked (any edit
  of the entry, or deleting its `model_identity`, confirms it).
- An edit of `matrix_4x4` wins over `input_matrix_4x4` (it was silently ignored); an edited layout.json makes merge
  not done, so merge, link and joint rerun by themselves (link used to rerun on the edit with the old merge).
- Hand-placed sections are kept where they are: no seam image alignment, link keeps them at the start placement
  (their cameras in `link/building` too). `"pin": false` in the entry lets merge and link refine them as before.
- link contacts: a long stretch of close cameras (L-shaped or fully shared corridor) gives one contact per 5 m on a
  real camera position (its mean lay where no camera was: no cross pairs); small groups are unchanged. Cameras more
  than 1.5 m apart in height (another floor) are no contact (link and merge seam image candidates). A section left
  weak tries once more against the sections placed after it.
- link `start.json` records each section's model identity and image count: a section registered again starts the
  link work fresh (old work moved to `link_prev_*`). A section without any contact is a note, not a qa link failure.

### Fixed: training path (12-20)
- A training whose evaluation or stats crashed is no longer moved to `_failed` and retrained: train writes
  `train_run.json` at launch and `stats.json` last; the next run finishes eval.json / stats.json only (also for an
  older version's run with splat.ply + stats.json but no eval.json), when settings and input are unchanged. A
  failing evaluation is a clean failure that keeps the trained PLY. Fill / merge / report take the latest run with
  `splat.ply` and `stats.json` (every finished run of earlier versions has both).
- New `gpu_profile` values `4gb` (1M splats, 1280 px) and `6gb` (2M splats, 1600 px), picked by `auto` only below
  8 GB. Untested guesses on real 4-6 GB cards; 8 GB and up keep the measured 3M / 1920 command. stats.json `gpu`
  records the resolved profile, cap and resolution (not "auto"); the log says the same.
- Out-of-memory trainer output adds a hint naming `gpu_profile` and `train.extra_args` `--max-splats` /
  `--max-resolution` (LichtFeld `--max-cap` / `--max-width`).
- An export below the requested iteration count fails as "stopped early" even with exit code 0 (train and finetune).
- `train.extra_args` changing `--total-steps` moves Brush's `--export-every` / `--eval-every` with it.
- `--help` output is read whole; a trainer that cannot run `--help` is reported as such, not as missing options.
- A trainer version other than the pinned one (docs/TOOLS_PIN.md; LichtFeld: the verified 0.5.4.3) is warned in the
  train log and recorded in stats.json `trainer`.
- Finetune passes `train.extra_args` `--sh-degree` / `--max-resolution` through (and records them in its fingerprint
  only when set, so finished finetunes stay valid), and turns its PSNR off when the training's held-out images
  (eval.json) differ from what the current settings would hold out.
- Fill backdrop colours (and fitted-wall textures) leave out the training's eval images.
- Trainers and COLMAP no longer run on when IndoorGS is killed: Linux parent-death signal, Windows kill-on-close job
  object (both fall back silently). Ctrl+C / Cancel still kill the process tree.
- More than 3 failed training folders per trainer/preset: the log lists the older ones and their size (never deleted).
- The splat.ply copy fallback writes a temporary file and renames it.

### Fixed: front of the pipeline (12-20)
- two_pass with route priors: when pair verification is skipped (pass-1 reference poses under half, or reading them
  / verifying fails) after a strided pass 1 (`register.pass1_stride` > 1), all images are now mapped on db.db
  instead of keeping the pass-1 model of every 3rd image. `colmap/verify.done` is written atomically; an unreadable
  one is redone instead of skipping verification.
- New setting `register.min_registered` (default 0.3): a new registration with fewer images in the model used fails
  with ways out; between it and `min_registered_frac` the result message carries a warning. Finished registrations
  are not re-judged.
- Variable frame rate video: extract records each kept frame's video timestamp (`frames/done.json` `times_s`,
  `duration_s`, `vfr`) and prior / anchored retiming use it. Older done.json files keep frame number / fps (no
  rerun). A video reporting NaN, <= 0 or > 1000 fps is refused with a message.
- Photo folders are read in natural name order (IMG_2 before IMG_10) for new extractions; finished extractions keep
  their frames. EXIF capture time is not used.
- The model chosen from `sparse/` is checked record by record: a 0-byte or truncated `images.bin` is skipped for the
  next largest model instead of crashing or being trusted by its header count.
- LingBot: a truncated npz is a clean "cannot read" error (a leftover output folder is moved to `_failed`); a pose
  with nan/inf drops that frame only (`register.external_min_frac` still applies); a warning when LingBot saw under
  60% of the image height or width (portrait video into 512x288) suggests `register.mode` two_pass or self.
- The poses stage refuses a photo folder with several cameras/lenses before running LingBot (register refused it
  only afterwards).
- Single-camera photo folders: the EXIF 35 mm focal length sets the COLMAP prior focal length when COLMAP had none
  (first photo re-saved upright). Video sections are unchanged.
- extract: a full drive deletes the partial frames of the failed run (instead of moving them aside on every retry)
  and says how much space is free; a failed done.json write is a clean stage failure.
- extract warns about HDR (HLG / PQ) video when ffprobe is installed (no tone mapping).
- Photos left out for another size / unreadable are logged as warnings; `indoorgs check` disk estimates no longer
  cap the frame size at 4K (48 MP photos).

### Security (12-20)
- `indoorgs check` no longer runs the programs a received project names (COLMAP `help`, trainer `--help`/`--version`,
  the LingBot torch probe) until the project is trusted on this PC; it lists the paths and how to confirm them with
  the new `check --trust`. `indoorgs run` asks y/N on a terminal and, without one, stops with exit code 2 unless
  `--trust` is given. Projects made by `indoorgs init` or the GUI on this PC stay trusted.
- Programs inside the project folder (or on a network path) need a second, separate confirmation: a checkbox in the
  GUI's trust bar, a second y/N in the CLI.
- The base config `train.lichtfeld_overrides` would adopt from `sections/*/train/lichtfeld_*` is now part of the
  trusted fingerprint (path + sha256).
- GUI token: new on every launch and not stored (`~/.indoorgs/gui_token` is removed); the cookie is a session cookie;
  writes need the `X-IndoorGS-Token` header from the page as well (trust, run and the LingBot probe need both).
- GUI responses carry `X-Content-Type-Options: nosniff`; the page has a Content-Security-Policy (own scripts only).
  The video endpoint serves only video file types, as a video type.
- Re-align runs the project that was checked for trust (no second read of project.yaml).
- A binary PLY whose header claims more data than the file holds (or a negative count) is refused before any
  allocation.
- `check` warns about inputs that resolve outside the project folder.

### Newcomer feedback (Linux, no GPU) (12-20)
- `indoorgs run` refused for a missing COLMAP now adds that the stages before register (extract, prior, poses) do
  not need it: `indoorgs run <project> --until extract`. The GUI's Build block says the same.
- `get-tools` next hint: init finds tools in the default folder by itself; after `--dest` it shows
  `init <project> --search <dest>`.
- GUI: the help and the Build step no longer say a route and checkpoints are required (optional, with a floor plan
  only) or "30–60 min per section"; times now match the README (one 199-photo room ~12 min, registration
  3–4 h per 1,000 images, RTX 5090). Stage counts are labelled: "N of 11 stages done (8 in sections + 3
  building-wide)" in the header, "N of 8 section stages" on a section row.
- `examples/demo` has a `DEMO` file: the GUI shows one "Example project: the videos are intentionally absent" banner
  instead of a "video not found" notice per section and a missing-program block.
- README requirements: COLMAP is built from source on Linux; what works without an NVIDIA GPU (Brush uses wgpu,
  LichtFeld needs CUDA, CPU-only COLMAP untested, `extract_args` for `--FeatureExtraction.use_gpu 0`); "tested on
  Python 3.10–3.13". QUICKSTART: Linux/macOS path and venv equivalents, no-GPU note. CAPTURE: one clip vs several
  for a small home, phone video (HEVC, rotation, variable frame rate, stabilization, HDR; untested items marked).

### Docs and messages (12-20)
- Docs: corrected result claims to match the evidence (README, TECH_REPORT_EN.md, TECH_REPORT.md).
- A section put beside the others without a floor plan: qa, merge and the docs no longer point to the GUI's
  position tool (it needs a plan); they say to change that section's `matrix_4x4` in `merged/layout.json`, set
  `"source": "manual"` and run `indoorgs run <project> --rerun merge`. With a plan the label is "Adjust position in
  the building".
- `indoorgs check <project> | head` no longer prints "unexpected error: BrokenPipeError"; it exits quietly with 1.
- USAGE / USAGE_EN describe the redesigned GUI with its exact English labels; TROUBLESHOOTING quotes the real
  messages (fold check, `FAILED at …`, link warnings, `walls is out of date`, the cleanup rule cap, all qa gates);
  CONTRACT documents qa.json `settings` and the placement gate, planes.json `plan_units_per_m` and the cleanup caps.

### Large-data performance (12-19)
- Cached model identity, image-only model reads, sparse covisibility, streamed PLY merge, ownership growth limited to
  a bounding box, vectorised lookups, lazy keypoints and a packed PLY health check: less memory and time on large
  sections and buildings.

### GUI review round 4 (12-19)
- No lost edits during a save (a change made while saving is saved next); path.json values are escaped in the page
  and checked on load; undo works after renaming a section; a tab left open on an older state shows a banner instead
  of writing; save errors stay visible in narrow windows; the 3D preview loop stops while hidden; one shared message
  for failed requests; keyboard and screen-reader (aria) fixes.

### Walls and cleanup review (12-19)
- Cleanup: one floaters rule may remove at most 20% of the splats (`walls/cleanup.MAX_RULE_FRAC`; otherwise it is
  skipped with a warning and listed in `clean.json` `skipped_rules`); large splats and sections without a plan are
  protected; metre thresholds are scaled by plan units when the plan size is estimated (`planes.json`
  `plan_units_per_m`); `huge` splitting is capped (64 pieces per splat, at most +50% splats, `growth_capped`).
- snap, repair and cleanup stop with `walls is out of date: rerun walls` when `planes.json` comes from another model;
  the wall footprint keeps clear of the cameras; ceiling heights are rescaled with the plan; seed images are checked;
  qa reruns when `link.json`, `layout.json`, `holdout.json` or `plan.json` change.

### Windows robustness round 3 (12-19)
- Junctions are detected on Python 3.10/3.11; a missing image source is a clear error; rename/replace retry while
  another program (antivirus, indexer) holds the file; output is safe on cp949/cp1252 consoles; a trailing backslash
  in a `.bat` argument works; a case-only section rename works; a race on the run lock is closed; walls reruns when
  the registration model changed.

### Review round 2 (12-19)
- CLI messages: unknown settings suggest the closest name; `status` shows failed stages with reason and log path;
  `init` stops on a missing video or empty photo folder; `run` reports missing inputs with missing tools; a
  non-video file is caught by `check`; paths in hints are quoted; one exit code whatever `--debug`; exit codes in
  `--help`; a project.yaml path is accepted as the project.
- Numbers: door ICP measures the move at the door, not at the plan origin (far doors were always refused); one stray
  far splat no longer blows up seam alignment or the Manhattan angle search; prior/sim3 fits refuse cameras or priors
  at one spot; a zero quaternion no longer turns into NaN; SH degree 4 is refused before merging; a warning for floor
  plans in survey coordinates (float32 precision).
- Tests and CI: the exported public copy and an installed wheel are tested in CI; tests no longer search this PC for
  tools; slow research tests run in one matrix entry; new tests for GUI routes, bounds masks and static file refs.

## [0.2.0] - 2026-12-19

### Robustness and first-run fixes (12-19)
- GUI: missing COLMAP/Brush is shown from page load (Build disabled, Next step says why); program paths can be set in
  Build settings > Programs; the time estimate scales whole-building stages with the frame count; skipping the plan
  sticks once work moved on; the Route tool is picked after adding a video only when there is a plan.
- GUI safety: a tab left on another project cannot write into the open one; edits are refused while a terminal run
  holds the project; plain HTML form posts are refused; project.yaml writes are serialized and atomic; a removed
  section's logs move aside with it; stale upload leftovers no longer block an upload.
- Pipeline: `--rerun` checks the tools of every stage it redoes first and puts results back if the stage fails;
  imported registrations are written last (a failed copy no longer looks done); image links are relative and
  relinked after a project moves; section names that differ only by case, or Windows reserved names, are refused;
  changed `extract.min_diff`/`sharp_ratio` mark extract stale; a truncated video is reported; a stale own-PID
  `run.lock` no longer blocks; `python -m indoorgs` works.

### Install and packaging (12-19)
- `indoorgs init` on an existing project fills only the empty `tools:` paths (e.g. after `get-tools`); every other
  line is kept.
- `windows\get_tools.bat`: double-click download of COLMAP and Brush (no Command Prompt needed).
- Package metadata: license `Apache-2.0 AND MIT` (three.js ships in the wheel), authors and project URLs; NOTICE
  describes the LingBot flashinfer stand-in.

### GUI redesign (12-19)
- New look: one accent colour (route cyan), quiet graphite panels, SVG icons, sentence-case labels, visible focus.
- Next-step guide in the right panel (plan and route marked optional, with Skip); Build says why it is disabled and
  shows a confirm sheet with stages and time per section; progress shows stage, section, elapsed time and ETA.
- Sections can be renamed and removed from the row menu (the folder moves to `<name>_skip`, nothing is deleted).
- Folder picker with recent projects instead of a bare path box; in-app confirm sheets replace browser `confirm()`.
- Result bar shows the full PLY path with Copy path and Open folder; help sheet (`?`) with steps and shortcuts.

### Faster link (12-19)
- `link.ba_backend: caspar` (off by default): the whole-building bundle adjustment can use COLMAP's GPU backend
  Caspar (COLMAP 4.1+ builds made with Caspar; the official Windows zip is not). A COLMAP without it falls back to
  Ceres. Not yet measured on real data.
- GUI screenshots retaken in English with the public name, from a synthetic project (`scripts/gui_screenshots.py`,
  so they can be redone after UI changes).
- New README front page (banner, badges, overview, flow chart, team credits by GitHub ID). The rename pass also fixes
  articles and Korean particles, leaves the cited paper alone and checks `--name`; `INDOORGS_TOOLS` is read by `init`
  on every OS, not only by the Windows script.
- `scripts/export_public.py` renames the public copy to FloorSplat (`--name`, default `floorsplat`): text, file and folder
  names, byte for byte so the Windows scripts keep CRLF; the cited IndoorGS (CVPR 2025) paper is left as is.
- Ready for the public rename: files and settings named after the product (LingBot done marker and depth file,
  `~/.indoorgs`, `INDOORGS_VRAM_GB`, `INDOORGS_HOME`) are still read under the old name after the rename (`legacy.py`).
- A rejected Caspar result is never left as the step's output (Caspar writes to `<step>_caspar`, only a
  checked result is moved in), so a later failed or cancelled Ceres run cannot be resumed from it. A result is accepted only
  when both reprojection errors can be read and some pose moved; after a resume Ceres stays in use once it was needed.
- `get-tools` checked with real downloads: both Windows zips match the pinned size and SHA256, and the Linux Brush build
  downloads, unpacks and passes `check`. On Linux, `init` no longer points to `get-tools` for COLMAP (there is no Linux release).
- Caspar is asked for only when every camera is PINHOLE or SIMPLE_RADIAL (it silently skips other models),
  and a Caspar result with a worse reprojection error is redone on Ceres; the backend used is kept when link resumes;
  cancelling a COLMAP step is reported as a cancel, not a failure.

### Easier install (12-18)
- NOTICE: the splat-repair commit the adapted code comes from and its NOTICE text; licenses of the pip packages
  (opencv-python wheels bundle FFmpeg under LGPL-2.1).
- CONTRIBUTING.md explains the internal notes that code comments cite (not published).
- USAGE.md / USAGE_EN.md: the install section names `get-tools` for COLMAP and Brush; the Korean guides say that
  the measurement notes they cite are not in the public repository.
- The GUI serves `.js` as JavaScript even where Windows maps it to text/plain; vendored three.js files
  are pinned by hash and kept out of line-ending conversion; NOTICE/README name LingBot-Map 2.0 (CC BY-NC 4.0) and
  the COLMAP binary's bundled libraries.
- The public export adds `experiments/README.md`: the copied research scripts are for the tests, unsupported, and
  some need folders that are not exported.
- The LingBot Windows shim's messages, pyproject comments and the demo project/plan are in English.
- NOTICE lists the optional tools that are installed separately and their licenses (COLMAP, Brush, LichtFeld
  Studio, LingBot-Map, RoMa for the learned-relocalization experiment).
- The import-layout tests (15) use a made-up layout in the old layout_v4 format, so they also run without the
  original building's layout file (they were skipped in a fresh checkout).
- The GUI's 3D view no longer loads three.js from a CDN: three.js 0.160.0 (MIT, unmodified npm files, hash in
  NOTICE) ships in `gui/static/vendor/three`, so the whole GUI works offline.
- Release check: QUICKSTART order fixed (install IndoorGS, then `get-tools`) and a broken code fence
  that swallowed the rest of the page; `get-tools` named in README, install.bat and init; Linux marked
  experimental; install.bat reuses a parent `.venv` only if IndoorGS is already in it.
- `CONTRACT_EN.md`: English stage/file/coordinate contract, exported; CONTRACT.md defaults corrected
  (`merge.seam_max_yaw` 2°, `seam_max_shift` 0.5 m, `register.external_clean*` off, `train.flat_seed` on,
  `walls.detect` auto).
- `docs/TECH_REPORT_EN.md`: English technical report (current defaults noted where they changed since the
  measurements), linked from README, QUICKSTART and USAGE_EN.
- `status` prints one `--rerun` hint per section (the earliest changed stage; it redoes the
  later ones), quotes folders with spaces, and says to run the whole project afterwards; the GUI stage grid marks
  them `Done*`. A renamed or moved video (same size and time) is no longer reported as changed. Photo-folder notes
  skip RAW files that have a JPG of the same name, macOS `._` files, and sub-folders that are their own section.
- `docs/USAGE_EN.md`: English version of the Windows GUI guide (USAGE.md), linked from README and QUICKSTART.
- `indoorgs status` marks finished stages whose settings changed since as `done*`, with what changed and the
  `--rerun` command (they were shown as plain done).
- Photo folders: HEIC/RAW/TIFF/WEBP files next to the JPGs and photos in sub-folders are named by `init`, `check`
  and extract (they were skipped silently when the folder also had JPGs).
- `indoorgs get-tools [--dest DIR] [--only colmap|brush]`: downloads the pinned COLMAP 4.2.1 / Brush 0.3.0 release
  archives, checks SHA256 against docs/TOOLS_PIN.md, and unpacks them into C:/tools (Linux ~/tools, Brush only) where
  `init` finds them. Existing folders are kept, a wrong download is moved aside and never unpacked, archives with
  unsafe paths or links are refused.
- get-tools review fixes: a cut-off download says so and leaves no file (was reported as tampering); an
  interrupted unpack happens inside `_downloads` (skipped by tool search) and is cleaned up; a corrupt archive is a
  clean error; an existing empty tool folder is an error; `--only colmap` on Linux says to build it; non-x86-64
  machines are refused; the default folder follows %SystemDrive%. Tool search ranks COLMAP.bat before its own
  bin/colmap.exe regardless of file times, so `init` picks what get-tools printed.

### Checks and CI (12-18)
- `indoorgs run` names failed qa gates and warnings on the `result:` line.
- Tests: Windows child-process-tree kill is tested on Windows too; two ~20 s tests marked `slow`; CI checks the skip
  count and a minimum number of passed tests (`scripts/skip_cap.py`), Python 3.10-3.13; dev extras include Pillow.
- GUI: a video upload cut off by the server (low disk) now says to check free disk space instead of only 'Upload failed'.

### Plan-free walls, on by default (12-17)
- **Default change:** `walls.detect: auto` and `train.flat_seed: true` (`flat_seed_opacity: null` = 0.9 on plan
  planes, 0.6 on detected planes). Measured against no-seed runs on one building (corridor + 3 rooms, gimbal video):
  wall see-through in new views 16 → 3% (corridor), 10 → 0% (room4), PSNR equal or higher; fake planes injected
  into the seeds are made transparent by training; end-to-end run without a plan removes < 2% in cleanup. Sections
  where detection finds nothing train exactly as before. Opposite-facing detected walls < 30 cm apart keep seeds
  only on a face with SfM points and a camera on its side. flat_seed is Brush only (LichtFeld: off, logged).
  Not yet checked on other buildings or phone photos: set `walls: {detect: off}` / `train: {flat_seed: false}` for
  the old behaviour. `detect: off` written bare in YAML (read as false) is accepted.
- `walls.detect: auto`: sections without a floor plan, or not registered in plan coordinates, find
  walls, floor and ceiling in the model itself (`walls/detect.py`): level from the gimbal camera axes and the floor,
  metric from camera height (`register.route_free_camera_height`), dominant wall directions from local point normals,
  walls kept only with enough points, length and height, with cameras on one side and no farther wall right behind
  (furniture fronts are dropped), door gaps with points seen behind them left open. Missing a wall is preferred to
  inventing one. No floor found = nothing detected.
- Such sections get `walls/planes.json` (`"planes_source": "detected"`, `frame` = model -> metric frame), `data_seed`,
  `train.flat_seed` (sizes converted to model units) and the see-through % in `stats.json`, like plan sections.
  snap, repair, fill walls and cleanup plane protection stay plan-only. Plan sections are unchanged.
- `experiments/seethrough/measure.py` measures detected planes in their metric frame; `--support N` counts only cells
  with N+ SfM points near the plane (plan planes over empty space no longer favour runs that seed them).
- `walls.detect_opts`: detection thresholds (`DetectOpts` names), e.g. `{top_cam: 1.15}`.

### Other changes (12-17)
- Revisit check: the read-only database URI is percent-encoded, so a `#` or `%` in a folder name no longer opens an
  empty database beside the project.
- `docs/SETTINGS.md`: every project.yaml key with its default, allowed values and notes, generated from
  `config.py` by `scripts/settings_reference.py` (a test fails when it is out of date). Linked from README and QUICKSTART.
- Fixes (stages after registration):
  - A cut-off `--rerun register` no longer leaves diagnose and train "done" on the old registration (input model
    recorded; train goes to a new folder).
  - Fill follows tall ceilings (halls, stairwells) instead of putting an opaque slab at 4x camera height.
  - The final PLY is joint's only when joint applies and is newer than the merge; moving a project folder no longer
    re-merges (layout.json `source_ply` is relative).
  - Changed train / link / joint settings give a warning; changed fill settings redo fill.
  - `train.extra_args` / `joint.extra_args` replace Brush defaults in both `--x v` and `--x=v` forms.
  - Section names with `__` are rejected for 2+ sections (init collapses underscores); `check` reports a missing
    Brush for joint and warns on GPUs under 8 GB; joint waits for a failed link.
  - report.html shows the final PLY, QA gates and link warnings, and is rebuilt after a failed run.
  - plyio reads straight into the array (about 1x file size), tolerates non-ASCII header comments and removes its
    temp file on failure; bounds finetune moves earlier results aside instead of deleting them.
- Merge auto placement ("ends" attach): when section B's size is only a guess, B's residual tolerance and spread are now measured in A's metres after the first fit (`b_scale_vs_guess` in layout.json).
- Fixes (first-time-user path):
  - `init` quotes section paths (`#`, `: ` in folder names broke project.yaml) and names sections from non-ASCII
    folders `photos1`, `video2` (printing which folder each is). It warns about missing inputs, a folder given as a
    video, and folders with only .HEIC photos or photos in sub-folders.
  - `check` no longer accepts an empty `video:` or a folder there.
  - Invalid YAML is a config error with the line and a hint (forward slashes or single quotes, spaces not tabs).
    `indoorgs gui` without the GUI extra says `pip install "indoorgs[gui]"`.
  - GUI: Build checks the needed programs and free disk before starting, like `indoorgs run`. A busy port is reported
    and no browser opens (it used to open the other project's GUI). Link, joint training and quality check have
    labels, so their failures show in notices. Registration time scales with the number of frames or photos. A photo
    folder on a new project switches to exhaustive matching as `init` does.
  - One run per project at a time (`logs/run.lock`; a lock left by a finished process is taken over).
  - Cancel stops frame extraction within a few frames.
  - The disk/time estimate counts every photo of a folder (extract keeps them all), not at most 1,100.
  - A bare tool name such as `colmap` is resolved on PATH; relative `--search` folders are made absolute.
  - The "lower extract.min_diff" note suggests a value below the current one.
  - Without nvidia-smi, `check` says the GPU memory is unknown, not that an NVIDIA GPU is required.
  - `scripts/export_public.py` rewrites the install lines for the public repository (`--repo-url`), flags more
    site-specific words, and lists relative links to files that were not exported.
- Fixes (stages after registration, plan-free data):
  - walls.detect without a found floor records its unit as a guess (`unit_known: false`, `m_per_unit_guess`).
    Cleanup and merge no longer take it as metres (cleanup had removed every splat).
  - Merge reruns when a section is added or removed, when a section now gives another PLY, or when a PLY is newer
    than building.ply. layout.json records `source_ply` per section.
  - NaN/inf splats are left out of cleanup and merge (a finite copy in merged/finite), instead of crashing.
  - Empty results fail: cleanup that removes every splat, merge with no splats, and qa on an empty building.
  - The known-length scale factor is no longer applied twice after one section is marked manual.
  - Models with fewer than 3 cameras get a scale of 1 (KeyError before).
  - One splat far away no longer collapses the floater voxel grid.
  - Sections put beside the others are spaced by their splat extent and are not split.
  - qa has a `placement` gate (fails on auto_beside) and warns when sizes are a guess.
  - walls.detect reruns when the camera height or detect_opts change; cleanup reruns when cleanup.steps change.
- Experimental `register.mode: self` for videos without a floor plan or route: a first COLMAP pass on neighbor pairs
  only (on its own copy of the database) gives the poses that far (loop) pairs are checked against, so false loop
  pairs cannot fold the model. When that pass breaks into pieces, they are cut at capture gaps and scale jumps and
  joined again through shared images or through 3D points of a few far pairs matched between them, keeping only
  joins that fit the walk (close in time = close in space, similar step length). Synthetic corridor: 2 of 3 runs
  registered 246-255 of 261 images with none off by more than 1 m (default: 120 off); the third folded like the
  default.
- project.yaml values of the wrong type (text where a number goes, a list where a table goes, ...) now stop
  when the file is read, naming the key, instead of failing later inside a stage. `1e-6` written without a dot
  (which YAML reads as text) is taken as a number for number settings.
  A key left empty (`max_frames:`) means the default.
- A finished stage skipped by `run` now also warns when `register.mode` or the section's video / photo folder
  changed since it ran (use `--rerun`).
- Photo folders: photos held the other way (portrait among landscape) are kept with their own COLMAP camera instead
  of being left out (`frames/done.json` `turned`). Folders with several cameras/lenses now run feature extraction
  with one camera per image, then fold them into one camera per group (checked with pycolmap 4.2.1).
- `register.mode: self` (review): a real change of walking speed is no longer cut as a scale break (the depth to the
  seen points must jump too); bridge pairs go first to where the walk passes from one part to the next, within the
  budget; level and scale use only images that kept their own pose; the database copy is removed when done.
- project.yaml: `1920.0` / `3e4` for integers are accepted; a section without a name gives a config error.
- GUI "Add … by Path" no longer replaces a section that imports a registration (`import_model`).
- merge split: the seam view count uses each section's own field of view (from its registration model) instead of
  the Osmo Pocket 3 value for every camera.
- GUI: "Add Video or Photo Folder by Path" takes a photo folder too (adds a `sections[].images` section).
- A COLMAP.bat whose own path holds `&`, `%`, ... is refused with the rename hint (only its arguments were checked).
- An unexpected error inside one stage now fails that section with the traceback in its log, and the other
  sections keep running (it used to stop the whole run).
- Photos taken with digital zoom get their own camera group (the 35 mm focal length differs), so a zoomed batch
  no longer shares lens parameters with unzoomed photos.
- `register.mode: external` / `self` with photos from more than one camera or lens stop at the start with a
  message (use `two_pass`, or `extract.mixed_cameras: largest`).
- Programs found on PATH (nvidia-smi, ...) are only taken from absolute PATH folders, never the current folder;
  on Windows the run stop uses taskkill from the system folder.
- GUI trust check also covers `train.lichtfeld_overrides` and `register.vocab_tree`.
- `off` written without quotes is accepted by every setting that offers "off" (e.g. `merge.layout_to_plan: off`
  used to stop with a config error).
- GUI: a project folder made elsewhere whose project.yaml names programs (tools.colmap, brush, lingbot_python, ...)
  shows those paths (and the argument lists passed to them) in a bar and does not build or probe LingBot until you
  press Trust. The confirmation is kept in
  `~/.indoorgs/trusted.json` (folder + hash of the paths; changing a path asks again). Projects made by `indoorgs init`
  or the GUI's New Project on this PC are trusted from the start; the CLI never asks.
- walls.detect: a wall that steps back 10-20 cm further along (pilaster, thicker stretch) is now found as its own
  segment instead of being swallowed by the first one.
- Windows: tool detection found nothing on PATH when the current folder held a copy of the same tool; PATH entries are
  now checked one by one.
- GUI: photo-folder and imported-registration sections no longer show "video not found"; they are labelled as such,
  and a missing photo folder or model is reported instead.
- Corridors are recognised by shape (facing walls 2.5+ times as long as they are apart; plan rooms by aspect ratio),
  not only by names containing "corr" / "hall".
- `indoorgs check --verify`: compares the COLMAP / Brush program SHA256 with the pinned builds in docs/TOOLS_PIN.md.
- GUI request limits: JSON bodies up to 20 MB, floor plan uploads up to 100 MB; a video upload stops with 507 when it
  would leave less than 2 GB of free disk.
- Security: the GUI needs a per-user token (`~/.indoorgs/gui_token`); `indoorgs gui` prints and opens
  `http://127.0.0.1:8765/?token=...`, which sets a SameSite=Strict cookie. Other accounts or programs on the same PC
  can no longer call `/api/`.
- Plan-free sections without detected walls: the camera-height scale now puts the median camera at the assumed height
  above the measured floor (it sat at ~1.16-1.19 m instead of 1.4 m), matching walls.detect's frame.
- `indoorgs init --images` picks `register.matcher: exhaustive` for photo folders of up to 300 photos (photos have no
  walking order); larger folders keep `sequential` with a note.
- Security: opening the GUI no longer runs `tools.lingbot_python`; the torch/CUDA check runs only from the new
  "Check torch/CUDA" button, and refuses a relative, network or in-project python path.
- Photo folders that mix cameras or lenses (EXIF model + focal length, e.g. phone 0.5x and 1x) keep only the largest
  group, with a warning (`extract.mixed_cameras: all` to keep everything); a zoom lens with no dominant focal length
  keeps all. When more than one camera/lens is kept, registration gives each its own COLMAP camera (start focal
  length from the EXIF 35 mm equivalent), instead of forcing one shared camera. Far-pair checks (pass-1 pair verification,
  revisit) and the coverage map use each image's own camera too.
- Partial registration is reported: `register.json` gets `registered` (images used / frames, model sizes); below
  `register.min_registered_frac` (0.7) or with the section split into several models, register warns and qa fails a
  `registration` gate.
- Sections not in plan coordinates: cleanup thresholds are converted to model units (from the detected frame or the
  camera height); with no floor found, floater/huge removal is skipped and recorded in `clean.json`.
- `register.mapper_args`: extra COLMAP mapper options, passed on every incremental mapper path; a change redoes mapping.
- `indoorgs run` warns when register settings changed after it finished (the done stage is skipped; use
  `--rerun register`).
- Photo folders: `extract.max_photos` (default 0 = all). Videos: a warning when the frame limit leaves frames more than
  0.7 s apart (split long videos into sections).
- `indoorgs check` warns when a photo folder has fewer than 30 photos.

## [0.1.0] - 2026-12-15

First public release (alpha). Validated end to end on one building: an indoor basement floor (white walls, dark
corridors and rooms), two corridors and four rooms, about 7,200 frames from an Osmo Pocket 3, on an RTX 5090.

### Pipeline
- Stages: extract, prior, poses, register, diagnose, walls, train, snap/cleanup/repair, fill, finetune, merge, link,
  joint, qa, report. Finished stages are skipped on the next run; `indoorgs run --rerun <stage>` reruns from that stage
  and keeps the previous results (`train` -> new `_2` folder, others -> `_prev_<time>`).
- Registration with COLMAP 4.2.1, optional floor-plan position priors (`pose_prior_mapper`), revisit refinement and
  fold detection.
- Section training with Brush 0.3.0 (default) or LichtFeld Studio (optional, GPL, separate program).
- Building assembly: floor-plan placement, seam registration, link (one SfM model for the whole building) and joint
  (one whole-building training run).
- QA gates (splat budget, translucency, NaN rows) and an HTML report.

### Your own data
- `sections[].images`: a folder of photos instead of a video (EXIF orientation applied, photos of another size left
  out; all photos used unless `extract.max_photos` is set (`extract.max_frames` is for video frames).
- No floor plan: `merge.auto_place` levels each section, scales it from camera height and attaches later sections by
  matching images near both ends of the captures (`seam_register` "ends" mode). Unattached sections are put beside
  the others with a warning.
- Relative `video` / `images` paths are relative to the project folder.
- Hole filling no longer stops the run when the backdrop cannot be estimated; the trained splats pass through.

### Usability
- `indoorgs init` finds COLMAP, Brush and LichtFeld under `--search` folders or `INDOORGS_TOOLS` (Windows), and
  common Linux names (`colmap`, `brush_app`).
- `gpu_profile: auto` reads VRAM with nvidia-smi and picks section caps and the joint budget (8, 12, 16, 24 or 32 GB).
  `INDOORGS_VRAM_GB` overrides detection. Only 8 GB section training and 32 GB joint are measured; other budgets are
  estimates.
- `indoorgs run` estimates time and disk before starting and stops when the disk is too small (`--no-disk-check`).
- `indoorgs check` reports tools, versions, videos, GPU and LingBot.
- Local web GUI (`indoorgs gui`), local connections only.
- Short error messages; `--debug` shows the traceback.

### Review fixes (12-17)
- `indoorgs init <dir> --video FILE --images FOLDER` (repeatable): one section each, no YAML editing needed.
- `indoorgs run` stops before any work when COLMAP or the trainer is not set; `check` marks optional tools as
  optional and ends with a problem summary; warns when no NVIDIA GPU is found.
- Safety: a `.bat` tool (COLMAP.bat) is not run with `& | < > ^ % !` in an argument (cmd.exe would misread it);
  an input folder placed inside a work folder is never moved aside; the web UI checks the full origin (port too),
  refuses cross-site API calls, refuses plan/route edits while running, and two uploads of one name no longer clash.
- LingBot's Windows flashinfer stand-in now ships inside the package (`indoorgs/_vendor`), so it works from a wheel.
- Eval image pick (`eval_list: auto`) keeps the same images when one frame fails to register.
- finetune after `train.exposure` uses the corrected images; flat_seed + eval_list no longer blocks finetune.
- Linux tool notes in docs/TOOLS_PIN.md.
- Time/disk estimate before `run` scales with frame size (1080p ~1/4 of 4K disk) and GPU memory class.
- `status` shows only the stages that run for this project, plus a legend.
- Photo folders: upright JPEGs are copied as they are, so COLMAP still reads their EXIF focal length.
- Floor/camera-height scale and plan-free placement work for COLMAP models in any unit.

### Training input (off by default)
- `train.exposure` / `joint.exposure`: per-image exposure gains solved from SfM tracks, applied to a copy
  of the images before training (idea from LighthouseGS, which learns it inside training). `exposure_mode: luma`
  (default, brightness only) or `rgb` (per channel; tinted walls yellow on one test section). Images are read and
  written in threads; joint writes them at `joint.width` and rescales the cameras to match.
- `train.sor`: statistical outlier removal of SfM points (K 5, mean + 1.3 std, from IndoorGS CVPR 2025).
- `train.flat_seed`: wall seed points start as flat, nearly opaque Gaussians in an `init.ply` that Brush reads.

### Experiments
- `experiments/interiorgs/walk.py`: plans a walking route through a 3DGS scene (InteriorGS compressed PLY or a plain
  PLY), renders overlapping captures on the CPU, makes an IndoorGS project from them and scores the plan-free placement
  against the true route, plus geometry (Chamfer-L1, F1 at 5 cm) of the final PLY against the scene. Scenes are not
  included (non-commercial research data, no redistribution).

### Known limits
- One building validated. Phone video and other buildings are untested.
- COLMAP bundle adjustment for link runs on the CPU (about 8 h for 7,200 frames).
- Brush crashes above about 16.7M splats; IndoorGS caps the init count and `--max-splats` below that.
- About 85% of Brush splats are semi-transparent; the QA gate only warns above 92%.
