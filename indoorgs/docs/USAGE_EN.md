# IndoorGS user guide (Windows)

English version of [USAGE.md](USAGE.md) (Korean).

**Summary**: run `windows\install.bat` once → make a project with `windows\new_project.bat` → open the app with `windows\IndoorGS.bat` → drag the videos onto the window → **Build** → **View result**. That is all you need.

**Optional, with a floor plan**: drag a floor-plan photo (e.g. the evacuation plan) onto the window too and draw the route you walked on it. The plan places every section in one building frame; the route and its checkpoints guide registration. Without a plan, sections are placed from the scans themselves and route and checkpoints are not used.
Everything works by double-clicking; no terminal needed (COLMAP and Brush too: `windows\get_tools.bat`). Tested on real data: one building (captured twice), Windows + RTX 5090/5070 ([TECH_REPORT_EN.md](TECH_REPORT_EN.md)). Short English guide: [QUICKSTART.md](QUICKSTART.md).

## 1. Install

Needed first (IndoorGS does not install anything system-wide; COLMAP and Brush can also come from `get-tools` below):
- Python 3.10 or newer (tick "Add python.exe to PATH" during install)
- COLMAP 4.2.1, Windows CUDA build (`COLMAP.bat`). 4.2.1 is the only tested version (other versions may use different option names, so `indoorgs check` warns)
- Brush 0.3.0 (`brush_app.exe`) — the default trainer
- (Optional) LichtFeld Studio v0.5.4.3 — higher quality, GPL, separate program. Build instructions: https://github.com/MrNeRF/LichtFeld-Studio

Then, in the package folder (the one with `pyproject.toml`), double-click `windows\install.bat`.
- It creates `.venv` in that folder (a Python environment only for this tool) and installs IndoorGS and the packages it needs (GUI, DXF, scipy) only inside it. If an older install (`<repository>\.venv`) exists, it keeps using that one
- Running it again keeps `.venv` and only updates the packages. If things break, delete the `.venv` folder and run it again
- `.venv` is not tracked by git (it does not show up in the GitHub Desktop change list either)

No COLMAP or Brush yet: double-click `windows\get_tools.bat` once (it runs `.venv\Scripts\indoorgs.exe get-tools`).
It downloads the tested versions (COLMAP 4.2.1, Brush 0.3.0), checks their SHA256 and unpacks them into `C:\tools`
([TOOLS_PIN.md](TOOLS_PIN.md)). Folders that are already there are left alone.

## 2. New project

Double-click `windows\new_project.bat` → type a name (e.g. `my_building`).
- A plain name goes to `%USERPROFILE%\IndoorGS_projects\<name>`; a full path (`D:\scan\my_building`) also works. **Use a path with only English (ASCII) characters**
- It finds COLMAP, Brush and LichtFeld automatically and writes them into `project.yaml`. Where it looks: PATH, `C:\tools`, folders named after the tool under `%LOCALAPPDATA%` and `Program Files`, the environment variable `INDOORGS_TOOLS`, or the `SEARCH` folder at the top of the bat (depth 4). If there are several, it takes the newest file. If it finds nothing, the entry stays `null` in `project.yaml`
- If your tools are somewhere else, open `new_project.bat` in Notepad and change `SEARCH` and `PROJECTS` at the top

## 3. Add videos

`new_project.bat` opens `project.yaml` in Notepad. Under `sections:`, give each section a name and a video:

```yaml
sections:
  - name: corridor1          # letters, digits, _ and - only (becomes a folder name)
    video: D:/capture/corridor1.MP4
  - name: room_r101
    video: D:/capture/room_r101.MP4
train: {trainer: brush, preset: default}     # higher quality: trainer: lichtfeld
```
Save and close Notepad, and the result of `indoorgs check` is shown (tools and videos found or missing, other candidates found automatically).
You can also drag a video file onto the app window (section 4) to make a section (the video is copied into the project's `videos\` folder; the original is not changed. To use it without copying: ☰ **Menu** > **Add video or photo folder in place…**, or **Use in place** under Layers).

**Photo folder**: instead of a video, `images: D:/capture/lobby_photos` (jpg/png; walking order = file name order). Photos with a different size or orientation are left out (take all landscape or all portrait).
`init --images` writes `register: {matcher: exhaustive}` for you if the folder has 300 photos or fewer. For more photos taken in no particular order, set `exhaustive` yourself (slow). Relative paths in `video` and `images` are relative to the project folder.

**Without a floor plan (`merge.auto_place`, on by default)**: each section is leveled, with the floor at z = 0 and scaled by the camera height (default 1.4 m, `register.route_free_camera_height`).
From the second section on, photos from the start and end of the video are matched to the previous section to join them. So **start each video where the previous one ended, and overlap by a few meters**.
A section that cannot be joined is placed to the side, with a warning in the report. The app's **Adjust position in the building** needs a floor plan, so without one move it in `merged\layout.json`: in that section's entry change `matrix_4x4` (section → building, 4×4, z up; the last column is the x, y, z shift in metres) and set `"source": "manual"`, then `indoorgs run <project>` (merge notices the edit; link and the later stages run again after it). It is kept exactly there; add `"pin": false` if it is only rough and seam image alignment should refine it. Not yet tested on real video (synthetic data only).

Adding trainer options (`train.extra_args`; only names you have confirmed with `--help`): e.g. `train: {trainer: lichtfeld, extra_args: ["--bg-mode=random"]}` — the default option with the same name (`--bg-mode=modulation`) is dropped and yours is used.

Changing LichtFeld config keys (`train.lichtfeld_overrides`): e.g. `train: {trainer: lichtfeld, lichtfeld_overrides: {opacity_decay: 0}}`.
Keys that have no command-line option (such as `opacity_decay`) can only be changed through a `--config` json, and LichtFeld stops with "key 'iterations' not found" if that json lacks the 12 required keys.
So the base is `train.lichtfeld_template` (a training_config.json or its folder, relative to the project), or else the `training_config.json` of the most recent LichtFeld run of this section (or of another section if this one has none). From a run with evaluation on, only `eval_split: true` is kept; runs made with overrides are not used as a base. Only the keys you list are changed; the result is written to `lichtfeld_config.json` in the run folder and passed with `--config=`.
A key that is not in the base is an error. Keys set by command options (`iterations` `max_cap` `sh_degree` `strategy` `bg_mode` `pose_opt` `enable_eval` etc.) are changed through the preset or `extra_args`.
Command-line value options win over the json (checked in the v0.5.4.3 source and by repeated test runs). For on/off flags (`--pose-opt` `--eval` etc.) the generated json is made to match the command. If there is no base config, the run stops before training (there is no dry-run option that only writes the config).
`lichtfeld_overrides` is recorded in eval.json and stats.json. If empty (default), nothing changes.
`opacity_decay: 0` on test corridor 1: PSNR −0.04, semi-transparent 46.9 → 45.0%, VR wall see-through (<0.9) 2.02 → 0.50%. **Not the default yet — check it once more on a second corridor first.**

Training presets:
- Brush `default` = baseline (1920, 3 million splats, SH2, 30,000 iterations, about 36 min on test corridor 1), `fast` = 5,000 iterations, for checking the pipeline
- LichtFeld `default` = best setting on test corridor 1 (MRNF + pose optimization, 80,000 iterations, about 91 min), `quick` = 30,000 iterations (about 42 min), `fast` = for checking the pipeline

## 4. Open the app

Drag the project folder onto `windows\IndoorGS.bat` (or double-click it, then drag the folder onto the window and press Enter).
A local page (`http://127.0.0.1:8765/?token=…`) opens in your browser. To quit, close the black console window.
The token at the end of the address is a key that stops other accounts or programs on the same PC from controlling the app. A new one is made every time `indoorgs gui` starts and it is never saved to a file. The browser keeps it only until it is closed (a session cookie), so after restarting the GUI or the browser, paste the new address printed in the black window. Writes such as Build, Trust and the LingBot check also need the `X-IndoorGS-Token` header the page itself sends, not only the cookie. Limitation: browser cookies do not separate ports, so other local servers opened in the same browser (other ports on 127.0.0.1) also receive this cookie (valid only while this GUI runs) → open unknown local web programs in a different browser.
The first time you open a project folder made by someone else (one with tool paths in project.yaml), a red bar at the top lists the programs this project will run ("This project runs these programs."). Builds and LingBot checks are blocked (403) until you click **Trust these programs**. Folders made on this PC with `indoorgs init` or a new project in the app are not asked about. The confirmation is stored outside the project in `~/.indoorgs/trusted.json` (folder + path hash), so if you move the folder you are asked again. If a program is **inside the project folder** (or on a network path), a separate box "This program is inside the project folder you received" must be ticked before Trust can be pressed. The command line uses the same record: `indoorgs check` does not run the programs of a project that is not confirmed (it checks that the files exist, skips the version checks) and prints the paths with `indoorgs check <folder> --trust`. `indoorgs run` asks y/N in a terminal (and a second y/N for programs inside the folder); without a terminal (scripts, Task Scheduler) it stops with exit code 2 unless `--trust` is given. `check` also warns about inputs that point outside the project folder (videos, photo folders, import_model, the PLYs in merged/layout.json, external poses).

### One screen (like Photoshop)
There are no tabs; everything is on one screen. The guide at the top left (**Next step · n of N**) tells you what to do next and ticks itself off when you do it.

| Where | What it does |
|---|---|
| Top | **☰ Menu** (File: **Open or new project…**, **Import floor plan…**, **Add video (copy into project)…**, **Add video or photo folder in place…**, **Save**; Edit: **Undo**, **Redo**, **Fit plan to window**; Build: **Results and report…**, **Stages and logs…**, **Build settings…**; **Help and shortcuts**), **Build** (**Stop** while it runs) + progress bar (e.g. "Registering frames · corridor1 (3 of 25)"), and **View result** when a result exists |
| Left tools | **Select and move** `V` · **Room** `R` (drag a rectangle) · **Door** `D` · **Route** `P` · **Checkpoint** `M` · **Pan** `H` (or hold Space). Under `⋯` (More tools): **Room wand** `W` · **Captured rooms** `S` · **Zoom** `Z` |
| Center | The large plan (the photo underlay is grey). Switch with **Plan / 3D / Result** at the top, in the same place: 2D plan, rooms in 3D, and the result PLY (shown as reduced points) |
| Right | **Layers**: one row for the plan and one per video (section); the eye = show/hide, plus a status; `⋯` on a row = **Build this section**, **Show stages and logs**, **Adjust position in the building** (only with a floor plan), **Rename…**, **Remove from project…**. **Add video** / **Use in place** add sections. Below it, **Properties**: only for the selected item (room, door, checkpoint, section), in plain words; rarely needed fields are under **Advanced** |
| Bottom | Video timeline of the selected section. Scrub to pick a scene, then **Place checkpoint** and click on the route in the plan |
| Top right | **Notices**: missing videos, failed stages, plan checks, diagnosis summary. Fixes you can make in the app also show in a bar over the plan (see "Manual fixes") |

- **Drag and drop**: a floor-plan photo (.jpg .png, or .dxf .svg) → automatic plan draft (finds the plan border in the photo, straightens it, sets the size) → click **Accept** in the bar at the top. A video → a new section (name made from the file name in English letters, e.g. `1.MP4` → `video1`)
- (With a floor plan only; without one, skip route and checkpoints.) When you draw the **Route**, "auto" checkpoints are added at the start (0 s) and end (end of the video) (`auto: true`; the end is set to the real video length at build time). Every **turn of more than 45°** gets a red dashed ring, and you must place a checkpoint near it (within 1 m) before you can build (Properties: "2 turns need one"). You can add more, e.g. in front of doors
- Changes are **saved automatically** after a moment (the save state is shown next to the project name). `Ctrl+Z` undo, `Ctrl+Y` redo, `Delete` delete the selection, `Ctrl+0` fit plan to window, `Ctrl+S` save now, `Esc` back to Select, short `Space` = play/pause video, `←/→` 0.5 s (Shift: 5 s), `?` help and shortcuts
- Captured rooms (what each video covers) are automatic by default, so you can leave them. The size is automatic too, and settings start at the defaults (Brush baseline)
- ☰ **Menu** > Build: **Stages and logs…** (section × stage grid, **Build all** with **Stop after**, click a cell for its log), **Build settings…** (frames, walls, cleanup, programs, fast registration; saved in `project.yaml`, used from the next build), **Results and report…** (**Report**, **Walls and cleanup**, **Wall textures**)

![Start screen](img/gui_1_start.png)
![Plan and route](img/gui_2_plan_route.png)
![Result](img/gui_3_result.png)

## 5. Make the space (optional, recommended)

The floor plan (left tools, evacuation-plan photo). With a space, registration is aligned to plan coordinates, and sections can be merged without extra transforms.
- **Room (R)** → drag a rectangle; use **Select and move (V)** to move, resize and rotate; **Door (D)** → click a wall. Units are meters
- If you have a plan image, put it in as `floorplan\plan.png` as a background and fit the boxes on top of it
- **Import floor plan** (drag and drop, or ☰ Menu > **Import floor plan…**): makes a room draft from a DXF or SVG file or a plan photo and shows it on top → **Accept** (or **Replace** / **Add** when a plan already exists) / **Cancel**. The four corners of the plan in a photo are found automatically; if they are wrong, use **Pick corners** (click the four corners, then **Apply corners**). A photo gives a draft, not a finished result, so tidy it up with boxes.
  **You do not need the real dimensions** — the size is set automatically (see "Size is automatic" below)
  The draft bar shows the plan size ("about 24 x 16 m"): if it is 10 or 1000 times off, the file's unit is wrong.
  DXF: blocks (INSERT) and arcs/circles are read; frozen or switched-off layers are skipped; door gaps in a wall line up to
  1.2 m are closed and become doors. If the unit in the file is missing or implausible it is guessed (warning; such a plan
  is then treated as rough, like a photo); set **Metres per unit** under **Known size** to fix it. A file with several
  floors (different heights) imports the lowest one; pick another with **Floor level**.
  Photos: transparent backgrounds and light-on-dark plans (blueprints) work; images over 400 MP are refused and
  images over 16 MP are reduced for detection.
- A photo (e.g. an emergency evacuation plan) is split into corridor and room areas to make a box draft: corridors (teal; L- and T-shapes become several boxes), rooms (purple), confidence % (orange below 60%), and doors.
  Click a draft room to **Delete** it or switch **Make it a room** / **Make it a corridor**; **Delete unsure rooms (n)** removes all low-confidence boxes.
  Add missing rooms with **Room wand (W)** (fills the inside of the walls; where a wall has a gap, draw the room yourself). Rooms you did not film can stay (the walls stage only uses rooms that have cameras in them).
  The old method is **Older detector (black and white)** under **Known size** in the draft bar (then **Detect again**)
- Click the "plan" layer to see a **Checks** list in Properties (overlapping rooms, doors not on a wall, etc.; also shown in Notices). Click an item to select that room or door
- Saved automatically → `floorplan\plan.json`

### Size is automatic (you do not need real dimensions)
- Plan photo: the scale is set **roughly** from the **door and corridor widths** in the drawing, assuming common sizes (door gap in the drawing about 0.7 m, corridor about 2.2 m) (on synthetic evacuation plans usually ±10–20%, sometimes ±35%).
  It is written as `"estimated"` in `plan.json` `source.scale`. An SVG without a size is also estimated roughly, as `"default"`.
- Refit from video: after registration, the **height from the floor to the camera** is measured and compared with the height you held the camera at (route `camera_height`, default 1.4 m) → the merge stage
  fixes the size of `merged\building.ply`. The log and report get one line such as "scale from video: … ×0.83 (±8%)". Details are in `merged\layout.json` `scale` and in each section's `colmap\register.json` `scale_cue`.
- Accuracy depends on **how well you know the camera height**: if it was really 1.3 m and you leave 1.4, the result is about 7% too big. Enter a camera height that fits your height and posture under **Advanced** in the section's Properties (**Camera height (m)**) for better accuracy (`project.yaml` `scale.camera_height_sigma`, default 0.12 m)
- If you know the real dimensions (optional): under **Known size** in the draft bar when importing, enter **Plan width (m)** and **Plan height (m)** (height needs the corners picked) or **Pixels per metre**, then **Detect again**.
  The scale is then `"measured"` → it is not changed from video (camera height is only recorded as a check)
- To turn this off: `scale: {auto: false}` in `project.yaml`
- **If you have tape-measured lengths (optional, most accurate)**: write them in `project.yaml`, and merge sets the size from them instead of camera height or the plan estimate.
  ```yaml
  scale:
    known_length:
      - {kind: ceiling_height, value_m: 2.65}                          # floor to ceiling (measured between the fitted floor and ceiling planes)
      - {kind: corridor_width, value_m: 2.41, section: corridor1, where: [12.0, 3.5]}   # where = plan coordinates (if missing, the middle of the cameras)
      - {kind: door_height, value_m: 2.05, model_m: 1.93, building_factor: 0.95}        # door height needs a value measured on building.ply in a viewer
  ```
  `model_m` and `points` are measured on building.ply, so also write that run's `merged\layout.json` `scale.factor` (1 if there was no size correction) as `building_factor`.
  Re-running only `--rerun merge` is enough (no retraining). Result: the log line "scale from n tape measurements: x…", and in `layout.json` `scale.known_length.items`,
  for each item the length before correction (`model_m`), after (`after_m`) and the remaining difference (`resid_pct`). Items that could not be measured get `error` (e.g. no fitted wall pair at that spot) → the rest are used; if none can be measured, the old method is used.
- Size check between sections (always on): after merge, the ceiling height of each section (and the corridor width of sections with corridor in their name) is measured; a difference over 2% gives a red warning in the report
  (`layout.json` `scale.consistency`). Within one floor of a building the ceiling height should be nearly the same → a difference points to a seam alignment or scale-cue problem.

## 6. Draw the route (optional)

Pick a section in the Layers panel on the right → draw the path you walked with **Route (P)** → use the timeline at the bottom to pick scenes and place a **Checkpoint (M)** at every turn (red dashed ring), and anywhere else you like, such as in front of doors → saved automatically.
Between checkpoints, IndoorGS assumes you walked at a steady speed and splits the positions along the line by time. If a turn of more than 45° has no checkpoint, the `prior` stage stops (turns are counted after simplifying the line to 0.5 m; turns within 1 m of each other count as one, like a U-turn).
With both a space and a route, the expected position of each frame is given to COLMAP, so registration goes wrong less often on white walls and in dark corridors.
If videos do not play in the app, see Troubleshooting below.

### Without a route: import an old registration · LingBot
There are two cases where you do not need to draw a route. The section's Properties then show **"Imported registration: no route needed"** or **"Fast poses (LingBot): no route needed"**.
Instead of a route, click **Set captured room** and click the room once (step 3 of the guide also asks for this instead of a route: "Captured room per section").
1. **Import an old registration** — use a COLMAP result that is already well registered (e.g. rooms from an earlier capture) without registering again:
   ```yaml
   sections:
     - {name: corridor1, video: D:/capture/1.MP4}      # corridors first (the reference for seam alignment)
     - {name: corridor2, video: D:/capture/2.MP4}
     - {name: room3, import_model: "D:/old_run/room3/data"}   # folder with images + sparse/0 (no video needed)
     - {name: room4, import_model: "D:/old_run/room4/data"}
   ```
   extract and prior are skipped, and register brings that model into `sections\room3\data` (photos are copied; the originals are not changed. To save disk space, `register.import_hardlink: true`). Diagnose, train, cleanup and fill run as usual;
   the walls stage is skipped because the model is not in plan coordinates (fill uses points for the floor and ceiling).
   Layout: copy an old layout file in the `layout_v4` format (per-section 4×4 matrices from an earlier Unity/Brush pipeline) to `merged\layout.json` and add `"section_keys": {"room3": "3", "room4": "4", "room5": "5", "room6": "6"}` at the top.
   merge converts y-down (old Brush/Unity) → z-up. If you set the **captured room** of each room section, the old building coordinates → plan coordinates are aligned at the room center, and then
   seam image alignment refines the fit against the neighboring corridor. Sections that are not in the layout file are placed roughly in their room once you set the captured room (room hint).
   If it is off, use **Adjust position in the building**. Results: `merged\layout.json` `layout_input`, `sections.<section>.seam_image_align`, `room_hint`.
2. **LingBot without a route** — with `register.mode: external` and no route (or no turn checkpoints), prior is skipped, the external poses are only leveled before registration,
   and merge places the section using the captured-room hint (experimental, checked on synthetic data only).

### Capture scope (rooms a section captured)
There is one plan but one video per section, so one video may cover only one room or one corridor. For each section you set its **captured rooms**.
- The default is **automatic**: the rooms that contain registered cameras (before registration, the rooms the route line passes through are shown as a preview).
- To choose yourself: select the section → tools `⋯` > **Captured rooms (S)** → click rooms to add or remove them (saved right away to `sections\<section>\scope.json`).
  Filled = selected scope, dashed = the rooms auto would pick. **Back to auto** in Properties clears your choice and goes back to automatic.
- You can also write it in `project.yaml` instead of the app: `- {name: corridor1, video: D:/capture/1.MP4, rooms: [corridor1]}`.
  Writing different values in both places is an error (use one place only). If it is set in project.yaml, you cannot change it in the app.
- Used by: the walls stage (rooms to make planes for; `walls\planes.json` `rooms_source: manual|auto`) and merge room cropping (only when turned on).
  After a change, re-run, e.g. `indoorgs run <project> --rerun walls`, for it to take effect (it does not re-run by itself).
- **Merge room cropping** (`merge.crop_to_scope`, **off by default**): when on, splats outside the scope rooms' floor + `crop_margin` (0.3 m) are removed for each section
  (around doors of scope rooms, door width/2 + `crop_door` 1.0 m is kept). On real test corridors 1 and 2 this also threw away splats outside the room that made up the wall color, leaving black holes,
  and two sections that both owned the same room produced blurry overlapping splats → the default is **split by camera position** (see results below). The number removed is in `merged\layout.json` `sections.<section>.crop`.

## 7. Run

Click **Build** at the top (per-section runs and **Stop after** are in ☰ Menu > **Stages and logs…**; one section only: `⋯` on its Layers row > **Build this section**).
It first shows **what will run and roughly how long it takes** and asks you to confirm (e.g. "corridor2: registration from the start (2 h – 7 h)").
A section whose registration stopped halfway **restarts registration from the beginning** (it does not resume). Cancel if you do not want that.
Order: frame extraction → (route positions) → registration → diagnosis (drop teleporting photos) → (fit wall planes, plant initial points) → training → (snap to walls) → cleanup → fill (floor/ceiling holes) → short retraining → merge → report.
- Frame extraction automatically keeps **at most 1,100 frames** (`extract.max_frames`, 0 = no limit). Nothing to do.
  If the median frame gap after thinning is more than 0.7 s, you get a warning → split long videos into sections or raise max_frames.
  Photo folders (`sections[].images`) are separate from this limit and **all photos are used** (`extract.max_photos`, 0 = all).
  If a photo folder mixes cameras or lenses (EXIF model / focal length, e.g. phone 0.5× + 1×), only the largest group is used, with a warning (with `extract.mixed_cameras: all` all are used, and registration gets a separate COLMAP camera per camera/lens — starting focal length from the EXIF 35 mm equivalent).
  To pass more registration options: `register.mapper_args: ["--Mapper.xxx", "value"]` (after changing, use `--rerun register`; a plain run only warns).
  Sharp frames are preferred, turning spots (where the view changes a lot) get more frames, and gaps between frames stay under about 1.5 s. The log has one line "N candidates … reduced to M",
  details in `frames\done.json` `thin`. The video is read twice, so extraction takes longer. 1,100 is the frame count at which an earlier test corridor registered well
  (with 2,878 frames, matching stalled for over 10 hours on an RTX 3060 Ti). To apply it to a section that is already extracted, use `--rerun extract` (the previous frames are kept as `frames_prev_<time>`, and later stages re-run too)
- Stages in parentheses only run when a space + route exist and registration is in plan coordinates. Wall flattening is turned on and off with `walls:` in `project.yaml`.
  **Defaults**: `enabled` and `seed` on (plane fitting + initial points on planes = a clear gain);
  `repair` and `remove_behind` **off**. `snap` and `flatten` (snap to walls and flatten) are **also off by default** (earlier versions turned them on automatically with finetune + Brush + seed, but
  the evidence was a single +0.24 dB run, within noise). To turn them on: `walls: {snap: true, flatten: true}` + finetune (on by default for Brush). Fixing without retraining makes things worse (−4.4 dB).
  `plan_align` (on by default): from facing pairs of fitted planes (two side walls, floor-ceiling, two end walls), the model → plan similarity transform (scale, tilt, position) is refit,
  written to `walls\planes.json` `plan_align`, and **applied to that section's PLY at merge time** (a tape-measured plan is assumed to be more accurate than the hand-drawn route). Training and wall snapping are unchanged.
  Synthetic corridor: route scale error 4.8% → median camera-to-plan error 0.31 → 0.08 m. If the plan dimensions are wrong, the result is off by the same amount, so use it only with a tape-measured plan (otherwise `plan_align: false`)
  `repair: true` needs snap. The original `splat.ply` is kept and `splat_walls.ply` is written separately.
  `trust_plan_dims: true` (off by default): only when you trust tape-measured plan dimensions — a wall that could not be fitted (no points) is estimated from a fitted parallel wall + the plan width
  `scale_search` (on by default): measures model scale / plan scale from facing pairs of fitted planes (over 2% difference gives a **scale warning** in the log and report, `walls\planes.json` `scale_check`),
  then first moves far end walls by that scale and refits with a window widened in proportion to distance (up to 1.5 m) (`source: "fit_scaled"`). By default no initial points are planted on these planes (turn on with `seed_scaled: true`)
- Diagnosis: **a photo is dropped only when there is evidence that the photo itself is wrong** — teleports, rotation jumps (more than 15° away from the photos before and after, or more than 5× the local rotation speed),
  photos with very few observed 3D points, and photos with large reprojection error (`teleports`, `rotation_jumps`, `low_observations`, `high_reproj_error`).
  If low observations or large reprojection error hit more than 15% of photos, nothing is dropped; there is only a warning.
  **Being far from the (roughly drawn) route or from the plan rooms is not enough to drop a photo** (on test corridor 1, dropping 75 "far from route" photos left a hole). Instead the log and report warn
  "N photos far from route/plan (#a~#b …)" → check that range in 3D. Exception: if register judged the model to be **folded**, they are dropped
  (default `exclude_by_position: auto`; folded pieces agree photo-to-photo, so other checks do not catch them). To always drop, `true` (old behavior); to never drop even when folded, `false`.
  The threshold is unchanged (for registration fitted to the route: median fit residual × 5, 1–2 m, `diagnose.json` `far_from_prior_threshold`).
  `diagnose.json` `excluded_by` = photos dropped per reason, `position_warnings` = photos that only got a warning
  If the model is upside down (camera up direction points down), diagnosis **fails** and does not write `data_clean` → register again with `register: {pair_verify: true}`
- Post-training cleanup (`cleanup`, after snap and before repair): **default `enabled: auto` = on for Brush only, off for LichtFeld** (on a real LichtFeld result of test corridor 1,
  walls smeared starting from the cleanup stage. Synthetic: with a 4.9° mismatch between the registered model and the plan on white walls, the 'air' rule removed real wall splats, leaving 3% of wall cells as holes).
  To turn it on or off regardless of trainer: `cleanup: {enabled: true}` / `false`. In the app (☰ Menu > **Build settings…** > **Cleanup after training**): Auto / On / Off.
  When cleanup is off, fill and merge use the raw training output `splat.ply` (a fill made earlier from a cleaned file is treated as stale and rebuilt).
  When on, by default only floaters inside rooms are removed (`floaters`) →
  `splat_clean.ply`; open `removed_clean.ply` to see what was removed. Other steps (very large splats `huge`, needle splitting `needles`, SH color spikes `sh`) are turned on
  by listing them, e.g. `cleanup: {steps: [floaters, huge, needles, sh]}` in `project.yaml`. Needle splitting increases the splat count (on synthetic scenes with 11–16% needles, +77–112%)
- Short retraining (`finetune`, after fill and before merge, on by default, Brush only): trains 1000 more iterations from the post-processed PLY, continuing from the original iteration number
  (no densification, fixed learning rate) → `train\<run>\finetune\splat_ft.ply`. Merge uses this (it retrains when inputs or settings change).
  `project.yaml`: `finetune: {enabled: true, iters: 1000, lr_mean: 1.0e-6, lr_scale: 6.0e-3, refine: false}`. To turn off: `enabled: false`.
  LichtFeld is skipped because it has no confirmed option to turn off densification. **On your PC, check that `brush_app.exe --help` lists `--start-iter`, `--lr-mean`, `--lr-mean-end`,
  `--lr-scale`, `--lr-scale-end`, `--growth-stop-iter`, `--refine-every`** (if not, this stage stops and tells you).
- Registration (with space + route): the default is **two-pass registration + pair verification with route poses** (`register: {pair_verify: true}`).
  Pass 1 registers using only neighboring photo pairs → candidate pairs within 12 m along the route are added → pairs that disagree with the pass-1 poses (false pairs, e.g. because both ends of a corridor look alike) are removed from a copy of the DB → pass 2 → level and fit to the plan.
  On a synthetic corridor this removed folds and teleports. Registration takes roughly twice as long.
  For video filmed hand-held with tilt (no gimbal leveling), `gimbal_level: false`. To use the old single-pass registration, `pair_verify: false`.
  Candidate range: `verify_max_distance` (12 m; 8 if matching takes too long), `verify_max_neighbors` (300). 6 m and 80 frames were not enough
  Speed: by default pass 1 registers only every 3rd photo and interpolates between them (`pass1_stride: 3`; 1 = all, as before). On a synthetic corridor this was faster and had fewer folds.
  `pass2_mapper: global` makes pass 2 4–5× faster but is **experimental and risky** (large folds depending on the seed). If you use it, always check the diagnose results (teleports, dropped photos)
  Pass 2 uses `pose_prior_mapper` by default (`pass2_priors: true`). With `false`, the plain `mapper` runs without position constraints, followed by leveling and plan fitting — 2.6–3× faster but folds more often on dense video, so it is not the default.
  Fold check: judged by the share of photos farther than a distance scaled to the route error (`far_m` = 3 × route error; 1.5–3 m for a roughly drawn route), plus teleports and rotation.
  The log shows one line **"fold check: …"** and **the problem ranges (photo number range #a~#b, distance to the constraint)**. Even if it is not a fold, if a "range far from constraints" appears, look at the route for that range again.
  Retries are **automatic** by default (`fold_retries: null`): 0 (check and report only) if pass 2 is pose_prior_mapper (default), 1 for plain mapper or global. If a retry gives the same result as before, no more retries.
  (On real test corridors 1 and 2, retries gave the same numbers and took 2–3 hours each.) For the old behavior, `fold_retries: 2`. The ranges are in `register.json` `pass2_attempts` `fold.segments`
- **Revisit refinement (on by default, `refine_revisits: true`)**: fixes double images, where two visits to the same place in one video do not line up and objects appear twice.
  After pass 2, all distant pairs are checked again with the pass-2 model, keeping only "same place" pairs (the 3D positions of the same feature within 0.6 m) and **dropping look-alike different places** such as evacuation plans and signs,
  then triangulation + BA are run 5 times with tolerance 80 → 40 → 20 → 10 → 4 px (intrinsics fixed) → aligned to the original coordinates → `colmap\sparse_refined\0`.
  It is not used if the error of the revisited pairs gets worse. Log: "revisit refinement: … median error A -> B px". Done by hand on test corridor 1: about 25 min, 33 → 0.9 px.
  To turn off: `refine_revisits: false`.
  **To only refine a project that is already registered**: move that section's `data` folder aside (rename it) and run `indoorgs run <project> --section <section> --until register` → registration is skipped and only refinement + undistortion run.
  After that, run diagnose and train with `--rerun diagnose`.
- **Re-register from neighboring frames (on by default, `recover_neighbors: true`)**: after revisit refinement, photos that were not registered and
  photos with wrong poses from teleports or rotation jumps are re-attached instead of thrown away. Video frames are only a few cm apart, so the pose is predicted from the good frames before and after
  (rotation slerp, position linear; up to 12 frames gap on both sides `recover_max_gap` / within 3 frames if only one side `recover_extrap`),
  and COLMAP `image_registrator` runs on a DB copy where that photo's pairs are limited to the 10 frames before and after (`recover_window`) + photos within 1.5 m of the predicted position (`recover_near_m`)
  → **accepted only if within 0.3 m (`recover_pos_tol_m`) and 10°+ (more where the camera turns fast) (`recover_rot_tol_deg`) of the prediction, with acceptable observations and reprojection error**
  → triangulation → BA → re-check → `colmap\sparse_recovered\0`. Photos that could not be attached are listed with the reason in the log, `register.json` `recover`, and the report's "Photo counts".
  Log: "neighbor-frame re-registration used: 1017 -> 1087 photos (missing … + wrong poses … recovered) …". Only for plan-coordinate registration (space + route).
  Synthetic: most missing photos and wrong poses were recovered to within a few cm of ground truth, 0 new wrong poses, in tens of seconds.
  Long gaps (more than 12 frames, e.g. a 3rd visit that pass 1 and pass 2 both missed entirely) cannot be predicted and are not recovered. To turn off: `recover_neighbors: false`.
  To **only re-register** a project that is already registered: as with revisit refinement, move the `data` folder aside and run `--until register` → then `--rerun diagnose`.
  In pair verification, pairs of photos with no pass-1 reference pose are not removed right away (`verify_unknown: loose`); they are checked against a reference interpolated over a longer gap (12 frames), and removed only if there is still none
  (the revisit links removed here are restored by revisit refinement above using the pass-2 model). `verify_unknown_max_m: 3`, which also keeps pairs within 3 m on the route with a matching walking direction, is experimental
  (on synthetic data: once perfect, once folded)
  `candidates: strata` (optional): instead of "the 300 nearest", candidate pairs are thinned per distance band (all within `strata_near_m` + 1 in `strata_every` in farther bands). Keeps distant pairs from being lost in dense video.
  `mode: anchored` (experimental): uses the drawn route as strong pose information — poses are set first without incremental registration (assumes gimbal leveling), only pairs near the route are matched → triangulation with fixed poses → one final refinement.
  On a synthetic corridor registration became much faster. Not the default yet. If you use it, always check the diagnose results. Do not use it for hand-held tilted video
  If a checkpoint time is wrong, part of the model can get the wrong scale, so this is checked with photos that saw the same wall from opposite directions. If the log or report shows **"route timing may be wrong: route spacing vs. video travel distance differs up to …. suspect: anchors around spans … recheck those anchor times in the video"** (anchor = checkpoint),
  check that checkpoint time in the video again and fix path.json (register automatically re-splits the route and registers once more: turn off with `anchored_retime: false`; the check itself with `anchored_timing_warn: 0`)
  `mode: external` (experimental): uses camera poses from another program (currently a **LingBot-Map 2.0** output folder, or `poses.json`) as initial poses.
  `register: {mode: external, external_poses: "lingbot/{section}"}` (relative to the project folder; `{section}` = section name; default `sections\<section>\external`).
  The poses are fitted to the route (without a route, only leveled; scale from `external_scale`), then only nearby pairs are matched → triangulation with fixed poses → BA → route fit → revisit refinement.
  LingBot-Map 2.0 is **CC BY-NC 4.0 (non-commercial)**. Compare it with COLMAP first using `experiments\lingbot\compare_poses.py` before relying on it
  `mode: self` (experimental; no plan, route or LingBot): runs COLMAP once with neighbor pairs only (a copy `colmap/self_pass1/db_self.db`,
  `register.self_stride` 1 = all photos) and uses those poses like external poses, so that distant pairs (revisits) are kept only if they agree with those poses before registering. Its purpose is to stop the model from folding
  because of false revisit pairs in video without a plan. If the neighbor-pair model breaks into pieces, it is cut at capture gaps and scale jumps and then re-joined:
  pieces that share a photo are joined through that camera; otherwise `register.self_bridge_pairs` (1500) distant pairs between pieces are matched separately and joined via 3D points,
  accepting only hypotheses where photos adjacent in time are also adjacent in space and the step length is similar (`colmap/self_join.py`, result `self_pass1/join.json`).
  Synthetic corridor: the default registration had 120 of 255 photos wrong by more than 1 m (folded). With self, seeds 0, 1 and 2 registered 246, 255 and 246 photos with 0 wrong by more than 1 m
  (including seed 0, which earlier had 109 wrong). The COLMAP mapper varies a little between runs, so results can vary;
  always check with diagnose and SuperSplat.
  **LingBot: automatic run ("Fast registration")**: if LingBot is installed separately (its venv, clone and weights), `register.mode: external` alone makes
  the `poses` stage (frame extraction → route → **poses** → registration) run LingBot and write to `sections\<section>\external\lingbot`, and registration reads it.
  To turn it on: in the app, ☰ Menu > **Build settings…** > **Fast registration** card > tick **Use fast registration** (**Check that it runs** tests the LingBot install; non-commercial licence), or in project.yaml:
  ```yaml
  tools:
    lingbot_python: C:/3DGS/lingbot/.venv/Scripts/python.exe
    lingbot_repo: C:/3DGS/lingbot/lingbot-map-v2          # clone that contains infer.py
    lingbot_checkpoint: C:/3DGS/lingbot/checkpoints/base-streaming   # model_weights.pt + config.json
  register: {mode: external}
  ```
  `indoorgs init` looks in the default places `C:\3DGS\lingbot`, `C:\tools\lingbot` and `~/lingbot` (or lingbot* under the `--search` folders) and fills these in; `indoorgs check` checks python, torch+CUDA, the weights and the flashinfer replacement module.
  On Windows, `--no-compile` + the bundled `indoorgs/_vendor/flashinfer_shim` (put first on `PYTHONPATH`) are used automatically. 1,100 frames: LingBot about 5 min + registration about 40 min (RTX 5090; default COLMAP about 3 hours).
  **Installing LingBot** (once per PC; its own venv, never the global pip; CUDA GPU with BF16, torch ≥ 2.8; non-commercial licence). Windows, in `C:\3DGS\lingbot`:
  ```powershell
  git clone https://github.com/Robbyant/lingbot-map-v2 C:\3DGS\lingbot\lingbot-map-v2
  py -3.12 -m venv C:\3DGS\lingbot\.venv                       # 3.11 also works
  C:\3DGS\lingbot\.venv\Scripts\python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  C:\3DGS\lingbot\.venv\Scripts\python -m pip install numpy Pillow opencv-python einops "huggingface_hub>=0.25" "safetensors>=0.4.3"
  C:\3DGS\lingbot\.venv\Scripts\python -m pip install --no-deps -e C:\3DGS\lingbot\lingbot-map-v2   # without flashinfer (Linux only)
  cd C:\3DGS\lingbot\lingbot-map-v2
  C:\3DGS\lingbot\.venv\Scripts\python download_model.py --source hf --output C:\3DGS\lingbot\checkpoints\base-streaming   # model_weights.pt, 4.4 GB
  ```
  Then `indoorgs init` (or the paths above in `tools:`) and `indoorgs check <project>`. On Linux, use `.venv/bin/python` and install the real `flashinfer-python` if you can; otherwise the shim is used.
  Behind a TLS-inspecting network, pip needs `--use-feature=truststore`. Relative `tools.lingbot_*` paths are read from the project folder.
  **LingBot-Map 1.0 fallback (Apache-2.0 code and weights, [LINGBOT_V1.md](LINGBOT_V1.md), real runs not yet verified)**: if 2.0 is not installed, the poses stage uses 1.0 (`tools.lingbot_version: auto`; `2` or `1` forces one; `indoorgs check` prints which and its licence). A 2.0 run that fails is never retried with 1.0. Install in its own venv:
  ```
  git clone https://github.com/Robbyant/lingbot-map C:\3DGS\lingbot\lingbot-map
  py -3.10 -m venv C:\3DGS\lingbot\lingbot-map\.venv
  C:\3DGS\lingbot\lingbot-map\.venv\Scripts\python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
  cd C:\3DGS\lingbot\lingbot-map
  .venv\Scripts\python -m pip install -e ".[vis]"     # batch_demo.py imports viser
  .venv\Scripts\huggingface-cli download robbyant/lingbot-map lingbot-map.pt --local-dir checkpoints   # 4.6 GB (newer huggingface_hub: `hf download ...`)
  ```
  ```yaml
  tools:
    lingbot1_python: C:/3DGS/lingbot/lingbot-map/.venv/Scripts/python.exe
    lingbot1_repo: C:/3DGS/lingbot/lingbot-map           # clone that contains demo_render/batch_demo.py
    lingbot1_checkpoint: C:/3DGS/lingbot/lingbot-map/checkpoints/lingbot-map.pt
  ```
  `indoorgs init` finds it too. It runs `demo_render/batch_demo.py --no_render --save_predictions` (SDPA attention without flashinfer, `--compile` only with `register.lingbot_compile: true`) and keeps its raw output in `external\lingbot\raw` (about 5 MB per frame).
  **The default is still `two_pass`** (license and validation still open). To use poses you computed yourself, use `external_poses` as before (then the poses stage does not run).
  To re-run: `--rerun poses` (the previous output is kept as `lingbot_prev_<time>`). Time limit `register.lingbot_timeout_min: 180`; an 8 GB GPU may run out of memory
  **LingBot depth (experimental, off by default)**: with `register: {mode: external, lingbot_depth: true}`, LingBot runs
  without `--no-depth`, and depth from every 4th frame (`lingbot_depth_stride`) is stored compactly in `external\lingbot\indoorgs_depth.npz` (1,100 frames about 160 MB). At the end of registration,
  depth is brought into model coordinates with a per-frame scale fitted to registered points, and the **floor and ceiling heights** are measured → `colmap\register.json` `depth_planes`
  (`ceiling_height_model` = ceiling height that does not depend on the camera-height assumption; log "depth floor z …, ceiling height …"). Recorded only; not yet used for the final size correction.
  For a section that is already registered, without registering again: `python experiments\lingbot\depth_planes.py --project <copy> --section <section> --lingbot <LingBot output with depth> --out <new folder>`.
  With `walls: {depth_seed: true}` (off by default), that depth adds initial points on white walls and floors in cells with few SfM points (within 4 cm of fitted planes or the depth floor/ceiling, up to 20% of the SfM points, `data_seed`).
  **Coverage map**: `python experiments\coverage\new_views.py --project <copy> --section <section> --out <new folder> [--extra-lingbot <LingBot output>]`
  → for each plane cell, the number of photos and viewpoints that saw it, a picture of likely hole spots (fewer than 3 photos), and the % of area newly covered by extra photos (e.g. 2,499 LingBot poses) (to judge "is it worth adding photos" without registering).
- Finished stages are not run again. If you stop halfway, the next run continues where it left off
- Logs: ☰ Menu > **Stages and logs…** (click a cell); files are `logs\<section>_<stage>.log`
- Training time (RTX 3060 Ti, test corridor 1): Brush default about 36 min, LichtFeld default about 1.5 hours. Extraction and registration are extra
- **Evaluation split off by default (`train: {eval_split: false}`)**: training that goes to merge and Unity uses all photos (on test corridor 1, holding out 1 in 8 photos = 118 photos
  even in the final result left holes). In that case no PSNR is reported (report "none (all photos trained)", eval.json `eval_split: false`).
  **Use `train: {eval_split: true}` only when comparing settings or measuring PSNR** (holds out 1 in 8 photos; same conditions and command as the earlier test-corridor records).
  Why it does not train twice automatically (once for scoring, once final): LichtFeld 46–90 min and Brush 25–36 min would double. Choose with true during experiments, then do the final run once with false.
  `--rerun train` trains into a new numbered folder (`_2`) and merge uses the newest folder, so do not merge while a scoring run is the newest (check the "held out for evaluation" column in the report's "Photo counts")
- **Fixed evaluation photos (`train: {eval_split: true, eval_list: auto}`)**: the trainer holds out "every 8th registered photo by name", so if even one more or fewer photo
  registers, the evaluation photos shift (most PSNR comparisons so far were measured on different photos). `auto` = fixed to photos whose frame number (file name `f_<number>_…`) is a multiple of 8
  → runs from the same frames folder are measured on the same photos even if their registered counts differ. A list also works (`eval_list: [f_00008_000123, …]` or
  `eval_list: eval.txt`). The trainers have no list option, so training uses `data_eval\` (links with an `s00000_` sequence prefix on the photo names + the same poses)
  so that the trainer's every-8th rule picks those photos (the original photos and data_clean are unchanged). eval.json `eval_list.stable` is the fixed list.
  Because of leftover slots, a few photos outside the list (`extra`) may be held out, or a few list photos (`dropped`) may be missed (usually 0–2).
  Brush averages PSNR over the fixed list only (`psnr_all` = all); LichtFeld uses the metrics.csv average, so `extra` is mixed in. When comparing with the baseline, run the baseline with the same setting.

### Training setting experiments (optional)
When you try training settings, change only one thing at a time and keep the result from before the change. Measure PSNR with `train: {eval_split: true}`.
1. Baseline: `train: {trainer: brush, preset: default}` (1920 / 3 million / SH2 / 30,000)
2. `walls: {seed: true}` — initial points on white wall planes
3. `train: {trainer: lichtfeld}` — LichtFeld MRNF (GPL, separate install)
4. `train: {exposure: true}` — per-photo brightness correction (gains are matched so SfM point colors agree between photos, `trainers/prep.py`). By default brightness only (`exposure_mode: luma`); for color too, `rgb` (walls turned yellow on a test corridor). For the whole building, `joint: {exposure: true}` (saved downscaled to 1920)
5. `train: {sor: true}` — removes SfM points far from their neighbors (K 5, mean + 1.3 standard deviations). Wall seed points are kept
6. `train: {flat_seed: true}` (on by default, together with `walls.seed`) — wall seed points start as flat, nearly opaque Gaussians (`init.ply`, read by Brush)
7. `walls: {detect: auto}` (on by default; to turn off, `detect: off`) — finds walls, floors and ceilings from the model even in sections without a plan, to make initial points and see-through % (`walls/detect.py`).
   First check "detected N walls … rejected …" in the log and `walls\planes.json` `detect` (furniture fronts must not be detected as walls). Comparison is easier together with 6.
   You can measure the see-through % of an existing PLY on the same planes with `python experiments\seethrough\measure.py <ply> walls\planes.json data_clean` (frame applied automatically)
4–6 build `data_prep/` and train from there (recorded in `prep.json`; not rebuilt if the settings are the same). Result: `prep` in `stats.json`.
Example settings: `examples\first_run\project.yaml`.
Numbers to compare: PSNR, semi-transparent ratio, **novel-view see-through % (wall / floor)** (report table: the area of fitted planes with coverage below 0.5, seen from training cameras moved sideways ±0.5 m, up/down ±0.3 m, turned left/right ±30° and turned down; in parentheses = below 0.9. Lower is better. Plan-coordinate sections only). 'Wall see-through (training views)' is the old value — overlapping semi-transparent splats look opaque from training views, so it comes out lower than reality (test corridors 1 and 2: 0.0%, yet see-through in a viewer). For an existing PLY: `python experiments\seethrough\measure.py <ply> <planes.json> <data_clean>` (CPU, with pictures)
**VR-view see-through % (last column of the report table)**: from eye heights of 1.6 m and 1.2 m around the walked route, rays looking straight at walls and down at the floor, counting only splats within ±5 cm of the plane;
the share with coverage below 0.5 (in parentheses below 0.9, plus the most see-through wall). Things hidden by fog behind the plane or mirror images below the floor are not counted as 'blocked' (in VR, with two eyes and motion, fog at the wrong depth shows through).
It is normal for this to be higher than novel-view see-through. For an existing PLY: `measure.py … --vr`.

### Whole-building link and training (on by default: link → joint → qa)
Three more stages run after merge (with 2 or more sections).
- **link**: starting from the merge layout, photos where sections meet (plan doors + places where cameras are close) are matched to each other, then a global BA. Finds the layout again without manual correction (on the second capture of the test building, including a room that was 90° off: +0.49 dB held-out over the manual layout). Result `link/link.json`. About 8 hours for 7,200 photos (BA runs on the CPU). If interrupted, running again continues.
- **joint**: trains all photos at once in building coordinates with Brush. Starting splats = `merged/parts` moved by the link correction. Result `joint/building.ply` (final). The splat budget fits the GPU (`gpu_profile: auto`, via nvidia-smi: 32 GB 15 million (26 min measured on an RTX 5090), 24 GB 10 million, 16 GB 7 million, 12 GB 5 million, 8 GB 3 million — all except 32 GB are estimates). You can set it yourself with `joint.max_splats`. With `joint.holdout_frac: 0.1`, it first holds out 10% as contiguous ranges and trains once more to produce a score (twice the time).
- **qa**: checks the final PLY (NaN, splat count, semi-transparent ratio, fog in doorways, link warnings) → `qa.json`. Warnings only.
To turn off: `link: {enabled: false}`, `joint: {enabled: false}` (the final result is then merged/building.ply).

## 8. Check the results
The **"Photo counts"** table in `report.html`: extracted → registered → recovered from neighboring frames → dropped by diagnosis → final model → held out for evaluation → **used for training**.
Below it: reasons and ranges (#a~#b) for photos that could not be recovered, photos dropped per diagnosis reason, photos that only got a far-from-route warning, ranges judged as folded, and the revisit (places passed twice) check result.
If fewer than 90% of extracted photos are used for training, look at the reason line and check that range in 3D (earlier run on test corridor 1: about 820 of 1,100)

- **Revisit consistency in diagnosis**: pairs from revisited places are measured with the final poses (3D distance between the two visits of the same point + epipolar error); groups of 50 photos by number
  that are off by more than 8 cm or 5 px get a warning ("revisit consistency: … mismatched: #50~99 <-> #250~299 53 cm, 1.0 px … may be a double image").
  This can appear even with good PSNR — rotate that range in 3D and look. No photos are dropped. `diagnose.json` `revisit`. To turn off: `diagnose: {revisit_check: false}`
- **View result** = shows the result PLY in the center, reduced to points. ☰ Menu > **Results and report…** > **Report** = `report.html`: frames per section, registered count, PSNR, semi-transparent ratio, wall see-through %, dropped photos (teleport, rotation jump, low observations, reprojection), transform to the plan, camera positions on the plan
- Section PLYs: `sections\<section>\train\<trainer>_<preset>\splat.ply` (snapped to walls `splat_walls.ply`, cleaned `splat_clean.ply`, repaired `splat_repaired.ply`), holes filled `sections\<section>\fill\holes_backdrop.ply`, retrained `...\train\<trainer>_<preset>\finetune\splat_ft.ply` (the final one used by merge)
- Removing far-off splats (`merge.far_crop`, on by default): at merge time, splats are removed if they are outside the floor of the **captured rooms** (the union of section scopes; if unknown, all plan rooms) + 1 m (`far_margin`), outside floor −0.5 m to ceiling +0.5 m, or more than 8 m (`far_cam_m`) horizontally from every section camera. Splats floating where unfilmed rooms are on the evacuation plan are removed too. Splats just outside walls are kept. Per-section results get the same crop in `merged\parts\<section>.ply` (`merge.write_parts`). To turn off: `merge: {far_crop: false}`
- Backdrop layer: on by default. Laid behind floor and ceiling holes that training did not cover, so nothing shows through. To turn off: `fill: {enabled: false}` (merge then uses the training result as-is). Walls: default `fill: {walls: fitted}` = discs with projected photo colors are laid **1.5 cm behind** the walls fitted by wall plane fitting (`walls/planes.json`), only on cells that training cameras saw but training splats did not cover (door openings excluded). If not in plan coordinates or no fitted planes, nothing is laid. To turn off, `walls: "off"`; the old plan-boundary walls (−2.4 dB on synthetic data) with `walls: legacy` or `holes_only: false`. If many walls are semi-transparent, compare `wall_min_cover: 0.9` (normal scenes −0.4 to −0.7 dB). Where to lay discs is judged not only from training views but also from rays from **novel views** (beside the route, up/down, turned) (`fill: {wall_judge: novel}` default; old behavior `train`), and the same discs go on fitted floors and ceilings (`wall_floor_ceiling: true` default)
- One building: `merged\building.ply`. Merge:
  - **Split by camera position** (`merge.split: trajectory`, default): each splat is kept only from the section whose registered cameras are horizontally closer (removes blurry overlaps, e.g. corridor 1 seen from far away
    in the corridor 2 video). At seams (distance difference within `split_band` 0.5 m), the section with more views of that spot wins. To give one side more by hand:
    `merge: {split_bias: {corridor1: -0.5}}` (negative = that section gets more, in m). To turn off: `split: off`. Kept/removed counts in `layout.json sections.<section>.split`.
  - **Seam alignment** (plan-coordinate sections, on by default): level the floor (`level_floor`, up to 3° tilt and 0.3 m height) → align wall directions to the plan (`seam_align`, up to 8°) →
    from the second section on, a horizontal shift against the previous section using the wall cross-section at the seam (up to 2.5 m; both axes when walls in two directions are visible, as at corners). Door ICP is horizontal only.
    The applied values are in the merge log and in `layout.json sections.<section>.level`, `seam` (be suspicious if `seam.shift.near_5cm` does not rise much after the shift).
    If a seam is off by more than 2.5 m it may be aligned wrongly → check the route and plan first; if still off, use **Adjust position in the building** below (needs a floor plan).
  - **Seam image alignment** (`merge.seam_image_align`, on by default, needs COLMAP):
    when the cameras of two sections come within 3 m (`seam_image_dist`), seam photos (up to 40 per section) are attached to the previous section's model with COLMAP to get the later section's position, rotation and **scale**
    directly (this also fixes a ×1.1 scale caused by a wrong corridor width in the plan; synthetic seam error 65 cm → 2 cm). When it works, it replaces the wall-line alignment and door ICP above for that section.
    Log "seam image alignment -> corridor1 (inliers 34 of 34 B photos, residual 2.4 cm …)", `layout.json sections.<section>.seam_image_align`
    (`applied`, `resid_cm`, `vs_start` = difference from the starting layout). If it fails, `reason` gives why (too few photos, large residual, more than 3 m from the starting layout, etc.) and the old method is used.
    The starting layout (plan, `layout.json` matrix, **Adjust position in the building**) is only used to pick seam photos, so roughly within 1 m is enough. Time: a few minutes per seam.
    Temporary files in `merged\seam_work\` (can be deleted; with the same inputs, a re-run reuses them). To turn off: `merge: {seam_image_align: false}`.
    The seam split itself is still a hard cut (blending opacity in the overlap band doubled the overlapping walls and did not reduce semi-transparency, on synthetic data).

### Manual fixes
Places to fix appear in plain words in a bar over the plan (and in **Notices**). Each has a button; ✕ hides it.

1. **"corridor1: frames #64–#105 misaligned. Add a checkpoint there."** (registration folded that range; only with a floor plan and route)
   - **Show the range** → selects that section; the timeline at the bottom jumps to the video time of those photos (yellow band), and that part of the route on the plan is painted yellow
   - Scrub the video inside that band to see the scene, and click where you were on the route (the Checkpoint tool is active). Turns and doorways are good spots
   - Once saved, a **Re-align section** button appears → click it to see what will run and how long, then **Re-align**. Video features, pair matching and pass-1 registration are reused;
     it redoes from pair verification + pass-2 registration (real 1,100 photos 1–4 hours, versus 2.5–7 hours from scratch), then the later stages of that section (training etc.), and merge too if all other sections are done.
     The previous results are kept as `_prev_<time>`. Only works for sections made with two-pass registration (the default flow); otherwise the reason is shown
   - Revisit mismatches from diagnosis (**"corridor1: frames #300–#349 do not match revisit #50–#99. Add a checkpoint near #300–#349."**) are fixed the same way
2. **"room_r101: seam with previous section not auto-aligned. Use 'Adjust position in the building' if needed."** (off by more than 2.5 m or 8°, etc.; floor plan only)
   - **Adjust position** in the bar (or `⋯` on the section's Layers row, or the section's Properties > **Adjust position in the building**): the section's camera path (line) and wall-height points of the 3D result are shown over the plan
   - **Drag on the plan to move** (0.1 m steps), **drag the round handle to turn** (1° steps). You can also type **X (m)**, **Y (m)**, **Rotation (°)**. A rough fit is enough; automatic seam alignment refines the rest
   - **Save position** → `sections\<section>\manual_offset.json`. Click **Build** at the top and only merge runs again (the previous `building.ply` is kept as `building_prev_<time>.ply`). **Reset** = back to 0, **Close** = done
3. **Without a floor plan** there is no **Adjust position in the building** (the plan is the canvas it works on). A section reported as "only put beside the others" is moved in `merged\layout.json`: change that section's `matrix_4x4` (section → building, 4×4, z up; the last column is the x, y, z shift in metres; an edited `matrix_4x4` wins over `input_matrix_4x4`), set `"source": "manual"`, save, then `indoorgs run <project>` (merge notices the edit; `--rerun merge` works too). The section then stays exactly where you put it (seam image alignment and link do not move it), so place it carefully; to have seam image alignment refine a rough placement (within about 1 m) instead, also add `"pin": false` to that entry. The other, automatic sections are still placed automatically, and a section added later is attached to it or put beside it. If the section is registered again later, merge stops and asks you to check that placement (edit the entry or delete its `"model_identity"` once it is right)
- Viewing: drag the PLY onto [SuperSplat](https://superspl.at/editor) (in the browser, free). For VR, use Unity or another engine that reads 3DGS

## Troubleshooting

See also [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

- **Non-English paths**: COLMAP works with Korean (non-ASCII) paths (checked). But OpenCV and some tools have failed silently on such paths before, so **use an English (ASCII) path for the project**
- **COLMAP option errors**: `indoorgs check` shows the version and whether `pose_prior_mapper` exists. If it is not 4.2.1, option names may differ → use the latest 4.x. Offline, loop_detection in sequential matching may fail because it cannot download the vocabulary tree → `register: {loop_detection: false}` in `project.yaml`
- **LichtFeld missing / build failed**: follow the build guide in the LichtFeld-Studio repository. VS **2022** + "C++ Clang Compiler for Windows", CUDA 12.8. No Korean (non-ASCII) characters in the build bat file. An exe built for an RTX 3060 Ti may not run on an RTX 5070 PC (rebuild with `"86;120"`). Installing Visual Studio and CUDA is your own decision
- **Brush semi-transparency warning**: if the report shows a semi-transparent ratio of 80% or more, walls may show through in VR (Brush baseline on test corridor 1 = 86.9%). LichtFeld `default` gives 49.4% → use LichtFeld if you can
- **Failed stage**: the output folder is moved aside as `<name>_failed_<time>` and the original data is not changed. Read the log, fix the problem, and run again. You can delete failed folders yourself after checking them
- **Video does not play in the app**: browsers may not play the HEVC (10-bit) video of an Osmo Pocket 3. Processing is fine; only the preview in the timeline does not work (you can still pick times on the timeline). To make an H.264 preview copy:
  with ffmpeg, `ffmpeg -i 1.MP4 -vf scale=1920:-2 -c:v libx264 -crf 23 -an 1_preview.mp4` (keeps the original and writes a new file)
- **The app does not open**: type the address from the black window into the browser yourself. If the port is in use, close other IndoorGS windows

## Capture tips (from diagnosing test corridor 1)

More detail: [CAPTURE.md](CAPTURE.md).

- Walk **slowly**. Walking fast gives photos with jumping poses (teleports) (test corridor 1: 25 photos)
- **Avoid fast turns**. When changing direction, stop walking and turn slowly
- **Pause for 2 seconds at corners and doorways**, and pass corners several times with overlap → easier to join sections and to place route checkpoints
- Keep **enough floor in view** (point the camera slightly down). Otherwise the floor has holes
- If exposure changes a lot (brightness 53–187), Brush cannot correct it → use LichtFeld (exposure correction on by default)
