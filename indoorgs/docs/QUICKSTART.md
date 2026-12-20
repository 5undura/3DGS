# IndoorGS quick start

From videos to one building PLY. Every project.yaml setting: [SETTINGS.md](SETTINGS.md). Step-by-step Windows GUI guide: [USAGE_EN.md](USAGE_EN.md) (Korean: [USAGE.md](USAGE.md)).

**Linux / macOS**: the examples below use Windows paths. Replace them with your own; the commands are the same:

| Windows | Linux / macOS |
|---|---|
| `.venv\Scripts\activate` | `source .venv/bin/activate` |
| `C:\tools` (get-tools) | `~/tools` (Linux: Brush only; build COLMAP yourself, [TOOLS_PIN.md](TOOLS_PIN.md#linux)) |
| `D:/scan/my_building` | `~/scan/my_building` |
| `D:/capture/corridor.mp4` | `~/capture/corridor.mp4` |

macOS has not been tried at all (no pinned COLMAP or Brush build for it).

## 1. Install IndoorGS

You need Python 3.10+ (python.org; on Windows tick "Add python.exe to PATH"), an NVIDIA GPU with a recent driver
(`nvidia-smi` should work in a terminal) and git. Get the code (the package is on the `indoorgs` branch, in the
`indoorgs/` folder):
```
git clone -b indoorgs https://github.com/5undura/3DGS.git
```

**Windows (no terminal)**: in the package folder (the one with `pyproject.toml`), double-click
`windows\install.bat`. It makes a private Python environment `.venv` in that folder and installs everything there.
Nothing is installed system-wide. To type the `indoorgs` commands below in a terminal afterwards, first run
`.venv\Scripts\activate` in that folder (or call `.venv\Scripts\indoorgs.exe` directly). The double-click
scripts in `windows\` need neither.

**Terminal (Windows or Linux)**:
```
cd 3DGS/indoorgs
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS (instead of the line above)
pip install -e ".[all]"
```

## 2. Get COLMAP and Brush

```
indoorgs get-tools
```
downloads the exact COLMAP and Brush builds below from their release pages, checks the SHA256 against
[TOOLS_PIN.md](TOOLS_PIN.md) and unpacks them into `C:\tools` (Linux: `~/tools`, Brush only). It never overwrites a
folder that is already there. (Windows without a terminal: double-click `windows\get_tools.bat`.) Tools you get
after making a project: run `indoorgs init <project>` again (it fills only the empty `tools:` paths) or set them in
the GUI (Menu > Build settings > Programs).

| Tool | Version | Where |
|---|---|---|
| COLMAP | 4.2.1 (CUDA build) | Windows: github.com/colmap/colmap releases. Linux: build from source ([TOOLS_PIN.md](TOOLS_PIN.md#linux)) |
| Brush | 0.3.0 | github.com/ArthurBrussee/brush releases (`brush_app.exe` / `brush_app`) |

Or put them anywhere yourself. `C:\tools\...`, `~/tools`, `/opt`, `~/.local/bin` or a folder on PATH is found
automatically. Other folders: pass `--search <folder>`, or set the environment variable `INDOORGS_TOOLS`
to that folder.

Linux is **experimental**: the test suite runs there, but a full real run has not been done yet, and COLMAP with CUDA
has to be built from source.

## 3. Make a project

**Windows**: double-click `windows\new_project.bat`, type a name, fill in the videos when Notepad opens.

**Terminal**:
```
indoorgs init <folder>
```
creates the project folder and its `project.yaml`. You can also name the captures right away. The paths below are
only examples; replace them with your own files:
```
indoorgs init D:/scan/my_building --video D:/capture/corridor.mp4 --images D:/capture/lobby_photos
```
Each `--video` / `--images` becomes one section (repeat them in walking order). Or run `init` without them and
open `D:/scan/my_building/project.yaml` to list one capture per section, either a video or a folder of photos:
```yaml
sections:
  - name: corridor             # letters, digits, _ and -
    video: D:/capture/corridor.mp4
  - name: room_a
    video: videos/room_a.mp4   # relative paths are relative to the project folder
  - name: lobby
    images: D:/capture/lobby_photos   # jpg/png in walking order (file name order)
```
Tool paths that were not found stay `null`. Fill them in by hand. Optional tools found on the PC (LichtFeld,
LingBot) are filled in too; they are only used if you turn them on.

**You do not need a floor plan.** One section is levelled and scaled on its own: floor at z = 0, size taken from an
assumed camera height of 1.4 m (set `register: {route_free_camera_height: 1.6}` if you held it higher). With several
sections, each one is attached to an earlier one by matching photos near the start and end of both captures, so
**let consecutive captures overlap** (start the next video where the last one ended). A section that cannot be
attached is put beside the others with a warning in `report.html`. To move it: with a floor plan, use **Adjust
position in the building** in the web UI; without one, edit `merged/layout.json` (change that section's
`matrix_4x4`: its last column is the x, y, z shift in metres; set `"source": "manual"`; it is then kept exactly
there, add `"pin": false` to let seam image alignment refine a rough placement), then `indoorgs run D:/scan/my_building`.
A floor plan (evacuation map photo, DXF, SVG) is optional and helps with look-alike corridors.

`indoorgs init --images` sets `register: {matcher: exhaustive}` by itself for a folder of up to 300 photos (any order
works). Above that it keeps `sequential` (photos named in walking order); switch to `exhaustive` if they are not (slow).

## 4. Check

```
indoorgs check D:/scan/my_building
```
Look at the last line: `all required items ok` means you can run. A project made on another PC first lists its program paths and checks files only (`programs not run: project not trusted`); if they are yours to run, add `--trust`. Lines saying `optional`, `not configured`,
`other detected candidate` or `space (plan.json): missing` (no floor plan) are fine. The GPU line shows the splat
budget the final training will use. Example (one video section, tools from `get-tools`, 12 GB GPU):
```
COLMAP   : ok  C:/tools/colmap/COLMAP.bat version 4.2.1
brush    : ok (version 0.3.0)  C:/tools/brush/brush_app.exe
lichtfeld: optional, not set
video corridor    : ok  D:/capture/corridor.mp4
space (plan.json): missing (space features off)
GPU      : 12 GB (nvidia-smi), gpu_profile auto: section cap 4,000,000 (12gb), joint budget 5,000,000 splats (12gb)
LingBot  : not configured (optional: fast registration, …)

all required items ok
```
Without an NVIDIA driver (or when `nvidia-smi` is not on PATH) the GPU line says `not detected` and one more line
appears. It is only a warning: the run uses the 8 GB budgets, which are safe but smaller. Set `gpu_profile` in
`project.yaml` (or the environment variable `INDOORGS_VRAM_GB`) if your GPU has more memory.
```
warning  : GPU memory unknown (nvidia-smi not found): splat budgets assume 8 GB. Set gpu_profile in project.yaml or INDOORGS_VRAM_GB if your GPU has more
```
No NVIDIA GPU at all: frame extraction (`indoorgs run <project> --until extract`) and the web UI's editor work without
one. Brush trains through wgpu (WebGPU), not CUDA, but has only been run with NVIDIA GPUs here; other GPUs are
untested. LichtFeld needs CUDA. A COLMAP build without CUDA is untested (see the requirements in the
[README](../README.md#requirements)).
Exact tool downloads and their SHA256: [TOOLS_PIN.md](TOOLS_PIN.md).

## 5. Run

```
indoorgs run D:/scan/my_building
```
- It first prints a rough time and disk estimate. If free disk looks too small it stops; free space, or add
  `--no-disk-check`.
- Long. Use `--until train` to stop after per-section training, then run again later. Finished stages are
  skipped, so after a crash or Ctrl+C just run the same command again.
- One section only: `--section room_a`. Redo from a stage: `--rerun joint` (old results are kept).

Or run it from the local web UI:
```
indoorgs gui D:/scan/my_building --open      # Windows: double-click windows\IndoorGS.bat
```

## 6. Results

| File | What |
|---|---|
| `joint/building.ply` | **final** whole-building splats (Brush PLY; opens in SuperSplat, Unity splat plugins). With one section link/joint do not run: the final file is `merged/building.ply` (`indoorgs run` prints the path at the end) |
| `qa.json` | checks: `ok`, NaN rows, splat count vs budget, translucency, door fog, link warnings |
| `report.html` | per-section image counts (extracted / registered / dropped and why), link placement, scores |
| `link/link.json` | how much each section moved, shared 3D points per doorway |
| `merged/building.ply` | the merge-only result (used if link or joint is turned off) |

**Viewing the result**: open `report.html` in a browser first (how many images registered per section; a
section with few registered images is the usual cause of holes). Then drag the final PLY onto
https://superspl.at/editor (runs in the browser, nothing installed), or use `indoorgs gui <folder> --open` →
Results. Coordinates: floor at z = 0, z up; metres when a floor plan or `scale.known_length` was given, otherwise
estimated from camera height (`register.route_free_camera_height`, 1.4 m).

**Walls without a floor plan** (on by default): IndoorGS finds walls, floor and ceiling in each section and
starts training with flat seed Gaussians on them, which cuts see-through white walls. It was checked on one building
(gimbal video) only. Walls not at right angles are skipped; glass, mirrors or large furniture fronts can be taken for
a wall: check `sections/<s>/walls/planes.json` (`detect`) and the result, and set `walls: {detect: off}` if it looks
wrong. If the camera was not held at about 1.4 m, set `register: {route_free_camera_height: <m>}`. The flat seeds
need Brush (LichtFeld trains without them).

Want a quality score? Set `joint: {holdout_frac: 0.1}`. Contiguous stretches of 10% of the images are held out,
trained without and scored. This doubles joint time.

## 7. Next

- Filming tips that make the link step work: [CAPTURE.md](CAPTURE.md)
- Errors and fixes: [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- Every project.yaml setting with its default: [SETTINGS.md](SETTINGS.md)
- All stages and files: [../CONTRACT_EN.md](../CONTRACT_EN.md), design and measurements: [TECH_REPORT_EN.md](TECH_REPORT_EN.md)
