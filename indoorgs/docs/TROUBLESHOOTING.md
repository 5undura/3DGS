# Troubleshooting

Logs are in `<project>/logs/<section>_<stage>.log` and `logs/project_<stage>.log`. For a Python error, run the
same command with `--debug` to get the full traceback, and include it when you open an issue.

## Install and tools

| Symptom | Fix |
|---|---|
| `colmap: not found` / `brush: not found` after `init` | Put the path in `project.yaml` under `tools:`, or run `indoorgs init <folder> --search <tools folder>` / set `INDOORGS_TOOLS` (folders separated by `;` on Windows, `:` elsewhere). Linux names searched: `colmap`, `brush_app`. |
| `check` says COLMAP version is not 4.2.1 | Other versions may name options differently. Use 4.2.1 if a stage fails with an unknown-option error. |
| `check` says Brush version is not 0.3.0 / `missing options` | Brush renamed options after 0.3.0 (e.g. `--total-steps`). Use the 0.3.0 release. |
| `python` opens the Microsoft Store (Windows) | Settings → Apps → App execution aliases → turn off python. Or install from python.org with "Add to PATH". |
| `pip install -e .` fails offline (cannot fetch setuptools) | Install the build tools first while online: `pip install "setuptools>=77" wheel`, then `pip install --no-build-isolation -e .` (in the package folder, the one with `pyproject.toml`). |
| `ImportError: libGL.so.1: cannot open shared object file` (Linux, often a headless server) | opencv-python needs the system OpenGL library: `sudo apt install libgl1`. Without admin rights, replace it with the headless build in the same environment: `pip uninstall opencv-python` then `pip install opencv-python-headless`. |
| Paths with non-English characters fail | Use an English-only project path (COLMAP and some tools still mishandle them on Windows). |

## Before / during the run

| Symptom | Fix |
|---|---|
| `not enough disk` before the run starts | Free space or move the project. The estimate includes ~4.5 GB per 1,000 images for link. `--no-disk-check` skips the check. |
| A stage stopped (crash, Ctrl+C, power) | Run the same command again. Finished stages are skipped; link resumes where it stopped. |
| Registration takes many hours | Normal with COLMAP (3–4 h per 1,000 images on an RTX 5090). Keep `extract.max_frames` at 1,100. Fewer frames per section is faster. |
| `fold` warning: "frames #64–#105 look misplaced" | That stretch of video folded onto another place. In the web UI use **Show Range** then **Re-align Section**, or re-film that part more slowly. |
| `COLMAP could not build a model` (register) / `result: FAILED` at register / few images registered | Look at `logs/<section>_register.log` and `report.html`. Photos taken in no particular order: set `register: {matcher: exhaustive}` and `indoorgs run <folder> --rerun register`. Too little overlap between neighbouring photos (≥ 60% shared view) or bare white walls: re-shoot with more overlap or add textured objects. |
| Photo folder: some photos not used | Only `.jpg/.jpeg/.png` directly in the folder are read (no sub-folders, no HEIC: convert to JPG). Photos of a different size than the majority are left out (one camera per section), and so are photos from a second camera or lens (EXIF model / focal length; `extract.mixed_cameras: all` keeps them, each with its own COLMAP camera). `extract.max_photos` (default 0 = all) limits the count. |
| Many frames dropped in `report.html` | Usually blur or fast turns. The report lists which frames and why. |

## Building assembly (merge, link)

| Symptom | Fix |
|---|---|
| A room is placed wrong after merge | link usually fixes it. If not, use **Adjust Position** in the web UI (drag / rotate the section on the plan), then `--rerun merge`. |
| `link` warning: section has no contact with ≥ 50 shared points | The sections barely overlap. Film through the connecting doorway from both sides and add those frames, or accept the merge placement for that section. |
| `link` warning: large move / weak initial alignment | Check `link/link.json` and the top view in `report.html`. A wrong match between look-alike doors is possible; `link: {plan_doors: false}` uses camera contacts only. |
| link uses all disk space | Keep `link: {keep_work: false}` (default). Intermediate models are deleted as it goes. |
| link is very slow (~8 h for 7,200 images) | COLMAP's bundle adjustment runs on the CPU in the 4.2.1 Windows build. Known limit. |

## Final training (joint) and quality

| Symptom | Fix |
|---|---|
| Brush crashes at the start of joint (`dispatch group size ... 65535`) | The initial splat count exceeded what Brush can handle, or `--max-splats` was below it. IndoorGS caps both; if you set `joint.max_splats` by hand, keep it ≥ the init count and ≤ 16,000,000. |
| Out of GPU memory in joint | Lower `joint.max_splats` (e.g. 3,000,000 for 8 GB, 5,000,000 for 12 GB) or set `gpu_profile` to your GPU size. Budgets below 32 GB are estimates; please report what works. To try a smaller GPU's budget on a big card, set `INDOORGS_VRAM_GB=8` (or 12, 16, 24) before `indoorgs run`. |
| `qa.json` `ok: false` | See `gates`. `budget`: too many splats for VR; lower `joint.max_splats`. `translucent`: expected to be high with Brush (~85%); the gate warns above 92%. `health`: NaN rows; rerun joint. |
| Fog / curtains in doorways | Known limit (there is no setting for it yet). Keep `link` and `joint` on: training the whole building at once removes most of the door curtains that merging separately trained sections leaves. |
| Want a quality number | `joint: {holdout_frac: 0.1}` trains once more without 10% of the frames and scores them (`joint/holdout.json`). |

## Optional tools

- **LichtFeld Studio** (`train: {trainer: lichtfeld}`): GPL, built separately. Higher per-section quality; not used
  by joint.
- **LingBot-Map** (`register: {mode: external}`): CC BY-NC, **non-commercial use only**. 3.5–4.7× faster
  registration on the validation data. `indoorgs check` shows whether it is usable.
