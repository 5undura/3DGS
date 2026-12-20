<p align="center">
  <img src="docs/img/banner.svg" alt="IndoorGS: indoor walkthrough videos to one building-wide 3D Gaussian Splatting model" width="100%">
</p>

<p align="center">
  <a href="https://github.com/5undura/FloorSplat/actions/workflows/tests.yml"><img src="https://github.com/5undura/FloorSplat/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%E2%80%93%203.13-3776ab" alt="Python 3.10-3.13">
  <img src="https://img.shields.io/badge/status-alpha-orange" alt="alpha">
</p>

<p align="center">
  <a href="docs/QUICKSTART.md">Quick start</a> ·
  <a href="docs/USAGE_EN.md">GUI guide</a> ·
  <a href="docs/CAPTURE.md">How to film</a> ·
  <a href="docs/SETTINGS.md">Settings</a> ·
  <a href="docs/TECH_REPORT_EN.md">Technical report</a> ·
  <a href="docs/USAGE.md">한국어</a>
</p>

Walk through a building with a phone or a gimbal camera, one clip per corridor or room. IndoorGS registers each clip,
places the pieces in one coordinate frame, joins them at the doorways and trains **one 3D Gaussian Splatting PLY of
the whole floor**. It is designed to need no floor plan, special camera, capture rig or hand placement; on real data
this has so far been shown only when starting from a rough existing layout.
It is built for the scenes that usually break photogrammetry: white walls, dark rooms and corridors that all look alike.
The output is meant for VR (Unity) and web viewers.

> **Status: alpha (0.2.1).** Each stage validated on real data from one building (two separate captures, 5–6 sections,
> ~7,200 images) on Windows with an RTX 5090; two sections were also run on an RTX 5070. Linux runs the test suite (fake tools) but has not done a
> full real run. Phone video, photo folders and projects without a floor plan are supported but so far tested only
> on synthetic data. Expect rough edges and please report them.

<p align="center">
  <img src="docs/img/gui_3_result.png" alt="Local web UI showing the merged building" width="80%">
  <br><sub>The local web UI: import a plan (optional), add clips, run, and inspect the merged building.</sub>
</p>

## Why IndoorGS

| | |
|---|---|
| **Designed to work without a floor plan** | Each section is levelled, put on the floor and scaled from camera height. A plan or walking route, if you have one, is used only as a weak hint. On real data this has so far been shown only from a rough existing layout. |
| **Automatic assembly** | Sections are matched where they meet (doorways), aligned with a checked similarity transform and refined in one bundle adjustment over all images. |
| **Whole-building training** | Every image is trained in building coordinates at once, which removes the door "curtains" and see-through walls that appear when separately trained pieces are merged. |
| **Robust on white walls** | Two-pass COLMAP with pair verification, fold detection, revisit refinement and recovery of dropped frames. |
| **Checked and resumable** | A quality report (`qa.json`, `report.html`) flags NaNs, translucency and door fog; finished stages are skipped and `--rerun` keeps old results. |

## How it works

```mermaid
flowchart LR
  A[videos / photos] --> B[extract]
  B --> C["register<br/>(COLMAP)"]
  C --> D[diagnose]
  D --> E["train per section<br/>(Brush)"]
  E --> F[merge]
  F --> G["link<br/>joint SfM + bundle adjustment"]
  G --> H["joint<br/>train the whole building"]
  H --> I[qa + report]
```

## Results

Measured on the validation building (details in [docs/TECH_REPORT_EN.md](docs/TECH_REPORT_EN.md)):

| | PSNR on 720 fixed views (also used in training) | note |
|---|---|---|
| per-section training + merge (best tuned) | 27.99 | manual placement |
| link + joint stages (see below) | 29.23 | same as the best hand-run result (29.19) |
| held-out: the 720 views left out of training | 26.45 vs 26.09 (+0.36 dB, 3 seeds vs 2) | link placement vs hand placement, same training |
| first capture, link instead of hand layout | +0.69 dB held-out | preliminary, see below |

- The 29.23 run used only the link, joint, qa and report stages, on a copy of a hand-tuned project: its section
  splats were trained with LichtFeld, `link.plan_doors` was set to `false` (not the default), and qa reported
  `ok: false` (two weak contacts). No full real run on the default COLMAP + Brush path has been measured yet.
- The +0.69 dB result is preliminary: one seed; the starting PLYs had been trained on the held-out images too; the
  whole gain is in the door chunks (+2.43 dB there, −0.18 dB along the path); the start was the hand layout minus
  one correction; and it was run with an experiment script, not the pipeline.

## Requirements

- Windows 10/11 (validated). Linux is experimental: tests pass, no full real run yet. On Linux COLMAP 4.2.1 has to be
  **built from source** (no Linux release; recipe in [docs/TOOLS_PIN.md](docs/TOOLS_PIN.md#linux)); `get-tools`
  fetches Brush only there
- Python 3.10+ (tested on 3.10–3.13). The `opencv-python` dependency is only used as `cv2` (no windows), so
  `opencv-python-headless` (servers, containers) works as well; pip still adds `opencv-python` when installing, so
  keep one of them: `pip uninstall -y opencv-python opencv-python-headless && pip install opencv-python-headless`
- NVIDIA GPU. Per-section training fits in 8 GB; the whole-building splat budget scales with memory
  (`gpu_profile: auto`, 32 GB → 15M splats measured; smaller budgets are estimates).
- Without an NVIDIA GPU: frame extraction and the web UI's editor need no GPU. Brush runs on wgpu (WebGPU), not
  CUDA, but IndoorGS has only run it on NVIDIA GPUs; AMD, Intel and Apple GPUs are untested. LichtFeld needs CUDA.
  A COLMAP build without CUDA is untested: `register` passes no GPU option to feature extraction (COLMAP's own
  default applies; `register.extract_args` / `match_args` can add `--FeatureExtraction.use_gpu 0` /
  `--FeatureMatching.use_gpu 0`), while `link` always asks for GPU features (2+ sections). Bundle adjustment ran on
  the CPU even on the validated CUDA build
- [COLMAP](https://github.com/colmap/colmap) **4.2.1** (BSD) — the verified version
- [Brush](https://github.com/ArthurBrussee/brush) **0.3.0** (Apache 2.0) — the default trainer
- Disk, per 1,000 4K images: about 9 GB for the per-section stages plus about 6 GB for link and joint (about 14 GB
  in all; 1080p frames need less). `indoorgs run` prints its estimate and checks free space first
- Time, one room from a photo folder (RTX 5090, 199 photos in shuffled order, all defaults): about 12 min end to end
  (registration 4.5 min, training 6.5 min, the rest ~1 min).
- Time, a whole floor (RTX 5090, 5 sections / 7,200 images): registration 3–4 h per 1,000 images, section training
  ~20 min each, link ~8 h in all (~1.1 h per 1,000 images; COLMAP's bundle adjustment runs on the CPU), joint ~30 min.

Optional, off by default: LichtFeld Studio (GPL, separate program), LingBot-Map 2.0 (CC BY-NC 4.0 — non-commercial only;
registration was 3.5–4.7× faster on two corridor sections). If 2.0 is not installed, LingBot-Map 1.0 is used instead
([github.com/Robbyant/lingbot-map](https://github.com/Robbyant/lingbot-map), code and weights Apache-2.0): commercial
users can use 1.0 or plain COLMAP (`register.mode: two_pass`). The 1.0 path is not yet verified on a GPU
([docs/LINGBOT_V1.md](docs/LINGBOT_V1.md)).

## Quick start

See **[docs/QUICKSTART.md](docs/QUICKSTART.md)** (every setting: [docs/SETTINGS.md](docs/SETTINGS.md)). In short:

```
git clone -b indoorgs https://github.com/5undura/3DGS.git && cd 3DGS/indoorgs   # the package lives on the indoorgs branch
pip install -e ".[all]"                    # Windows: double-click windows\install.bat
indoorgs get-tools                         # pinned COLMAP + Brush into C:/tools (Linux ~/tools: Brush only)
indoorgs init D:/scan/my_building --images D:/photos/room   # or --video D:/videos/1.mp4 (repeat per section); finds COLMAP / Brush
indoorgs check D:/scan/my_building         # tools, videos, GPU
indoorgs run D:/scan/my_building           # result: joint/building.ply (one section: merged/building.ply), qa.json, report.html
indoorgs gui D:/scan/my_building --open    # or use the local web UI
```

Example project files: [examples/first_run](examples/first_run/project.yaml) (a typical project.yaml, commented) and
[examples/demo](examples/demo) (a drawn floor plan with two sections whose videos are intentionally left out:
`indoorgs gui examples/demo` opens the editor without any video or GPU and says so in a banner; to build, add your own
video).

How to film: **[docs/CAPTURE.md](docs/CAPTURE.md)**. When something fails: **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)**.

## Limits

- One validated building so far. Glass, mirrors, stairs and multiple floors are untested.
- Sections must overlap at doorways (film through each door from both sides).
- 82–88% of splats stay semi-transparent (Brush has no option that makes surfaces more opaque; its
  `--opac-loss-weight` only pushes opacity down); visible fog near doors remains.
- Scale comes from an assumed hand-held camera height (1.4 m) unless you give one measured length
  (`scale.known_length`).
- Not yet checked on a VR headset for frame rate at 15M splats.

## Related work

[InteriorGS](https://github.com/manycore-research/InteriorGS) is a dataset of 1,000 rendered indoor 3DGS scenes with
labels and floor plans. It ships scenes, not a tool for capturing your own building, so it complements IndoorGS:
`experiments/interiorgs/walk.py` renders overlapping walkthroughs from one of its scenes and scores IndoorGS's
plan-free placement against the true camera route. The dataset is for non-commercial research only and may not be
redistributed; download it yourself from Hugging Face after accepting its terms, and cite it if you publish results.

## Team

IndoorGS is made by [@5undura](https://github.com/5undura),
[@sungjae127](https://github.com/sungjae127) and [@wwoo7](https://github.com/wwoo7).

Dept. of Art & Technology, Chung-Ang University.

## Development

```
pip install -e ".[all,dev]"                # ".[all,dev-full]" also runs the few tests that need pycolmap
python -m pytest -q                         # ~1,250 tests with fake COLMAP / Brush, a few minutes
```
File formats and stage contracts: [CONTRACT_EN.md](CONTRACT_EN.md) (한국어 [CONTRACT.md](CONTRACT.md)). How to report problems and send changes:
[CONTRIBUTING.md](CONTRIBUTING.md). Release notes: [CHANGELOG.md](CHANGELOG.md).

**Upgrading** from an older version: read "Upgrading from …" at the top of the release in
[CHANGELOG.md](CHANGELOG.md) (from 0.2.0: trust each project once with `indoorgs check <project> --trust`).

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). The local web UI bundles three.js 0.160.0 (MIT,
[licenses/three.js-MIT.txt](licenses/three.js-MIT.txt)), unmodified. COLMAP, Brush and the optional tools are
separate programs under their own licenses; IndoorGS calls them and ships none of their code.
