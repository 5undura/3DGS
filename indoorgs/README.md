# IndoorGS

Turn indoor walkthrough videos or photo sets — one capture per corridor or room — into **one building-wide 3D
Gaussian Splatting PLY**, with the sections placed and joined automatically. No floor plan, special camera or
capture rig is required. Built for hard indoor scenes: white walls, dark rooms,
look-alike corridors. Output is meant for VR (Unity) and web viewers.

> **Status: alpha (0.1.0).** Validated end to end on one building (two separate captures, 5–6 sections,
> ~7,200 images) on Windows with an RTX 5090 / 5070. Linux runs the test suite (fake tools) but has not done a
> full real run. Phone video, photo folders and projects without a floor plan are supported but so far tested only
> on synthetic data. Expect rough edges and please report them.

Windows GUI guide: [docs/USAGE_EN.md](docs/USAGE_EN.md) · 한국어: [docs/USAGE.md](docs/USAGE.md) · Technical report: [docs/TECH_REPORT_EN.md](docs/TECH_REPORT_EN.md) (한국어 [docs/TECH_REPORT.md](docs/TECH_REPORT.md)) ·
개발 과정 [docs/RND_HISTORY.md](docs/RND_HISTORY.md)

## What it does

```
videos / photos ─► extract ─► register (COLMAP) ─► diagnose ─► train per section (Brush)
       ─► merge ─► link (joint SfM + bundle adjustment) ─► joint (train the whole building) ─► qa ─► report
```

- **Robust registration for white walls**: with a floor plan and rough walking route (weak priors), two-pass COLMAP
  with pair verification, fold detection, revisit refinement and recovery of dropped frames. Without them, one plain
  COLMAP pass; if only part of a section registers, the log, report and qa say so.
- **No floor plan needed**: each section is levelled, put on the floor (z = 0) and scaled from camera height; the
  next section is attached to an earlier one by matching photos where the captures overlap.
- **Automatic building assembly (link)**: matches images where sections meet (doorways), aligns each section with a
  checked similarity transform (retries when a fit looks wrong), and runs one bundle adjustment over all images.
  No manual placement.
- **Whole-building training (joint)**: trains every image in building coordinates at once, starting from the
  per-section results. This removes the door "curtains" and see-through walls that appear when separately trained
  sections are merged.
- **Quality check (qa)**: NaN/inf, splat budget, translucency, door fog, link warnings → `qa.json`.
- **Resumable and safe**: finished stages are skipped; `--rerun <stage>` keeps previous results.
- Local web UI (floor plan import from DXF/SVG/photo, route drawing, run, results), Windows double-click scripts.

Measured on the validation building (details in [docs/TECH_REPORT_EN.md](docs/TECH_REPORT_EN.md)):

| | held-out PSNR | note |
|---|---|---|
| per-section training + merge (best tuned) | 27.99 | manual placement |
| IndoorGS pipeline (link + joint, automatic) | 29.23 | same quality as the best hand-built result (29.19) |
| second capture, no manual placement | +0.69 dB vs hand layout | +2.43 dB near doors |

## Requirements

- Windows 10/11 (validated). Linux is experimental: tests pass, no full real run yet, COLMAP must be built with CUDA
- Python 3.10+
- NVIDIA GPU. Per-section training fits in 8 GB; the whole-building splat budget scales with memory
  (`gpu_profile: auto`, 32 GB → 15M splats measured; smaller budgets are estimates).
- [COLMAP](https://github.com/colmap/colmap) **4.2.1** (BSD) — the verified version
- [Brush](https://github.com/ArthurBrussee/brush) **0.3.0** (Apache 2.0) — the default trainer
- Disk: roughly 5–7 GB per 1,000 images (`indoorgs run` prints an estimate and checks free space first)
- Time, one room from a photo folder (RTX 5090, 199 photos in shuffled order, all defaults): about 12 min end to end
  (registration 4.5 min, training 6.5 min, the rest ~1 min).
- Time, a whole floor (RTX 5090, 5 sections / 7,200 images): registration 3–4 h per section, section training ~20 min each,
  link ~8 h (COLMAP's bundle adjustment runs on the CPU), joint ~30 min.

Optional, off by default: LichtFeld Studio (GPL, separate program), LingBot-Map 2.0 (CC BY-NC 4.0 — non-commercial only,
3.5–4.7× faster registration).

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

How to film: **[docs/CAPTURE.md](docs/CAPTURE.md)**. When something fails: **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)**.

## Limits

- One validated building so far. Glass, mirrors, stairs and multiple floors are untested.
- Sections must overlap at doorways (film through each door from both sides).
- 82–88% of splats stay semi-transparent (Brush has no opacity regularization); visible fog near doors remains.
- Scale comes from an assumed hand-held camera height (1.4 m) unless you give one measured length
  (`scale.known_length`).
- Not yet checked on a VR headset for frame rate at 15M splats.

## Related work

[InteriorGS](https://github.com/manycore-research/InteriorGS) is a dataset of 1,000 rendered indoor 3DGS scenes with
labels and floor plans. It ships scenes, not a tool for capturing your own building, so it complements IndoorGS:
`experiments/interiorgs/walk.py` renders overlapping walkthroughs from one of its scenes and scores IndoorGS's
plan-free placement against the true camera route. The dataset is for non-commercial research only and may not be
redistributed; download it yourself from Hugging Face after accepting its terms, and cite it if you publish results.

## Development

```
pip install -e ".[all,dev]"
PYTHONPATH=src python -m pytest -q          # ~1,000 tests with fake COLMAP / Brush, a few minutes
```
File formats and stage contracts: [CONTRACT_EN.md](CONTRACT_EN.md) (한국어 [CONTRACT.md](CONTRACT.md)). How to report problems and send changes:
[CONTRIBUTING.md](CONTRIBUTING.md). Release notes: [CHANGELOG.md](CHANGELOG.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). COLMAP, Brush and the optional tools are separate
programs under their own licenses; IndoorGS calls them and ships none of their code.
