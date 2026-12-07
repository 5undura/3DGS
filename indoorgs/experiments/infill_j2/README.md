# J2 noise-infill mesh (2026-12-07, code 1258efb) - stopped at step 2

- `python -m pytest -q tests/test_z_infill_mesh.py`: 2 passed.
- `make_infill_mesh.py --plan C:\3DGS\joint_c12_fill\floorplan\plan.json --model ...\data_eval\sparse\0 --rooms corr1_1,corr1_2
  --out C:\3DGS\infill\c12_infill.obj --check-ply ...\train\lichtfeld_default\splat.ply` (= `splat_160000.ply`, same bytes).
  Defaults: margin 0.8, margin_z 0.15, thick 0.4, voxel 0.1. Floor z −0.054, ceiling z 1.958, solid 212,752 voxels,
  carved 1,975 by 94,681 rays, 223,316 triangles.
- **check share_pct 0.512%** (16,518 of 3,228,451 small opaque splats inside the noise) → under 1%.
- PNG: the script writes it only when matplotlib is installed; neither venv has it (no error, PNG skipped). `c12_infill.png`
  is redrawn with PIL from the same grid, carving (rng seed 0) and check (reproduces carved 1,975 and share 0.512%).
  Red = noise slab (wall-height band), black = small opaque splats, blue = plan rooms, magenta = black splats inside the noise.
- **Why stopped**: the long corridor walls are inside the free space (not covered), but at the **west end of corr1_1** a dense
  block of black points beyond the end wall (seen through the opening there, likely the stair side) is inside the noise
  (`c12_infill_west_end_zoom.png`), plus scattered dots along the corr1_2 north side and the corr1_1 south edge.
  Carving cleared only 1,975 voxels, so this opening was not carved out. Steps 3-5 (new project, training) not started.
