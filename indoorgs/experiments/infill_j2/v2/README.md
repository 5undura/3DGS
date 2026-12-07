# J2 noise-infill v2 (2026-12-07, code 65177b2) - training stopped after 3 min

- `pytest tests/test_z_infill_mesh.py`: 3 passed.
- Mesh v2 (`--clear-ply` = `--check-ply` = J2 `splat.ply`, run with the lingbot venv because the repo venv has no PIL):
  cleared 47,466 voxels within 0.3 of visible splats, 238,752 triangles, **check share 0.007%** (240 of 3,228,451, v1 0.512%).
  `c12_infill_v2.png`: west-end magenta gone. Black splats are drawn over the pink there, so `mesh_only_top_v1_vs_v2.png`
  draws only the mesh faces (wall-height band): v2 shell still goes all the way round both corridors, no big break,
  only pushed back where splats were cleared.
- Project `C:\3DGS\joint_c12_infill` (J2 copy, hard links, no train results; `data_eval` not copied because train rewrites it).
  `train.extra_args` += `--noise-infill-mesh=C:/3DGS/infill/c12_infill_v2.obj --eval-green-infill`.
- Train log (`train_log_stopped.log`): mesh loaded (118,885 vertices, 238,752 faces), mesh2splat 5,871,202 gaussians,
  collision grid 342 x 96 x 41 at 0.0935 units, **8,411 sparse records**, then
  **`Noise infill: 3 Gaussians at cell 0.09346776, 0 open loops capped`** and `Frozen training mask: 3 / 1524040`.
  The training model is the 1,524,037 SfM points + 3 → the noise is effectively empty, the run would be J2 again.
  Stopped at 22:59 (before step 1 of 160,000 finished loading images). No fill/merge.
- Likely cause: the shell is a 0.4 m slab (≈ 4 cells of 0.0935) and LichtFeld fills only cells it classifies as interior of a
  closed volume; almost none qualify. Not tested yet: thicker slab (`--thick`), or a mesh that is one closed solid.
