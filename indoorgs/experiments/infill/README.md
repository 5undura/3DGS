
## v3 (after J2 v2 got "Noise infill: 3 Gaussians")
LichtFeld (src/training/noise_infill.cpp, docs features/noise-infill.md): cell edge set for ~200,000 inside cells; inside =
cells no free path joins to the grid border; noise only 2+ cells clear of the surface. A 0.4 m slab was ~4 cells thick,
so nothing survived. Also: a fully closed shell would make the corridor itself "inside" (noise everywhere).
So: `--thick` default 1.5, `--vent` (1 m hole in the ceiling slab, default centre of the first room) keeps the trained
space joined to the outside, and the tool estimates LichtFeld's result (`lichtfeld_estimate` in the json) and exits
2 if noise would land outside the slab (enclosed trained space) or 3 if almost no noise would be made.
