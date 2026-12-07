import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "mim", Path(__file__).resolve().parents[1] / "experiments" / "infill" / "make_infill_mesh.py")
mim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mim)


def test_shell_closed_and_carved(tmp_path):
    poly = [(0, 0), (6, 0), (6, 2), (0, 2)]
    lo, n, solid, free = mim.build_grid([poly], 0.0, 2.5, 0.3, 0.1, 0.4, 0.1)
    assert solid.any() and not (solid & free).any()
    # a camera in the corridor looking at a wall point 1 m beyond the plan wall (y=2 -> y=3.3): door opening
    C = np.tile([3.0, 1.0, 1.2], (5, 1))
    P = np.tile([3.0, 3.3, 1.2], (5, 1))
    probe = np.floor((np.array([3.0, 2.6, 1.2]) - lo) / 0.1).astype(int)
    assert solid[tuple(probe)]
    s1 = solid.copy()
    assert mim.carve(s1, lo, 0.1, C[:1], P[:1], min_hits=2) == 0          # one stray ray: no hole
    cleared = mim.carve(solid, lo, 0.1, C, P, min_hits=2)
    assert cleared > 0 and not solid[tuple(probe)]
    V, Q = mim.faces(solid, lo, 0.1)
    nt = mim.write_ply(tmp_path / "m.ply", V, Q)
    T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    # closed: every undirected edge is used by an even number of triangles, and directed edges cancel
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    fwd = {tuple(x) for x in e}
    assert all((b, a) in fwd for a, b in fwd)
    assert nt == len(T) and (tmp_path / "m.ply").stat().st_size > 100
    # outward winding: signed volume positive
    vol = np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6
    assert vol > 0 and abs(vol - solid.sum() * 1e-3) < 1e-6


def test_main_end_to_end(tmp_path):
    import json
    from indoorgs import plyio
    from indoorgs.colmap import model as cm
    (tmp_path / "plan.json").write_text(json.dumps({"version": 1, "rooms": [
        {"id": "corr1", "floor": [[0, 0], [6, 0], [6, 2], [0, 2]]},
        {"id": "room1", "floor": [[0, 2.3], [6, 2.3], [6, 5], [0, 5]]}]}), encoding="utf-8")
    rng = np.random.default_rng(0)
    imgs, pts = {}, {}
    for k in range(1, 6):
        C = np.array([2.8 + 0.1 * k, 1.0, 1.2])
        imgs[k] = cm.Image(k, np.array([1.0, 0, 0, 0]), -C, 1, f"{k}.jpg")
    pid = 1
    # walls/floor/ceiling of the corridor seen by every camera, plus a doorway with points 2 m behind it
    for xyz in ([[x, y, z] for x in np.linspace(0.2, 5.8, 15) for y in (0.0, 2.0) for z in np.linspace(0, 2.5, 6)]
                + [[x, y, z] for x in np.linspace(0.2, 5.8, 15) for y in np.linspace(0.2, 1.8, 5) for z in (0.0, 2.5)]
                + [[3.0, 4.0, z] for z in np.linspace(0.3, 2.0, 8)] * 3):
        xyz = np.array(xyz, float) + rng.normal(0, 0.01, 3)
        pts[pid] = cm.Point3D(pid, xyz, np.zeros(3, np.uint8), 0.5,
                              np.array([[k, 0] for k in range(1, 6)], np.uint32))
        pid += 1
    cm.write_model(cm.Model({1: cm.Camera(1, 1, 64, 48, np.array([50.0, 50, 32, 24]))}, imgs, pts),
                   tmp_path / "sparse" / "0")
    names = plyio.lichtfeld_names(0)
    g = plyio.make(3, names)
    g.data["x"], g.data["y"], g.data["z"] = [3.0, 3.0, 3.0], [1.0, 2.0, 2.6], [1.2, 1.2, 1.2]
    g.data["opacity"] = 5.0
    for i in range(3):
        g.data[f"scale_{i}"] = np.log(0.01)
    plyio.write(tmp_path / "s.ply", g)
    out = tmp_path / "o" / "infill.obj"
    assert mim.main(["--plan", str(tmp_path / "plan.json"), "--model", str(tmp_path), "--rooms", "corr1",
                     "--margin", "0.3", "--out", str(out), "--check-ply", str(tmp_path / "s.ply")]) == 0
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rec["triangles"] > 0 and rec["carved_voxels"] > 0
    assert rec["check"]["small_opaque"] == 3 and rec["check"]["small_opaque_inside_noise"] == 0  # 2.6: doorway carved


def test_clear_near_visible_splats():
    poly = [(0, 0), (6, 0), (6, 2), (0, 2)]
    lo, n, solid, free = mim.build_grid([poly], 0.0, 2.5, 0.3, 0.1, 0.4, 0.1)
    # a dense visible surface inside the west slab (opening the rays missed)
    X = np.array([[-0.45, y, z] for y in np.linspace(0.5, 1.5, 30) for z in np.linspace(0.5, 2.0, 30)])
    probe = np.floor((np.array([-0.45, 1.0, 1.2]) - lo) / 0.1).astype(int)
    far = np.floor((np.array([3.0, 2.5, 1.2]) - lo) / 0.1).astype(int)
    assert solid[tuple(probe)] and solid[tuple(far)]
    assert mim.clear_near(solid, lo, 0.1, X, 0.3) > 0
    assert not solid[tuple(probe)] and solid[tuple(far)]


def test_predict_lichtfeld_thin_slab_and_enclosed_space():
    poly = [(0, 0), (40, 0), (40, 3), (0, 3)]   # J2-sized: ~200 m3 of 0.4 m slab

    def vent(lo, n, solid):
        xs, ys, zs = (lo[k] + (np.arange(n[k]) + 0.5) * 0.1 for k in range(3))
        solid &= ~((np.abs(xs - 20) < 0.5)[:, None, None] & (np.abs(ys - 1.5) < 0.5)[None, :, None]
                   & (zs > 2.5)[None, None, :])
        return solid

    lo, n, thin, _ = mim.build_grid([poly], 0.0, 2.5, 0.3, 0.1, 0.4, 0.1)
    p = mim.predict_lichtfeld(vent(lo, n, thin), 0.1)
    assert p["noise_cells"] < 1000 and p["noise_outside_solid_cells"] == 0  # the 3-Gaussian failure
    lo, n, thick, _ = mim.build_grid([poly], 0.0, 2.5, 0.3, 0.1, 1.5, 0.1)
    p = mim.predict_lichtfeld(thick, 0.1)
    assert p["noise_outside_solid_cells"] > 1000                           # closed shell: corridor would fill
    p = mim.predict_lichtfeld(vent(lo, n, thick), 0.1)
    assert p["noise_cells"] > 1000 and p["noise_outside_solid_cells"] == 0  # vent opens it
