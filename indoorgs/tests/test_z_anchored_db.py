"""colmap/anchored.py database reading without pycolmap (a tiny sqlite database built here, COLMAP's table layout), and
Register._anchored_timing run for real on a small path.json + model (it was only ever replaced by a fake)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import numpy as np

from indoorgs.colmap import anchored as A, model as cm
from indoorgs.colmap.pair_verify import pair_id
from indoorgs.stages.register import Register
from a_fixtures import ctx_of, make_model, make_project

K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
NAMES = [f"f_{i:05d}_{i * 10:06d}.jpg" for i in range(1, 5)]


def _project(X, C):
    """Pixels of world points X seen from a camera at C looking along +z (R = I)."""
    x = (X - C) @ K.T
    return x[:, :2] / x[:, 2:]


def _make_db(path, n_pts=120, weak=(3, 4)):
    """4 images walking along x; pairs (1,2), (2,3), (1,4) with all points matched; pair `weak` with 5 matches."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-1, 4, n_pts), rng.uniform(-1.5, 1.5, n_pts), rng.uniform(2, 9, n_pts)])
    C = {i: np.array([1.0 * (i - 1), 0.0, 0.0]) for i in range(1, 5)}
    with closing(sqlite3.connect(str(path))) as c, c:
        c.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER,"
                  " params BLOB, prior_focal_length INTEGER)")
        c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        c.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        c.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER,"
                  " data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB)")
        c.execute("INSERT INTO cameras VALUES (1, 1, 320, 240, ?, 0)",
                  (np.array([300.0, 300.0, 160.0, 120.0]).tobytes(),))
        for i, nm in enumerate(NAMES, 1):
            c.execute("INSERT INTO images VALUES (?, ?, 1)", (i, nm))
            kp = np.zeros((n_pts, 6), np.float32)
            kp[:, :2] = _project(X, C[i])
            kp[:, 2] = kp[:, 5] = 1.0
            c.execute("INSERT INTO keypoints VALUES (?, ?, 6, ?)", (i, n_pts, kp.tobytes()))
        c.execute("INSERT INTO keypoints VALUES (99, 0, 6, ?)", (b"",))          # empty row: skipped
        for a, b in ((1, 2), (2, 3), (1, 4), weak):
            m = np.column_stack([np.arange(n_pts)] * 2).astype(np.uint32)
            if (a, b) == weak:
                m = m[:5]
            c.execute("INSERT INTO two_view_geometries VALUES (?, ?, 2, ?, 2, ?, NULL, NULL)",
                      (pair_id(a, b), len(m), m.tobytes(), np.eye(3).tobytes()))


def test_read_db_tables_min_inliers_and_exclude(tmp_path):
    db = tmp_path / "db.db"
    _make_db(db)
    d = A.read_db(db)
    assert d.names == dict(enumerate(NAMES, 1)) and d.image_camera == {i: 1 for i in range(1, 5)}
    cid, model, w, h, params = d.camera
    assert (cid, model, w, h) == (1, 1, 320, 240) and np.allclose(params, [300, 300, 160, 120])
    assert sorted(d.keypoints) == [1, 2, 3, 4] and d.keypoints[1].shape == (120, 2)   # x, y only
    assert sorted(d.geoms) == [(1, 2), (1, 4), (2, 3)]              # (3, 4) has 5 < 15 inliers
    g = d.geoms[(1, 2)]
    assert g["m"].shape == (120, 2) and g["config"] == 2 and np.allclose(g["F"], np.eye(3))
    assert (3, 4) in A.read_db(db, min_inliers=3).geoms
    ex = A.read_db(db, exclude={(NAMES[3], NAMES[0])})              # unordered name pair
    assert sorted(ex.geoms) == [(1, 2), (2, 3)]


def test_collect_relposes_sequential_window_and_direction(tmp_path):
    db = tmp_path / "db.db"
    _make_db(db)
    d = A.read_db(db)
    rels = A.collect_relposes(d, NAMES, K, np.zeros(4), seq_graph=1, extra_per_image=5)
    by = {(r.i, r.j): r for r in rels}
    assert sorted(by) == [(0, 1), (0, 3), (1, 2)]                   # (0, 3) is beyond seq_graph: an extra pair
    r = by[(0, 1)]
    assert r.n == 120 and np.allclose(r.R, np.eye(3), atol=1e-3)
    assert r.d is not None and r.d[0] > 0.99                        # camera 2 is to the +x of camera 1
    assert r.parallax_deg > 1.0 and len(r.kp[0]) == 120
    # extra_per_image 0: only the sequential pairs; a high min_inliers drops everything
    assert sorted((r.i, r.j) for r in A.collect_relposes(d, NAMES, K, np.zeros(4), seq_graph=1,
                                                         extra_per_image=0)) == [(0, 1), (1, 2)]
    assert A.collect_relposes(d, NAMES, K, np.zeros(4), min_inliers=500) == []


def _timing_setup(tmp_path):
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: anchored}\n")
    ctx, logs = ctx_of(root)
    names = sorted(f.name for f in ctx.paths.frames.glob("f_*.jpg"))
    priors = {"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": nm, "t": 0.1 * k, "xyz": [0.1 * k, 0.0, 1.4], "sigma": [0.5, 0.5, 0.3]} for k, nm in enumerate(names)]}
    md = tmp_path / "model"
    cm.write_model(make_model(30), md)
    return ctx, logs, names, priors, md


def test_anchored_timing_runs_on_a_small_route(tmp_path):
    ctx, logs, names, priors, md = _timing_setup(tmp_path)
    tc, crosses = Register()._anchored_timing(ctx, md, priors, names, [])
    assert tc == {"skipped": "no path.json (anchor times unknown)"} and crosses == []
    ctx.paths.path_json.write_text(json.dumps({"version": 1, "stroke": [[0, 0], [3, 0]], "anchors": [
        {"t": 0.0, "point": [0, 0]}, {"t": 1.5, "point": [1.5, 0]}, {"t": 2.9, "point": [3, 0]}]}), encoding="utf-8")
    tc, crosses = Register()._anchored_timing(ctx, md, priors, names, [])
    assert "skipped" not in tc, (tc, logs)
    assert crosses == [] and tc["cross_candidates"] == 0 and tc["cross_verified"] == 0
    assert tc["segments"] and isinstance(tc["message"], str) and "spread" in tc
    assert any(m.startswith("route timing check:") for m in logs), logs
