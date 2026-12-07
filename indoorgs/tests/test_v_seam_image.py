"""Seam image alignment (colmap/seam_register.py, merge.seam_image_align, 12-04).
Uses a fake COLMAP to check command order, option names, similarity, records, reuse, and merge wiring
(M_B = M_A S, wall lines/ICP skipped).
Real COLMAP (pycolmap shim) validation: experiments/real_fixes/seam_image_eval.py (RESULTS_seam_image.md)."""
import math
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from indoorgs import config, plyio, schemas
from indoorgs.colmap import model as cm, runner, seam_register as sr
from indoorgs.colmap.runner import ToolResult

REGISTER_SRC = (Path(sr.__file__).parents[1] / "stages" / "register.py").read_text(encoding="utf-8")


def sim3(s=1.0, yaw=0.0, tilt=0.0, t=(0, 0, 0)):
    a, b = math.radians(yaw), math.radians(tilt)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    M = np.eye(4)
    M[:3, :3] = s * Rz @ Rx
    M[:3, 3] = t
    return M


def look(yaw, pitch=0.0):
    f = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f, r), f], 1)        # R_wc (columns = x right, y down, z forward)


def apply_pose(M, Rw, C):
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    return (M[:3, :3] / s) @ Rw, M[:3, :3] @ C + M[:3, 3]


# ---------------- similarity ----------------
def test_fit_sim3_straight_corridor_with_outliers():
    rng = np.random.default_rng(0)
    n = 30
    C = np.c_[np.linspace(0, 6, n), rng.normal(0, 0.05, n), 1.4 + rng.normal(0, 0.02, n)]   # nearly one line (roll hard to determine)
    Rw = np.array([look(rng.normal(0, 0.4), rng.normal(0, 0.1)) for _ in range(n)])
    T = sim3(1.18, 37, 2.0, (1, -2, 0.3))
    RA, CA = zip(*[apply_pose(T, R, c) for R, c in zip(Rw, C)])
    RA, CA = np.array(RA), np.array(CA) + rng.normal(0, 0.005, (n, 3))
    bad = [3, 11, 20, 27]
    CA[bad] += [0.5, -0.3, 0.2]
    RA[5] = look(2.0) @ RA[5]
    S, rec = sr.fit_sim3(RA, CA, Rw, C, pos_tol=0.1, min_n=6)
    assert S is not None, rec
    assert rec["inliers"] == n - len(bad) - 1 and not set(bad) & set(rec["inlier_idx"])
    X = rng.uniform([0, -1, 0], [6, 1, 2.6], (200, 3))
    err = np.linalg.norm(X @ S[:3, :3].T + S[:3, 3] - (X @ T[:3, :3].T + T[:3, 3]), axis=1)
    assert err.max() < 0.02 and abs(rec["scale"] - 1.18) < 0.005 and rec["res_rms"] < 0.01


def test_fit_sim3_refuses():
    Rw = np.array([look(0.1 * k) for k in range(5)])
    C = np.zeros((5, 3))
    S, rec = sr.fit_sim3(Rw, C, Rw, C, min_n=3)
    assert S is None and "one point" in rec["reason"]
    S, rec = sr.fit_sim3(Rw[:2], C[:2], Rw[:2], C[:2], min_n=6)
    assert S is None and "min" in rec["reason"]


# ---------------- selection, pairs ----------------
def test_pick_seam_thin_and_door():
    s = np.arange(0, 20, 0.05)
    CA = np.c_[s, np.ones_like(s), np.full_like(s, 1.4)]
    FA = np.tile([1.0, 0, 0], (len(s), 1))
    CB = np.c_[np.full(200, 21.0), 1 + np.arange(200) * 0.05, np.full(200, 1.4)]
    FB = np.tile([0, 1.0, 0], (200, 1))
    ia, ib, how = sr.pick_seam(CA, FA, CB, FB, sr.Opts(dist=3.0, max_images=40))
    assert how == "cameras" and len(ia) and len(ib)
    assert np.all(np.hypot(*(CA[ia, :2] - [21, 1]).T) < 3.2) and np.all(CB[ib, 1] < 4.0)
    assert len(ia) <= 40 and len(ia) < (CA[:, 0] > 18).sum() / 2                        # thinned by 25 cm cells
    _, ib2, _ = sr.pick_seam(CA, FA, CB, FB, sr.Opts(dist=3.0, max_images=5))
    assert len(ib2) == 5
    # two sections far apart (wrong start placement): via cameras near the same door
    CB2 = CB + [0, 4.0, 0]
    ia3, ib3, how3 = sr.pick_seam(CA, FA, CB2, FB, sr.Opts(dist=4.0), doors=[("AB", (21.0, 3.5))])
    assert how3 == "door AB" and len(ia3) >= 6 and len(ib3) >= 6
    pairs = sr.make_pairs(CA[ia], FA[ia], CB[ib], FB[ib], 3.0)
    kinds = {k for *_, k in pairs}
    assert kinds == {"ab", "aa", "bb"}
    assert all(i != j for i, j, k in pairs if k != "ab")


def test_set_camera(tmp_path):
    db = tmp_path / "db.db"
    with closing(sqlite3.connect(db)) as c, c:
        c.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, "
                  "params BLOB, prior_focal_length INTEGER)")
        c.execute("INSERT INTO cameras VALUES (1, 1, 64, 48, ?, 0)", (np.zeros(4).tobytes(),))
    sr.set_camera(db, 1, cm.Camera(1, 1, 64, 48, np.array([50.0, 51.0, 32.0, 24.0])))
    with closing(sqlite3.connect(db)) as c:
        m, w, h, p, pf = c.execute("SELECT model, width, height, params, prior_focal_length FROM cameras").fetchone()
    assert (m, w, h, pf) == (1, 64, 48, 1) and np.allclose(np.frombuffer(p), [50, 51, 32, 24])
    assert sr.db_camera_size(db, 1) == (64, 48)


# ---------------- one pair with a fake COLMAP ----------------
E_B = sim3(0.85, 37.0, 2.0, (4.0, -7.0, 1.3))           # truth -> B model


def gt_cams():
    A = [(f"a_{k:04d}.jpg", look(0.3 * math.sin(k)), np.array([12 + 0.25 * k, 1.0, 1.4])) for k in range(37)]
    B = [(f"b_{k:04d}.jpg", look(math.pi / 2 + 0.3 * math.sin(k)), np.array([21.0, 1 + 0.25 * k, 1.4])) for k in range(37)]
    return A, B


def write_model(folder: Path, cams, M, two_cams: bool = False):
    images = {}
    for k, (n, Rw, C) in enumerate(cams, 1):
        Rm, Cm = apply_pose(M, Rw, C)
        Rcw = Rm.T
        images[k] = cm.Image(k, plyio.mat_to_quat(Rcw[None])[0], -Rcw @ Cm, 1 + (two_cams and k % 2 == 0), n)
    cams_d = {1: cm.Camera(1, 1, 64, 48, np.array([50.0, 50.0, 32.0, 24.0]))}
    if two_cams:
        cams_d[2] = cm.Camera(2, 1, 64, 48, np.array([52.0, 52.0, 32.0, 24.0]))
    cm.write_model(cm.Model(cams_d, images, {}), folder / "sparse" / "0")
    img = folder / "images"
    img.mkdir(parents=True, exist_ok=True)
    for n, *_ in cams:
        (img / n).write_bytes(b"jpg")


class FakeColmap:
    """feature_extractor: one DB row per image (one camera per run);
    image_registrator: B images at true poses (A = truth coordinates);
    bundle_adjuster: plain copy. Called commands and options go into calls."""

    def __init__(self, gtB, noise=0.0, wrong=()):
        self.calls, self.gt = [], {f"b__{n}": (R, C) for n, R, C in gtB}
        self.rng, self.noise, self.wrong = np.random.default_rng(1), noise, set(wrong)

    def __call__(self, cmd, log_file=None, echo=None, timeout=None, keep=400):
        args = dict(zip(cmd[2::2], cmd[3::2]))
        self.calls.append((cmd[1], list(cmd[2::2])))
        op = cmd[1]
        if op == "feature_extractor":
            db = Path(args["--database_path"])
            with closing(sqlite3.connect(db)) as c, c:
                c.execute("CREATE TABLE IF NOT EXISTS cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER,"
                          " height INTEGER, params BLOB, prior_focal_length INTEGER)")
                c.execute("CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
                cid = (c.execute("SELECT MAX(camera_id) FROM cameras").fetchone()[0] or 0) + 1
                c.execute("INSERT INTO cameras VALUES (?, 1, 64, 48, ?, 0)", (cid, np.array([60.0, 60, 32, 24]).tobytes()))
                for f in sorted(Path(args["--image_path"]).iterdir()):
                    c.execute("INSERT INTO images (name, camera_id) VALUES (?, ?)", (f.name, cid))
        elif op == "matches_importer":
            assert Path(args["--match_list_path"]).read_text().strip()
        elif op == "point_triangulator":
            m = cm.read_model(Path(args["--input_path"]))
            pts = {k: cm.Point3D(k, np.array([float(k), 0, 0]), np.zeros(3, np.uint8), 0.5,
                                 np.array([[1, 0], [2, 0]], np.uint32)) for k in range(1, 81)}
            cm.write_model(cm.Model(m.cameras, m.images, pts), Path(args["--output_path"]))
        elif op == "image_registrator":
            m = cm.read_model(Path(args["--input_path"]))
            with closing(sqlite3.connect(Path(args["--database_path"]))) as c:
                rows = c.execute("SELECT image_id, name, camera_id FROM images").fetchall()
            imgs = dict(m.images)
            for iid, name, cid in rows:
                if name in self.gt and iid not in imgs:
                    R, C = self.gt[name]
                    C = C + self.rng.normal(0, self.noise, 3) + ([0.4, 0, 0] if name[3:] in self.wrong else 0)
                    imgs[iid] = cm.Image(iid, plyio.mat_to_quat(R.T[None])[0], -R.T @ C, cid, name)
            cm.write_model(cm.Model(m.cameras, imgs, m.points), Path(args["--output_path"]))
        elif op == "bundle_adjuster":
            shutil.copytree(args["--input_path"], args["--output_path"], dirs_exist_ok=True)
        else:
            raise AssertionError(op)
        return ToolResult(0, ["ok"])


def pair_setup(tmp_path):
    A, B = gt_cams()
    write_model(tmp_path / "A", A, np.eye(4))
    write_model(tmp_path / "B", B, E_B)
    a = sr.Source("A", tmp_path / "A" / "sparse" / "0", tmp_path / "A" / "images")
    b = sr.Source("B", tmp_path / "B" / "sparse" / "0", tmp_path / "B" / "images")
    P = sim3(1.0, 0, 0, (21.0, 3.0, 0.0))
    D = sim3(1.0, 0, 0, (0.15, 0, 0)) @ P @ sim3(1.1, 1.5) @ np.linalg.inv(P)     # plan roughness (center near B start)
    return a, b, B, D @ np.linalg.inv(E_B)


def test_align_pair_fake_colmap(tmp_path, monkeypatch):
    a, b, B, MB0 = pair_setup(tmp_path)
    fake = FakeColmap(B, noise=0.004, wrong=["b_0003.jpg"])
    monkeypatch.setattr(runner, "run", fake)
    S, rec = sr.align_pair("colmap", a, b, np.eye(4), MB0, tmp_path / "w", sr.Opts(), extract_args=["--X", "1"])
    assert S is not None and rec["applied"], rec
    G = np.c_[np.full(50, 21.0), np.linspace(0, 4, 50), np.full(50, 1.2)]
    err = np.linalg.norm((G @ E_B[:3, :3].T + E_B[:3, 3]) @ S[:3, :3].T + S[:3, 3] - G, axis=1)
    assert err.max() < 0.02
    assert "b_0003.jpg" in rec["outliers"] and rec["registered_b"] == rec["images_b"]
    assert rec["a_side"]["resid_cm"]["rms"] < 0.1 and rec["resid_cm"]["rms"] < 2
    assert rec["vs_start"]["shift_m"] > 0.05 and abs(rec["vs_start"]["scale_ratio"] - 1 / 1.1) < 0.01
    ops = [c for c, _ in fake.calls]
    assert ops[:5] == ["feature_extractor", "feature_extractor", "matches_importer", "point_triangulator",
                       "image_registrator"] and "bundle_adjuster" in ops
    # COLMAP option names: only those register.py already uses (excluding user options passed via extract_args)
    for _, opts in fake.calls:
        for o in opts:
            if o != "--X":
                assert f'"{o}"' in REGISTER_SRC, o
    pairs = (tmp_path / "w" / "pairs.txt").read_text().split()
    assert all(re.match(r"^[ab]__", n) for n in pairs)
    # section outputs unchanged; same input -> reused (COLMAP not called)
    n0 = len(fake.calls)
    S2, rec2 = sr.align_pair("colmap", a, b, np.eye(4), MB0, tmp_path / "w", sr.Opts(), extract_args=["--X", "1"])
    assert len(fake.calls) == n0 and rec2.get("cached") and np.allclose(S, S2)
    assert sorted(p.name for p in (tmp_path / "B" / "images").iterdir())[0] == "b_0000.jpg"


def test_align_pair_two_camera_model(tmp_path, monkeypatch):
    """Joint training set (two cameras c1_, c2_) as A: no images dropped, one DB camera per camera
    (12-07 final_v2: using only the main camera dropped 19 A images)."""
    A, B = gt_cams()
    write_model(tmp_path / "A", A, np.eye(4), two_cams=True)
    write_model(tmp_path / "B", B, E_B)
    a = sr.Source("A", tmp_path / "A" / "sparse" / "0", tmp_path / "A" / "images")
    b = sr.Source("B", tmp_path / "B" / "sparse" / "0", tmp_path / "B" / "images")
    _, _, _, MB0 = pair_setup(tmp_path / "x")
    fake = FakeColmap(B, noise=0.004)
    monkeypatch.setattr(runner, "run", fake)
    S, rec = sr.align_pair("colmap", a, b, np.eye(4), MB0, tmp_path / "w", sr.Opts())
    assert S is not None and rec["applied"], rec
    assert rec["cameras"] == [2, 1]
    assert [c for c, _ in fake.calls][:3] == ["feature_extractor"] * 3
    init = cm.read_model(tmp_path / "w" / "init")
    assert len(init.cameras) == 2 and len(init.images) == rec["images_a"]
    assert {im.camera_id for im in init.images.values()} == set(init.cameras)


def test_align_pair_refusals(tmp_path, monkeypatch):
    a, b, B, MB0 = pair_setup(tmp_path)
    S, rec = sr.align_pair(None, a, b, np.eye(4), MB0, tmp_path / "w", sr.Opts())
    assert S is None and "COLMAP not found" in rec["reason"]
    monkeypatch.setattr(runner, "run", FakeColmap(B, noise=0.004))
    # seam off the start placement by more than max_change (taken as wrongly attached) -> not used
    far = sim3(1.0, 0, 0, (1.5, 0, 0)) @ MB0
    S, rec = sr.align_pair("colmap", a, b, np.eye(4), far, tmp_path / "w2", sr.Opts(max_change=1.0))
    assert S is None and "seam off start placement" in rec["reason"] and not rec["applied"]
    # cameras far apart -> no images to select
    S, rec = sr.align_pair("colmap", a, b, np.eye(4), sim3(1, 0, 0, (0, 30, 0)) @ MB0, tmp_path / "w3", sr.Opts())
    assert S is None and "too few seam images" in rec["reason"]


# ---------------- merge wiring ----------------
def test_merge_uses_image_seam(tmp_path, monkeypatch):
    import test_p_merge_seams as tp
    from indoorgs.stages import merge as mg
    from indoorgs.stages.base import StageContext
    pr, E = tp.seam_project(tmp_path, "tools: {colmap: colmap}\n")
    calls = []

    def fake(exe, a, b, MA, MB, work, opts, log, ea, ma, doors):
        calls.append((a.name, b.name, work, opts))
        assert work.parent == pr.merged / sr.SEAM_DIR and a.model_dir.parts[-3] == "data_clean"
        return np.linalg.inv(E), {"ref": a.name, "applied": True, "registered_b": 20, "inliers": 18,
                                  "resid_cm": {"rms": 1.0}, "resid_deg": {"median": 0.1}, "vs_start": {"shift_m": 1.2}}
    monkeypatch.setattr(mg.seam_register, "align_pair", fake)
    logs = []
    res = mg.Merge().run(StageContext(pr, None, None, logs.append))
    assert res.ok, res.message
    assert [(c[0], c[1]) for c in calls] == [("a", "b")]
    lay = schemas.read_json(pr.layout_json)
    a, b = lay["sections"]["a"], lay["sections"]["b"]
    assert "+seamimg" in b["source"] and b["seam_image_align"]["applied"]
    assert "skipped" in b["seam"] and "level" not in b and b.get("icp") == "skipped: seam-image-aligned"
    assert np.allclose(np.array(b["matrix_4x4"]), np.array(a["matrix_4x4"]) @ np.linalg.inv(E), atol=1e-6)
    assert "seam_image_align" not in a and any("seam image alignment -> a" in m for m in logs)


def test_merge_image_seam_fallback(tmp_path, monkeypatch):
    import test_p_merge_seams as tp
    from indoorgs.stages import merge as mg
    from indoorgs.stages.base import StageContext
    pr, _ = tp.seam_project(tmp_path, "merge: {seam_max_shift: 2.5, seam_max_yaw: 8.0}\n")     # no tools.colmap
    res = mg.Merge().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok
    b = schemas.read_json(pr.layout_json)["sections"]["b"]
    assert not b["seam_image_align"]["applied"] and "COLMAP not found" in b["seam_image_align"]["reason"]
    assert "+seamimg" not in b["source"] and b["seam"]["shift"]["applied"]          # old wall-line alignment


def test_config_seam_image_fields():
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    c = config.parse(base)
    assert c.merge.seam_image_align and c.merge.seam_image_dist == 3.0 and c.merge.seam_image_min == 6
    for bad in ({"seam_image_align": "yes"}, {"seam_image_min": 1}, {"seam_image_dist": 0}, {"seam_image_max": 2.5}):
        with pytest.raises(config.ConfigError):
            config.parse({**base, "merge": bad})


def test_seam_rejected_when_room_leaves_clicked_room():
    """12-07 final_v2 room4: image alignment attached to a similar other door, room moved into the corridor -> rejected."""
    from indoorgs import schemas
    from indoorgs.stages.merge import _seam_leaves_room
    plan = schemas.parse_plan({"version": 1, "units": "m", "doors": [], "rooms": [
        {"id": "corr", "box": {"center": [5.0, 1.0], "size": [10.0, 2.0], "yaw_deg": 0}},
        {"id": "rm", "box": {"center": [5.0, 3.5], "size": [4.0, 3.0], "yaw_deg": 0}}]})
    rng = np.random.default_rng(0)
    C = np.c_[rng.uniform(3.5, 6.5, 200), rng.uniform(2.5, 4.5, 200), np.full(200, 1.4)]
    lay = {"matrix": np.eye(4), "room_hint": {"rooms": ["rm"]}}
    assert _seam_leaves_room("x", C, lay, sim3(1, 0, 0, (0.2, 0.1, 0)), plan) is None       # small refinement
    why = _seam_leaves_room("x", C, lay, sim3(1, 0, 0, (0, -2.5, 0)), plan)                 # into the corridor
    assert why and "left captured room" in why
    assert _seam_leaves_room("x", C, {"matrix": np.eye(4)}, sim3(1, 0, 0, (0, -2.5, 0)), plan) is None  # no captured room
