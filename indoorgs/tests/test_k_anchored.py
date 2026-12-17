"""Route-anchored registration (colmap/anchored.py, register.mode anchored). Each step on synthetic poses, command order
with fake COLMAP."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest

from a_fixtures import FakeRunner, arg, colmap_handlers, make_model, make_project
from indoorgs.colmap import anchored as A
from indoorgs.colmap import model as cm
from indoorgs.colmap import runner
from indoorgs.config import ConfigError, parse


def _rotz(a):
    return A._exp([0, 0, a])


# ---------------------------------------------------------------- 1) route -> yaw, flags
def test_route_headings_straight_stop_and_turn():
    t = np.arange(0, 20, 0.2)
    x = np.where(t < 8, 0.5 * t, np.where(t < 10, 4.0, 4.0 + 0.5 * (t - 10)))        # stop at 8~10 s
    y = np.where(t < 14, 0.0, 0.5 * (t - 14))                                        # 45° turn at 14 s
    P = np.stack([x, y, np.full_like(t, 1.4)], 1)
    h = A.route_headings(P, t, window_s=0.4, turn_deg_s=40.0)
    assert abs(math.degrees(h["yaw"][5])) < 1e-6
    assert h["flag"][(t > 8.5) & (t < 9.5)].all()                                     # stop
    assert all(h["reason"][i] == "stop" for i in np.flatnonzero((t > 8.6) & (t < 9.4)))
    assert not h["flag"][(t > 2) & (t < 6)].any()
    assert h["flag"][np.argmin(np.abs(t - 14))]                                       # sharp turn
    assert abs(math.degrees(h["yaw"][-1]) - 45) < 1                                  # 45° after the turn
    assert abs(h["yaw"][np.argmin(np.abs(t - 9))]) < 0.1                              # stop takes neighbor yaw


def test_yaw_pitch_to_R_roundtrip_level_and_colmap_axes():
    for yaw in (-2.5, -1.0, 0.0, 0.3, 3.0):
        R = A.yaw_pitch_to_R(yaw)
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
        assert abs(R[2, 0]) < 1e-12                                       # right axis (x) horizontal = roll 0
        assert R[2, 1] < 0                                                # camera y (down) points world down
        assert abs(A._wrap(A.R_yaw(R) - yaw)) < 1e-9


# ---------------------------------------------------------------- 2) pair selection
def test_select_pairs_distance_yaw_and_sequential():
    n = 50
    P = np.stack([0.5 * np.arange(n), np.zeros(n), np.full(n, 1.4)], 1)
    P[30:40] = P[29:19:-1]                     # 30~39: walk back along the path backwards (same view direction)
    P[40:50] = P[29:19:-1] + [0, 0.3, 0]       # 40~49: same path after turning around (opposite direction)
    yaw = np.where(np.arange(n) < 40, 0.0, math.pi)
    pairs = A.select_pairs(P, yaw, seq_window=3, max_dist_m=1.2, max_yaw_deg=60, max_per_image=10)
    s = set(pairs)
    assert all((i, i + k) in s for i in range(n - 3) for k in (1, 2, 3))            # all 3 neighbors each side
    far = [(i, j) for i, j in pairs if j - i > 3]
    assert (20, 39) in s and (29, 30) in s                                          # same place, same direction
    assert all(np.linalg.norm(P[i, :2] - P[j, :2]) <= 1.2 + 1e-9 for i, j in far)
    assert all(math.cos(yaw[i] - yaw[j]) >= math.cos(math.radians(60)) - 1e-9 for i, j in far)
    assert not any(i < 40 <= j for i, j in far)                                     # opposite direction not selected
    assert all(i < j for i, j in pairs)


def test_write_pairs_file(tmp_path):
    n = A.write_pairs_file(tmp_path / "p.txt", ["a.jpg", "b.jpg", "c.jpg"], [(0, 2), (1, 2)])
    assert n == 2 and (tmp_path / "p.txt").read_text(encoding="utf-8") == "a.jpg c.jpg\nb.jpg c.jpg\n"


# ---------------------------------------------------------------- focal length, relative pose (synthetic points)
def _scene(n_pts=300, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(-3, 3, n_pts), rng.uniform(-2, 2, n_pts), rng.uniform(4, 9, n_pts)], 1)


def _project(X, R_cw, t, K):
    x = (X @ R_cw.T + t) @ K.T
    return x[:, :2] / x[:, 2:]


def test_estimate_focal_from_fundamentals():
    f, w, h = 600.0, 960, 540
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    Fs = []
    rng = np.random.default_rng(1)
    for k in range(12):
        R = cv2.Rodrigues(rng.normal(0, 0.08, 3))[0]
        tvec = rng.normal(0, 1, 3)
        tvec /= np.linalg.norm(tvec)
        tx = np.array([[0, -tvec[2], tvec[1]], [tvec[2], 0, -tvec[0]], [-tvec[1], tvec[0], 0]])
        E = tx @ R
        Fs.append(np.linalg.inv(K).T @ E @ np.linalg.inv(K))
    est, info = A.estimate_focal(Fs, w, h)
    assert est is not None and abs(est - f) / f < 0.02, info
    assert A.estimate_focal(Fs[:3], w, h)[0] is None                                  # too few -> None


def test_relative_pose_translation_and_pure_rotation():
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    X = _scene()
    R2 = _rotz(0.05) @ cv2.Rodrigues(np.array([0.02, 0.0, 0.0]))[0]
    C2 = np.array([0.5, 0.0, 0.3])
    p1 = _project(X, np.eye(3), np.zeros(3), K)
    p2 = _project(X, R2, -R2 @ C2, K)
    R, d, par = A.relative_pose(p1, p2, K, np.zeros(4))
    assert np.degrees(np.linalg.norm(A._log(R.T @ R2))) < 0.2
    assert d is not None and np.degrees(math.acos(np.clip(d @ C2 / np.linalg.norm(C2), -1, 1))) < 1.0
    p3 = _project(X, R2, np.zeros(3), K)                                              # rotation in place
    R, d, par = A.relative_pose(p1, p3, K, np.zeros(4))
    assert d is None and par < 1.0 and np.degrees(np.linalg.norm(A._log(R.T @ R2))) < 0.2


# ---------------------------------------------------------------- 3) rotation/position averaging (synthetic graph)
def _graph(n=60, noise_deg=0.3, seed=0, wobble=0.4):
    rng = np.random.default_rng(seed)
    yaw_true = wobble * np.sin(np.arange(n) / 6.0)                     # sways around the heading (0)
    Rg = np.array([A.yaw_pitch_to_R(y, 0.05 * math.sin(k / 9)) for k, y in enumerate(yaw_true)])
    Cg = np.stack([0.15 * np.arange(n), 0.1 * np.sin(np.arange(n) / 10), np.full(n, 1.45)], 1)
    rels = []
    for i in range(n):
        for j in range(i + 1, min(n, i + 6)):
            Rij = Rg[j].T @ Rg[i]
            Rij = A._exp(rng.normal(0, math.radians(noise_deg), 3)) @ Rij
            dv = Rg[i].T @ (Cg[j] - Cg[i])
            rels.append(A.RelPose(i, j, Rij, dv / np.linalg.norm(dv), 100, 3.0))
    return Rg, Cg, rels


def test_solve_rotations_recovers_wobbling_heading_with_route_yaw():
    n = 60
    Rg, Cg, rels = _graph(n)
    rels.append(A.RelPose(3, 40, _rotz(1.0) @ (Rg[40].T @ Rg[3]), None, 20, 0.5))      # false pair (rotation 57° off)
    yaw_route = np.zeros(n)                                                         # route is straight (sway unknown)
    R, conn, used, st = A.solve_rotations(n, rels, yaw_route, np.zeros(n, bool))
    assert conn.all()
    # overall yaw is set by the mean route yaw (may be off by the mean sway -> align_model_to_priors fixes it later).
    # per-image error after removing one overall yaw
    off = float(np.angle(np.mean(np.exp(1j * A._wrap(np.array([A.R_yaw(b) - A.R_yaw(a) for a, b in zip(R, Rg)]))))))
    err = [np.degrees(np.linalg.norm(A._log((_rotz(off) @ a).T @ b))) for a, b in zip(R, Rg)]
    assert np.median(err) < 1.0 and max(err) < 2.0, err
    assert not any(r.i == 3 and r.j == 40 for r in used)                           # false pair dropped
    assert st["rel_res_median_deg"] < 1.0


def test_translation_averaging_pulls_noisy_route_to_directions():
    n = 60
    Rg, Cg, rels = _graph(n, noise_deg=0.0)
    rng = np.random.default_rng(3)
    P = Cg + np.stack([np.cumsum(rng.normal(0, 0.03, n)), rng.normal(0, 0.2, n), np.zeros(n)], 1)
    S = np.tile([0.5, 0.5, 0.3], (n, 1))
    C, st = A.translation_averaging(Rg, rels, P, S)
    e_prior = np.linalg.norm(P - Cg, axis=1)
    e = np.linalg.norm(C - Cg, axis=1)
    assert np.median(e) < 0.5 * np.median(e_prior), (np.median(e), np.median(e_prior))
    assert st["edges"] == len(rels)


def test_initial_model_poses_and_focal():
    m0 = make_model(5)
    names = sorted(im.name for im in m0.images.values())
    dbd = A.DbData({i + 1: nm for i, nm in enumerate(names)}, (1, 4, 960, 540, np.array([1152.0, 1152, 480, 270, 0.1, 0, 0, 0])),
                   {i + 1: 1 for i in range(5)}, {})
    R = np.array([A.yaw_pitch_to_R(0.1 * k) for k in range(5)])
    C = np.stack([np.arange(5.0), np.zeros(5), np.full(5, 1.4)], 1)
    use = np.array([True, True, False, True, True])
    m = A.initial_model(dbd, names, R, C, use, 570.0)
    assert len(m.images) == 4 and not m.points
    cam = m.cameras[1]
    assert np.allclose(cam.params, [570, 570, 480, 270, 0, 0, 0, 0])
    for im in m.images.values():
        k = names.index(im.name)
        assert np.allclose(im.center, C[k]) and np.allclose(im.R.T, R[k])


# ---------------------------------------------------------------- points, windows
def test_weak_images_and_thin_points():
    m = make_model(10)
    obs = A.observation_counts(m)
    names = sorted(obs)
    assert obs[names[0]] == 1 and obs[names[1]] == 2 and obs[names[5]] == 3 and obs[names[-1]] == 1
    assert A.weak_images(m, 2) == {names[0], names[-1]}
    t, st = A.thin_points(m, max_per_image=1)
    assert st["points_before"] == len(m.points) and st["points_after"] <= len(m.points)
    t, st = A.thin_points(m, min_track=4)                                  # all tracks are 3 -> all dropped
    assert st["points_after"] == 0 and all((im.pid < 0).all() for im in t.images.values())


def test_windows_cover_every_frame_once_inside_its_window():
    order = [f"f{i:03d}" for i in range(103)]
    ws = A.windows(order, 20)
    cores = [nm for _, core in ws for nm in core]
    assert cores == order
    assert all(set(core) <= set(win) and len(win) == 20 for win, core in ws)
    assert A.windows(order[:7], 20) == [(order[:7], order[:7])]
    assert A.windows([], 20) == []


def test_merge_windows_undoes_window_gauge():
    base = make_model(12)
    names = sorted(im.name for im in base.images.values())
    from indoorgs.colmap.pair_verify import transform_model
    res = []
    for win, core in A.windows(names, 6, 3):
        sub = A.submodel(base, set(win))
        assert {im.name for im in sub.images.values()} == set(win)
        # mimic BA output: a different similarity per window (poses themselves unchanged)
        res.append((core, transform_model(sub, 2.0, _rotz(0.7), np.array([5.0, -1.0, 0.3]))))
    merged, st = A.merge_windows(base, res)
    assert st["windows"] == len(res) and st["moved_max_m"] < 1e-6
    for iid, im in base.images.items():
        assert np.allclose(merged.images[iid].center, im.center, atol=1e-6)
    assert not merged.points


# ---------------------------------------------------------------- config, register flow (fake COLMAP)
def test_config_mode_and_finish_enums():
    base = {"sections": [{"name": "s1", "video": "v.mp4"}]}
    cfg = parse(base)
    assert cfg.register.mode == "two_pass" and cfg.register.anchored_finish == "prior_mapper"
    assert not cfg.register.ba_use_gpu
    assert parse({**base, "register": {"mode": "anchored", "anchored_finish": "windowed"}}).register.mode == "anchored"
    with pytest.raises(ConfigError):
        parse({**base, "register": {"mode": "fast"}})
    with pytest.raises(ConfigError):
        parse({**base, "register": {"anchored_finish": "global"}})


def _ctx(root):
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    pj = Project(root)
    sec, paths = pj.sections()[0]
    logs = []
    return StageContext(pj, sec, paths, logs.append), logs


def _priors(ctx, n=30):
    names = sorted(f.name for f in ctx.paths.frames.glob("f_*.jpg"))
    ctx.paths.colmap.mkdir(parents=True, exist_ok=True)
    fr = [{"image": nm, "t": 0.1 * k, "xyz": [0.1 * k, 0.0, 1.4], "sigma": [0.5, 0.5, 0.3]} for k, nm in enumerate(names)]
    ctx.paths.priors.write_text(json.dumps({"version": 1, "coordinate_system": "CARTESIAN", "frames": fr}),
                                encoding="utf-8")
    return names


def _fake_graph(names):
    n = len(names)
    R = np.array([A.yaw_pitch_to_R(0.0) for _ in range(n)])
    C = np.stack([0.1 * np.arange(n), np.zeros(n), np.full(n, 1.4)], 1)
    dbd = A.DbData({i + 1: nm for i, nm in enumerate(names)}, (1, 4, 64, 48, np.array([50.0, 50, 32, 24, 0, 0, 0, 0])),
                   {i + 1: 1 for i in range(n)}, {})
    head = A.route_headings(C, 0.1 * np.arange(n))
    return {"order": names, "R": R, "C": C, "use": np.ones(n, bool), "focal": 55.0, "K": np.eye(3), "dist": np.zeros(4),
            "heading": head, "rels": [], "dbd": dbd, "stats": {"frames": n, "used": n, "connected": n, "dropped_far": 0,
                                                               "focal": 55.0, "rotation": {}, "route_flagged": 0}}


@pytest.mark.parametrize("finish,expect", [
    ("prior_mapper", ["point_triangulator", "pose_prior_mapper"]),
    ("ba", ["point_triangulator", "bundle_adjuster", "point_triangulator", "bundle_adjuster", "point_triangulator",
            "image_registrator", "point_triangulator"]),
    ("none", ["point_triangulator", "image_registrator", "point_triangulator"]),
])
def test_register_anchored_flow(tmp_path, monkeypatch, finish, expect):
    root = make_project(tmp_path / "p", extra_yaml=f"register: {{mode: anchored, anchored_finish: {finish}, finish_guard: false}}\n")
    ctx, logs = _ctx(root)
    names = _priors(ctx)
    h = colmap_handlers()

    def copy_model(cmd):
        out = arg(cmd, "--output_path")
        cm.write_model(make_model(30), out)
    for k in ("point_triangulator", "bundle_adjuster", "image_registrator"):
        h[k] = copy_model
    h["pose_prior_mapper"] = copy_model                         # with --input_path, writes directly to output_path
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    monkeypatch.setattr(A, "solve_graph", lambda db, pri, nm, prm=None: _fake_graph(names))
    wrote = []
    monkeypatch.setattr("indoorgs.colmap.database.write_pose_priors",
                        lambda db, pri: wrote.append((str(db), pri["frames"][0]["sigma"])) or (len(names), []))
    monkeypatch.setattr("indoorgs.colmap.pair_verify.verify_pairs",
                        lambda db, ref, **kw: {"pairs": 0, "dropped": 0, "drop_rot": 0, "drop_no_pose": 0, "kw": kw})
    from indoorgs.stages.register import Register
    r = Register().run(ctx)
    assert r.ok, (r.message, logs)
    assert fake.names() == ["feature_extractor", "sequential_matcher", "matches_importer", *expect, "image_undistorter"]
    seq = fake.calls[1]
    assert arg(seq, "--SequentialMatching.quadratic_overlap") == "0" and arg(seq, "--SequentialMatching.loop_detection") == "0"
    imp = fake.calls[2]
    assert arg(imp, "--match_type") == "pairs"
    col = ctx.paths.colmap
    assert arg(imp, "--match_list_path") == str(col / "anchored_pairs.txt")
    tri = fake.calls[3]
    assert arg(tri, "--database_path") == str(col / "db_anchored.db")
    assert arg(tri, "--input_path") == str(col / "anchored" / "init")
    for c in fake.calls:
        if c[1] == "image_registrator":
            assert "--image_path" not in c                              # not in 4.2.1 image_registrator
        if c[1] == "bundle_adjuster":
            assert arg(c, "--BundleAdjustmentCeres.max_num_iterations") == "100"
        assert "--Mapper.ba_use_gpu" not in c and "--BundleAdjustmentCeres.use_gpu" not in c
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["mode"] == "anchored" and info["anchored_finish"] == finish and info["aligned"]
    assert info["model"] == "sparse_aligned/0"
    assert info["mapper"] == ("pose_prior_mapper" if finish == "prior_mapper" else "anchored")
    assert (col / "anchored" / "anchored.json").exists()
    assert wrote[0] == (str(col / "db.db"), [0.5, 0.5, 0.3])
    if finish == "prior_mapper":                                   # loose priors in the copy (sigma x 4)
        assert wrote[1] == (str(col / "db_anchored.db"), [2.0, 2.0, 1.2])
    else:
        assert len(wrote) == 1
    assert (ctx.paths.data_model / "images.bin").exists()
    # pair candidate file: only pairs more than seq_overlap (20) apart
    lines = (col / "anchored_pairs.txt").read_text(encoding="utf-8").split("\n")
    for ln in filter(None, lines):
        a, b = ln.split()
        assert names.index(b) - names.index(a) > 20


def test_register_anchored_gpu_flags_and_settings_change(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: anchored, ba_use_gpu: true, anchored_finish: ba, finish_guard: false,"
                                                     " anchored_ba_rounds: 1}\n")
    ctx, logs = _ctx(root)
    names = _priors(ctx)
    h = colmap_handlers()
    for k in ("point_triangulator", "bundle_adjuster", "image_registrator"):
        h[k] = lambda cmd: cm.write_model(make_model(30), arg(cmd, "--output_path"))
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    monkeypatch.setattr(A, "solve_graph", lambda db, pri, nm, prm=None: _fake_graph(names))
    monkeypatch.setattr("indoorgs.colmap.database.write_pose_priors", lambda db, pri: (len(names), []))
    monkeypatch.setattr("indoorgs.colmap.pair_verify.verify_pairs",
                        lambda db, ref, **kw: {"pairs": 0, "dropped": 0, "drop_rot": 0, "drop_no_pose": 0})
    from indoorgs.stages.register import Register
    assert Register().run(ctx).ok
    tris = [c for c in fake.calls if c[1] == "point_triangulator"]
    bas = [c for c in fake.calls if c[1] == "bundle_adjuster"]
    assert all(arg(c, "--Mapper.ba_use_gpu") == "1" for c in tris)
    assert all(arg(c, "--BundleAdjustmentCeres.use_gpu") == "1" for c in bas)
    # changing only finish settings keeps matching and redoes from the pose graph (mimics run_all moving finished data)
    import shutil
    shutil.move(str(ctx.paths.data), str(ctx.paths.data.parent / "data_prev"))
    (root / "project.yaml").write_text((root / "project.yaml").read_text(encoding="utf-8").replace(
        "anchored_finish: ba", "anchored_finish: none"), encoding="utf-8")
    ctx, logs = _ctx(root)
    fake.calls.clear()
    assert Register().run(ctx).ok
    assert fake.names() == ["point_triangulator", "image_registrator", "point_triangulator", "image_undistorter"]
    assert any("route-anchored settings changed" in m for m in logs)


def test_register_anchored_without_priors_falls_back(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: anchored}\n")
    ctx, logs = _ctx(root)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    from indoorgs.stages.register import Register
    assert Register().run(ctx).ok
    assert "matches_importer" not in fake.names() and "mapper" in fake.names()
    assert any("anchored" in m for m in logs)


def test_solve_ls_without_scipy_matches(monkeypatch):
    import builtins
    rng = np.random.default_rng(0)
    rows, cols, vals, rhs = [], [], [], []
    for m in range(120):
        for c in rng.choice(30, int(rng.integers(1, 4)), replace=False):
            rows.append(m)
            cols.append(int(c))
            vals.append(float(rng.normal()))
        rhs.append(float(rng.normal()))
    x1 = A._solve_ls(rows, cols, vals, rhs, 30)
    real = builtins.__import__

    def no_scipy(name, *a, **k):
        if name.startswith("scipy"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_scipy)
    x2 = A._solve_ls(rows, cols, vals, rhs, 30)
    assert np.allclose(x1, x2, atol=1e-8)


# ---------------------------------------------------------------- 5) opposite-direction pairs, route timing check
# (RESULTS.md sec. 7)
def test_select_cross_pairs_converging_views_only():
    n = 20
    # forward (looking at the left wall)
    Pf = np.stack([0.5 * np.arange(n), np.full(n, -0.3), np.full(n, 1.4)], 1)
    # return (looking at the left wall)
    Pr = np.stack([9.5 - 0.5 * np.arange(n), np.full(n, 0.3), np.full(n, 1.4)], 1)
    P = np.vstack([Pf, Pr])
    yaw = np.r_[np.full(n, math.radians(35)), np.full(n, math.radians(145))]
    pairs = A.select_cross_pairs(P, yaw, max_dist_m=3.0, min_yaw_deg=60, max_per_image=4, min_gap=5)
    assert pairs
    for i, j in pairs:
        # only between forward/return (same direction has small yaw diff)
        assert i < n <= j
        # sight lines meet ahead = return image is further ahead
        assert P[j, 0] > P[i, 0]
        assert np.linalg.norm(P[i, :2] - P[j, :2]) <= 3.0 + 1e-9
    # back-to-back directions (0° / 180°): sight lines parallel, not selected
    yaw2 = np.r_[np.zeros(n), np.full(n, math.pi)]
    assert A.select_cross_pairs(P, yaw2, max_dist_m=3.0) == []


def _look_at(C, target):
    z = np.asarray(target, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)                                          # world_from_cam


def _cross_views(seed=0, n=60):
    rng = np.random.default_rng(seed)
    W = np.stack([rng.uniform(2, 5, n), np.full(n, 1.2), rng.uniform(0.3, 2.5, n)], 1)   # left wall points
    C1, C2 = np.array([2.5, -0.3, 1.4]), np.array([4.8, 0.3, 1.45])
    R1, R2 = _look_at(C1, [4.0, 1.2, 1.4]), _look_at(C2, [3.3, 1.2, 1.4])               # yaw difference about 100°
    b1 = (W - C1) @ R1
    b2 = (W - C2) @ R2
    return W, (C1, R1, b1 / np.linalg.norm(b1, axis=1, keepdims=True)), (C2, R2, b2 / np.linalg.norm(b2, axis=1, keepdims=True))


def test_direction_given_rotation_recovers_baseline_and_rejects_outliers():
    _, (C1, R1, b1), (C2, R2, b2) = _cross_views()
    rng = np.random.default_rng(1)
    bad = rng.normal(size=(20, 3))
    bad[:, 2] = np.abs(bad[:, 2]) + 1
    bad /= np.linalg.norm(bad, axis=1, keepdims=True)
    B1, B2 = np.vstack([b1, b1[:20]]), np.vstack([b2, bad])                # 20 false matches
    c, inl, par = A.direction_given_rotation(B1, B2, R2.T @ R1, thr_rad=0.003)
    truth = R1.T @ (C2 - C1)
    truth /= np.linalg.norm(truth)
    assert math.degrees(math.acos(min(1.0, float(c @ truth)))) < 0.5
    assert inl[:60].all() and inl[60:].sum() <= 2
    assert par > 20                                                        # opposite direction, so large parallax
    # if all matches are bogus, the inlier ratio is low (false pairs from look-alike corridor ends)
    r = A.direction_given_rotation(b1, np.roll(b2, 17, axis=0), R2.T @ R1, thr_rad=0.003)
    assert r is None or r[1].mean() < 0.5


def test_verify_cross_pairs_uses_known_rotation():
    _, (C1, R1, b1), (C2, R2, b2) = _cross_views(n=40)
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])

    def px(b):
        x = b @ K.T
        return x[:, :2] / x[:, 2:]
    n = len(b1)
    dbd = A.DbData({1: "a.jpg", 2: "b.jpg"}, (1, 1, 640, 480, np.array([500.0, 500, 320, 240])), {1: 1, 2: 1},
                   {1: px(b1), 2: px(b2)}, {(1, 2): {"m": np.stack([np.arange(n), np.arange(n)], 1).astype(np.uint32),
                                                     "config": 2, "F": None}})
    out = A.verify_cross_pairs(dbd, ["a.jpg", "b.jpg"], {"a.jpg": R1, "b.jpg": R2}, K, np.zeros(4), [(0, 1)])
    assert len(out) == 1 and out[0]["n"] == n and out[0]["frac"] == 1.0
    d = (C2 - C1) / np.linalg.norm(C2 - C1)
    assert float(out[0]["dir_w"] @ d) > math.cos(math.radians(1))
    # rotation 15° off (pair inconsistent with the graph) is rejected
    out2 = A.verify_cross_pairs(dbd, ["a.jpg", "b.jpg"], {"a.jpg": R1, "b.jpg": _rotz(math.radians(15)) @ R2}, K,
                                np.zeros(4), [(0, 1)])
    assert out2 == []


def _two_segment_model(sig_a=0.9, sig_b=1.0):
    """40 images forward (x 0 -> 9.75) + 40 returning. The two segments share no points; only 30 left-wall points link
    them via opposite-direction pairs. Segment A has model scale sig_a, B has sig_b (true x scale)."""
    cams = {1: cm.Camera(1, 1, 640, 480, np.array([500.0, 500, 320, 240]))}
    images, points = {}, {}
    T = 0.2 * np.arange(80)
    true = np.array([[0.25 * k, -0.3, 1.4] if k < 40 else [9.75 - 0.25 * (k - 40), 0.3, 1.4] for k in range(80)])
    names = [f"f_{k + 1:05d}_{k * 6:06d}.jpg" for k in range(80)]
    pid = [1]

    def add_point(xyz):
        points[pid[0]] = cm.Point3D(pid[0], np.asarray(xyz, float), np.array([1, 2, 3], np.uint8), 0.5,
                                    np.zeros((0, 2), np.uint32))
        pid[0] += 1
        return pid[0] - 1
    seg_pts = {}
    for k in range(80):
        sA = k < 40
        sig, off = (sig_a, np.zeros(3)) if sA else (sig_b, np.array([0.3, 0.1, 0.0]))
        C = sig * true[k] + off
        obs = []
        # shares many points with neighboring images (within a segment)
        for q in range(k * 5, k * 5 + 30):
            key = (sA, q)
            if key not in seg_pts:
                seg_pts[key] = add_point(C + [0, 2, 0])
            obs.append(seg_pts[key])
        images[k + 1] = cm.Image(k + 1, np.array([1.0, 0, 0, 0]), -C, 1, names[k], np.zeros((len(obs), 2)),
                                 np.array(obs, np.int64))
    rng = np.random.default_rng(0)
    W = np.stack([rng.uniform(2, 8, 30), np.full(30, 1.2), rng.uniform(0.3, 2.5, 30)], 1)
    crosses = []
    for ia, jb in ((10, 70), (20, 60), (30, 50)):
        ka, kb = [], []
        for w in W:
            pa = add_point(sig_a * w)
            pb = add_point(sig_b * w + [0.3, 0.1, 0.0])
            for k, p_, lst in ((ia, pa, ka), (jb, pb, kb)):
                im = images[k + 1]
                lst.append(len(im.pid))
                images[k + 1] = cm.Image(im.id, im.q, im.t, 1, im.name, np.zeros((len(im.pid) + 1, 2)),
                                         np.r_[im.pid, p_].astype(np.int64))
        crosses.append({"i": ia, "j": jb, "kp": (np.array(ka), np.array(kb))})
    return cm.Model(cams, images, points), names, T, crosses


def test_timing_check_finds_wrong_anchor_time_and_retimes():
    m, names, T, crosses = _two_segment_model()
    assert [len(s) for s in A.rigid_segments(m, names)] == [40, 40]
    # truth: t=0 s=0, t=4 s=5 (knot 1), t=8 s=10 (turnaround), t=15.8 end. Knot 1 misremembered as 5 s
    kt, ks = [0.0, 5.0, 8.0, 16.0], [0.0, 5.0, 10.0, 20.0]
    tc = A.timing_check(m, names, T, kt, ks, crosses, warn_frac=0.08)
    assert tc["links"] and tc["links"][0]["used"] and abs(tc["links"][0]["scale"] - 0.9) < 1e-3
    k = [iv["k"] for iv in tc["intervals"]]
    assert abs(k[0] / k[2] - 0.8) < 0.03 and abs(k[1] / k[2] - 4.667 / 3.5) < 0.04    # route spacing / true spacing
    assert tc["warn"] and tc["spread"] > 0.5
    ns = A.retime_knots(kt, ks, k)
    assert ns[0] == 0 and abs(ns[-1] - 20) < 1e-9 and abs(ns[1] - 6.25) < 0.25 and abs(ns[2] - 10) < 0.3
    sh = A.anchor_time_shifts(kt, ks, ns)
    assert abs(sh[1] + 1.0) < 0.15 and sh[0] == 0 and sh[-1] == 0                       # knot 1 is about 4 s
    # without opposite-direction pairs segments cannot be compared -> only the two intervals within segment A (still
    # warns)
    tc2 = A.timing_check(m, names, T, kt, ks, [], warn_frac=0.08)
    assert tc2["compared_intervals"] == 2 and tc2["warn"] and not tc2["links"]
    # correct knots: no warning
    tc3 = A.timing_check(m, names, T, [0.0, 4.0, 8.0, 16.0], ks, crosses, warn_frac=0.08)
    assert not tc3["warn"] and tc3["spread"] < 0.03


def test_retime_knots_keeps_ends_and_unknown_intervals():
    assert A.retime_knots([0, 10], [0.0, 8.0], [None]) == [0.0, 8.0]
    ns = A.retime_knots([0, 5, 10], [1.0, 5.0, 9.0], [1.0, None])
    assert ns == [1.0, 5.0, 9.0]
    # route of the first interval was compressed by half
    ns = A.retime_knots([0, 5, 10], [1.0, 5.0, 9.0], [0.5, 1.0])
    assert ns[0] == 1.0 and abs(ns[-1] - 9.0) < 1e-12 and abs((ns[1] - 1.0) / (9.0 - ns[1]) - 2.0) < 1e-9


def test_register_anchored_timing_warning_retimes_and_diagnose_uses_it(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: anchored}\n")
    ctx, logs = _ctx(root)
    names = _priors(ctx)
    ctx.paths.path_json.write_text(json.dumps({"version": 1, "stroke": [[0, 0], [3, 0]], "anchors": [
        {"t": 0.0, "point": [0, 0]}, {"t": 1.5, "point": [1.0, 0]}, {"t": 2.9, "point": [3, 0]}]}), encoding="utf-8")
    h = colmap_handlers()
    for k in ("point_triangulator", "pose_prior_mapper"):
        h[k] = lambda cmd: cm.write_model(make_model(30), arg(cmd, "--output_path"))
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    monkeypatch.setattr(A, "solve_graph", lambda db, pri, nm, prm=None: _fake_graph(names))
    monkeypatch.setattr("indoorgs.colmap.database.write_pose_priors", lambda db, pri: (len(names), []))
    monkeypatch.setattr("indoorgs.colmap.pair_verify.verify_pairs",
                        lambda db, ref, **kw: {"pairs": 0, "dropped": 0, "drop_rot": 0, "drop_no_pose": 0})
    from indoorgs.stages.register import Register
    calls = []

    def fake_timing(self, ctx_, model_dir, priors, nm, cross, knots_s=None):
        calls.append(knots_s)
        tc = {"warn": knots_s is None, "spread": 0.2, "intervals": [], "links": [], "segments": [],
              "message": "route timing may be wrong: test", "retime_s": [0.0, 1.5, 3.0], "anchor_shift_s": [0, -0.5, 0]}
        return tc, []
    monkeypatch.setattr(Register, "_anchored_timing", fake_timing)
    r = Register().run(ctx)
    assert r.ok, (r.message, logs)
    assert fake.names().count("pose_prior_mapper") == 2 and calls == [None, [0.0, 1.5, 3.0]]
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    tm = info["anchored_timing"]
    assert tm["retimed"] and tm["priors"] == "priors_retimed.json" and "after" in tm
    pri2 = json.loads((col / "priors_retimed.json").read_text(encoding="utf-8"))
    x = [f["xyz"][0] for f in pri2["frames"]]
    assert abs(x[1] - 1.0) < 1e-3                       # t=1 s: 1.0 m along the stroke (original route 0.67 m)
    assert (col / "anchored" / "pass1_sparse" / "0" / "images.bin").exists()     # pass-1 result moved aside
    assert any("route timing may be wrong: test" in m for m in logs)
    # diagnose: compare with the retimed route + warning
    from indoorgs.stages.diagnose import Diagnose
    d = Diagnose().run(ctx)
    assert d.ok
    dj = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    assert dj["route_timing"]["retimed"] and any("route timing" in w for w in dj["warnings"])


def test_pair_verify_relative_pose_two_lenses():
    """Photos from two lenses: each image is normalized with its own K (one shared K bends the rotation)."""
    from indoorgs.colmap import pair_verify as pv
    K1 = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    K2 = np.array([[900.0, 0, 320], [0, 900.0, 240], [0, 0, 1]])
    X = _scene()
    R2 = _rotz(0.08) @ cv2.Rodrigues(np.array([0.03, 0.0, 0.0]))[0]
    C2 = np.array([0.5, 0.0, 0.3])
    p1 = _project(X, np.eye(3), np.zeros(3), K1)
    p2 = _project(X, R2, -R2 @ C2, K2)
    z = np.zeros(4)
    R, _ = pv._relative_pose(p1, p2, K1, z, K2, z)
    good = np.degrees(np.linalg.norm(A._log(R.T @ R2)))
    shared = pv._relative_pose(p1, p2, K1, z)
    bad = 180.0 if shared is None else np.degrees(np.linalg.norm(A._log(shared[0].T @ R2)))
    assert good < 0.3 and bad > 1.0
    ref = pv.Reference({}, K1, z, cams={"b.jpg": (K2, z)})
    assert ref.kd("b.jpg")[0] is K2 and ref.kd("a.jpg")[0] is K1
