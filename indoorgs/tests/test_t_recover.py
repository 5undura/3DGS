"""Neighbor-frame re-registration (colmap/recover.py, register recover_neighbors) — 12-03 fix for corridor 1 image
loss."""
import json
import shutil
import sqlite3
from contextlib import closing
import struct
from pathlib import Path

import numpy as np

from indoorgs.colmap import model as cm, pair_verify, recover as rcv, runner
from indoorgs.stages.base import StageContext
from indoorgs.stages.register import Register
from a_fixtures import FakeRunner, arg, make_project

F, W, H = 500.0, 640, 480
N = 40
R_LOOK = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])      # cam_from_world: looking +y
# unregistered (37~39 one-sided extrapolation, 40 unpredictable)
MISSING = {10, 11, 12, 37, 38, 39, 40}
TELE = 25                                                         # image jumped 2 m sideways
WRONG = 11                                                        # image the fake image_registrator attaches 1 m off


def _name(i):
    return f"f_{i:05d}_{(i - 1) * 10:06d}.jpg"


def _center(i):
    return np.array([0.25 * (i - 1), 0.0, 1.4])


def _wall():
    xs, zs = np.meshgrid(np.arange(-2.0, 13.0, 0.2), np.arange(0.2, 2.6, 0.25))
    return np.c_[xs.ravel(), np.full(xs.size, 3.0), zs.ravel()]


def _project(C, X):
    Xc = (X - C) @ R_LOOK.T
    uv = F * Xc[:, :2] / Xc[:, 2:3] + [W / 2, H / 2]
    vis = (Xc[:, 2] > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv, vis


def make_db(path: Path):
    P = _wall()
    with closing(sqlite3.connect(str(path))) as c, c:
        c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        c.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
        c.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        vis = {}
        for i in range(1, N + 1):
            uv, v = _project(_center(i), P)
            vis[i] = v
            c.execute("INSERT INTO images VALUES (?, ?, 1)", (i, _name(i)))
            kp = np.c_[uv, np.ones(len(uv)), np.zeros((len(uv), 3))].astype(np.float32)
            c.execute("INSERT INTO keypoints VALUES (?, ?, 6, ?)", (i, len(kp), kp.tobytes()))
        for i in range(1, N + 1):
            for j in range(i + 1, N + 1):
                k = np.where(vis[i] & vis[j])[0]
                if len(k) >= 15:
                    m = np.c_[k, k].astype(np.uint32)
                    c.execute("INSERT INTO two_view_geometries VALUES (?, ?, 2, ?)",
                              (pair_verify.pair_id(i, j), len(m), m.tobytes()))


def gt_model(ids, offsets=None) -> cm.Model:
    """ids images (ground-truth pose + shifted by offsets[i]) + ground-truth 3D points (observations = ground-truth
    projection)."""
    offsets = offsets or {}
    P = _wall()
    cams = {1: cm.Camera(1, 1, W, H, np.array([F, F, W / 2, H / 2]))}
    images, tracks = {}, {}
    for i in sorted(ids):
        uv, v = _project(_center(i), P)
        pid = np.where(v, np.arange(len(P)) + 1, -1).astype(np.int64)
        for k in np.where(v)[0]:
            tracks.setdefault(int(k) + 1, []).append((i, k))
        C = _center(i) + np.asarray(offsets.get(i, np.zeros(3)))
        images[i] = cm.Image(i, pair_verify.rot2qvec(R_LOOK), -R_LOOK @ C, 1, _name(i), uv, pid)
    points = {}
    for q, tr in tracks.items():
        if len(tr) >= 2:
            points[q] = cm.Point3D(q, P[q - 1], np.array([128, 128, 128], np.uint8), 0.5, np.array(tr, np.uint32))
    for im in images.values():
        im.pid[~np.isin(im.pid, list(points))] = -1
    frames = [cm.Frame(i, 1, (1.0, 0, 0, 0, 0, 0, 0), [(0, 1, i)]) for i in images]
    return cm.Model(cams, images, points, frames, struct.pack("<QIIiI", 1, 1, 1, 0, 1))


BASE_IDS = set(range(1, N + 1)) - MISSING


# ---------------------------------------------------------------- pure functions
def test_predict_interp_extrap_and_limits():
    order = [_name(i) for i in range(1, N + 1)]
    good = rcv.poses_of(gt_model(BASE_IDS))
    pr = rcv.predict(order, good, [_name(i) for i in sorted(MISSING)], max_gap=12, extrap=3)
    for i in (10, 11, 12):
        assert pr[_name(i)]["how"] == "interp" and pr[_name(i)]["gap"] == 4
        assert np.linalg.norm(pr[_name(i)]["C"] - _center(i)) < 1e-9
    for i in (37, 38, 39):
        assert pr[_name(i)]["how"] == "extrap" and np.linalg.norm(pr[_name(i)]["C"] - _center(i)) < 1e-9
    assert _name(40) not in pr                                    # 4 images from good neighbors (beyond extrap 3)
    assert rcv.predict(order, good, [_name(11)], max_gap=3, extrap=0) == {}   # gap 4 > 3
    # rotation is slerped too: neighbor yaws 0 / 20° give 10° in the middle
    Ra, Rb = np.eye(3), np.array([[np.cos(0.349), -np.sin(0.349), 0], [np.sin(0.349), np.cos(0.349), 0], [0, 0, 1]])
    p2 = rcv.predict(["f_00001_000000.jpg", "f_00002_000010.jpg", "f_00003_000020.jpg"],
                     {"f_00001_000000.jpg": (Ra, np.zeros(3)), "f_00003_000020.jpg": (Rb, np.ones(3))},
                     ["f_00002_000010.jpg"], 12, 3)["f_00002_000010.jpg"]
    assert abs(rcv.rot_deg(Ra, p2["R"]) - 10.0) < 0.05 and np.allclose(p2["C"], 0.5)


def test_predict_uses_frame_numbers_for_uneven_spacing():
    order = ["f_00001_000000.jpg", "f_00002_000030.jpg", "f_00003_000040.jpg"]      # time gaps 30 / 10
    good = {order[0]: (np.eye(3), np.zeros(3)), order[2]: (np.eye(3), np.array([4.0, 0, 0]))}
    assert np.allclose(rcv.predict(order, good, [order[1]], 12, 3)[order[1]]["C"], [3.0, 0, 0])


def test_split_suspects_keeps_consistent_and_flags_teleport():
    m = gt_model(BASE_IDS, {TELE: [0, 2.0, 0]})
    order = [_name(i) for i in range(1, N + 1)]
    bad, ok, unk = rcv.split_suspects(m, order, {_name(24), _name(25), _name(26), _name(1)}, 12, 0, 0.3, 10)
    assert bad == {_name(25)} and ok == {_name(24), _name(26)} and unk == {_name(1)}


def test_restrict_db_keeps_neighbours_and_near_only(tmp_path):
    make_db(tmp_path / "db.db")
    shutil.copy2(tmp_path / "db.db", tmp_path / "dbr.db")
    # model DB copy: assume pair verification deleted 10's pairs
    with closing(sqlite3.connect(str(tmp_path / "dbr.db"))) as c, c:
        c.execute("DELETE FROM two_view_geometries WHERE pair_id IN (?, ?)",
                  (pair_verify.pair_id(9, 10), pair_verify.pair_id(10, 13)))
    order = [_name(i) for i in range(1, N + 1)]
    m = gt_model(BASE_IDS)
    good_C = {n: c for n, (_, c) in rcv.poses_of(m).items()}
    preds = rcv.predict(order, rcv.poses_of(m), [_name(10)], 12, 3)
    st = rcv.restrict_db(tmp_path / "dbr.db", tmp_path / "db.db", order, good_C, preds, window=2, near_m=0.6)
    with closing(sqlite3.connect(str(tmp_path / "dbr.db"))) as c, c:
        left = {r[0] for r in c.execute("SELECT pair_id FROM two_view_geometries")}
    pid = pair_verify.pair_id
    assert pid(9, 10) in left and pid(8, 10) in left             # 2 neighbors (restored from db.db)
    # 3 later (outside window 2), 0.75 m from prediction (outside 0.6)
    assert pid(10, 13) not in left
    assert pid(10, 11) not in left                               # 11 is not a prediction target
    assert pid(10, 20) not in left                               # far in space and time
    assert all(pid(a, 40) not in left for a in range(1, 40))     # unpredictable missing image has no pairs
    assert pid(5, 6) in left                                     # good-good pairs untouched
    assert st["restored"] == 2 and st["restored_temporal"] == 2 and st["targets_without_pairs"] == 0


def test_judge_reasons():
    m = gt_model(BASE_IDS | {10, 11}, {11: [1.0, 0, 0]})
    order = [_name(i) for i in range(1, N + 1)]
    preds = rcv.predict(order, rcv.poses_of(gt_model(BASE_IDS)), [_name(i) for i in (10, 11, 12)], 12, 3)
    acc, rej = rcv.judge(m, [_name(10), _name(11), _name(12)], preds, 0.3, 10, {"low_obs": [], "high_reproj": []})
    assert acc == [_name(10)] and rej == {_name(11): "far", _name(12): "not_registered"}
    acc, rej = rcv.judge(m, [_name(10)], preds, 0.3, 10, {"low_obs": [_name(10)], "high_reproj": []})
    assert rej == {_name(10): "few_points"}
    assert rcv.ranges([_name(i) for i in (3, 4, 5, 9)]) == "#3~#5, #9"


# ---------------------------------------------------------------- register flow
def _ctx(root):
    from indoorgs.project import Project
    p = Project(root)
    sec, paths = p.sections()[0]
    logs = []
    return StageContext(p, sec, paths, logs.append), logs


def _setup(tmp_path, monkeypatch, yaml="register: {refine_revisits: false}\n", wrong=WRONG):
    root = make_project(tmp_path / "p", n_frames=N, extra_yaml=yaml)
    ctx, logs = _ctx(root)
    names = sorted(f.name for f in ctx.paths.frames.glob("*.jpg"))
    ctx.paths.colmap.mkdir(parents=True, exist_ok=True)
    ctx.paths.priors.write_text(json.dumps({"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": nm, "xyz": _center(i + 1).tolist(), "sigma": [0.5, 0.5, 0.3]} for i, nm in enumerate(names)]}))
    seen = {}

    def feat(cmd):
        make_db(Path(arg(cmd, "--database_path")))

    def mapper(cmd):
        cm.write_model(gt_model(BASE_IDS, {TELE: [0, 2.0, 0]}), Path(arg(cmd, "--output_path")) / "0")

    def registrator(cmd):
        dbr = Path(arg(cmd, "--database_path"))
        with closing(sqlite3.connect(str(dbr))) as c, c:
            seen["pairs"] = {r[0] for r in c.execute("SELECT pair_id FROM two_view_geometries")}
        have = {im.id for im in cm.read_model(Path(arg(cmd, "--input_path"))).images.values()}
        # only images with remaining pairs attach (unpredicted 40 has no pairs)
        paired = {p // pair_verify.MAX_ID for p in seen["pairs"]} | {p % pair_verify.MAX_ID for p in seen["pairs"]}
        ids = have | {i for i in range(1, N + 1) if i in paired}
        off = {TELE: [0, 2.0, 0]} if TELE in have else {}
        if wrong:
            off[wrong] = [1.0, 0, 0]
        cm.write_model(gt_model(ids, off), Path(arg(cmd, "--output_path")))

    def tri(cmd):
        if arg(cmd, "--database_path").endswith("db_recover.db"):
            # re-registration keeps existing points (revisit correction uses 1)
            assert arg(cmd, "--clear_points") == "0"
        cm.write_model(cm.read_model(Path(arg(cmd, "--input_path"))), Path(arg(cmd, "--output_path")))

    def ba(cmd):
        m = cm.read_model(Path(arg(cmd, "--input_path")))
        cm.write_model(pair_verify.transform_model(m, 1.0, np.eye(3), np.array([0.01, 0, 0])),
                       Path(arg(cmd, "--output_path")))

    def undist(cmd):
        out = Path(arg(cmd, "--output_path"))
        (out / "images").mkdir(parents=True)
        cm.write_model(cm.read_model(Path(arg(cmd, "--input_path"))), out / "sparse")

    fake = FakeRunner({"feature_extractor": feat, "mapper": mapper, "pose_prior_mapper": mapper,
                       "image_registrator": registrator, "point_triangulator": tri, "bundle_adjuster": ba,
                       "image_undistorter": undist})
    monkeypatch.setattr(runner, "run", fake)

    def load_ref(sparse_dir, priors, max_far_m=1.5, min_model=10, level=True, **kw):
        return pair_verify.Reference({nm: (np.eye(3), np.zeros(3)) for nm in names}, np.eye(3), np.zeros(4),
                                     {"models": [N], "poses": N})
    monkeypatch.setattr(pair_verify, "load_reference", load_ref)
    monkeypatch.setattr(pair_verify, "verify_pairs", lambda db, ref, **kw: {
        "pairs": 1, "kept_sequential": 0, "kept": 1, "drop_rot": 0, "drop_dir": 0, "drop_unknown": 0, "drop_no_pose": 0,
        "dropped": 0})
    monkeypatch.setattr(pair_verify, "align_model_to_priors",
                        lambda model, priors, level=True: (model, {"scale": 1.0, "resid_median_m": 0.1, "n_priors": N,
                                                                    "leveled_deg": 0.0, "far_1m": 0, "transform": {}}))
    return root, ctx, logs, fake, seen


def test_register_recover_flow_and_rerun(tmp_path, monkeypatch):
    root, ctx, logs, fake, seen = _setup(tmp_path, monkeypatch)
    res = Register().run(ctx)
    assert res.ok, res.message
    col = ctx.paths.colmap
    n = fake.names()
    assert n[5:] == ["image_registrator", "point_triangulator", "image_registrator", "point_triangulator",
                     "bundle_adjuster", "image_undistorter"] or \
        n[5:] == ["image_registrator", "point_triangulator", "bundle_adjuster", "image_undistorter"], n
    assert arg(fake.calls[5], "--database_path").endswith("db_recover.db")
    assert arg(fake.calls[5], "--input_path").replace("\\", "/").endswith("recover/in")
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    rv = info["recover"]
    assert info["model"] == "sparse_recovered/0" and rv["applied"] and rv["input"] == "sparse_aligned/0"
    assert rv["unregistered"] == 7 and rv["bad_pose"] == 1 and rv["predicted"] == 7         # 40 is unpredictable
    assert rv["recovered_unregistered"] == 5 and rv["recovered_bad"] == 1                    # 10 12 37 38 39 + 25
    assert rv["rejected"] == {"far": 1, "no_prediction": 1}                                  # 11 (1 m off), 40
    m = cm.read_model(col / "sparse_recovered" / "0")
    names = {im.name for im in m.images.values()}
    assert _name(11) not in names and _name(40) not in names and len(names) == N - 2
    assert np.linalg.norm(next(im for im in m.images.values() if im.name == _name(TELE)).center - _center(TELE)) < 0.05
    pid = pair_verify.pair_id
    assert pid(9, 10) in seen["pairs"] and not any(pid(a, 40) in seen["pairs"] for a in range(1, 40))
    assert (col / "recover.done").exists() and "recovered 6 from neighbor frames" in res.message
    assert any("neighbor re-registration applied" in x for x in logs)

    # move only data aside -> rerun: re-registration skipped too
    shutil.rmtree(ctx.paths.data)
    fake.calls.clear()
    assert Register().run(ctx).ok and fake.names() == ["image_undistorter"]
    assert json.loads((col / "register.json").read_text(encoding="utf-8"))["model"] == "sparse_recovered/0"

    # only settings changed -> redo re-registration only, previous output moved aside
    (root / "project.yaml").write_text((root / "project.yaml").read_text().replace(
        "register: {refine_revisits: false}", "register: {refine_revisits: false, recover_pos_tol_m: 1.5}"))
    ctx, logs = _ctx(root)
    shutil.rmtree(ctx.paths.data)
    fake.calls.clear()
    assert Register().run(ctx).ok
    assert fake.names()[0] == "image_registrator" and "pose_prior_mapper" not in fake.names()
    rv = json.loads((col / "register.json").read_text(encoding="utf-8"))["recover"]
    # at 1.5 m, 11 passes on position, but its pose is 1 m off so it is rejected by reprojection error
    assert rv["recovered"] == 6 and rv["rejected"] == {"reprojection": 1, "no_prediction": 1}
    assert rv["input"] == "sparse_aligned/0"
    assert any(x.name.startswith("sparse_recovered_") for x in col.iterdir())

    # off -> pre-re-registration model
    (root / "project.yaml").write_text((root / "project.yaml").read_text().replace(
        "recover_pos_tol_m: 1.5", "recover_neighbors: false"))
    ctx, logs = _ctx(root)
    shutil.rmtree(ctx.paths.data)
    fake.calls.clear()
    assert Register().run(ctx).ok and fake.names() == ["image_undistorter"]
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["model"] == "sparse_aligned/0" and "recover" not in info and not (col / "recover.done").exists()


def test_register_recover_after_refine_follows_refined_model(tmp_path, monkeypatch):
    """Re-register on the model after revisit correction. If correction settings change, redo correction then
    re-registration."""
    root, ctx, logs, fake, seen = _setup(tmp_path, monkeypatch, yaml="register: {refine_schedule: [10, 4]}\n")
    assert Register().run(ctx).ok
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["refine"]["input"] == "sparse_aligned/0"
    assert info["recover"]["input"] == "sparse_refined/0" and info["model"] == "sparse_recovered/0"
    assert info["recover"]["pairs"]["model_db"] == "db_refine.db"
    (root / "project.yaml").write_text((root / "project.yaml").read_text().replace("[10, 4]", "[4]"))
    ctx, logs = _ctx(root)
    shutil.rmtree(ctx.paths.data)
    fake.calls.clear()
    assert Register().run(ctx).ok
    n = fake.names()
    assert n[:2] == ["point_triangulator", "bundle_adjuster"] and n[2] == "image_registrator"
    # correction from the original model
    assert arg(fake.calls[0], "--input_path").replace("\\", "/").endswith("sparse_aligned/0")
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["recover"]["input"] == "sparse_refined/0" and info["model"] == "sparse_recovered/0"


def test_register_recover_failure_keeps_model(tmp_path, monkeypatch):
    root, ctx, logs, fake, seen = _setup(tmp_path, monkeypatch)
    fake.handlers["image_registrator"] = lambda cmd: 1
    assert Register().run(ctx).ok
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["model"] == "sparse_aligned/0" and "image_registrator failed" in info["recover"]["failed"]
    assert not (col / "recover.done").exists() and any("neighbor re-registration failed" in x for x in logs)


def test_register_recover_skipped_when_not_plan_coords(tmp_path, monkeypatch):
    # no priors -> single registration (mapper), not floor-plan coords
    root = make_project(tmp_path / "p", n_frames=N)
    ctx, logs = _ctx(root)
    fake = FakeRunner({"feature_extractor": lambda c: make_db(Path(arg(c, "--database_path"))),
                       "mapper": lambda c: cm.write_model(gt_model(BASE_IDS), Path(arg(c, "--output_path")) / "0"),
                       "image_undistorter": lambda c: (Path(arg(c, "--output_path")) / "images").mkdir(parents=True)
                       or cm.write_model(cm.read_model(Path(arg(c, "--input_path"))),
                                         Path(arg(c, "--output_path")) / "sparse")})
    monkeypatch.setattr(runner, "run", fake)
    assert Register().run(ctx).ok
    assert "image_registrator" not in fake.names()
    assert any("not in floor plan coords" in x for x in logs)


def test_register_recover_drops_image_that_moves_away_in_ba(tmp_path, monkeypatch):
    root, ctx, logs, fake, seen = _setup(tmp_path, monkeypatch, wrong=None)

    def ba(cmd):                                     # refinement moves the restored 10 by 1 m
        m = cm.read_model(Path(arg(cmd, "--input_path")))
        ims = dict(m.images)
        im = ims[10]
        ims[10] = cm.Image(im.id, im.q, im.t - im.R @ np.array([0, 1.0, 0]), im.camera_id, im.name, im.xy, im.pid)
        cm.write_model(cm.Model(m.cameras, ims, m.points, m.frames, m.rigs_bytes), Path(arg(cmd, "--output_path")))
    fake.handlers["bundle_adjuster"] = ba
    assert Register().run(ctx).ok
    rv = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))["recover"]
    assert rv["rejected"].get("after_ba") == 1 and rv["recovered"] == 6
    names = {im.name for im in cm.read_model(ctx.paths.colmap / "sparse_recovered" / "0").images.values()}
    assert _name(10) not in names and _name(11) in names


# ---------------------------------------------------------------- settings / finetune record compatibility
def test_config_recover_and_position_defaults_and_checks(tmp_path):
    import pytest
    from indoorgs import config
    c = config.parse({"sections": [{"name": "a", "video": "v.mp4"}]})
    assert c.register.recover_neighbors is True and c.diagnose.exclude_by_position == "auto"
    assert c.train.eval_split is False
    for bad in ({"register": {"recover_max_gap": 1}}, {"register": {"recover_pos_tol_m": 0}},
                {"register": {"recover_neighbors": "yes"}}, {"diagnose": {"exclude_by_position": 1}}, {"diagnose": {"exclude_by_position": "yes"}}):
        with pytest.raises(config.ConfigError):
            config.parse({"sections": [{"name": "a", "video": "v.mp4"}], **bad})


def test_finetune_old_record_without_eval_split_means_true(tmp_path):
    from indoorgs.project import Project
    from indoorgs.stages.finetune import _same_config, fingerprint
    old = {"trainer": "brush", "preset": "default", "iters": 1000, "lr_mean": 1e-6, "lr_scale": 6e-3, "refine": False}
    p_true = Project(make_project(tmp_path / "a", extra_yaml="train: {eval_split: true}\n"))
    p_false = Project(make_project(tmp_path / "b"))
    assert _same_config(old, p_true) and not _same_config(old, p_false)      # old record = old default true
    assert fingerprint(p_false)["eval_split"] is False and _same_config(fingerprint(p_false), p_false)


def test_section_path_fits_auto_end_like_prior(tmp_path):
    """Fix 5c5893e: register (anchored route timing check / retiming) uses the same route as prior (auto end = video
    length)."""
    from indoorgs.project import Project
    from indoorgs.stages.prior import section_path, video_duration
    root = make_project(tmp_path / "p")
    p = Project(root)
    sec, paths = p.sections()[0]
    paths.frames_done.write_text(json.dumps({"version": 1, "fps": 10.0, "count": 30, "total_frames": 525}))
    paths.path_json.write_text(json.dumps({"version": 1, "stroke": [[0, 0], [20, 0]], "anchors": [
        {"t": 0, "s": 0, "auto": True}, {"t": 39.75, "s": 20, "auto": True}]}))
    assert video_duration(paths) == 52.5
    cam, notes = section_path(paths)
    assert max(a.t for a in cam.anchors) == 52.5 and notes
    import indoorgs.stages.register as reg
    src = Path(reg.__file__).read_text(encoding="utf-8")
    assert "schemas.load_path(p.path_json)" not in src          # register uses only section_path
