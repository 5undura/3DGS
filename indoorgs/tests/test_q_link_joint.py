"""link / joint / qa (12-12): SfM-level link + whole-building training + quality gates (stages/link.py, joint.py,
qa.py, colmap/sfm_link.py, trainers/chunksplit.py). Fake COLMAP and Brush: plumbing and geometry, not quality."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from indoorgs import config, plyio
from indoorgs.colmap import model as cm
from indoorgs.colmap import sfm_link
from indoorgs.colmap import runner
from indoorgs.colmap.runner import ToolResult
from indoorgs.project import Project
from indoorgs.stages.base import StageContext, all_stages
from indoorgs.trainers import chunksplit


def yaw_R(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def sim(s=1.0, yaw=0.0, t=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3] = s * yaw_R(yaw)
    M[:3, 3] = t
    return M


def look_R(heading_deg):
    """cam_from_world for a camera looking horizontally along heading (camera z forward, y down)."""
    h = np.radians(heading_deg)
    f = np.array([np.cos(h), np.sin(h), 0.0])
    down = np.array([0, 0, -1.0])
    x = np.cross(down, f)
    return np.stack([x, down, f])


def section_model(centres, headings, n_pts=40) -> cm.Model:
    cams = {1: cm.Camera(1, 1, 64, 48, np.array([50.0, 50.0, 32.0, 24.0]))}
    imgs = {}
    for i, (c, h) in enumerate(zip(centres, headings)):
        R = look_R(h)
        imgs[i + 1] = cm.Image(i + 1, plyio.mat_to_quat(R[None])[0], -R @ np.asarray(c, float), 1,
                               f"f_{i + 1:05d}_{i * 10:06d}.jpg")
    pts = {}
    for k in range(n_pts):                      # every point seen by every image -> covisibility everywhere
        tr = np.array([[i, k] for i in imgs], np.uint32)
        pts[k + 1] = cm.Point3D(k + 1, np.array([k * 0.1, 1.0, 1.0]), np.array([1, 2, 3], np.uint8), 0.5, tr)
    return cm.Model(cams, imgs, pts)


# ------------------------------------------------------------------ pure helpers
def test_fit_sim3_recovers_with_flipped_outliers():
    rng = np.random.default_rng(0)
    M = sim(1.04, 33.0, (2.0, -1.0, 0.1))
    s, R, t = plyio.similarity_parts(M)
    n = 60
    Cs = rng.normal(size=(n, 3)) * 3
    Rs = np.array([look_R(h) for h in rng.uniform(0, 360, n)])
    Cd = s * Cs @ R.T + t
    Rd = np.einsum("nij,jk->nik", Rs, R.T)
    Rd[:12] = np.einsum("nij,jk->nik", Rd[:12], yaw_R(90))     # attached to a repeated door: 90 deg off
    Mf, f = sfm_link.fit_sim3(Rs, Cs, Rd, Cd)
    assert f["inliers"] == n - 12
    assert np.allclose(Mf, M, atol=1e-6)


def test_contacts_order_and_unreached():
    xs = np.linspace(0, 10, 40)
    cams = {"corr": np.c_[xs, np.zeros(40), np.full(40, 1.4)],
            "roomA": np.c_[np.full(20, 5.0), np.linspace(1.0, 4.0, 20), np.full(20, 1.4)],
            "roomB": np.c_[np.full(10, 30.0), np.linspace(20, 22, 10), np.full(10, 1.4)]}
    C = sfm_link.find_contacts(cams, 2.5, doors=[(5.0, 0.5)])
    pairs = {(c["a"], c["b"]) for c in C}
    assert pairs == {("corr", "roomA")}
    assert any(c["kind"] == "door" for c in C)
    ref, order, unreached = sfm_link.link_order(list(cams), C)
    assert ref == "corr" and order[:2] in (["corr", "roomA"],) and unreached == ["roomB"]
    with pytest.raises(ValueError):
        sfm_link.link_order(list(cams), C, ref="nope")


def test_covis_and_time_pairs():
    m = section_model([(i, 0, 1.4) for i in range(6)], [0] * 6, n_pts=35)
    p = sfm_link.covis_pairs(m, None, k=2, min_shared=30)
    assert p and all(a < b for a, b in p)
    assert not sfm_link.covis_pairs(m, None, k=2, min_shared=36)
    t = sfm_link.time_pairs(["f_10.jpg", "f_9.jpg", "f_11.jpg"], 1)
    assert t == {("f_10.jpg", "f_9.jpg"), ("f_10.jpg", "f_11.jpg")}     # natural order 9, 10, 11


def test_chunksplit_contiguous_contact_first():
    rows = [(f"c1_f_{i:05d}_x.jpg", np.array([i * 0.1, 0, 1.4])) for i in range(200)]
    held, recs = chunksplit.pick(rows, [(15.0, 0.0)], frac=0.1, chunks=3)
    assert recs[0]["kind"] == "contact" and recs[0]["contact_dist_min_m"] < 1.0
    assert len(recs) == 3 and 15 <= len(held) <= 24
    idx = sorted(int(h.split("_")[2]) for h in held)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    assert len(runs) == 3 and all(len(r) >= 5 for r in runs)


def test_chunksplit_stays_inside_video():
    rows = [(f"c1_f_{i:05d}_x.jpg", np.array([i, 0, 0])) for i in range(30)] + \
           [(f"c2_f_{i:05d}_x.jpg", np.array([100 + i, 0, 0])) for i in range(30)]
    held, recs = chunksplit.pick(rows, [(29.5, 0.0)], frac=0.2, chunks=2)
    for r in recs:
        assert chunksplit.video_of(r["first"]) == chunksplit.video_of(r["last"])


def test_config_defaults_and_validation():
    cfg = config.parse({"sections": [{"name": "a"}]})
    assert cfg.link.enabled and cfg.joint.enabled and cfg.joint.layout == "link" and cfg.joint.holdout_frac == 0
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a"}], "joint": {"holdout_frac": 0.7}})
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a"}], "joint": {"layout": "plan"}})


def test_stage_order():
    names = [s.name for s in all_stages()]
    assert names[names.index("merge"):] == ["merge", "link", "joint", "qa", "report"]


# ------------------------------------------------------------------ fake project
TRUE_ROOM = sim(1.05, 30.0, (6.0, 1.0, 0.0))     # room section -> building (truth)
START_ROOM = TRUE_ROOM @ sim(1.0, 8.0, (0.4, -0.3, 0))   # merge's start: 8 deg and 0.5 m off
DRIFT = sim(1.0, 4.0, (0.3, 0.2, 0.0))           # fake bundle_adjuster moves the whole model (gauge test)


def make_two_sections(root: Path) -> Project:
    tools = root / "tools"
    tools.mkdir(parents=True)
    (tools / "colmap.bat").write_text("x")
    (tools / "brush.exe").write_text("x")
    (root / "project.yaml").write_text(
        f"tools:\n  colmap: {(tools / 'colmap.bat').as_posix()}\n  brush: {(tools / 'brush.exe').as_posix()}\n"
        "sections:\n  - {name: corr, video: a.mp4}\n  - {name: room, video: b.mp4}\n"
        "link:\n  min_reg: 5\njoint:\n  iters: 10\n  max_splats: 50\n", encoding="utf-8")
    pr = Project(root)
    corr = section_model([(x, 0.0, 1.4) for x in np.linspace(0, 7, 15)], [0] * 15)
    # room cameras in room coords: walk inside the room; in building they come near x~6..7
    room_local = [(0.5 + 0.2 * i, 0.3 * (i % 3), 1.4) for i in range(12)]
    room = section_model(room_local, [90 + 10 * i for i in range(12)])
    for name, m in (("corr", corr), ("room", room)):
        d = pr.section(name).data_clean
        cm.write_model(m, d / "sparse" / "0")
        (d / "images").mkdir(parents=True)
        for im in m.images.values():
            (d / "images" / im.name).write_bytes(b"jpg")
    lay = {"version": 1, "sections": {"corr": {"matrix_4x4": np.eye(4).tolist()},
                                      "room": {"matrix_4x4": START_ROOM.tolist()}}}
    pr.merged.mkdir()
    pr.layout_json.write_text(json.dumps(lay), encoding="utf-8")
    return pr


def fake_colmap(pr: Project, calls: list):
    corr = cm.read_model(pr.section("corr").data_clean / "sparse" / "0")
    room = cm.read_model(pr.section("room").data_clean / "sparse" / "0")
    truth = {}
    for sec, m, M in (("corr", corr, np.eye(4)), ("room", room, TRUE_ROOM)):
        for nm, (R, C) in sfm_link.poses(m, M).items():
            truth[f"{sec}__{nm}"] = (R, C)

    def arg(cmd, k):
        return cmd[cmd.index(k) + 1]

    def db_images(db):
        with closing(sqlite3.connect(db)) as c, c:
            return {n: (i, cid) for i, n, cid in c.execute("SELECT image_id, name, camera_id FROM images")}

    def run(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        op = cmd[1]
        calls.append(op)
        if op == "feature_extractor":
            db, imgs = arg(cmd, "--database_path"), Path(arg(cmd, "--image_path"))
            with closing(sqlite3.connect(db)) as c, c:
                c.execute("CREATE TABLE IF NOT EXISTS cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT, model "
                          "INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
                c.execute("CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT "
                          "UNIQUE, camera_id INTEGER)")
                cid = c.execute("INSERT INTO cameras (model, width, height, params, prior_focal_length) "
                                "VALUES (1, 64, 48, x'', 0)").lastrowid
                for f in sorted(imgs.rglob("*.jpg")):
                    c.execute("INSERT INTO images (name, camera_id) VALUES (?, ?)", (f.relative_to(imgs).as_posix(), cid))
        elif op in ("point_triangulator", "bundle_adjuster"):
            m = cm.read_model(Path(arg(cmd, "--input_path")))
            if op == "bundle_adjuster":
                sfm_link.move_model(m, DRIFT)
            cm.write_model(m, Path(arg(cmd, "--output_path")))
        elif op == "image_registrator":
            m = cm.read_model(Path(arg(cmd, "--input_path")))
            ids = db_images(arg(cmd, "--database_path"))
            have = {im.name for im in m.images.values()}
            for nm, (iid, cid) in ids.items():
                if nm.startswith("room__") and nm not in have:
                    R, C = truth[nm]
                    if cid not in m.cameras:
                        m.cameras[cid] = cm.Camera(cid, 1, 64, 48, np.array([50.0, 50.0, 32.0, 24.0]))
                    m.images[iid] = cm.Image(iid, plyio.mat_to_quat(R[None])[0], -R @ C, cid, nm,
                                             np.zeros((25, 2)), np.zeros(25, np.int64))
            cm.write_model(m, Path(arg(cmd, "--output_path")))
        elif op == "model_analyzer":
            return ToolResult(0, ["Mean reprojection error: 0.91px"])
        return ToolResult(0, [])
    return run


def test_link_stage_recovers_room_placement(tmp_path, monkeypatch):
    from indoorgs.stages.link import Link
    pr = make_two_sections(tmp_path / "p")
    calls = []
    monkeypatch.setattr("indoorgs.colmap.runner.run", fake_colmap(pr, calls))
    st = Link()
    ctx = StageContext(pr, None, None, lambda m: None)
    assert st.applies(ctx) and not st.is_done(ctx)
    res = st.run(ctx)
    assert res.ok, res.message
    rep = json.loads(pr.link_json.read_text())
    assert rep["ref"] == "corr"
    Mr = np.array(rep["sections"]["room"]["matrix_4x4"])
    assert np.allclose(Mr, TRUE_ROOM, atol=1e-5)            # start error and BA drift both removed
    assert abs(rep["sections"]["room"]["vs_start"]["yaw_deg"] + 8.0) < 1e-3
    J = cm.read_model(pr.link_model)
    assert len(J.images) == 27 and all("__" in im.name for im in J.images.values())
    corr = cm.read_model(pr.section("corr").data_clean / "sparse" / "0")
    Pc = sfm_link.poses(corr)
    for im in J.images.values():                            # gauge: corridor back at its start placement
        if im.name.startswith("corr__"):
            assert np.allclose(im.center, Pc[im.name.split("__", 1)[1]][1], atol=1e-6)
    assert calls.count("bundle_adjuster") == 2 and "matches_importer" in calls
    assert st.is_done(ctx)
    # resumable: a second run reuses every step (no new COLMAP calls before the analyzer)
    pr.link_json.unlink()
    calls.clear()
    assert st.run(ctx).ok
    assert "feature_extractor" not in calls and "bundle_adjuster" not in calls


def test_joint_stage_moves_parts_and_trains(tmp_path, monkeypatch):
    from indoorgs.stages import joint as jmod
    from indoorgs.stages.link import Link
    pr = make_two_sections(tmp_path / "p")
    monkeypatch.setattr("indoorgs.colmap.runner.run", fake_colmap(pr, []))
    assert Link().run(StageContext(pr, None, None, lambda m: None)).ok
    # merge's parts: one splat per section at a known section-local point, placed by the START layout
    parts = pr.merged / "parts"
    parts.mkdir()
    local = {"corr": np.array([1.0, 0.5, 1.0]), "room": np.array([0.5, 0.5, 1.0])}
    starts = {"corr": np.eye(4), "room": START_ROOM}
    for n, p in local.items():
        ply = plyio.make(1, plyio.brush_names(2))
        q = starts[n][:3, :3] @ p + starts[n][:3, 3]
        ply.data["x"], ply.data["y"], ply.data["z"] = q
        ply.data["rot_0"] = 1.0
        ply.data["opacity"] = 40.0 if n == "room" else 1.0          # saturated logit -> clamped
        plyio.write(parts / f"{n}.ply", ply)

    brush_cmds = []

    def brush(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        brush_cmds.append(cmd)
        out = Path(cmd[cmd.index("--export-path") + 1])
        init = plyio.read(Path(cmd[1]) / "init.ply")
        plyio.write(out / f"export_{cmd[cmd.index('--total-steps') + 1]}.ply", init)
        return ToolResult(0, [])
    monkeypatch.setattr("indoorgs.colmap.runner.run", brush)
    monkeypatch.setattr(jmod.REGISTRY["brush"], "detect",
                        lambda exe: type("I", (), {"found": True, "message": "", "missing_options": []})())
    st = jmod.Joint()
    ctx = StageContext(pr, None, None, lambda m: None)
    res = st.run(ctx)
    assert res.ok, res.message
    out = plyio.read(pr.joint_ply)
    P = out.xyz
    want_room = TRUE_ROOM[:3, :3] @ local["room"] + TRUE_ROOM[:3, 3]
    assert np.allclose(P[0], local["corr"], atol=1e-5) and np.allclose(P[1], want_room, atol=1e-4)
    assert out.data["opacity"][1] == pytest.approx(15.0)
    rec = json.loads((pr.joint / "joint.json").read_text())
    assert rec["layout"] == "link" and rec["init"]["clamped_opacity"] == 1 and rec["images"] == 27
    cmd = brush_cmds[-1]
    assert cmd[cmd.index("--max-splats") + 1] == "50"
    imgs = sorted(p.name for p in (pr.joint / "data" / "images").iterdir())
    assert len(imgs) == 27 and imgs[0].startswith("corr__")
    hdr = (pr.joint / "data" / "init.ply").read_bytes()[:200]
    assert b"comment Exported from Brush" in hdr
    assert st.is_done(ctx)


def test_qa_gates(tmp_path):
    from indoorgs.stages.qa import Qa, ply_health
    pr = make_two_sections(tmp_path / "p")
    ply = plyio.make(10, plyio.brush_names(2))
    ply.data["opacity"] = -2.0
    ply.data["x"][3] = np.nan
    pr.joint.mkdir()
    plyio.write(pr.joint_ply, ply)
    H = ply_health(pr.joint_ply)
    assert H["nan_rows"] == 1 and H["translucent_ratio"] == 1.0
    res = Qa().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok
    q = json.loads(pr.qa_json.read_text())
    assert q["gates"]["health"] is False and q["gates"]["translucent"] is False and q["ok"] is False


def test_joint_holdout_run_first(tmp_path, monkeypatch):
    from indoorgs.stages import joint as jmod
    pr = make_two_sections(tmp_path / "p")
    y = (pr.root / "project.yaml").read_text().replace("joint:\n", "joint:\n  holdout_frac: 0.2\n  init: points\n")
    (pr.root / "project.yaml").write_text(y)
    pr = Project(pr.root)
    cmds = []

    def brush(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        cmds.append(cmd)
        out = Path(cmd[cmd.index("--export-path") + 1])
        plyio.write(out / f"export_{cmd[cmd.index('--total-steps') + 1]}.ply", plyio.make(3, plyio.brush_names(2)))
        return ToolResult(0, [])
    monkeypatch.setattr("indoorgs.colmap.runner.run", brush)
    monkeypatch.setattr(jmod.REGISTRY["brush"], "detect",
                        lambda exe: type("I", (), {"found": True, "message": "", "missing_options": []})())
    res = jmod.Joint().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok, res.message
    rec = json.loads((pr.joint / "joint.json").read_text())
    assert rec["layout"] == "merge"                  # no link result -> merge's placement
    assert len(cmds) == 2 and "--eval-split-every" in cmds[0] and "--eval-split-every" not in cmds[1]
    ho = json.loads((pr.joint / "holdout.json").read_text())
    assert ho["held_out"] >= 4 and {c["section"] for c in ho["chunks"]} == {"corr", "room"}
    names = sorted(p.name for p in (pr.joint / "data_holdout" / "images").iterdir())
    assert len(names) == 27


# ------------------------------------------------------------------ 12-13 fixes from the first real run (final_v3 copy)
def test_plan_door_only_between_its_sides():
    cams = {"corr": np.c_[np.linspace(0, 10, 40), np.zeros(40), np.full(40, 1.4)],
            "r3": np.c_[np.full(20, 3.0), np.linspace(1, 3, 20), np.full(20, 1.4)],
            "r4": np.c_[np.full(20, 7.0), np.linspace(1, 3, 20), np.full(20, 1.4)]}
    door = {"xy": (3.0, 0.5), "sides": [["corr"], ["r3"]]}
    C = sfm_link.find_contacts(cams, 0.5, doors=[door])          # contact_m small: only the door counts
    assert {(c["a"], c["b"]) for c in C if c["kind"] == "door"} == {("corr", "r3")}


def test_judge_fit_rejects_clustered_or_rescaled():
    o = sfm_link.LinkOpts(min_reg=5)
    good = {"n": 100, "inliers": 80, "spread_m": 1.2}
    assert sfm_link.judge_fit(good, np.eye(4), np.eye(4), o) is None
    assert "spread" in sfm_link.judge_fit({**good, "spread_m": 0.14}, np.eye(4), np.eye(4), o)
    assert "scale" in sfm_link.judge_fit(good, sim(0.607), np.eye(4), o)
    assert "inliers" in sfm_link.judge_fit({**good, "inliers": 17, "n": 100}, np.eye(4), np.eye(4), o)


def test_link_retries_broad_when_contact_alignment_is_clustered(tmp_path, monkeypatch):
    from indoorgs.stages.link import Link
    pr = make_two_sections(tmp_path / "p")
    calls = []
    base = fake_colmap(pr, calls)

    def run(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        r = base(cmd, log_file)
        if cmd[1] == "image_registrator" and "align_room_contacts" in cmd[cmd.index("--output_path") + 1]:
            out = Path(cmd[cmd.index("--output_path") + 1])
            m = cm.read_model(out)               # keep only 4 room images next to each other (room3 on 5th copy)
            room = sorted((i for i, im in m.images.items() if im.name.startswith("room__")))
            for i in room[4:]:
                del m.images[i]
            cm.write_model(m, out)
        return r
    monkeypatch.setattr("indoorgs.colmap.runner.run", run)
    assert Link().run(StageContext(pr, None, None, lambda m: None)).ok
    IA = json.loads((pr.link / "init_align.json").read_text())["room"]
    assert [a["tag"] for a in IA["attempts"]] == ["contacts", "broad"] and IA["used"] == "broad"
    assert "inliers" in IA["attempts"][0]["rejected"] or "spread" in IA["attempts"][0]["rejected"]
    rep = json.loads(pr.link_json.read_text())
    assert np.allclose(np.array(rep["sections"]["room"]["matrix_4x4"]), TRUE_ROOM, atol=1e-5)
    assert not list(pr.link.glob("align_room_*"))           # per-round models removed (keep_work false)
    assert not (pr.link / "full" / "tri1").exists() and (pr.link / "full" / "ba2").exists()


def test_link_warnings_vs_notes():
    from indoorgs.stages.link import warnings_for
    lc = config.parse({"sections": [{"name": "a"}]}).link
    rep = {"sections": {"c": {"vs_start": {"dxy": [0, 0], "yaw_deg": 0, "scale": 1}},
                        "r4": {"vs_start": {"dxy": [0, 0], "yaw_deg": 0, "scale": 1}},
                        "r5": {"vs_start": {"dxy": [0, 0], "yaw_deg": 0, "scale": 1}}},
           "contacts": [{"a": "c", "b": "r4", "xy": [0, 0], "tracks": 9000},
                        {"a": "r4", "b": "r5", "xy": [1, 0], "tracks": 1},
                        {"a": "c", "b": "r5", "xy": [2, 0], "tracks": 7000}]}
    w, n = warnings_for(rep, lc)
    assert w == [] and len(n) == 1
    rep["contacts"][2]["tracks"] = 3
    w, n = warnings_for(rep, lc)
    assert len(w) == 1 and w[0].startswith("r5")


def test_cap_count_keeps_most_opaque(tmp_path):
    from indoorgs.stages.joint import cap_count
    ply = plyio.make(10, plyio.brush_names(2))
    ply.data["opacity"] = np.arange(10, dtype=np.float32)
    ply.data["x"] = np.arange(10, dtype=np.float32)
    f = tmp_path / "a.ply"
    plyio.write(f, ply)
    assert cap_count(f, 4) == 6
    out = plyio.read(f)
    assert sorted(out.data["x"].tolist()) == [6, 7, 8, 9]
    assert cap_count(f, 4) == 0


def test_joint_without_parts_uses_section_plys(tmp_path, monkeypatch):
    from indoorgs.stages import joint as jmod
    pr = make_two_sections(tmp_path / "p")
    lay = json.loads(pr.layout_json.read_text())
    local = {"corr": np.array([1.0, 0.5, 1.0]), "room": np.array([0.5, 0.5, 1.0])}
    for n, p in local.items():
        ply = plyio.make(1, plyio.brush_names(2))
        ply.data["x"], ply.data["y"], ply.data["z"] = p
        ply.data["rot_0"] = 1.0
        f = pr.root / f"{n}_splat.ply"
        plyio.write(f, ply)
        lay["sections"][n]["ply"] = str(f)
    pr.layout_json.write_text(json.dumps(lay))
    monkeypatch.setattr("indoorgs.colmap.runner.run", lambda cmd, log_file=None, **kw: ToolResult(0, []))

    def brush(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        out = Path(cmd[cmd.index("--export-path") + 1])
        plyio.write(out / f"export_{cmd[cmd.index('--total-steps') + 1]}.ply", plyio.read(Path(cmd[1]) / "init.ply"))
        return ToolResult(0, [])
    monkeypatch.setattr("indoorgs.colmap.runner.run", brush)
    monkeypatch.setattr(jmod.REGISTRY["brush"], "detect",
                        lambda exe: type("I", (), {"found": True, "message": "", "missing_options": []})())
    res = jmod.Joint().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok, res.message
    rec = json.loads((pr.joint / "joint.json").read_text())
    assert rec["layout"] == "merge" and rec["init"]["source"]["room"].startswith("section_ply")
    P = plyio.read(pr.joint_ply).xyz                       # placed by merge's matrix (no link run here)
    assert np.allclose(P[1], START_ROOM[:3, :3] @ local["room"] + START_ROOM[:3, 3], atol=1e-5)


def test_door_sides_from_plan_rooms(tmp_path):
    from indoorgs.stages.link import door_sides
    pr = make_two_sections(tmp_path / "p")
    corr = cm.read_model(pr.section("corr").data_clean / "sparse" / "0")
    room = cm.read_model(pr.section("room").data_clean / "sparse" / "0")
    Pr = np.array([c for _, c in sfm_link.poses(room, START_ROOM).values()])
    lo, hi = Pr[:, :2].min(0) - 0.2, Pr[:, :2].max(0) + 0.2
    plan = {"version": 1, "units": "m", "rooms": [
        {"id": "hall", "box": {"center": [3.5, 0.0], "size": [7.6, 0.6]}},
        {"id": "rm", "floor": [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]},
        {"id": "empty", "box": {"center": [50, 50], "size": [2, 2]}}],
        "doors": [{"id": "d1", "rooms": ["hall", "rm"], "center": [6.0, 0.3], "width": 0.9},
                  {"id": "d2", "rooms": ["hall", "empty"], "center": [3.0, 0.3], "width": 0.9}]}
    pr.plan_json.parent.mkdir(parents=True)
    pr.plan_json.write_text(json.dumps(plan))
    secs = [sfm_link.SectionInput("corr", pr.section("corr").data_clean, np.eye(4), corr),
            sfm_link.SectionInput("room", pr.section("room").data_clean, START_ROOM, room)]
    d = door_sides(pr, {"sections": {}}, secs)
    assert [x["id"] for x in d] == ["d1"] and d[0]["sides"] == [["corr"], ["room"]]


def test_joint_fallback_when_layout_ply_missing(tmp_path, monkeypatch):
    """layout.json "ply" points elsewhere (copied project) -> the section's own training result."""
    from indoorgs.stages import joint as jmod
    pr = make_two_sections(tmp_path / "p")
    lay = json.loads(pr.layout_json.read_text())
    for n in ("corr", "room"):
        lay["sections"][n]["ply"] = str(tmp_path / "gone" / f"{n}.ply")
        ply = plyio.make(2, plyio.brush_names(2))
        ply.data["rot_0"] = 1.0
        plyio.write(pr.section(n).train_run("brush", "default") / "splat.ply", ply)
    pr.layout_json.write_text(json.dumps(lay))

    def brush(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        out = Path(cmd[cmd.index("--export-path") + 1])
        plyio.write(out / f"export_{cmd[cmd.index('--total-steps') + 1]}.ply", plyio.read(Path(cmd[1]) / "init.ply"))
        return ToolResult(0, [])
    monkeypatch.setattr("indoorgs.colmap.runner.run", brush)
    monkeypatch.setattr(jmod.REGISTRY["brush"], "detect",
                        lambda exe: type("I", (), {"found": True, "message": "", "missing_options": []})())
    res = jmod.Joint().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok, res.message
    assert plyio.read_header(pr.joint_ply).count == 4


def test_joint_fallback_cut_at_merge_bounds(tmp_path):
    """No merged/parts: section PLYs are cut at merge.split_bounds like merge does (final_v3 run 5: unsplit
    init -> door fog +59%)."""
    from indoorgs.stages import joint as jmod
    pr = make_two_sections(tmp_path / "p")
    (pr.root / "b.json").write_text(json.dumps({"hub": "corr", "sections": {"room": {"rect": [5, 10, 0, 5]}}}))
    y = (pr.root / "project.yaml").read_text(encoding="utf-8")
    (pr.root / "project.yaml").write_text(y + "merge:\n  split_bounds: b.json\n", encoding="utf-8")
    pr = Project(pr.root)
    lay = json.loads(pr.layout_json.read_text())
    pts = {"corr": [(1, 1), (2, 1), (6, 1), (7, 2)], "room": [(6, 1), (7, 1), (1, 1)]}
    for n, xy in pts.items():
        ply = plyio.make(len(xy), plyio.brush_names(2))
        ply.data["rot_0"] = 1.0
        ply.data["x"] = [p[0] for p in xy]
        ply.data["y"] = [p[1] for p in xy]
        ply.data["z"] = 1.0
        f = tmp_path / f"{n}.ply"
        plyio.write(f, ply)
        lay["sections"][n]["ply"] = str(f)
        lay["sections"][n]["matrix_4x4"] = np.eye(4).tolist()
    pr.layout_json.write_text(json.dumps(lay))
    eye = {n: np.eye(4) for n in pts}
    rec = jmod.build_init(pr, eye, eye, tmp_path / "init.ply", 15.0, 100)
    assert rec["count"] == 4 and rec["parts"] == {"corr": 2, "room": 2}
    assert set(rec["source"].values()) == {"section_ply (cut at merge bounds)"}
    xs = sorted(plyio.read_xyz(tmp_path / "init.ply")[:, 0].tolist())
    assert xs == [1, 2, 6, 7]


def test_joint_fallback_no_bounds_keeps_whole(tmp_path):
    from indoorgs.stages import joint as jmod
    pr = make_two_sections(tmp_path / "p")
    assert jmod.bounds_keep(pr, "room", tmp_path / "x.ply", np.eye(4)) is None


def test_joint_budget_from_gpu_caps_init(tmp_path, monkeypatch):
    """joint.max_splats unset: the GPU budget sets both the cap and the initial count (small GPUs do not crash)."""
    from indoorgs import gpu
    from indoorgs.stages import joint as jmod
    from indoorgs.stages.link import Link
    pr = make_two_sections(tmp_path / "p")
    pr.cfg.joint.max_splats = None
    monkeypatch.setattr("indoorgs.colmap.runner.run", fake_colmap(pr, []))
    assert Link().run(StageContext(pr, None, None, lambda m: None)).ok
    parts = pr.merged / "parts"
    parts.mkdir()
    for n, op in (("corr", [3.0, -4.0]), ("room", [2.0, 1.0])):
        ply = plyio.make(2, plyio.brush_names(2))
        ply.data["rot_0"] = 1.0
        ply.data["opacity"] = op
        plyio.write(parts / f"{n}.ply", ply)
    cmds = []

    def brush(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        cmds.append(cmd)
        out = Path(cmd[cmd.index("--export-path") + 1])
        plyio.write(out / f"export_{cmd[cmd.index('--total-steps') + 1]}.ply", plyio.read(Path(cmd[1]) / "init.ply"))
        return ToolResult(0, [])
    monkeypatch.setattr("indoorgs.colmap.runner.run", brush)
    monkeypatch.setattr(jmod.REGISTRY["brush"], "detect",
                        lambda exe: type("I", (), {"found": True, "message": "", "missing_options": []})())
    monkeypatch.setattr(gpu, "joint_budget", lambda profile: (3, "8gb"))
    res = jmod.Joint().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok, res.message
    rec = json.loads((pr.joint / "joint.json").read_text())
    assert rec["gpu"] == {"profile": "8gb", "budget": 3, "max_splats": 3, "max_init": 3}
    assert rec["init"]["count"] == 3 and rec["init"]["capped_dropped"] == 1
    assert cmds[-1][cmds[-1].index("--max-splats") + 1] == "3"
    assert sorted(plyio.read(pr.joint_ply).data["opacity"].tolist()) == [1.0, 2.0, 3.0]   # least opaque (-4) dropped


def test_qa_partly_registered_section(tmp_path):
    """P14-1: register.json "registered" below min_registered_frac (or split into models) -> registration gate."""
    from indoorgs.stages.qa import Qa
    pr = make_two_sections(tmp_path / "p")
    ply = plyio.make(10, plyio.brush_names(2))
    ply.data["opacity"] = 3.0
    pr.joint.mkdir()
    plyio.write(pr.joint_ply, ply)
    for name, cov in (("corr", {"images": 95, "frames": 100, "frac": 0.95, "pieces": [95], "split": False}),
                      ("room", {"images": 40, "frames": 100, "frac": 0.4, "pieces": [40, 35], "split": True})):
        c = pr.section(name).colmap
        c.mkdir(parents=True, exist_ok=True)
        (c / "register.json").write_text(json.dumps({"registered": cov}), encoding="utf-8")
    Qa().run(StageContext(pr, None, None, lambda m: None))
    q = json.loads(pr.qa_json.read_text())
    assert q["gates"]["registration"] is False and q["partly_registered"] == ["room"]
    assert any("room: only 40/100" in w for w in q["warnings"])
    (pr.section("room").colmap / "register.json").write_text(
        json.dumps({"registered": {"images": 90, "frames": 100, "frac": 0.9, "pieces": [90], "split": False}}))
    Qa().run(StageContext(pr, None, None, lambda m: None))
    assert "registration" not in json.loads(pr.qa_json.read_text())["gates"]


def test_link_caspar_backend_and_fallback(tmp_path, monkeypatch):
    """link.ba_backend caspar: bundle_adjuster gets --BundleAdjustment.backend CASPAR; a COLMAP built without Caspar
    fails that call -> the same step on Ceres, and Caspar is not tried again. Not part of the result."""
    from indoorgs.stages.link import Link, LINK_SKIP
    for fails in (False, True, "worse"):
        pr = make_two_sections(tmp_path / f"p{fails}")
        y = pr.root / "project.yaml"
        y.write_text(y.read_text(encoding="utf-8").replace("link:\n  min_reg: 5", "link:\n  min_reg: 5\n  ba_backend: caspar"),
                     encoding="utf-8")
        pr = Project(pr.root)
        calls, ba_cmds = [], []
        inner = fake_colmap(pr, calls)

        def run(cmd, log_file=None, **kw):
            cmd = [str(c) for c in cmd]
            if cmd[1] == "bundle_adjuster":
                ba_cmds.append(cmd)
                if fails is True and "CASPAR" in cmd:
                    return ToolResult(1, ["unknown backend CASPAR"])
            if fails == "worse" and cmd[1] == "model_analyzer" and ba_cmds and "CASPAR" in ba_cmds[-1] \
                    and cmd[cmd.index("--path") + 1] == ba_cmds[-1][ba_cmds[-1].index("--output_path") + 1]:
                return ToolResult(0, ["Mean reprojection error: 9.5px"])   # Caspar diverged (exit 0)
            return inner(cmd, log_file=log_file, **kw)
        monkeypatch.setattr("indoorgs.colmap.runner.run", run)
        res = Link().run(StageContext(pr, None, None, lambda m: None))
        assert res.ok, res.message
        rep = json.loads(pr.link_json.read_text())
        assert np.allclose(np.array(rep["sections"]["room"]["matrix_4x4"]), TRUE_ROOM, atol=1e-5)
        with_caspar = ["--BundleAdjustment.backend" in c and "CASPAR" in c for c in ba_cmds]
        if fails:
            assert with_caspar == [True, False, False] and rep["ba_backend"] == ["ceres", "ceres"]
            # resumed after the BA (e.g. a crash in the report): the record of what ran is kept
            pr.link_json.unlink()
            assert Link().run(StageContext(pr, None, None, lambda m: None)).ok
            assert json.loads(pr.link_json.read_text())["ba_backend"] == ["ceres", "ceres"]
        else:
            assert with_caspar == [True, True] and rep["ba_backend"] == ["caspar", "caspar"]
    assert "ba_backend" in LINK_SKIP


def test_link_ba_backend_validated(tmp_path):
    (tmp_path / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\nlink: {ba_backend: cuda}\n", encoding="utf-8")
    with pytest.raises(Exception, match="ba_backend"):
        Project(tmp_path)


def test_link_caspar_skipped_for_unsupported_cameras(tmp_path, monkeypatch):
    """Caspar skips SIMPLE_PINHOLE etc. silently with exit 0 -> never asked for such a model."""
    from indoorgs.stages.link import Link
    pr = make_two_sections(tmp_path / "p")
    for name in ("corr", "room"):
        d = pr.section(name).data_clean / "sparse" / "0"
        m = cm.read_model(d)
        for c in m.cameras.values():
            c.model, c.params = 0, np.array([50.0, 32.0, 24.0])           # SIMPLE_PINHOLE
        cm.write_model(m, d)
    y = pr.root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("link:\n  min_reg: 5", "link:\n  min_reg: 5\n  ba_backend: caspar"),
                 encoding="utf-8")
    pr = Project(pr.root)
    calls, ba_cmds, msgs = [], [], []
    inner = fake_colmap(pr, calls)

    def run(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        if cmd[1] == "bundle_adjuster":
            ba_cmds.append(cmd)
        return inner(cmd, log_file=log_file, **kw)
    monkeypatch.setattr("indoorgs.colmap.runner.run", run)
    assert Link().run(StageContext(pr, None, None, msgs.append)).ok
    assert ba_cmds and not any("CASPAR" in c for c in ba_cmds)
    assert any("SIMPLE_PINHOLE" in m for m in msgs)


def test_link_colmap_cancel_is_not_a_failure(monkeypatch):
    calls = []
    monkeypatch.setattr("indoorgs.colmap.runner.run",
                        lambda cmd, log_file=None, **kw: calls.append(cmd) or ToolResult(-15, [], cancelled=True))
    col = sfm_link.Colmap("colmap", Path("x.log"), lambda m: None)
    from indoorgs.colmap.runner import Cancelled
    with pytest.raises(Cancelled):
        col("bundle_adjuster")


@pytest.mark.parametrize("mode", ["ceres_fails", "cancel_in_analyzer", "nan", "noop"])
def test_link_rejected_caspar_result_never_reused(tmp_path, monkeypatch, mode):
    """Review 20: Caspar writes to <step>_caspar and only a checked result becomes ba2. A rejected one (worse,
    unreadable error, no pose moved) followed by a failed or cancelled Ceres run must not be picked up on resume."""
    from indoorgs.stages.link import Link
    pr = make_two_sections(tmp_path / "p")
    y = pr.root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("link:\n  min_reg: 5", "link:\n  min_reg: 5\n  ba_backend: caspar"),
                 encoding="utf-8")
    pr = Project(pr.root)
    calls, ba, st = [], [], {"phase": 1, "cancel": False}
    inner = fake_colmap(pr, calls)

    def out(c):
        return c[c.index("--output_path") + 1]

    def run(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        if st["cancel"]:
            return ToolResult(-15, ["not run: cancelled"], cancelled=True)
        if cmd[1] == "bundle_adjuster":
            ba.append(cmd)
            if mode == "noop" and "CASPAR" in cmd:            # silent skip: model written back unchanged
                m = cm.read_model(Path(cmd[cmd.index("--input_path") + 1]))
                cm.write_model(m, Path(out(cmd)))
                return ToolResult(0, [])
            if st["phase"] == 1 and "CASPAR" not in cmd and out(cmd).endswith("ba2"):
                return ToolResult(1, ["ceres out of memory"])
        if st["phase"] == 1 and cmd[1] == "model_analyzer" and ba and "CASPAR" in ba[-1] \
                and "ba2" in out(ba[-1]) and cmd[cmd.index("--path") + 1] == out(ba[-1]):
            if mode == "cancel_in_analyzer":
                st["cancel"] = True
                return ToolResult(-15, [], cancelled=True)
            if mode in ("nan", "ceres_fails"):
                return ToolResult(0, ["Mean reprojection error: nanpx" if mode == "nan" else "Mean reprojection error: 95.0px"])
        return inner(cmd, log_file=log_file, **kw)
    monkeypatch.setattr("indoorgs.colmap.runner.run", run)
    msgs = []
    try:
        Link().run(StageContext(pr, None, None, msgs.append))
    except runner.Cancelled:
        pass
    full = pr.link / "full"
    assert not (full / "ba2_caspar").exists()
    if mode != "noop":
        assert not (full / "ba2" / "images.bin").exists()
    st["phase"], st["cancel"] = 2, False
    n = len(ba)
    res = Link().run(StageContext(pr, None, None, msgs.append))
    assert res.ok, res.message
    rep = json.loads(pr.link_json.read_text())
    if mode == "noop":
        assert any("no pose changed" in m for m in msgs) and rep["ba_backend"] == ["ceres", "ceres"]
    else:
        assert len(ba) > n and len(rep["ba_backend"]) == 2       # the BA ran again, not reused


def test_analyzer_reproj_reads_only_finite_numbers(monkeypatch, tmp_path):
    from indoorgs.colmap import sfm_link
    col = sfm_link.Colmap("colmap", tmp_path / "log.txt", lambda m: None)
    for text, ok, want in (("Mean reprojection error: 0.91px", True, 0.91), ("Mean reprojection error: 1e-05px", True, 1e-05),
                           ("Mean reprojection error: nanpx", True, None), ("Mean reprojection error: 0.9px", False, None)):
        monkeypatch.setattr("indoorgs.colmap.runner.run", lambda *a, **k: ToolResult(0 if ok else 1, [text]))
        assert col.analyzer_reproj(tmp_path) == want
