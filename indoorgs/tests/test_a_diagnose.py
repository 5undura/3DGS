import json
import os

import numpy as np
import pytest

from indoorgs.colmap import model as cm
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.diagnose import Diagnose, find_paired_jumps, find_teleports
from a_fixtures import make_model, make_project


def setup(tmp_path, teleport_at=None, start=(0.0, 0.0, 1.4), mapper="mapper"):
    root = make_project(tmp_path / "p")
    p = Project(root)
    sec, paths = p.sections()[0]
    cm.write_model(make_model(30, teleport_at, start), paths.data_model)
    (paths.data / "images").mkdir()
    for f in paths.frames.glob("*.jpg"):
        (paths.data / "images" / f.name).write_bytes(b"jpg")
    paths.colmap.mkdir(parents=True, exist_ok=True)
    (paths.colmap / "register.json").write_text(json.dumps({"version": 1, "mapper": mapper}))
    return p, StageContext(p, sec, paths, lambda m: None)


def test_find_teleports():
    m = make_model(30, teleport_at=12)
    ims = list(m.images.values())
    t = find_teleports([i.name for i in ims], np.array([i.center for i in ims]))
    assert {x["from"] for x in t} | {x["to"] for x in t} >= {ims[12].name}
    assert all(x["speed_x_median"] > 5 for x in t)
    m = make_model(30)
    ims = list(m.images.values())
    assert find_teleports([i.name for i in ims], np.array([i.center for i in ims])) == []


def test_diagnose_excludes_teleport(tmp_path):
    p, ctx = setup(tmp_path, teleport_at=12)
    res = Diagnose().run(ctx)
    assert res.ok, res.message
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    bad = "f_00013_000120.jpg"
    assert bad in d["excluded"] and d["registered"] == 30 and d["total"] == 30
    clean = cm.read_model(ctx.paths.data_clean / "sparse" / "0")
    assert bad not in {i.name for i in clean.images.values()}
    assert len(clean.images) == 30 - len(d["excluded"])
    assert (ctx.paths.data_clean / "images" / bad).exists()          # images linked to the originals
    img = ctx.paths.data_clean / "images"
    # Windows uses a junction (PC check 11-29); Path.is_junction is 3.12+, so on 3.10/3.11 compare the resolved path
    junction = img.is_junction() if hasattr(img, "is_junction") else os.path.realpath(img) != os.path.abspath(img)
    assert img.is_symlink() or junction
    assert len(list(ctx.paths.data.glob("sparse/0/*.bin"))) >= 3       # original untouched
    assert Diagnose().is_done(ctx)


def test_diagnose_photo_input_keeps_jumps(tmp_path):
    """Photo folders have no smooth capture order: a jump between consecutive names is warned, not dropped."""
    p, ctx = setup(tmp_path, teleport_at=12)
    ctx.paths.frames_done.write_text(json.dumps({"version": 1, "source": "images"}), encoding="utf-8")
    assert Diagnose().run(ctx).ok
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    assert "f_00013_000120.jpg" not in d["excluded"]
    assert any("photo input" in w for w in d.get("warnings", []))


def test_diagnose_space_and_prior(tmp_path):
    # room: x 0~2 (only images 0~20 inside), priors put only image 5 3 m away
    p, ctx = setup(tmp_path, mapper="pose_prior_mapper")
    p.plan_json.parent.mkdir(parents=True, exist_ok=True)
    p.plan_json.write_text(json.dumps({"version": 1, "rooms": [
        {"id": "r", "box": {"center": [1.0, 0.0], "size": [2.05, 2.0]}}]}))
    m = cm.read_model(ctx.paths.data_model)
    frames = []
    for im in m.images.values():
        xyz = im.center.tolist()
        if im.id == 6:
            xyz[1] += 3.0
        frames.append({"image": im.name, "xyz": xyz, "sigma": [0.5, 0.5, 0.3]})
    ctx.paths.priors.write_text(json.dumps({"version": 1, "coordinate_system": "CARTESIAN", "frames": frames}))
    assert Diagnose().run(ctx).ok
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    assert d["far_from_prior"] == ["f_00006_000050.jpg"]
    assert len(d["outside_space"]) == 9                                 # images 21~29 with x > 2.025
    pos = set(d["outside_space"]) | set(d["far_from_prior"])
    # 12-03 default: route/floor-plan distance is warning only (not evidence of a wrong image)
    assert not pos & set(d["excluded"]) and d["position_warnings"] == 10 and d["exclude_by_position"] == "auto"
    assert any("10 images far from route/floor plan" in w and "#6" in w for w in d["warnings"])
    clean = cm.read_model(ctx.paths.data_clean / "sparse" / "0")
    assert pos <= {i.name for i in clean.images.values()}
    # old behavior (exclude_by_position: true) -> dropped
    (p.root / "project.yaml").write_text((p.root / "project.yaml").read_text() + "diagnose: {exclude_by_position: true}\n")
    from indoorgs.project import Project
    p2 = Project(p.root)
    sec, paths = p2.sections()[0]
    ctx2 = StageContext(p2, sec, paths, lambda m: None)
    assert Diagnose().run(ctx2).ok
    d = json.loads(ctx2.paths.diagnose.read_text(encoding="utf-8"))
    assert pos <= set(d["excluded"]) and d["excluded_by"]["outside_space"] == 9 and d["excluded_by"]["far_from_prior"] == 1
    # auto (default): dropped if register judged a fold (folded pieces are self-consistent and pass other checks)
    (p.root / "project.yaml").write_text((p.root / "project.yaml").read_text().replace(
        "diagnose: {exclude_by_position: true}", "diagnose: {exclude_by_position: auto}"))
    rj = json.loads((paths.colmap / "register.json").read_text(encoding="utf-8"))
    (paths.colmap / "register.json").write_text(json.dumps({**rj, "folded": True}), encoding="utf-8")
    p3 = Project(p.root)
    ctx3 = StageContext(p3, *p3.sections()[0], lambda m: None)
    assert Diagnose().run(ctx3).ok
    d = json.loads(ctx3.paths.diagnose.read_text(encoding="utf-8"))
    assert pos <= set(d["excluded"]) and d["excluded_position"] is True and d["position_warnings"] == 0
    assert any("dropped 10 images far from route/floor plan" in w for w in d["warnings"])


def test_diagnose_space_ignored_without_prior_mapper(tmp_path):
    p, ctx = setup(tmp_path, start=(100.0, 100.0, 0.0))
    p.plan_json.parent.mkdir(parents=True, exist_ok=True)
    p.plan_json.write_text(json.dumps({"version": 1, "rooms": [
        {"id": "r", "box": {"center": [0.0, 0.0], "size": [2.0, 2.0]}}]}))
    assert Diagnose().run(ctx).ok
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    assert d["outside_space"] == [] and d["excluded"] == []


# ---------------- rotation jumps, low observations, reprojection error (item 4) ----------------
def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _rot2q(R):
    w = np.sqrt(max(1e-12, 1 + np.trace(R))) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def make_seen_model(n=40, rotate=(), rotate_deg=40.0, few_obs=(), noisy=(), turn_deg_per_frame=1.0):
    """Walk along x while slowly yawing (about y); project points on a wall 3 m ahead (camera +z) as observations.
    rotate: images with these indices get only their pose rotated by rotate_deg more (position same, observations from
    the original pose) few_obs: images with these indices get only 10 observations. noisy: 15 px error on these images'
    observations"""
    rng = np.random.default_rng(0)
    cam = cm.Camera(1, 1, 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))
    P = np.stack([rng.uniform(-3, 7, 3000), rng.uniform(-1, 1, 3000), np.full(3000, 3.0)], 1)
    points = {j + 1: cm.Point3D(j + 1, P[j], np.array([200, 200, 200], np.uint8), 0.5, np.zeros((0, 2), np.uint32))
              for j in range(len(P))}
    images, tracks = {}, {j + 1: [] for j in range(len(P))}
    for i in range(n):
        c = np.array([0.1 * i, 0.0, 0.0])
        R = _rot_y(turn_deg_per_frame * i)
        t = -R @ c
        Xc = P @ R.T + t
        uv = np.stack([500 * Xc[:, 0] / Xc[:, 2] + 320, 500 * Xc[:, 1] / Xc[:, 2] + 240], 1)
        vis = np.where((Xc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480))[0]
        vis = vis[:10] if i in few_obs else vis[:300]
        xy = uv[vis].copy()
        if i in noisy:
            xy += rng.normal(0, 15, xy.shape)
        Rp = _rot_y(rotate_deg) @ R if i in rotate else R
        tp = -Rp @ c
        images[i + 1] = cm.Image(i + 1, _rot2q(Rp), tp, 1, f"f_{i + 1:05d}_{i * 6:06d}.jpg", xy, (vis + 1).astype(np.int64))
        for k, j in enumerate(vis):
            tracks[j + 1].append((i + 1, k))
    for j, tr in tracks.items():
        points[j].track = np.array(tr, np.uint32).reshape(-1, 2)
    points = {j: p for j, p in points.items() if len(p.track)}
    for im in images.values():
        im.pid = np.array([p if p in points else -1 for p in im.pid], np.int64)
    return cm.Model({1: cam}, images, points)


def test_find_rotation_jumps_spikes():
    from indoorgs.stages.diagnose import find_rotation_jumps
    m = make_seen_model(rotate=(10, 25))
    ims = list(m.images.values())
    r = find_rotation_jumps([i.name for i in ims], [i.R for i in ims])
    assert {s["image"] for s in r["spikes"]} == {ims[10].name, ims[25].name}
    assert all(s["deg_prev"] > 30 and s["deg_skip"] < 5 for s in r["spikes"])
    assert r["jumps"] == []
    # smooth turning (3° per step, fast turn) is not a jump
    m = make_seen_model(turn_deg_per_frame=3.0)
    ims = list(m.images.values())
    assert find_rotation_jumps([i.name for i in ims], [i.R for i in ims]) == {"spikes": [], "jumps": []}


def test_find_rotation_jumps_step():
    """From image 20 on, all rotated 40° (a piece attached rotated as a whole) -> jump between 19 and 20, both sides"""
    from indoorgs.stages.diagnose import find_rotation_jumps
    m = make_seen_model(rotate=tuple(range(20, 40)))
    ims = sorted(m.images.values(), key=lambda i: i.name)
    r = find_rotation_jumps([i.name for i in ims], [i.R for i in ims])
    assert r["spikes"] == []
    assert [(j["from"], j["to"]) for j in r["jumps"]] == [(ims[19].name, ims[20].name)]


def test_image_quality_flags():
    from indoorgs.stages.diagnose import image_quality, quality_flags
    m = make_seen_model(few_obs=(5,), noisy=(30,))
    q = image_quality(m)
    assert q[m.images[1].name]["reproj_px"] < 1e-6              # exact projection
    f = quality_flags(q)
    assert f["low_obs"] == [m.images[6].name]
    assert f["high_reproj"] == [m.images[31].name]
    assert f["thresholds"]["obs"] == 30


def test_diagnose_excludes_rotation_and_quality(tmp_path):
    p, ctx = setup(tmp_path)
    cm.write_model(make_seen_model(rotate=(10,), few_obs=(5,), noisy=(30,)), ctx.paths.data_model)
    for i in range(40):
        f = ctx.paths.data / "images" / f"f_{i + 1:05d}_{i * 6:06d}.jpg"
        f.write_bytes(b"jpg")
    res = Diagnose().run(ctx)
    assert res.ok, res.message
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    assert [s["image"] for s in d["rotation_jumps"]["spikes"]] == ["f_00011_000060.jpg"]
    assert d["low_observations"] == ["f_00006_000030.jpg"]
    # pose-only rotated images also have large reprojection error (observations from the original pose)
    assert d["high_reproj_error"] == ["f_00011_000060.jpg", "f_00031_000180.jpg"]
    assert d["teleports"] == []
    assert set(d["excluded"]) == {"f_00011_000060.jpg", "f_00006_000030.jpg", "f_00031_000180.jpg"}
    clean = cm.read_model(ctx.paths.data_clean / "sparse" / "0")
    assert len(clean.images) == 37
    assert "rotation jumps 1," in res.message


def test_diagnose_quality_cap(tmp_path):
    """If low observations exceed 15%, warn instead of dropping"""
    p, ctx = setup(tmp_path)
    cm.write_model(make_seen_model(few_obs=tuple(range(0, 40, 3))), ctx.paths.data_model)
    for i in range(40):
        (ctx.paths.data / "images" / f"f_{i + 1:05d}_{i * 6:06d}.jpg").write_bytes(b"jpg")
    assert Diagnose().run(ctx).ok
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    assert len(d["low_observations"]) == 14 and not set(d["low_observations"]) & set(d["excluded"])
    assert any("low 3D observations" in w for w in d["warnings"])


def _walk(n=300, step=0.1, seed=0):
    """Straight corridor walk along x with a little sideways sway; names like extract's f_{k}_{i}."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * step
    C = np.c_[t, 0.05 * np.sin(t) + rng.normal(0, 0.005, n), np.full(n, 1.4) + rng.normal(0, 0.005, n)]
    return [f"f_{i + 1:05d}_{i:06d}.jpg" for i in range(n)], C


def _err(pj, names, C_true):
    """Largest error after removing one common offset (which half counts as right is a choice)."""
    d = np.array([pj["corrected"][n] - c for n, c in zip(names, C_true) if n not in set(pj["unsure"])])
    return float(np.linalg.norm(d - np.median(d, axis=0), axis=1).max())


def test_paired_jumps_block_moved_one_stretch():
    names, C = _walk()
    D = C.copy()
    D[100:200] += [4.6, 0, 0]                          # one block put one look-alike stretch further on
    pj = find_paired_jumps(names, D)
    assert pj["reject"] is None and pj["net"] == 0
    assert [(b["first"], b["last"], b["n"]) for b in pj["blocks"]] == [(names[100], names[199], 100)]
    assert pj["shift"][0] == pytest.approx(4.6, abs=0.05)
    assert _err(pj, names, C) < 0.05


def test_paired_jumps_boundary_images_flip_back_and_forth():
    names, C = _walk(seed=1)
    D = C.copy()
    D[150:] += [-4.4, 0, 0]                            # tail moved (net 1), and images 145..149 flip between the two
    D[[145, 147]] += [-4.4, 0, 0]
    D[148] += [0.0, 2.0, 0]                            # one image thrown sideways (not a multiple of the shift)
    pj = find_paired_jumps(names, D)
    assert pj["reject"] is None
    assert names[148] in pj["unsure"]
    assert _err(pj, names, C) < 0.05


def test_paired_jumps_leaves_real_walks_alone():
    names, C = _walk()
    pj = find_paired_jumps(names, C)
    assert pj["jumps"] == 0 and pj["blocks"] == [] and pj["reject"] == "no paired jumps"
    U = np.r_[C[:150], C[149::-1][:150]]               # walk out and back (U-turn): no jumps
    pj = find_paired_jumps(names, U)
    assert pj["blocks"] == []
    D = C.copy()
    D[200:] += [3.0, 0, 0]                             # one real capture gap: nothing to pair with
    assert find_paired_jumps(names, D)["reject"] == "no paired jumps"


def test_paired_jumps_refuses_jumps_that_are_not_one_vector():
    names, C = _walk()
    D = C.copy()
    D[100:] += [4.6, 0, 0]
    D[220:] += [0, 3.1, 0]                             # second jump another way: no single shift explains both
    pj = find_paired_jumps(names, D)
    assert pj["reject"] and pj["blocks"] == [] and "corrected" not in pj


def test_diagnose_reports_block_one_stretch_off(tmp_path):
    p, ctx = setup(tmp_path)
    m = make_model(90)
    for im in m.images.values():                       # images 31..60 one look-alike stretch further on
        if 30 <= im.id - 1 < 60:
            im.t = im.t - np.array([4.6, 0.0, 0.0])
    cm.write_model(m, ctx.paths.data_model)
    res = Diagnose().run(ctx)
    assert res.ok, res.message
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    pj = d["paired_jumps"]
    assert pj["reject"] is None and [b["n"] for b in pj["blocks"]] == [30] and "corrected" not in pj
    assert any("one repeating stretch off" in w for w in d["warnings"])


def test_paired_jumps_long_frame_gaps_are_not_jumps():
    names, C = _walk()
    fr = np.arange(300) * 10
    fr[100:] += 400                                    # extract skipped stretches twice while walking straight on
    fr[200:] += 400
    names = [f"f_{i + 1:05d}_{f:06d}.jpg" for i, f in enumerate(fr)]
    D = C.copy()
    D[100:] += [4.0, 0, 0]
    D[200:] += [4.0, 0, 0]
    pj = find_paired_jumps(names, D)
    assert pj["jumps"] == 0 and pj["blocks"] == []


def test_paired_jumps_noisy_edge_taken_as_one_cluster():
    names, C = _walk(seed=2)
    D = C.copy()
    D[100:200] += [4.6, 0, 0]
    D[[196, 198]] -= [4.6, 0, 0]                       # images at the far edge flip back, with noisy positions
    D[[197, 199]] += [0.0, 0.9, 0]
    D[196] += [0.8, 0, 0]
    pj = find_paired_jumps(names, D)
    assert pj["reject"] is None
    assert {names[i] for i in (196, 197, 198, 199)} <= set(pj["unsure"])
    assert _err(pj, names, C) < 0.05
