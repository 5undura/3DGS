import json

import numpy as np

from indoorgs.colmap import model as cm
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.diagnose import Diagnose, find_teleports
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
    assert (ctx.paths.data_clean / "images" / bad).exists()          # 사진은 원본 연결
    img = ctx.paths.data_clean / "images"
    assert img.is_symlink() or img.is_junction()                       # Windows 는 정션 (PC 확인 11-29)
    assert len(list(ctx.paths.data.glob("sparse/0/*.bin"))) >= 3       # 원본 그대로
    assert Diagnose().is_done(ctx)


def test_diagnose_space_and_prior(tmp_path):
    # 방: x 0~2 (사진 0~20 만 안에), priors 는 사진 5 만 3m 떨어짐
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
    assert len(d["outside_space"]) == 9                                 # x > 2.025 인 사진 21~29
    pos = set(d["outside_space"]) | set(d["far_from_prior"])
    # 12-03 기본: 동선·도면 거리는 경고만 (사진이 틀린 증거가 아님)
    assert not pos & set(d["excluded"]) and d["position_warnings"] == 10 and d["exclude_by_position"] == "auto"
    assert any("동선·도면에서 먼 사진 10장" in w and "#6" in w for w in d["warnings"])
    clean = cm.read_model(ctx.paths.data_clean / "sparse" / "0")
    assert pos <= {i.name for i in clean.images.values()}
    # 예전 동작 (exclude_by_position: true) -> 뺌
    (p.root / "project.yaml").write_text((p.root / "project.yaml").read_text() + "diagnose: {exclude_by_position: true}\n")
    from indoorgs.project import Project
    p2 = Project(p.root)
    sec, paths = p2.sections()[0]
    ctx2 = StageContext(p2, sec, paths, lambda m: None)
    assert Diagnose().run(ctx2).ok
    d = json.loads(ctx2.paths.diagnose.read_text(encoding="utf-8"))
    assert pos <= set(d["excluded"]) and d["excluded_by"]["outside_space"] == 9 and d["excluded_by"]["far_from_prior"] == 1
    # auto (기본): register 가 접힘으로 판정했으면 뺌 (접힌 조각은 사진끼리 맞아 다른 검사로 안 걸림)
    (p.root / "project.yaml").write_text((p.root / "project.yaml").read_text().replace(
        "diagnose: {exclude_by_position: true}", "diagnose: {exclude_by_position: auto}"))
    rj = json.loads((paths.colmap / "register.json").read_text(encoding="utf-8"))
    (paths.colmap / "register.json").write_text(json.dumps({**rj, "folded": True}), encoding="utf-8")
    p3 = Project(p.root)
    ctx3 = StageContext(p3, *p3.sections()[0], lambda m: None)
    assert Diagnose().run(ctx3).ok
    d = json.loads(ctx3.paths.diagnose.read_text(encoding="utf-8"))
    assert pos <= set(d["excluded"]) and d["excluded_position"] is True and d["position_warnings"] == 0
    assert any("접힘으로 판정해 동선·도면에서 먼 사진 10장을 뺌" in w for w in d["warnings"])


def test_diagnose_space_ignored_without_prior_mapper(tmp_path):
    p, ctx = setup(tmp_path, start=(100.0, 100.0, 0.0))
    p.plan_json.parent.mkdir(parents=True, exist_ok=True)
    p.plan_json.write_text(json.dumps({"version": 1, "rooms": [
        {"id": "r", "box": {"center": [0.0, 0.0], "size": [2.0, 2.0]}}]}))
    assert Diagnose().run(ctx).ok
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    assert d["outside_space"] == [] and d["excluded"] == []


# ---------------- 회전 튐·관측 부족·재투영 오차 (4번) ----------------
def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _rot2q(R):
    w = np.sqrt(max(1e-12, 1 + np.trace(R))) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def make_seen_model(n=40, rotate=(), rotate_deg=40.0, few_obs=(), noisy=(), turn_deg_per_frame=1.0):
    """x 축으로 걸으며 천천히 요(y 축) 회전, 앞(카메라 +z) 3 m 벽의 점을 실제로 투영해 관측으로 둠.
    rotate: 이 번호 사진은 자세만 rotate_deg 더 돌림 (위치는 그대로, 관측은 원래 자세로 찍은 것)
    few_obs: 이 번호 사진은 관측 10개만. noisy: 이 번호 사진의 관측에 15 px 오차"""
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
    # 부드럽게 도는 것(걸음당 3도, 빠른 돌기)은 튐 아님
    m = make_seen_model(turn_deg_per_frame=3.0)
    ims = list(m.images.values())
    assert find_rotation_jumps([i.name for i in ims], [i.R for i in ims]) == {"spikes": [], "jumps": []}


def test_find_rotation_jumps_step():
    """사진 20 부터 모두 40도 돌아감 (조각이 통째로 돌아 붙음) -> 19·20 사이 튐, 양쪽"""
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
    assert q[m.images[1].name]["reproj_px"] < 1e-6              # 정확한 투영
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
    # 자세만 돌린 사진은 재투영 오차도 큼 (관측은 원래 자세로 찍은 것)
    assert d["high_reproj_error"] == ["f_00011_000060.jpg", "f_00031_000180.jpg"]
    assert d["teleports"] == []
    assert set(d["excluded"]) == {"f_00011_000060.jpg", "f_00006_000030.jpg", "f_00031_000180.jpg"}
    clean = cm.read_model(ctx.paths.data_clean / "sparse" / "0")
    assert len(clean.images) == 37
    assert "회전 튐 1곳" in res.message


def test_diagnose_quality_cap(tmp_path):
    """관측 부족이 15% 넘게 나오면 빼지 않고 경고"""
    p, ctx = setup(tmp_path)
    cm.write_model(make_seen_model(few_obs=tuple(range(0, 40, 3))), ctx.paths.data_model)
    for i in range(40):
        (ctx.paths.data / "images" / f"f_{i + 1:05d}_{i * 6:06d}.jpg").write_bytes(b"jpg")
    assert Diagnose().run(ctx).ok
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    assert len(d["low_observations"]) == 14 and not set(d["low_observations"]) & set(d["excluded"])
    assert any("관측 부족" in w for w in d["warnings"])
