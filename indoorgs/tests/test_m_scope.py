"""Section capture scope (scope.json, project.yaml rooms): config reading, walls manual scope, merge overlap crop, GUI API."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from indoorgs import config, plyio, schemas, scope
from indoorgs.project import Project


# ---------------- config ----------------
def test_config_section_rooms_and_merge():
    c = config.parse({"sections": [{"name": "a", "video": "a.mp4", "rooms": ["A", "B"]}, {"name": "b", "video": "b.mp4"}],
                      "merge": {"crop_margin": 0.5}})
    assert c.sections[0].rooms == ["A", "B"] and c.sections[1].rooms == []
    # 12-01: room crop off by default, trajectory split by default
    assert c.merge.crop_to_scope is False and c.merge.crop_margin == 0.5 and c.merge.crop_door == 1.0
    assert c.merge.split == "trajectory" and c.merge.level_floor and c.merge.seam_align and c.merge.door_icp
    assert config.parse({"sections": [{"name": "a", "video": "a"}]}).merge.crop_margin == 0.3
    assert config.parse({"sections": [{"name": "a", "video": "a"}], "merge": {"split": False}}).merge.split == "off"
    for bad in ({"split": "rooms"}, {"split_bias": {"zz": -0.3}}, {"split_bias": {"a": "x"}}, {"seam_align": 1}):
        with pytest.raises(config.ConfigError, match="merge"):
            config.parse({"sections": [{"name": "a", "video": "a"}], "merge": bad})
    for bad in ({"rooms": "A"}, {"rooms": ["A", "A"]}, {"rooms": [1]}):
        with pytest.raises(config.ConfigError, match="rooms"):
            config.parse({"sections": [{"name": "a", "video": "a", **bad}]})
    with pytest.raises(config.ConfigError, match="merge"):
        config.parse({"sections": [{"name": "a", "video": "a"}], "merge": {"crop_margin": -1}})
    with pytest.raises(config.ConfigError, match="unknown setting \"merge.crop\""):
        config.parse({"sections": [{"name": "a", "video": "a"}], "merge": {"crop": True}})


def _proj(root: Path, yaml_secs: str, plan: dict | None) -> Project:
    root.mkdir(parents=True, exist_ok=True)
    (root / "project.yaml").write_text("sections:\n" + yaml_secs, encoding="utf-8")
    if plan is not None:
        schemas.write_json(root / "floorplan" / "plan.json", plan)
    return Project(root)


PLAN2 = {"version": 1, "units": "m",
         "rooms": [{"id": "A", "box": {"center": [-2, 0], "size": [4, 4]}, "floor_z": 0, "ceiling_z": 2.6},
                   {"id": "B", "box": {"center": [2, 0], "size": [4, 4]}, "floor_z": 0, "ceiling_z": 2.6}],
         "doors": [{"id": "AB", "rooms": ["A", "B"], "center": [0, 0], "width": 1.0, "height": 2.1}]}


def test_manual_rooms_sources_and_conflict(tmp_path):
    pr = _proj(tmp_path / "p", "  - {name: a, video: a.mp4, rooms: [A]}\n  - {name: b, video: b.mp4}\n"
                               "  - {name: c, video: c.mp4, rooms: [Z]}\n", PLAN2)
    (sa, pa), (sb, pb), (sc, pc) = pr.sections()
    assert scope.manual_rooms(sa, pa) == (["A"], "project.yaml")
    assert scope.manual_rooms(sb, pb) == ([], None)
    schemas.write_json(pb.scope_json, {"version": 1, "rooms": ["B"]})
    assert scope.manual_rooms(sb, pb) == (["B"], "scope.json")
    schemas.write_json(pa.scope_json, {"version": 1, "rooms": ["A"]})        # same is fine
    assert scope.manual_rooms(sa, pa)[0] == ["A"]
    schemas.write_json(pa.scope_json, {"version": 1, "rooms": ["B"]})        # different -> error
    with pytest.raises(scope.ScopeError, match="capture scope differs"):
        scope.manual_rooms(sa, pa)
    w = pr.warnings()
    assert any("capture scope differs" in x for x in w) and any("'Z'" in x and "not in plan.json" in x for x in w)
    plan = schemas.load_plan(pr.plan_json)
    with pytest.raises(scope.ScopeError, match="no room in plan.json"):
        scope.resolve(plan, sc, pc)


def test_path_rooms(tmp_path):
    plan = schemas.parse_plan(PLAN2)
    f = tmp_path / "path.json"
    schemas.write_json(f, {"version": 1, "stroke": [[-3, 0], [-0.5, 0]], "anchors": [{"t": 0, "s": 0}, {"t": 5, "s": 2}]})
    assert scope.path_rooms(plan, f) == ["A"]
    schemas.write_json(f, {"version": 1, "stroke": [[-3, 0], [3, 0]], "anchors": [{"t": 0, "s": 0}, {"t": 5, "s": 6}]})
    assert scope.path_rooms(plan, f) == ["A", "B"]


# ---------------- walls: manual scope ----------------
def test_walls_uses_manual_scope(tmp_path):
    from test_h_walls_stages import setup
    from indoorgs.stages import walls as walls_stage
    p, ctx, logs = setup(tmp_path, extra="walls: {seed: false}")
    plan = json.loads(p.plan_json.read_text(encoding="utf-8"))
    plan["rooms"].append({"id": "B", "floor": [[6, 0], [10, 0], [10, 3], [6, 3]], "floor_z": 0.0, "ceiling_z": 2.6})
    p.plan_json.write_text(json.dumps(plan), encoding="utf-8")
    st = walls_stage.Walls()
    # auto: only A, which has cameras
    res = st.run(ctx)
    assert res.ok, res.message
    d = schemas.read_json(ctx.paths.planes_json)
    assert d["rooms"] == ["A"] and d["rooms_source"] == "auto" and d["rooms_auto"] == ["A"]
    # manual: only B (+ unknown room Z warned and dropped)
    schemas.write_json(ctx.paths.scope_json, {"version": 1, "rooms": ["B", "Z"]})
    shutil.rmtree(ctx.paths.walls)
    res = st.run(ctx)
    assert res.ok, res.message
    d = schemas.read_json(ctx.paths.planes_json)
    assert d["rooms"] == ["B"] and d["rooms_source"] == "manual" and d["origin"] == "scope.json"
    assert d["rooms_auto"] == ["A"] and d["unknown"] == ["Z"] and d["cameras_inside"] == 0.0
    assert {q["room"] for q in d["plan_planes"]} == {"B"}
    assert any("not in plan.json" in m for m in logs) and any("over half the cameras" in m for m in logs)
    # all rooms unknown -> fail
    schemas.write_json(ctx.paths.scope_json, {"version": 1, "rooms": ["Z"]})
    shutil.rmtree(ctx.paths.walls)
    res = st.run(ctx)
    assert not res.ok and "no room in plan.json" in res.message


# ---------------- merge: overlap crop ----------------
def _splats(P):
    p = plyio.make(len(P), plyio.brush_names(0))
    for i, k in enumerate("xyz"):
        p.data[k] = P[:, i]
    p.data["opacity"] = 4.0
    p.data["rot_0"] = 1
    return p


def _crop_project(tmp_path, extra=""):
    pr = _proj(tmp_path / "p", "  - {name: a, video: a.mp4}\n  - {name: b, video: b.mp4}\n" + extra, PLAN2)
    for n in ("a", "b"):
        schemas.write_json(pr.section(n).colmap / "register.json", {"version": 1, "mapper": "pose_prior_mapper"})
    rng = np.random.default_rng(0)
    # a: room A video that also sees B through the door (x -4..4). b: room B only, 1.6 m outside the door (no ICP)
    Pa = np.c_[rng.uniform(-4, 4, 20000), rng.uniform(-2, 2, 20000), rng.uniform(0, 2.6, 20000)]
    Pb = np.c_[rng.uniform(0, 4, 8000), rng.uniform(-2, 2, 8000), rng.uniform(0, 2.6, 8000)]
    Pb = Pb[np.hypot(Pb[:, 0], Pb[:, 1]) > 1.6]
    for n, P in (("a", Pa), ("b", Pb)):
        plyio.write(pr.section(n).train_run("brush", "default") / "splat.ply", _splats(P))
    return Project(pr.root), Pa, Pb


def _run_merge(pr):
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.merge import Merge
    logs = []
    return Merge().run(StageContext(pr, None, None, logs.append)), logs


def test_merge_crops_to_scope_keeps_door_zone(tmp_path):
    pr, Pa, Pb = _crop_project(tmp_path, "merge: {crop_to_scope: true, split: off}\n")
    pa, pb = pr.section("a"), pr.section("b")
    schemas.write_json(pa.scope_json, {"version": 1, "rooms": ["A"]})                       # a: manual
    pb.walls.mkdir(parents=True)
    schemas.write_json(pb.planes_json, {"version": 1, "rooms": ["B"], "rooms_source": "auto"})  # b: auto (walls record)
    src = pa.train_run("brush", "default") / "splat.ply"
    before = hashlib.sha1(src.read_bytes()).hexdigest()
    res, logs = _run_merge(pr)
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)
    ca, cb = lay["sections"]["a"]["crop"], lay["sections"]["b"]["crop"]
    door = np.hypot(Pa[:, 0], Pa[:, 1]) < 0.5 + 1.0
    exp_a = (Pa[:, 0] < 0.3) | door                                    # A + 0.3 m margin (y inside room) + near door
    assert ca["rooms"] == ["A"] and ca["rooms_source"] == "manual" and ca["doors_kept"] == ["AB"]
    assert ca["kept"] == int(exp_a.sum()) and ca["dropped"] == len(Pa) - int(exp_a.sum()) and ca["dropped"] > 5000
    assert cb["rooms"] == ["B"] and cb["rooms_source"] == "auto" and cb["dropped"] == 0
    assert lay["sections"]["a"]["count"] == ca["kept"]
    assert any("a: dropped" in n and "outside scope" in n for n in lay["notes"])
    out = plyio.read(pr.building_ply)
    assert out.n == ca["kept"] + len(Pb) == lay["count"]
    xa = out.xyz[:ca["kept"]]
    assert not np.any((xa[:, 0] > 0.3) & (np.hypot(xa[:, 0], xa[:, 1]) >= 1.5))   # duplicates inside B removed
    assert np.any((xa[:, 0] > 0.5) & (np.hypot(xa[:, 0], xa[:, 1]) < 1.5))       # near the door kept
    assert hashlib.sha1(src.read_bytes()).hexdigest() == before                 # input PLY unchanged


def test_merge_crop_off_or_no_rooms(tmp_path):
    pr, Pa, Pb = _crop_project(tmp_path)                                  # default: room crop off
    res, _ = _run_merge(pr)
    lay = schemas.read_json(pr.layout_json)
    assert res.ok and plyio.read(pr.building_ply).n == len(Pa) + len(Pb)
    assert "crop" not in lay["sections"]["a"]
    assert any("no split" in n for n in lay["notes"])                   # no registration model (cameras), so no split either
    # even when on, no crop if scope rooms are unknown (no manual scope, no registration model)
    pr2, Pa2, Pb2 = _crop_project(tmp_path / "x", "merge: {crop_to_scope: true}\n")
    res, _ = _run_merge(pr2)
    lay = schemas.read_json(pr2.layout_json)
    assert res.ok and lay["count"] == len(Pa2) + len(Pb2)
    assert lay["sections"]["a"]["crop"]["applied"] is False


def test_merge_files_mask(tmp_path):
    a = _splats(np.arange(30, dtype=float).reshape(10, 3))
    plyio.write(tmp_path / "a.ply", a)
    keep = np.zeros(10, bool); keep[[1, 4]] = True
    res = plyio.merge_files(tmp_path / "o.ply", [(tmp_path / "a.ply", None)], masks=[keep])
    assert res["count"] == 2 and res["parts"] == [2]
    np.testing.assert_array_equal(plyio.read(tmp_path / "o.ply").xyz, a.xyz[[1, 4]])
    np.testing.assert_array_equal(plyio.read_xyz(tmp_path / "a.ply"), a.xyz)
    with pytest.raises(plyio.PlyError):
        plyio.merge_files(tmp_path / "o.ply", [(tmp_path / "a.ply", None)], masks=[keep[:3]])


# ---------------- GUI ----------------
def test_gui_scope_roundtrip(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    root = tmp_path / "demo"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "demo", root)
    c = TestClient(create_app(root))
    g = c.get("/api/sections/corridor1/scope").json()
    assert g["rooms"] == [] and g["source"] == "auto" and g["auto_basis"] is None and g["auto_rooms"] == []
    g = c.get("/api/sections/room_r101/scope").json()                  # with a route, rooms the route passes through
    assert g["auto_basis"] == "path" and g["auto_rooms"]
    r = c.put("/api/sections/corridor1/scope", json={"rooms": ["corridor1", "r101"]})
    assert r.status_code == 200, r.text
    assert schemas.read_json(root / "sections" / "corridor1" / "scope.json")["rooms"] == ["corridor1", "r101"]
    g = c.get("/api/sections/corridor1/scope").json()
    assert g["source"] == "manual" and g["origin"] == "scope.json" and g["rooms"] == ["corridor1", "r101"]
    r = c.put("/api/sections/corridor1/scope", json={"rooms": ["nope"]})
    assert r.status_code == 400 and "nope" in r.json()["detail"]
    assert c.put("/api/sections/corridor1/scope", json={"rooms": "x"}).status_code == 400
    assert c.put("/api/sections/corridor1/scope", json={"rooms": []}).json()["source"] == "auto"
    assert c.get("/api/sections/corridor1/scope").json()["source"] == "auto"
    assert c.get("/api/sections/nope/scope").status_code == 404
    # rooms in project.yaml cannot be changed from the GUI
    y = (root / "project.yaml").read_text(encoding="utf-8").replace(
        "video: D:/capture/5.MP4", "video: D:/capture/5.MP4\n    rooms: [r101]")
    (root / "project.yaml").write_text(y, encoding="utf-8")
    g = c.get("/api/sections/room_r101/scope").json()
    assert g["origin"] == "project.yaml" and g["rooms"] == ["r101"]
    r = c.put("/api/sections/room_r101/scope", json={"rooms": ["corridor1"]})
    assert r.status_code == 400 and "project.yaml" in r.json()["detail"]
