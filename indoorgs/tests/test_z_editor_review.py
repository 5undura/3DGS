"""Floor plan editor review (2026-12-20): captured rooms follow renames / removals, file revisions (two tabs),
an empty plan is moved aside, manual_offset.json keeps its keys and values, plan.json checks (door ids, outlines
without area, room ids), one-sided doors, stale captured rooms block Build early."""
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from indoorgs import schemas
from indoorgs.gui import plan_import, server, workspace
from indoorgs.project import Project

server.LOCAL_HOSTS.add("testserver")
DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"
STATIC = Path(__file__).resolve().parents[1] / "src" / "indoorgs" / "gui" / "static"
REV = server.REV_HEADER


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "demo"
    shutil.copytree(DEMO, r)
    return r


def _plan(root: Path) -> dict:
    return json.loads((root / "floorplan" / "plan.json").read_text(encoding="utf-8"))


def _scope(root: Path, sec: str, rooms=None):
    f = root / "sections" / sec / "scope.json"
    if rooms is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"version": 1, "rooms": rooms}), encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))["rooms"]


# ---------------- 1: captured rooms follow the plan ----------------
def test_rename_moves_captured_room(root):
    c = TestClient(server.create_app(root))
    _scope(root, "room_r101", ["r101"])
    d = _plan(root)
    d["rooms"][1]["id"] = "lab"
    for dr in d["doors"]:
        dr["rooms"] = ["corridor1", "lab"]
    r = c.put("/api/plan", json=d | {"_renames": {"r101": "lab"}})
    assert r.status_code == 200, r.text
    assert _scope(root, "room_r101") == ["lab"]
    assert r.json()["renamed"] == {"r101": "lab"} and r.json()["scope"][0]["section"] == "room_r101"
    assert "_renames" not in _plan(root)                       # the hint is not stored in plan.json


def test_rename_without_hint_matches_same_outline(root):
    c = TestClient(server.create_app(root))
    _scope(root, "room_r101", ["r101", "corridor1"])
    d = _plan(root)
    d["rooms"][1]["id"] = "lab"
    for dr in d["doors"]:
        dr["rooms"] = ["corridor1", "lab"]
    assert c.put("/api/plan", json=d).status_code == 200
    assert _scope(root, "room_r101") == ["lab", "corridor1"]


def test_removed_room_is_dropped_and_reported(root):
    c = TestClient(server.create_app(root))
    _scope(root, "room_r101", ["r101"])
    _scope(root, "corridor1", ["corridor1", "r101"])
    d = _plan(root)
    d["rooms"] = d["rooms"][:1]
    d["doors"] = []
    r = c.put("/api/plan", json=d)
    assert r.status_code == 200
    assert _scope(root, "room_r101") == [] and _scope(root, "corridor1") == ["corridor1"]
    by = {x["section"]: x for x in r.json()["scope"]}
    assert by["room_r101"]["removed"] == ["r101"] and by["room_r101"]["now_auto"]
    assert by["corridor1"]["removed"] == ["r101"] and not by["corridor1"]["now_auto"]
    # scope.resolve no longer stops on it
    from indoorgs import scope
    p = Project(root)
    plan = schemas.load_plan(p.plan_json)
    for s, sp in p.sections():
        scope.resolve(plan, s, sp)


def test_replace_plan_drops_old_rooms(root):
    """The importer's Replace: new ids, new outlines -> captured rooms of the old plan are dropped."""
    c = TestClient(server.create_app(root))
    _scope(root, "room_r101", ["r101"])
    d = {"version": 1, "units": "m", "rooms": [{"id": "room1", "box": {"center": [50, 50], "size": [3, 3]}}], "doors": []}
    assert c.put("/api/plan", json=d).status_code == 200
    assert _scope(root, "room_r101") == []


def test_yaml_rooms_are_reported_not_written(root):
    y = (root / "project.yaml").read_text(encoding="utf-8").replace(
        "  - name: room_r101\n    video: D:/capture/5.MP4", "  - name: room_r101\n    video: D:/capture/5.MP4\n    rooms: [r101]")
    (root / "project.yaml").write_text(y, encoding="utf-8")
    c = TestClient(server.create_app(root))
    d = _plan(root)
    d["rooms"] = d["rooms"][:1]
    d["doors"] = []
    r = c.put("/api/plan", json=d)
    assert r.status_code == 200
    x = next(x for x in r.json()["scope"] if x["section"] == "room_r101")
    assert x["yaml"] and x["removed"] == ["r101"]
    assert not (root / "sections" / "room_r101" / "scope.json").exists()
    # ... and Build says so before it starts
    assert "not in the floor plan" in server.run_blockers(Project(root), None, None)


def test_run_blockers_stale_scope(root):
    p = Project(root)
    assert "captured rooms" not in server.run_blockers(p, None, None)
    _scope(root, "room_r101", ["gone"])
    why = server.run_blockers(p, None, None)
    assert "room_r101" in why and "not in the floor plan" in why and "Back to auto" in why
    assert "room_r101" not in server.run_blockers(p, "corridor1", None)     # another section's build is not held
    _scope(root, "room_r101", ["gone", "r101"])                             # one room left: resolve warns only
    assert "not in the floor plan" not in server.run_blockers(p, None, None)


# ---------------- 2: revisions (two tabs) ----------------
def test_plan_revision_conflict(root):
    c = TestClient(server.create_app(root))
    g = c.get("/api/plan")
    rev = g.headers[REV]
    assert rev == server.file_rev(root / "floorplan" / "plan.json")
    d = g.json()
    r = c.put("/api/plan", json=d, headers={REV: rev})                      # tab A saves
    assert r.status_code == 200 and r.json()["rev"]
    d2 = dict(d, rooms=[dict(d["rooms"][0], name="moved")] + d["rooms"][1:])
    r2 = c.put("/api/plan", json=d2, headers={REV: rev})                    # tab B still holds the old revision
    if r.json()["rev"] == rev:                                              # same bytes: no conflict to see yet
        r2 = c.put("/api/plan", json=d2, headers={REV: "0" * 16})
    assert r2.status_code == 409 and "changed elsewhere" in r2.json()["detail"]
    assert r2.headers[server.CONFLICT_HEADER] == "1" and r2.headers[REV] == r.json()["rev"]
    assert _plan(root)["rooms"][0].get("name") != "moved"
    assert c.put("/api/plan", json=d2, headers={REV: r.json()["rev"]}).status_code == 200
    assert c.put("/api/plan", json=d).status_code == 200                    # no revision sent: scripts still work


def test_path_revision_conflict(root):
    c = TestClient(server.create_app(root))
    g = c.get("/api/sections/room_r101/path")
    rev = g.headers[REV]
    body = g.json()
    assert c.put("/api/sections/room_r101/path", json=body, headers={REV: "stale"}).status_code == 409
    assert c.put("/api/sections/room_r101/path", json=body, headers={REV: rev}).status_code == 200
    # a section without a route: 'none' until the first save
    assert c.put("/api/sections/corridor1/path", json=body, headers={REV: "none"}).status_code == 200
    assert c.put("/api/sections/corridor1/path", json=body, headers={REV: "none"}).status_code == 409


def test_missing_plan_answers_none_revision(tmp_path):
    workspace.new_project(tmp_path / "p")
    c = TestClient(server.create_app(tmp_path / "p"))
    r = c.get("/api/plan")
    assert r.status_code == 404 and r.headers[REV] == "none"


# ---------------- 4: empty plan ----------------
def test_clear_plan_moves_it_aside(root):
    c = TestClient(server.create_app(root))
    _scope(root, "room_r101", ["r101"])
    old = (root / "floorplan" / "plan.json").read_bytes()
    rev = c.get("/api/plan").headers[REV]
    assert c.post("/api/plan/clear", headers={REV: "stale"}).status_code == 409
    r = c.post("/api/plan/clear", headers={REV: rev})
    assert r.status_code == 200 and r.json()["moved_to"] == "floorplan/plan_skip.json"
    assert not (root / "floorplan" / "plan.json").exists()
    assert (root / "floorplan" / "plan_skip.json").read_bytes() == old          # kept, not deleted
    assert _scope(root, "room_r101") == []
    assert c.get("/api/project").json()["has_space"] is False
    # a second empty plan does not overwrite the first one kept
    (root / "floorplan" / "plan.json").write_bytes(old)
    r = c.post("/api/plan/clear", headers={REV: server.file_rev(root / "floorplan" / "plan.json")})
    assert r.json()["moved_to"] == "floorplan/plan_skip_2.json"
    assert (root / "floorplan" / "plan_skip.json").exists()
    assert c.post("/api/plan/clear", headers={REV: "none"}).json()["moved_to"] is None   # nothing left to move


def test_clear_plan_refused_while_running(root, monkeypatch):
    app = server.create_app(root)
    monkeypatch.setattr(app.state.runner, "busy", lambda: True)
    assert TestClient(app).post("/api/plan/clear").status_code == 409
    assert (root / "floorplan" / "plan.json").exists()


def test_run_state_says_busy(root):
    j = TestClient(server.create_app(root)).get("/api/run/state").json()
    assert j["busy"] is False


# ---------------- 5: manual_offset.json ----------------
def test_offset_keeps_keys_and_values(root):
    sp = Project(root).section("room_r101")
    f = sp.root / workspace.OFFSET_FILE
    f.write_text(json.dumps({"version": 1, "dx": 0.37, "dy": -1.24, "yaw_deg": 2.5, "pivot": [1, 2], "scale": 1.2}))
    m0 = f.stat().st_mtime_ns
    got = workspace.read_offset(sp)
    out = workspace.write_offset(sp, got)                                   # opened and saved without a change
    assert out["changed"] is False and f.stat().st_mtime_ns == m0
    out = workspace.write_offset(sp, dict(got, yaw_deg=3.5))
    d = json.loads(f.read_text())
    assert out["changed"] and d["scale"] == 1.2 and d["dx"] == 0.37 and d["dy"] == -1.24 and d["yaw_deg"] == 3.5
    c = TestClient(server.create_app(root))
    r = c.put("/api/sections/room_r101/offset", json={"dx": 0.123456, "dy": 0, "yaw_deg": 0, "pivot": [1, 2]})
    assert r.json()["dx"] == 0.123 and json.loads(f.read_text())["scale"] == 1.2


# ---------------- 11: plan.json checks ----------------
@pytest.mark.parametrize("mut, msg", [
    (lambda d: d["doors"][1].update(id="r101_s"), "duplicate door id"),
    (lambda d: d["doors"][1].update(id={"a": 1}), "id must be a non-empty string"),
    (lambda d: d["doors"][1].pop("id"), "id must be a non-empty string"),
    (lambda d: d["rooms"][1].update(floor=[[0, 0], [1, 1], [2, 2]]), "no area"),
    (lambda d: d["rooms"][1].update(floor=[[0, 0], [0, 0], [0, 0]]), "no area"),
    (lambda d: d["rooms"][0]["box"].update(size=[0, 0]), "must be positive"),
    (lambda d: d["rooms"][0]["box"].update(size=[-2.4, 30]), "must be positive"),
])
def test_plan_rejects(root, mut, msg):
    d = _plan(root)
    mut(d)
    with pytest.raises(schemas.SchemaError, match=msg):
        schemas.parse_plan(d)
    r = TestClient(server.create_app(root)).put("/api/plan", json=d)
    assert r.status_code == 400 and msg in r.json()["detail"]


def test_bowtie_still_reaches_validate():
    iss = plan_import.validate_plan({"rooms": [{"id": "a", "floor": [[0, 0], [4, 4], [4, 0], [0, 4]]}]})
    assert "self_intersect" in [i["kind"] for i in iss]


def test_room_id_rule(root):
    c = TestClient(server.create_app(root))
    for bad in ["../방 1", "a b", "x/y", "<img>"]:
        d = _plan(root)
        d["rooms"][0]["id"] = bad
        d["doors"] = []
        r = c.put("/api/plan", json=d)
        assert r.status_code == 400 and "letters, digits" in r.json()["detail"], bad
    # an id already in the saved plan stays editable (plans made before the rule)
    d = _plan(root)
    d["rooms"][0]["id"] = "old id"
    d["doors"] = []
    schemas.write_json(root / "floorplan" / "plan.json", d)
    d["rooms"][0]["name"] = "renamed only"
    assert c.put("/api/plan", json=d).status_code == 200


# ---------------- 6: one-sided doors ----------------
def test_one_sided_door_warns(root):
    d = _plan(root)
    d["doors"][0]["rooms"] = ["r101"]                        # on the corridor / r101 wall, joins only r101
    iss = plan_import.validate_plan(d)
    one = [i for i in iss if i["kind"] == "door_one_sided"]
    assert one and one[0]["ids"] == ["r101_s", "corridor1"]
    assert not [i for i in plan_import.validate_plan(_plan(root)) if i["kind"] == "door_one_sided"]


# ---------------- page source (behaviour checked with the reviewer's browser scripts) ----------------
def test_editor_source_fixes():
    js = (STATIC / "editor.js").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "const snapOn = () => true" not in js and "ev?.altKey" in js            # 7: Alt = no snap
    assert "snapshot(secsOf(E.undo.at(-1)))" in js                                 # 3: redo keeps other routes
    assert "/api/plan/clear" in js and "'X-IndoorGS-Rev'" in js                    # 4, 2
    assert "function relinkDoor" in js and "E.nudgeSel" in js                      # 6, 10
    assert "app.editor.runEnded()" in app and "data-obj" in app                    # 8, 10
    assert "#import-bar:not(.hidden)) #demo-bar" in css                            # 9
