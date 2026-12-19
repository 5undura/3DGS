"""GUI review 4 (2026-12-19): /api/status names the project root (a tab notices another tab switched projects),
GET path.json is validated and rebuilt (no stored XSS through hand-edited values)."""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from indoorgs.gui import server, workspace

server.LOCAL_HOSTS.add("testserver")

YAML = """tools: {colmap: null}
sections:
  - name: hall
    video: "videos/hall.mp4"
"""
GOOD = {"version": 1, "camera_height": 1.5, "sigma_xy": 0.4, "sigma_z": 0.3, "stroke": [[0, 0], [4, 0]],
        "anchors": [{"t": 0, "point": [0, 0], "auto": True}, {"t": 9.5, "s": 4}], "extra": "<b>x</b>"}


def _proj(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "project.yaml").write_text(YAML, encoding="utf-8")
    (tmp_path / "sections" / "hall").mkdir(parents=True)
    return tmp_path


def _write_path(root: Path, d) -> None:
    (root / "sections" / "hall" / "path.json").write_text(json.dumps(d), encoding="utf-8")


def test_status_names_root_and_follows_switch(tmp_path):
    a = _proj(tmp_path / "a")
    b = tmp_path / "b"
    workspace.new_project(b)
    c = TestClient(server.create_app(a))
    assert c.get("/api/status").json()["root"] == c.get("/api/project").json()["root"] == str(a.resolve())
    assert c.post("/api/project/switch", json={"path": str(b)}).status_code == 200
    assert c.get("/api/status").json()["root"] == str(b.resolve())


def test_get_path_is_rebuilt_from_parsed_values(tmp_path):
    root = _proj(tmp_path)
    _write_path(root, GOOD)
    j = TestClient(server.create_app(root)).get("/api/sections/hall/path").json()
    assert j == {"version": 1, "camera_height": 1.5, "sigma_xy": 0.4, "sigma_z": 0.3, "stroke": [[0, 0], [4, 0]],
                 "anchors": [{"t": 0, "point": [0, 0], "auto": True}, {"t": 9.5, "s": 4}]}


def test_get_path_refuses_script_in_numbers(tmp_path):
    root = _proj(tmp_path)
    bad = json.loads(json.dumps(GOOD))
    bad["anchors"][1]["t"] = '"><img src=x onerror=alert(1)>'
    _write_path(root, bad)
    r = TestClient(server.create_app(root)).get("/api/sections/hall/path")
    assert r.status_code == 422 and "path.json cannot be read" in r.json()["detail"]


def test_get_path_refuses_nan_and_broken_files(tmp_path):
    root = _proj(tmp_path)
    c = TestClient(server.create_app(root))
    p = root / "sections" / "hall" / "path.json"
    p.write_text(json.dumps(GOOD).replace('"t": 9.5', '"t": NaN'), encoding="utf-8")
    assert c.get("/api/sections/hall/path").status_code == 422
    for text in ("[1, 2]", "{not json", json.dumps({**GOOD, "anchors": [{"t": 1}]}), json.dumps({**GOOD, "version": 7})):
        p.write_text(text, encoding="utf-8")
        assert c.get("/api/sections/hall/path").status_code == 422, text
    p.unlink()
    assert c.get("/api/sections/hall/path").status_code == 404
