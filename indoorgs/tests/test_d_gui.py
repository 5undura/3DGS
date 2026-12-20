import json
import shutil
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from indoorgs import schemas  # noqa: E402
from indoorgs.gui.server import create_app  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"
STATIC = Path(__file__).resolve().parents[1] / "src" / "indoorgs" / "gui" / "static"


@pytest.fixture
def proj(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root)
    # fake video: point room_r101's video path at a file inside the project
    video = root / "v.mp4"
    video.write_bytes(bytes(range(256)) * 4)          # 1024 bytes
    y = (root / "project.yaml").read_text(encoding="utf-8").replace("D:/capture/5.MP4", video.as_posix())
    (root / "project.yaml").write_text(y, encoding="utf-8")
    return root


@pytest.fixture
def client(proj):
    return TestClient(create_app(proj))


def test_index_and_project(client):
    assert "IndoorGS" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    p = client.get("/api/project").json()
    assert [s["name"] for s in p["sections"]] == ["corridor1", "room_r101"]
    assert p["has_space"] and "report" in p["stages"]


def test_gui_token(proj, tmp_path):
    """P18-3: with a token, /api/ needs the cookie set by /?token=... (or the header); "/" without it shows only a note."""
    from indoorgs.gui.server import TOKEN_COOKIE, gui_token
    old = tmp_path / "tok" / "gui_token"
    old.parent.mkdir()
    old.write_text("x" * 43, encoding="utf-8")                                         # an older version's file
    tok = gui_token(old)
    assert tok != gui_token(old) and len(tok) >= 32 and not old.exists()               # new on every launch, not kept
    c = TestClient(create_app(proj, token=tok))
    assert c.get("/api/project").status_code == 401
    r = c.get("/")
    assert r.status_code == 401 and "?token=" in r.text and "app.js" not in r.text
    assert c.get("/?token=wrong").status_code == 401
    r = c.get(f"/?token={tok}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    sc = r.headers["set-cookie"].lower()
    assert "httponly" in sc and "samesite=strict" in sc and "max-age" not in sc and "expires" not in sc
    assert c.get("/api/project").status_code == 200 and "IndoorGS" in c.get("/").text       # cookie from now on
    c2 = TestClient(create_app(proj, token=tok))
    assert c2.get("/api/project", headers={"X-IndoorGS-Token": tok}).status_code == 200
    c2.cookies.set(TOKEN_COOKIE, "x" * 43)
    assert c2.post("/api/run", json={}).status_code == 401
    assert c.post("/api/run", json={}).status_code == 401                     # right cookie but no header from the page
    assert f'content="{tok}"' in c.get("/").text                               # the page's script reads it from here
    assert c2.get("/static/app.js").status_code == 200                                  # page code is public


def test_trust_gate(proj, tmp_path, monkeypatch):
    """P18-2: a project whose project.yaml names programs is not run (nor its LingBot python probed) until the user
    confirms its paths; the confirmation is kept outside the project and is undone by changing a path."""
    store = tmp_path / "home" / "trusted.json"
    y = proj / "project.yaml"
    c = TestClient(create_app(proj, trust_store=store))
    assert c.get("/api/project").json()["trusted"] is True                 # no program paths: nothing to ask
    y.write_text(y.read_text(encoding="utf-8").replace("brush: null", "brush: ../evil/brush.bat"), encoding="utf-8")
    p = c.get("/api/project").json()
    assert p["trusted"] is False and list(p["programs"]) == ["brush"]
    assert p["programs"]["brush"].startswith("../evil/brush.bat (= ")      # relative: shown with where it points
    for url, body in (("/api/run", {}), ("/api/run/realign", {"section": "corridor1"}),
                      ("/api/settings/lingbot/probe", None)):
        r = c.post(url, json=body) if body is not None else c.post(url)
        assert r.status_code == 403 and "Trust" in r.json()["detail"], url
    assert not store.exists()
    assert c.post("/api/project/trust").status_code == 409                # must say what the page showed
    assert c.post("/api/project/trust", json={"root": p["root"], "fingerprint": "0" * 64}).status_code == 409
    assert c.post("/api/project/trust", json={"root": p["root"], "fingerprint": p["trust_fp"]}).json()["trusted"]
    assert c.get("/api/project").json()["trusted"] is True and store.is_file()
    assert not any(f.name == "trusted.json" for f in proj.rglob("*"))      # marker is not inside the project
    y.write_text(y.read_text(encoding="utf-8").replace("../evil/brush.bat", "../evil/brush2.bat"), encoding="utf-8")
    assert c.get("/api/project").json()["trusted"] is False               # changed path: ask again
    p = c.get("/api/project").json()
    c.post("/api/project/trust", json={"root": p["root"], "fingerprint": p["trust_fp"]})
    y.write_text(y.read_text(encoding="utf-8").replace("register: {", "register: {lingbot_args: [--checkpoint, x.pt], ", 1),
                 encoding="utf-8")
    p = c.get("/api/project").json()
    assert p["trusted"] is False and "register.lingbot_args" in p["programs"]   # argument lists count too
    # a project made from the GUI on this PC is trusted from the start (tool paths found on this PC)
    from indoorgs import tools_detect as td
    monkeypatch.setattr(td, "find_tools", lambda search: {})
    monkeypatch.setattr(td, "best", lambda found: {"colmap": str(tmp_path / "colmap"), "brush": None, "lichtfeld": None})
    r = c.post("/api/project/switch", json={"path": str(tmp_path / "fresh"), "create": True})
    assert r.status_code == 200
    p = c.get("/api/project").json()
    assert p["programs"].get("colmap") and p["trusted"] is True


def test_plan_roundtrip(client, proj):
    plan = client.get("/api/plan").json()
    plan["rooms"][0]["box"]["center"] = [1.0, 2.0]          # move the box
    plan["rooms"].append({"id": "r3", "box": {"center": [10, 0], "size": [3, 4], "yaw_deg": 15}, "floor_z": 0, "ceiling_z": 2.5})
    plan["doors"].append({"id": "d3", "rooms": ["r3"], "center": [8.5, 0], "width": 0.9, "height": 2.1})
    r = client.put("/api/plan", json=plan)
    assert r.status_code == 200, r.text
    saved = schemas.load_plan(proj / "floorplan" / "plan.json")
    assert {x.id for x in saved.rooms} == {"corridor1", "r101", "r3"}
    assert saved.room_at(1.0, 2.0).id == "corridor1"
    assert client.get("/api/plan").json()["rooms"][0]["box"]["center"] == [1.0, 2.0]


@pytest.mark.parametrize("bad, msg", [
    ({"version": 1, "rooms": []}, "empty"),
    ({"version": 1, "rooms": [{"id": "a", "box": {"center": [0, 0], "size": [-1, 1]}}]}, "positive"),
    ({"version": 1, "rooms": [{"id": "a", "box": {"center": [0, 0], "size": [1, 1]}}],
      "doors": [{"id": "d", "rooms": ["x"], "center": [0, 0], "width": 1}]}, "unknown room"),
    ({"version": 1, "rooms": [{"id": "a", "box": {"center": [0], "size": [1, 1]}}]}, "two numbers"),
])
def test_plan_bad_is_400(client, proj, bad, msg):
    before = (proj / "floorplan" / "plan.json").read_bytes()
    r = client.put("/api/plan", json=bad)
    assert r.status_code == 400 and msg in r.json()["detail"]
    assert (proj / "floorplan" / "plan.json").read_bytes() == before      # unchanged


def test_path_roundtrip(client, proj):
    assert client.get("/api/sections/corridor1/path").status_code == 404
    body = {"version": 1, "camera_height": 1.5, "sigma_xy": 0.5, "sigma_z": 0.3,
            "stroke": [[-2.4, 0], [-2.4, 20]],
            "anchors": [{"t": 0, "point": [-2.4, 0]}, {"t": 30.5, "point": [-2.4, 20]}]}
    assert client.put("/api/sections/corridor1/path", json=body).status_code == 200
    cam = schemas.load_path(proj / "sections" / "corridor1" / "path.json")
    assert cam.camera_height == 1.5 and len(cam.anchors) == 2
    assert client.get("/api/sections/corridor1/path").json()["anchors"][1]["t"] == 30.5
    r = client.put("/api/sections/corridor1/path", json={"version": 1, "anchors": [{"t": 0, "point": [0, 0]}]})
    assert r.status_code == 400 and "at least 2" in r.json()["detail"]
    assert client.get("/api/sections/nope/path").status_code == 404


def test_status(client):
    st = client.get("/api/status").json()
    cells = {(r["section"], r["stage"]): r["state"] for r in st["rows"]}
    assert cells[("room_r101", "extract")] == "todo"
    assert cells[("corridor1", "prior")] == "skip"
    assert cells[("*", "report")] == "todo"


def test_status_fail_from_log(client, proj):
    (proj / "logs").mkdir(exist_ok=True)
    (proj / "logs" / "room_r101_extract.log").write_text("[10:00:00] extract: 시작\n[10:00:01] extract: 실패 영상 없음\n", encoding="utf-8")
    cells = {(r["section"], r["stage"]): r for r in client.get("/api/status").json()["rows"]}
    assert cells[("room_r101", "extract")]["state"] == "fail"
    assert cells[("room_r101", "extract")]["log"] == "room_r101_extract.log"
    logs = client.get("/api/logs").json()
    assert logs[0]["name"] == "room_r101_extract.log"
    tail = client.get("/api/logs/room_r101_extract.log?n=1").json()["lines"]
    assert tail == ["[10:00:01] extract: 실패 영상 없음"]


@pytest.mark.parametrize("name", ["..%2Fproject.yaml", "..%2F..%2Fetc%2Fpasswd", "a.txt", "%2Fetc%2Fpasswd.log", "..%5Cx.log"])
def test_log_traversal_rejected(client, name):
    r = client.get(f"/api/logs/{name}")
    assert r.status_code in (400, 404)
    assert "root:" not in r.text and "sections" not in r.text


def test_video_range(client):
    full = client.get("/api/sections/room_r101/video")
    assert full.status_code == 200 and len(full.content) == 1024
    assert full.headers["accept-ranges"] == "bytes"
    r = client.get("/api/sections/room_r101/video", headers={"Range": "bytes=10-19"})
    assert r.status_code == 206
    assert r.headers["content-range"] == "bytes 10-19/1024"
    assert r.content == bytes(range(10, 20))
    r = client.get("/api/sections/room_r101/video", headers={"Range": "bytes=1000-"})
    assert r.status_code == 206 and len(r.content) == 24
    r = client.get("/api/sections/room_r101/video", headers={"Range": "bytes=-4"})
    assert r.content == bytes([252, 253, 254, 255])
    assert client.get("/api/sections/room_r101/video", headers={"Range": "bytes=5000-"}).status_code == 416
    assert client.get("/api/sections/corridor1/video").status_code == 404        # no video
    assert client.get("/api/sections/..%2F..%2Fproject.yaml/video").status_code == 404


def test_run_in_background(client, proj):
    r = client.post("/api/run", json={"section": "room_r101", "until": "extract"})
    assert r.status_code == 200
    for _ in range(600):                              # slow CI runners (Windows) need up to ~30 s
        s = client.get("/api/run/state").json()
        if not s["running"]:
            break
        time.sleep(0.05)
    assert not s["running"], s                         # finished within the polling time
    assert s["ok"] is False and s["finished"]           # the video is fake (1 KB of bytes)
    assert any("extract: failed" in line and "cannot open video" in line for line in s["lines"]), s["lines"]
    assert client.post("/api/run", json={"section": "nope"}).status_code == 404
    assert client.post("/api/run", json={"until": "zzz"}).status_code == 400


def test_run_only_one(client):
    import threading
    app_runner = client.app.state.runner
    gate = threading.Event()
    app_runner.thread = threading.Thread(target=gate.wait, daemon=True)
    app_runner.thread.start()
    try:
        assert client.post("/api/run", json={}).status_code == 409
    finally:
        gate.set()


def test_report_endpoint(client, proj):
    r = client.get("/api/report?rebuild=1")
    assert r.status_code == 200 and "IndoorGS report" in r.text
    assert (proj / "report.html").exists()


def test_report_served_without_scripts(client):
    """12-17 security review: report.html shows values from diagnose/register json; served with a no-script CSP."""
    r = client.get("/api/report?rebuild=1")
    assert "default-src 'none'" in r.headers.get("content-security-policy", "")


def test_trust_bar_rendered_on_first_load():
    """PC check 12-18 (P18-2): main() rendered only the summary, so a project made elsewhere opened with the trust bar
    hidden (it appeared only after a project switch). The first load must render it too."""
    src = (STATIC / "app.js").read_text(encoding="utf-8")
    main = src[src.index("async function main()"):src.index("// ---------- sections")]
    assert "renderTrustBar()" in main


def test_trust_covers_lichtfeld_overrides_and_vocab_tree():
    """Review 12-17: both reach external programs (LichtFeld config, a URL COLMAP downloads) -> part of what is confirmed."""
    from indoorgs import trust
    from indoorgs.config import parse
    base = {"sections": [{"name": "a", "video": "x"}]}
    assert trust.program_paths(parse(base)) == {}
    c = parse({**base, "train": {"trainer": "lichtfeld", "lichtfeld_overrides": {"opacity_decay": 0}},
               "register": {"vocab_tree": "https://example.invalid/v.bin"}})
    pp = trust.program_paths(c)
    assert pp["train.lichtfeld_overrides"] == '{"opacity_decay": 0}' and "register.vocab_tree" in pp


def test_trust_refusal_shows_the_bar_again():
    """review 12-18: a run refused with 403 (program paths changed while the page was open) re-reads the project so the
    trust bar the message points at actually appears."""
    src = (STATIC / "app.js").read_text(encoding="utf-8")
    fn = src[src.index("app.runError = "):src.index("function renderTrustBar()")]
    assert "403" in fn and "renderTrustBar()" in fn and "/api/project" in fn
    assert src.count("app.runError(e)") == 2                     # build and re-align
