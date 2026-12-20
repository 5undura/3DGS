"""Single-screen GUI API: add video (section), new/open project, notices, result PLY points."""
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from indoorgs import config as config_mod  # noqa: E402
from indoorgs.gui import workspace  # noqa: E402
from indoorgs.gui.server import create_app  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


@pytest.fixture
def proj(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root)
    return root


@pytest.fixture
def client(proj):
    return TestClient(create_app(proj))


@pytest.mark.parametrize("fn, want", [("1.MP4", "video1"), ("복도 1.mp4", "video1"), ("corridor A.mov", "corridor_A"),
                                      ("한글.mp4", "video"), ("room_r101.mp4", "room_r101_2")])
def test_section_name(fn, want):
    assert workspace.section_name_from(fn, {"room_r101", "corridor1"}) == want


def test_add_section_by_path_keeps_comments(client, proj, tmp_path):
    v = tmp_path / "원본 영상" / "3.MP4"
    v.parent.mkdir()
    v.write_bytes(b"abc")
    before = v.read_bytes()
    r = client.post("/api/sections/add", json={"video": str(v)})
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "video3"
    text = (proj / "project.yaml").read_text(encoding="utf-8")
    assert text.startswith("# Format example")                       # comments kept
    cfg = config_mod.parse(yaml.safe_load(text))
    assert [s.name for s in cfg.sections] == ["corridor1", "room_r101", "video3"]
    assert cfg.sections[-1].video == v.as_posix()
    assert v.read_bytes() == before                            # video untouched
    names = [s["name"] for s in client.get("/api/project").json()["sections"]]
    assert names[-1] == "video3"


def test_add_section_photo_folder_by_path(client, proj, tmp_path):
    """Review 12-17: the GUI could only add videos; a photo folder becomes sections[].images."""
    d = tmp_path / "lobby photos"
    d.mkdir()
    assert client.post("/api/sections/add", json={"video": str(d)}).status_code == 400     # no photos yet
    (d / "a.jpg").write_bytes(b"x")
    r = client.post("/api/sections/add", json={"video": str(d)})
    assert r.status_code == 200, r.text
    cfg = config_mod.parse(yaml.safe_load((proj / "project.yaml").read_text(encoding="utf-8")))
    sec = cfg.sections[-1]
    assert sec.name == r.json()["name"] == "lobby_photos" and sec.images == d.as_posix() and not sec.video


def test_add_section_rejects_missing(client):
    assert client.post("/api/sections/add", json={"video": "/no/such.mp4"}).status_code == 400


def test_upload_video_copies(client, proj):
    data = bytes(range(256)) * 10
    r = client.post("/api/videos/upload?filename=" + "복도%201.MP4", content=data)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["copied_to"] == "videos/1.mp4" and j["name"] == "video1"
    assert (proj / "videos" / "1.mp4").read_bytes() == data
    r2 = client.post("/api/videos/upload?filename=1.MP4", content=data)
    assert r2.json()["copied_to"] == "videos/1_2.mp4" and r2.json()["name"] == "video1_2"    # no overwrite
    secs = client.get("/api/project").json()["sections"]
    assert secs[-1]["video_exists"]
    assert client.post("/api/videos/upload?filename=a.txt", content=b"x").status_code == 400


def test_new_project_placeholder_replaced(client, tmp_path):
    new = tmp_path / "newproj"
    r = client.post("/api/project/switch", json={"path": str(new), "create": True})
    assert r.status_code == 200, r.text
    p = client.get("/api/project").json()
    assert p["name"] == "newproj" and p["sections"][0]["placeholder"]
    assert not p["sections"][0]["video_exists"]
    r = client.post("/api/videos/upload?filename=hall.mp4", content=b"123")
    assert r.json()["replaced"] and r.json()["name"] == "hall"
    secs = client.get("/api/project").json()["sections"]
    assert [s["name"] for s in secs] == ["hall"] and not secs[0]["placeholder"]


def test_switch_missing_is_404(client, tmp_path):
    assert client.post("/api/project/switch", json={"path": str(tmp_path / "nope")}).status_code == 404


def test_notices(client, proj):
    (proj / workspace.DEMO_MARKER).unlink()          # a real project made from the example
    n = client.get("/api/notices").json()["notices"]
    assert any("video not found" in x["text"] for x in n)
    assert client.get("/api/project").json()["demo"] is False


def test_demo_project_is_honest(client, proj):
    """The shipped example has no videos on purpose: the GUI gets demo: true (one banner, app.js) and no 'video not
    found' notice per section. Building is still refused (missing programs) until real videos are added."""
    assert (DEMO / workspace.DEMO_MARKER).is_file()
    pj = client.get("/api/project").json()
    assert pj["demo"] is True and "not found" in pj["run_block"]
    n = client.get("/api/notices").json()["notices"]
    assert not any("video not found" in x["text"] for x in n)


def _write_ply(path, xyz, dc, op):
    n = len(xyz)
    head = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {n}\n"
            + "".join(f"property float {k}\n" for k in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"])
            + "end_header\n").encode()
    arr = np.concatenate([xyz, dc, op[:, None]], 1).astype("<f4")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head + arr.tobytes())


def test_result_points(client, proj):
    rng = np.random.default_rng(1)
    _write_ply(proj / "merged" / "building.ply", rng.normal(size=(500, 3)), np.zeros((500, 3)), np.full(500, 5.0))
    plys = client.get("/api/results/plys").json()["plys"]
    assert plys[0]["path"] == "merged/building.ply"
    r = client.get("/api/results/points?path=merged/building.ply&n=1000")
    assert r.status_code == 200
    n = struct.unpack("<I", r.content[:4])[0]
    assert n == 500 and len(r.content) == 4 + n * 12 + n * 4
    assert client.get("/api/results/points?path=project.yaml").status_code == 404


def test_cameras_empty(client):
    assert client.get("/api/sections/corridor1/cameras").json()["xy"] == []


def test_notices_failed_stage(client, proj):
    (proj / "logs").mkdir(exist_ok=True)
    (proj / "logs" / "room_r101_extract.log").write_text("[1] extract: 시작\n[2] extract: 실패 영상 없음: x.mp4\n", encoding="utf-8")
    n = client.get("/api/notices").json()["notices"]
    assert any(x["level"] == "error" and "room_r101: Extract Frames failed: 영상 없음" in x["text"] for x in n)


def test_upload_video_path_is_absolute(client, proj):
    client.post("/api/videos/upload?filename=a.mp4", content=b"1")
    v = yaml.safe_load((proj / "project.yaml").read_text(encoding="utf-8"))["sections"][-1]["video"]
    assert Path(v).is_absolute() and Path(v).is_file()


def test_request_size_caps(client, monkeypatch):
    """P18-6: JSON bodies over 20 MB -> 413 before reading; a video upload that would leave < 2 GB free -> 507, nothing
    left behind."""
    import shutil
    from collections import namedtuple
    from indoorgs.gui import server
    monkeypatch.setattr(server, "JSON_MAX", 1000)
    big = b'{"a": "' + b"x" * 2000 + b'"}'
    r = client.put("/api/settings/post", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and "too large" in r.json()["detail"]
    assert server.body_cap("/api/plan/import") == server.PLAN_MAX and server.body_cap("/api/videos/upload") is None
    du = namedtuple("du", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: du(10, 0, server.DISK_SPARE + 100))
    r = client.post("/api/videos/upload?filename=big.mp4", content=b"1" * 500)
    assert r.status_code == 507
    vids = client.app.state.runner.root / "videos"
    assert not any(vids.glob("big*")) if vids.exists() else True
    assert client.post("/api/videos/upload?filename=ok.mp4", content=b"1" * 50).status_code == 200


def test_notices_photo_and_import_sections(tmp_path):
    """A photo-folder or import_model section has no video: no 'video not found' error; a missing folder is named."""
    from indoorgs.project import Project
    (tmp_path / "ph").mkdir()
    (tmp_path / "project.yaml").write_text(
        f"sections:\n  - {{name: room, images: '{(tmp_path / 'ph').as_posix()}'}}\n"
        f"  - {{name: old, import_model: '{(tmp_path / 'gone').as_posix()}'}}\n", encoding="utf-8")
    texts = [n["text"] for n in workspace.notices(Project(tmp_path))]
    assert not any("video not found" in t for t in texts)
    assert any(t.startswith("old: imported model not found") for t in texts)
    assert not any(t.startswith("room:") and "not found" in t for t in texts)
