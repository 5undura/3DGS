"""Small paths no other test ran: SpaceModel.move_door / set_door, qa.door_fog, GUI rename while a build runs, video
upload leftovers (.part) and duplicate names."""
from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest

from indoorgs import plyio
from indoorgs.space import SpaceModel
from indoorgs.stages.qa import door_fog


def two_rooms():
    m = SpaceModel()
    m.add_box_room((0, 0), (10, 2.4), id="corr", ceiling_z=2.7)       # x -5..5, y -1.2..1.2
    m.add_box_room((-2, 3.2), (4, 4), id="r1", ceiling_z=2.6)          # y 1.2..5.2: touches the corridor at y 1.2
    return m


# ---------------- space/model.py doors ----------------
def test_move_door_snaps_and_relinks():
    m = two_rooms()
    d = m.add_door((0, 1.1))
    assert m.door(d).center == (0.0, 1.2) and sorted(m.door(d).rooms) == ["corr", "r1"]
    m.move_door(d, (3.0, 1.0))                                         # corridor wall beyond the room: one room
    assert m.door(d).center == (3.0, 1.2) and m.door(d).rooms == ["corr"]
    m.move_door(d, (-1.0, 1.3), relink=False)                          # snapped back, rooms left as they were
    assert m.door(d).center == pytest.approx((-1.0, 1.2)) and m.door(d).rooms == ["corr"]
    m.move_door(d, (20.0, 20.0), snap=False)                           # off every wall: no rooms
    assert m.door(d).center == (20.0, 20.0) and m.door(d).rooms == []
    assert any(i.kind == "door_rooms" for i in m.validate())
    with pytest.raises(KeyError):
        m.move_door("nope", (0, 0))


def test_set_door_sizes_and_rooms():
    m = two_rooms()
    d = m.add_door((0, 1.2))
    assert m.set_door(d, width=1.2, height=2.3) == d
    assert (m.door(d).width, m.door(d).height) == (1.2, 2.3)
    m.set_door(d, rooms=["r1"])
    assert m.door(d).rooms == ["r1"]
    m.set_door(d)                                                      # nothing given: unchanged
    assert (m.door(d).width, m.door(d).rooms) == (1.2, ["r1"])
    with pytest.raises(KeyError):
        m.set_door(d, rooms=["zz"])
    assert m.door(d).rooms == ["r1"]


def test_set_door_refuses_non_positive_size():
    m = two_rooms()
    d = m.add_door((0, 1.2))
    with pytest.raises(ValueError):
        m.set_door(d, width=0)


def test_set_door_refused_call_changes_nothing():
    m = two_rooms()
    d = m.add_door((0, 1.2))
    with pytest.raises(KeyError):
        m.set_door(d, width=1.5, rooms=["zz"])
    assert m.door(d).width == pytest.approx(0.9)


# ---------------- stages/qa.py door_fog ----------------
def test_door_fog_counts_low_opacity_near_each_door(tmp_path):
    xy = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.25], [0.5, 0.0], [5.0, 5.0], [5.1, 5.0], [0.05, 0.05]])
    op = np.array([-1.0, -2.0, -0.5, -1.0, -3.0, 2.0, 1.0])           # logits: < 0 is opacity < 0.5
    ply = plyio.make(len(xy), plyio.brush_names(0))
    ply.data["x"], ply.data["y"], ply.data["z"], ply.data["opacity"] = xy[:, 0], xy[:, 1], np.arange(len(xy)), op
    f = plyio.write(tmp_path / "s.ply", ply)
    doors = [("a", 0.0, 0.0), ("b", 5.0, 5.0), ("c", 9.0, 9.0)]
    want = {"a": 3, "b": 1, "c": 0}            # a: rows 0, 1, 2 (0.5 m away and the opaque one are not); b: row 4 only
    assert door_fog(f, doors, radius=0.3) == want
    assert door_fog(f, doors, radius=0.3, chunk=2) == want             # same result across chunk borders
    assert door_fog(f, [], radius=0.3) == {}


# ---------------- GUI: rename while a build runs, upload leftovers ----------------
@pytest.fixture
def gui(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    root = tmp_path / "demo"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "demo", root)
    (root / "sections" / "room_r101").mkdir(parents=True, exist_ok=True)
    return TestClient(create_app(root)), root


def test_rename_refused_while_gui_build_runs(gui):
    client, root = gui
    yaml_before = (root / "project.yaml").read_bytes()
    gate = threading.Event()
    r = client.app.state.runner
    r.thread = threading.Thread(target=gate.wait, daemon=True)
    r.thread.start()
    try:
        res = client.post("/api/sections/room_r101/rename", json={"name": "room_b"})
        assert res.status_code == 409 and "while a build is running" in res.json()["detail"]
    finally:
        gate.set()
        r.thread.join(5)
    assert (root / "project.yaml").read_bytes() == yaml_before
    assert (root / "sections" / "room_r101").is_dir() and not (root / "sections" / "room_b").exists()
    res = client.post("/api/sections/room_r101/rename", json={"name": "room_b"})      # finished: allowed
    assert res.status_code == 200, res.text
    assert (root / "sections" / "room_b").is_dir()


def test_rename_and_upload_refused_while_terminal_run_holds_the_lock(gui):
    import json
    client, root = gui
    (root / "logs").mkdir(exist_ok=True)
    # another live process (this test's parent) holds logs/run.lock, as `indoorgs run` in a terminal would
    (root / "logs" / "run.lock").write_text(json.dumps({"pid": os.getppid(), "started": "now"}), encoding="utf-8")
    assert client.post("/api/sections/room_r101/rename", json={"name": "room_b"}).status_code == 409
    assert client.post("/api/videos/upload?filename=a.mp4", content=b"123").status_code == 409
    assert not (root / "videos" / "a.mp4").exists() and (root / "sections" / "room_r101").is_dir()


def test_upload_cleans_leftover_part_and_never_overwrites(gui):
    client, root = gui
    vids = root / "videos"
    vids.mkdir(exist_ok=True)
    (vids / "hall.mp4.part").write_bytes(b"half a video from a server that stopped")
    r = client.post("/api/videos/upload?filename=hall.mp4", content=b"new video")
    assert r.status_code == 200, r.text
    assert r.json()["copied_to"] == "videos/hall.mp4" and r.json()["bytes"] == 9
    assert (vids / "hall.mp4").read_bytes() == b"new video"
    assert not list(vids.glob("*.part"))                               # leftover removed, no new one left
    r2 = client.post("/api/videos/upload?filename=hall.mp4", content=b"second")
    assert r2.status_code == 200 and r2.json()["copied_to"] == "videos/hall_2.mp4"
    assert (vids / "hall.mp4").read_bytes() == b"new video"            # the first copy untouched
    assert client.post("/api/videos/upload?filename=empty.mp4", content=b"").status_code == 400
    assert not (vids / "empty.mp4").exists() and not list(vids.glob("*.part"))
