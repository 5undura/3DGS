"""GUI HTTP routes the other GUI tests do not reach: section remove/rename, folder picker, open-folder (and its
per-platform file manager choice), plan image."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from indoorgs.gui.server import create_app

YAML = """tools: {colmap: null}
sections:
  - name: hall
    video: "videos/hall.mp4"
  - name: lobby
    video: "videos/lobby.mp4"
train: {trainer: brush}
"""


@pytest.fixture()
def proj(tmp_path):
    root = tmp_path / "p"
    (root / "sections" / "hall" / "frames").mkdir(parents=True)
    (root / "project.yaml").write_text(YAML, encoding="utf-8")
    return root


@pytest.fixture()
def client(proj):
    return TestClient(create_app(proj))


def _names(root: Path) -> list[str]:
    return [s["name"] for s in yaml.safe_load((root / "project.yaml").read_text(encoding="utf-8"))["sections"]]


def test_remove_section_route(client, proj):
    r = client.post("/api/sections/hall/remove")
    assert r.status_code == 200, r.text
    assert _names(proj) == ["lobby"] and (proj / "sections" / "hall_skip").is_dir()
    assert client.post("/api/sections/nope/remove").status_code == 400


def test_rename_section_route(client, proj):
    r = client.post("/api/sections/hall/rename", json={"name": "hall_east"})
    assert r.status_code == 200, r.text
    assert _names(proj) == ["hall_east", "lobby"] and (proj / "sections" / "hall_east").is_dir()
    assert client.post("/api/sections/hall_east/rename", json={"name": "bad name/.."}).status_code == 400
    assert client.post("/api/sections/hall_east/rename", json={"name": "lobby"}).status_code == 400   # taken
    assert _names(proj) == ["hall_east", "lobby"]


def test_remove_rename_refused_while_busy(client, proj, monkeypatch):
    monkeypatch.setattr(client.app.state.runner, "busy", lambda: True)
    assert client.post("/api/sections/hall/remove").status_code == 409
    assert client.post("/api/sections/hall/rename", json={"name": "x"}).status_code == 409
    assert _names(proj) == ["hall", "lobby"] and (proj / "sections" / "hall").is_dir()


def test_folders_route(client, proj):
    r = client.get("/api/folders", params={"path": str(proj)})
    assert r.status_code == 200
    j = r.json()
    assert j["project"] is True and [d["name"] for d in j["dirs"]] == ["sections"]
    assert client.get("/api/folders", params={"path": str(proj / "missing")}).status_code == 400


def test_plan_image_route(client, proj):
    assert client.get("/api/plan/image").status_code == 404
    (proj / "floorplan").mkdir()
    png = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
    (proj / "floorplan" / "plan.png").write_bytes(png)
    r = client.get("/api/plan/image")
    assert r.status_code == 200 and r.content == png and r.headers["content-type"] == "image/png"


class _Opened(list):
    def popen(self, cmd, *a, **k):
        self.append(("popen", list(cmd)))

    def startfile(self, path, *a, **k):
        self.append(("startfile", path))


@pytest.fixture()
def opened(monkeypatch):
    """Nothing really opens: every opener the route may pick is recorded instead."""
    rec = _Opened()
    monkeypatch.setattr(subprocess, "Popen", rec.popen)
    monkeypatch.setattr(os, "startfile", rec.startfile, raising=False)
    return rec


def test_open_folder_refuses_outside_and_missing(client, proj, opened):
    assert client.post("/api/open-folder", json={"path": "../.."}).status_code == 400
    assert client.post("/api/open-folder", json={"path": str(proj.parent)}).status_code == 400   # absolute outside
    assert client.post("/api/open-folder", json={"path": "sections/missing"}).status_code == 404
    assert opened == []


@pytest.mark.parametrize("platform, kind, exe", [("win32", "startfile", None), ("darwin", "popen", "open"),
                                                 ("linux", "popen", "xdg-open")])
def test_open_folder_opener_per_platform(client, proj, opened, monkeypatch, platform, kind, exe):
    monkeypatch.setattr(sys, "platform", platform)
    (proj / "sections" / "hall" / "frames" / "a.jpg").write_bytes(b"x")
    r = client.post("/api/open-folder", json={"path": "sections/hall/frames/a.jpg"})   # a file opens its folder
    assert r.status_code == 200, r.text
    want = str((proj / "sections" / "hall" / "frames").resolve())
    assert r.json()["path"] == want
    assert len(opened) == 1 and opened[0][0] == kind
    assert opened[0][1] == (want if exe is None else [exe, want])


def test_open_folder_reports_opener_error(client, proj, monkeypatch):
    def boom(*a, **k):
        raise OSError("no file manager")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "Popen", boom)
    r = client.post("/api/open-folder", json={"path": "sections"})
    assert r.status_code == 500 and "no file manager" in r.json()["detail"]

