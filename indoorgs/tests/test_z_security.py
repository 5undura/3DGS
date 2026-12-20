"""12-20 security review: a project folder received from someone else must not run its programs before the user
confirms them (CLI and GUI), programs shipped inside the folder need a separate confirmation, the GUI token lives for
one launch, served files are never sniffed into pages, and a crafted PLY header cannot allocate terabytes."""
from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from indoorgs import cli, plyio, trust
from indoorgs.colmap import runner
from indoorgs.project import Project

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


class Calls:
    """Records every program IndoorGS would start (runner.run)."""

    def __init__(self):
        self.cmds = []

    def __call__(self, cmd, *a, **k):
        self.cmds.append([str(c) for c in cmd])
        return runner.ToolResult(0, ["COLMAP 4.2.1 (Commit x)", "pose_prior_mapper", "brush-cli 0.3.0"])


@pytest.fixture
def calls(monkeypatch):
    c = Calls()
    monkeypatch.setattr(runner, "run", c)
    return c


def _init(tmp_path: Path, monkeypatch) -> Path:
    """`indoorgs init` with no tools found (nothing to trust yet)."""
    from indoorgs import tools_detect as td
    monkeypatch.setattr(td, "best", lambda found: {"colmap": None, "brush": None, "lichtfeld": None})
    root = tmp_path / "proj"
    assert cli.main(["init", str(root)]) == 0
    return root


def _set_tool(root: Path, name: str, value: str) -> None:
    y = root / "project.yaml"
    text = y.read_text(encoding="utf-8")
    assert f"{name}: null" in text
    y.write_text(text.replace(f"{name}: null", f"{name}: {json.dumps(value)}", 1), encoding="utf-8")


def _fake_exe(where: Path) -> Path:
    where.parent.mkdir(parents=True, exist_ok=True)
    where.write_text("fake", encoding="utf-8")
    return where


@pytest.mark.trust_gate
def test_init_marks_trust_with_found_tools(tmp_path, monkeypatch):
    from indoorgs import tools_detect as td
    exe = _fake_exe(tmp_path / "tools" / "colmap.bat")
    monkeypatch.setattr(td, "best", lambda found: {"colmap": str(exe), "brush": None, "lichtfeld": None})
    root = tmp_path / "mine"
    assert cli.main(["init", str(root)]) == 0
    p = Project(root)
    assert trust.program_paths(p.cfg, p.root) and cli.project_trusted(p)


@pytest.mark.trust_gate
def test_check_untrusted_runs_nothing(tmp_path, monkeypatch, calls, capsys):
    root = _init(tmp_path, monkeypatch)
    colmap = _fake_exe(tmp_path / "elsewhere" / "colmap.bat")
    brush = _fake_exe(tmp_path / "elsewhere" / "brush_app.exe")
    _set_tool(root, "colmap", str(colmap))
    _set_tool(root, "brush", str(brush))
    cli.main(["check", str(root)])
    out = capsys.readouterr().out
    assert calls.cmds == []                                          # no help / --help / --version / -c probe
    assert str(colmap) in out and "--trust" in out and "not run" in out
    assert not cli.project_trusted(Project(root))
    cli.main(["check", str(root), "--trust"])
    out = capsys.readouterr().out
    assert cli.project_trusted(Project(root)) and "trusted:" in out
    ran = [c[0] for c in calls.cmds]
    assert str(colmap) in ran and str(brush) in ran                  # versions checked once trusted
    calls.cmds.clear()
    cli.main(["check", str(root)])                                   # trusted from now on: no flag needed
    assert calls.cmds


@pytest.mark.trust_gate
def test_run_untrusted_without_terminal_refuses(tmp_path, monkeypatch, calls, capsys):
    root = _init(tmp_path, monkeypatch)
    _set_tool(root, "colmap", str(_fake_exe(tmp_path / "x" / "colmap.bat")))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    ran = []
    monkeypatch.setattr(cli, "run_all", lambda *a, **k: ran.append(1) or True)
    assert cli.main(["run", str(root)]) == 2
    err = capsys.readouterr().err
    assert "--trust" in err and not ran and calls.cmds == []
    assert not cli.project_trusted(Project(root))


@pytest.mark.trust_gate
@pytest.mark.parametrize("answers, ok", [(["n"], False), ([""], False), (["y"], True)])
def test_run_untrusted_on_terminal_asks(tmp_path, monkeypatch, calls, answers, ok):
    root = _init(tmp_path, monkeypatch)
    _set_tool(root, "colmap", str(_fake_exe(tmp_path / "x" / "colmap.bat")))
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))
    monkeypatch.setattr(cli, "_todo", lambda *a, **k: [])
    monkeypatch.setattr(cli, "run_all", lambda *a, **k: True)
    code = cli.main(["run", str(root), "--no-disk-check"])
    assert cli.project_trusted(Project(root)) is ok
    assert (code != 2) if ok else code == 2


@pytest.mark.trust_gate
@pytest.mark.parametrize("answers, ok", [(["y", "n"], False), (["y", "y"], True)])
def test_program_inside_project_needs_second_yes(tmp_path, monkeypatch, calls, capsys, answers, ok):
    root = _init(tmp_path, monkeypatch)
    _set_tool(root, "brush", str(_fake_exe(root / "bin" / "brush_app.exe")))
    p = Project(root)
    assert "brush" in trust.shipped_programs(p.cfg, p.root)
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))
    monkeypatch.setattr(cli, "_todo", lambda *a, **k: [])
    monkeypatch.setattr(cli, "run_all", lambda *a, **k: True)
    cli.main(["run", str(root), "--no-disk-check"])
    assert "inside the project folder you received" in capsys.readouterr().out
    assert cli.project_trusted(Project(root)) is ok


@pytest.mark.trust_gate
def test_program_inside_project_non_interactive_needs_flag(tmp_path, monkeypatch, calls):
    root = _init(tmp_path, monkeypatch)
    _set_tool(root, "colmap", "tools/colmap.bat")                    # relative: lands in the project folder
    _fake_exe(root / "tools" / "colmap.bat")
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr(cli, "_todo", lambda *a, **k: [])
    monkeypatch.setattr(cli, "run_all", lambda *a, **k: True)
    assert cli.main(["run", str(root)]) == 2
    assert cli.main(["run", str(root), "--trust", "--no-disk-check"]) == 0
    assert cli.project_trusted(Project(root))


def test_shipped_programs_kinds(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    from types import SimpleNamespace as NS
    from indoorgs.config import Tools
    cfg = NS(tools=Tools(colmap=str(root / "c.exe"), brush="\\\\host\\share\\brush.exe",
                         lingbot_repo=str(tmp_path / "lb"), lingbot_checkpoint=str(root / "w" / "model_weights.pt")))
    s = trust.shipped_programs(cfg, root)
    assert set(s) == {"colmap", "brush", "lingbot_checkpoint"}
    assert "network" in s["brush"] and "inside the project folder" in s["colmap"]
    assert trust.is_network("//host/share/x") and not trust.is_network("\\\\?\\C:\\x.exe")


def test_lichtfeld_auto_template_in_fingerprint(tmp_path):
    root = tmp_path / "p"
    shutil.copytree(DEMO, root)
    y = root / "project.yaml"
    text = y.read_text(encoding="utf-8")
    assert "train: {trainer: brush, preset: default}" in text
    text = text.replace("train: {trainer: brush, preset: default}",
                        "train: {trainer: lichtfeld, preset: default, lichtfeld_overrides: {iterations: 10}}")
    y.write_text(text, encoding="utf-8")
    p = Project(root)
    before = trust.fingerprint(p.root, p.cfg)
    sec = p.cfg.sections[0].name
    f = root / "sections" / sec / "train" / "lichtfeld_default" / "training_config.json"
    f.parent.mkdir(parents=True)
    f.write_text('{"optimization": {"a": 1}}', encoding="utf-8")
    progs = trust.program_paths(p.cfg, p.root)
    assert "sha256" in progs["train.lichtfeld_template (auto)"]
    fp1 = trust.fingerprint(p.root, p.cfg)
    f.write_text('{"optimization": {"a": 2}}', encoding="utf-8")
    assert len({before, fp1, trust.fingerprint(p.root, p.cfg)}) == 3     # path and content both count


def test_check_lists_inputs_outside_project(tmp_path, monkeypatch, calls, capsys):
    root = _init(tmp_path, monkeypatch)
    v = tmp_path / "other" / "1.mp4"
    _fake_exe(v)
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("videos/1.mp4", v.as_posix()), encoding="utf-8")
    cli.main(["check", str(root)])
    out = capsys.readouterr().out
    assert "outside the project folder" in out and "sections[section1].video" in out


# ---------- PLY header ----------
def _ply(path: Path, count: int, rows: int) -> Path:
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\nproperty float x\nend_header\n"
    path.write_bytes(head.encode() + np.zeros(rows, "<f4").tobytes())
    return path


@pytest.mark.parametrize("count", [-1, 10 ** 15])
def test_ply_header_count_checked(tmp_path, count):
    f = _ply(tmp_path / "a.ply", count, 2)
    with pytest.raises(plyio.PlyError):
        plyio.read(f)


def test_ply_header_ok(tmp_path):
    assert plyio.read_header(_ply(tmp_path / "a.ply", 2, 2)).count == 2


# ---------- GUI ----------
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from indoorgs.gui.server import TOKEN_COOKIE, create_app  # noqa: E402


@pytest.fixture
def gproj(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root)
    return root


def test_gui_trust_shipped_needs_separate_ok(gproj, tmp_path):
    store = tmp_path / "home" / "trusted.json"
    y = gproj / "project.yaml"
    _fake_exe(gproj / "bin" / "brush.bat")
    y.write_text(y.read_text(encoding="utf-8").replace("brush: null", f"brush: {json.dumps(str(gproj / 'bin' / 'brush.bat'))}"),
                 encoding="utf-8")
    c = TestClient(create_app(gproj, trust_store=store))
    p = c.get("/api/project").json()
    assert p["trusted"] is False and "brush" in p["shipped"]
    body = {"root": p["root"], "fingerprint": p["trust_fp"]}
    r = c.post("/api/project/trust", json=body)
    assert r.status_code == 400 and not store.exists()
    assert c.post("/api/project/trust", json=body | {"shipped_ok": True}).json()["trusted"]


def test_gui_token_header_and_headers(gproj):
    tok = "t" * 43
    c = TestClient(create_app(gproj, token=tok))
    r = c.get("/")
    assert r.status_code == 401 and r.headers["x-content-type-options"] == "nosniff"
    c.get(f"/?token={tok}")
    r = c.get("/")
    csp = r.headers["content-security-policy"]
    assert "script-src 'self' 'sha256-" in csp and "unsafe-eval" not in csp
    assert r.headers["x-content-type-options"] == "nosniff" and "no-store" in r.headers["cache-control"]
    assert c.get("/static/app.js").headers["x-content-type-options"] == "nosniff"
    assert c.get("/api/project").status_code == 200                                     # reads: cookie is enough
    for url in ("/api/project/trust", "/api/run", "/api/run/cancel", "/api/settings/lingbot/probe"):
        assert c.post(url, json={}).status_code == 401, url                             # writes: header too
    assert c.post("/api/run/cancel", json={}, headers={"X-IndoorGS-Token": tok}).status_code != 401
    c2 = TestClient(create_app(gproj, token=tok))                                       # header without cookie
    assert c2.post("/api/run/cancel", json={}, headers={"X-IndoorGS-Token": tok}).status_code == 401
    c2.cookies.set(TOKEN_COOKIE, tok)
    assert c2.post("/api/run/cancel", json={}, headers={"X-IndoorGS-Token": tok}).status_code != 401


def test_index_inline_scripts_are_hashed():
    """The CSP lists a hash for every inline script of index.html (the import map), else the GUI would not start."""
    import base64
    import hashlib
    import re
    from indoorgs.gui.server import STATIC, _inline_script_hashes
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    blocks = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)
    assert blocks
    hs = _inline_script_hashes(html)
    for b in blocks:
        assert base64.b64encode(hashlib.sha256(b.encode()).digest()).decode() in hs
    assert not re.search(r"\son[a-z]+=", html)                                          # no inline handlers


@pytest.mark.parametrize("name, status, ctype", [("v.mp4", 200, "video/mp4"), ("v.html", 415, None),
                                                 ("v.txt", 415, None)])
def test_video_endpoint_types(gproj, name, status, ctype):
    f = gproj / name
    f.write_bytes(b"<html><script>alert(1)</script>" if name.endswith("html") else b"\0" * 64)
    y = gproj / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("D:/capture/5.MP4", f.as_posix()), encoding="utf-8")
    c = TestClient(create_app(gproj))
    r = c.get("/api/sections/room_r101/video")
    assert r.status_code == status and r.headers["x-content-type-options"] == "nosniff"
    if ctype:
        assert r.headers["content-type"].startswith(ctype)
        r = c.get("/api/sections/room_r101/video", headers={"Range": "bytes=0-9"})
        assert r.status_code == 206 and r.headers["content-type"].startswith(ctype)


def test_realign_uses_checked_project(gproj, monkeypatch):
    from indoorgs.gui import server
    seen = []
    monkeypatch.setattr(server.Runner, "start_realign", lambda self, sec, project=None: seen.append(project) or {})
    c = TestClient(create_app(gproj))
    c.post("/api/run/realign", json={"section": "corridor1"})
    assert len(seen) == 1 and isinstance(seen[0], Project)
