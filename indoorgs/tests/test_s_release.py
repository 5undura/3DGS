"""Release readiness: GPU budgets, pre-run estimate, friendly CLI errors, Linux tool names, local-only GUI."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from indoorgs import cli, gpu, preflight, tools_detect as td
from indoorgs.trainers.base import Preset, TrainerAdapter


# ---------- gpu ----------
@pytest.mark.parametrize("gb,want", [(8, "8gb"), (12, "12gb"), (16, "16gb"), (24, "24gb"), (32, "32gb"), (48, "32gb"),
                                     (None, None)])
def test_profile_for(gb, want):
    assert gpu.profile_for(gb) == want


def test_resolve_auto_and_fixed():
    assert gpu.resolve("auto", vram_gb=12) == "12gb"
    assert gpu.resolve("auto", detect=lambda: None) == "8gb"          # no nvidia-smi -> smallest
    assert gpu.resolve("24gb") == "24gb" and gpu.resolve("bogus") == "8gb"


def test_joint_budget_prefers_detected_gpu():
    # old project.yaml says 8gb but the machine is a 5090: keep the full budget (as before this change)
    assert gpu.joint_budget("8gb", detect=lambda: 32) == (15_000_000, "32gb")
    # a real 8 GB card gets a budget it can train
    assert gpu.joint_budget("auto", detect=lambda: 8) == (3_000_000, "8gb")
    # nothing detected: the configured profile
    assert gpu.joint_budget("12gb", detect=lambda: None) == (5_000_000, "12gb")


def test_detect_vram_parses_nvidia_smi(monkeypatch):
    gpu._cache.clear()
    from indoorgs.colmap import runner
    monkeypatch.setattr(runner, "which_on_path", lambda n: "/usr/bin/nvidia-smi")
    out = SimpleNamespace(stdout="8192\n32607\n")
    assert gpu.detect_vram_gb(run=lambda *a, **k: out) == 32
    gpu._cache.clear()
    monkeypatch.setattr(runner, "which_on_path", lambda n: None)
    assert gpu.detect_vram_gb() is None
    gpu._cache.clear()


def test_section_cap_follows_profile():
    p = Preset(cap=3_000_000)
    assert TrainerAdapter.clamp_cap(p, "8gb") == 3_000_000
    assert TrainerAdapter.clamp_cap(Preset(cap=9_000_000), "12gb") == 4_000_000


# ---------- preflight ----------
class _Sec:
    def __init__(self, name, video=""):
        self.name, self.video = name, video


def _proj(tmp_path, n_frames, mode="two_pass", keep=False, holdout=0.0):
    secs = []
    for i, n in enumerate(n_frames):
        fr = tmp_path / f"s{i}" / "frames"
        fr.mkdir(parents=True)
        for k in range(n):
            (fr / f"f_{k:05d}.jpg").write_bytes(b"x")
        secs.append((_Sec(f"s{i}"), SimpleNamespace(frames=fr)))
    cfg = SimpleNamespace(extract=SimpleNamespace(max_frames=1100), register=SimpleNamespace(mode=mode),
                          link=SimpleNamespace(keep_work=keep), joint=SimpleNamespace(holdout_frac=holdout))
    return SimpleNamespace(cfg=cfg, root=tmp_path, sections=lambda: secs)


def test_estimate_counts_section_and_project_stages(tmp_path, monkeypatch):
    monkeypatch.setenv("INDOORGS_VRAM_GB", "32")                    # the 5090 the rates come from
    pr = _proj(tmp_path, [1000, 500])
    e = preflight.estimate(pr, [("s0", "register"), ("s1", "register"), ("*", "link"), ("*", "joint")])
    h = 3.5 * (1.0 + 0.5 * 0.5) + 1.1 * 1.5 + 0.07 * 1.5      # register below 1,000 images: x (n / 1,000)
    assert abs(e.hours - h) < 1e-6
    assert abs(e.gb - (2.0 * 1.5 + 4.5 * 1.5 + 1.2 * 1.5)) < 1e-6
    assert e.free_gb is not None and any(ln.strip().startswith("link") for ln in e.lines)
    ext = preflight.estimate(_proj(tmp_path / "b", [1000], mode="external"), [("s0", "register")])
    assert abs(ext.hours - 1.0) < 1e-6


def test_estimate_scales_with_frame_size_and_gpu(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    monkeypatch.setenv("INDOORGS_VRAM_GB", "8")
    pr = _proj(tmp_path, [1000])
    for f in (tmp_path / "s0" / "frames").iterdir():               # 1080p frames
        f.unlink()
    for k in range(1000):
        if k == 0:
            cv2.imwrite(str(tmp_path / "s0" / "frames" / "f_00000.jpg"), np.zeros((1080, 1920, 3), np.uint8))
        else:
            (tmp_path / "s0" / "frames" / f"f_{k:05d}.jpg").write_bytes(b"x")
    e = preflight.estimate(pr, [("s0", "register"), ("s0", "train")])
    assert abs(e.gb - (2.0 + 1.2) * 0.25) < 1e-6                     # 1/4 of 4K
    assert abs(e.hours - (3.5 + 0.25 * 2.5)) < 1e-6                  # training x2.5 on an 8 GB card
    assert "8.0 GB GPU" in e.note or "8 GB GPU" in e.note


def test_disk_gate():
    assert preflight.Estimate(gb=10, free_gb=12).disk_ok
    assert not preflight.Estimate(gb=10, free_gb=11).disk_ok          # 15% margin
    assert preflight.Estimate(gb=10, free_gb=None).disk_ok            # unknown: do not block


def test_unextracted_section_uses_video_length(tmp_path):
    import cv2
    import numpy as np
    v = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    for _ in range(25):
        w.write(np.zeros((24, 32, 3), np.uint8))
    w.release()
    paths = SimpleNamespace(frames=tmp_path / "none")
    assert preflight.section_images(_Sec("a", "v.mp4"), paths, 1100, tmp_path) == 25
    assert preflight.section_images(_Sec("a", "missing.mp4"), paths, 1100, tmp_path) == 1100


# ---------- cli ----------
def test_unexpected_error_is_short_unless_debug(monkeypatch, capsys):
    def boom(a):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(cli, "cmd_status", boom)
    assert cli.main(["status", "x"]) == 2
    err = capsys.readouterr().err
    assert "unexpected error: RuntimeError: disk on fire" in err and "--debug" in err and "Traceback" not in err
    assert cli.main(["--debug", "status", "x"]) == 2           # same exit code, traceback printed (12-19)
    err = capsys.readouterr().err
    assert "Traceback" in err and "disk on fire" in err


def test_template_has_no_fake_tool_paths():
    assert "C:/tools" not in cli.TEMPLATE and "gpu_profile: auto" in cli.TEMPLATE


# ---------- tools_detect ----------
def test_linux_tool_names(tmp_path):
    for rel in ("colmap/bin/colmap", "brush/brush_app", "lfs/LichtFeld-Studio"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")
    found = td.best(td.find_tools([str(tmp_path)], env={"PATH": ""}, use_common=False))
    assert found["colmap"].endswith("colmap") and found["brush"].endswith("brush_app")
    assert found["lichtfeld"].endswith("LichtFeld-Studio")


def test_set_tool_line_keeps_other_lines():
    t = td.set_tool_line(cli.TEMPLATE, "brush", "/opt/brush/brush_app")
    assert "  brush: '/opt/brush/brush_app'" in t and "  colmap: null" in t


# ---------- gui ----------
def test_gui_answers_only_local_hosts(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from indoorgs.gui import server, workspace
    root = tmp_path / "p"
    workspace.new_project(root)
    c = TestClient(server.create_app(root))
    assert c.get("/api/project").status_code == 200
    assert c.get("/api/project", headers={"host": "evil.example:8765"}).status_code == 403
    assert c.get("/api/project", headers={"host": "127.0.0.1:8765"}).status_code == 200
    r = c.post("/api/project/switch", json={"path": str(root)}, headers={"origin": "http://evil.example"})
    assert r.status_code == 403
    r = c.post("/api/project/switch", json={"path": str(root)},
               headers={"host": "127.0.0.1:8765", "origin": "http://127.0.0.1:3000"})       # another local app
    assert r.status_code == 403
    assert c.get("/api/report?rebuild=1", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert c.get("/api/project", headers={"sec-fetch-site": "same-origin"}).status_code == 200


def test_bat_tool_refuses_cmd_metacharacters(tmp_path):
    from indoorgs.colmap import runner
    r = runner.run(["C:/COLMAP/COLMAP.bat", "feature_extractor", "--image_path", "F:/R&D/images"])
    assert r.code == 2 and "R&D" in r.tail[0]
    assert runner.bat_unsafe(["/usr/bin/colmap", "--image_path", "/data/R&D"]) is None
    assert runner.bat_unsafe(["C:/R&D/COLMAP/COLMAP.bat", "-h"]) == "C:/R&D/COLMAP/COLMAP.bat"   # the .bat path too


def test_input_inside_work_folder_is_not_moved(tmp_path):
    from indoorgs.colmap.runner import overlaps
    assert overlaps(tmp_path / "s" / "frames", tmp_path / "s" / "frames" / "x")
    assert overlaps(tmp_path / "s" / "frames", tmp_path / "s" / "frames")
    assert not overlaps(tmp_path / "photos", tmp_path / "s" / "frames")


def test_vram_env_override(monkeypatch):
    from indoorgs import gpu
    monkeypatch.setenv("INDOORGS_VRAM_GB", "8")
    assert gpu.detect_vram_gb() == 8 and gpu.joint_budget("32gb") == (3_000_000, "8gb")
    assert gpu.resolve("12gb") == "8gb"            # the override wins over project.yaml for section caps too (12-16 PC)
    monkeypatch.setenv("INDOORGS_VRAM_GB", "12")
    assert gpu.joint_budget("auto") == (5_000_000, "12gb")
