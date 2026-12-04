"""LingBot-Map 2.0 자동 실행 (poses 단계), check 점검, GUI 빠른 정합 토글 (12-04). 가짜 LingBot = 실제 출력 형식을 쓰는 작은 스크립트."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from a_fixtures import make_project
from indoorgs import lingbot as lb
from indoorgs.colmap import external_poses as xp
from indoorgs.colmap import runner
from indoorgs.project import Project
from indoorgs.stages import base
from indoorgs.stages.base import StageContext, run_all
from indoorgs.stages.poses import DONE, Poses, check_order, out_dir

FAKE_INFER = r'''
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser()
for k in ("--checkpoint", "--config", "--images", "--output"):
    ap.add_argument(k, required=True)
ap.add_argument("--no-depth", action="store_true")
ap.add_argument("--no-compile", action="store_true")
a = ap.parse_args()
out = Path(a.output)
if out.exists():
    print("output exists, refusing"); sys.exit(2)
log = os.environ.get("FAKE_LB_LOG")
if log:
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"argv": sys.argv[1:], "pythonpath": os.environ.get("PYTHONPATH", ""), "cwd": os.getcwd()}) + "\n")
mode = os.environ.get("FAKE_LB_MODE", "ok")
nat = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]
imgs = sorted((p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")), key=lambda p: nat(p.name))
if mode == "shuffle":
    imgs = imgs[::-1]
out.mkdir(parents=True)
man = {"status": "running", "image_paths": [str(p) for p in imgs], "input_wh": [512, 288], "pose_convention": "C2W",
       "scene_scale": "arbitrary", "completed_outputs": []}
(out / "manifest.json").write_text(json.dumps(man))
if mode == "fail":
    print("RuntimeError: CUDA out of memory"); sys.exit(1)
n = len(imgs)
K = np.array([[400.0, 0, 256], [0, 400.0, 144], [0, 0, 1]])
start = 0
for g in [min(8, n)] + [1] * max(0, n - 8):
    T = np.tile(np.eye(4), (g, 1, 1)); T[:, 0, 3] = 0.1 * np.arange(start, start + g)
    fn = "%06d_%06d.npz" % (start, start + g)
    np.savez(out / fn, poses_c2w=T.astype(np.float32), intrinsics=np.tile(K, (g, 1, 1)), raw_indices=np.arange(start, start + g))
    man["completed_outputs"].append(fn)
    start += g
man["status"] = "complete"
(out / "manifest.json").write_text(json.dumps(man))
print("done", n)
'''


def fake_lingbot(tmp: Path) -> dict:
    repo = tmp / "lingbot" / "lingbot-map-v2"
    (repo / "lingbot_map2").mkdir(parents=True)
    (repo / "infer.py").write_text(FAKE_INFER, encoding="utf-8")
    ck = tmp / "lingbot" / "checkpoints" / "base-streaming"
    ck.mkdir(parents=True)
    (ck / "model_weights.pt").write_bytes(b"w" * 100)
    (ck / "config.json").write_text("{}")
    return {"python": sys.executable, "repo": repo, "ck": ck}


def setup(tmp_path, monkeypatch, mode="external", extra_tools="", extra_reg=""):
    fk = fake_lingbot(tmp_path)
    root = make_project(tmp_path / "p", n_frames=12, extra_yaml=f"register: {{mode: {mode}{extra_reg}}}\n")
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace(
        "tools:\n", "tools:\n"
        f"  lingbot_python: '{Path(fk['python']).as_posix()}'\n"
        f"  lingbot_repo: '{fk['repo'].as_posix()}'\n"
        f"  lingbot_checkpoint: '{fk['ck'].as_posix()}'\n" + extra_tools, 1), encoding="utf-8")
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LB_LOG", str(log))
    monkeypatch.setenv("FAKE_LB_MODE", "ok")
    pj = Project(root)
    sec, paths = pj.sections()[0]
    logs: list[str] = []
    return root, StageContext(pj, sec, paths, logs.append), logs, log, fk


def calls(log: Path) -> list[dict]:
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


# ---------------------------------------------------------------- 단계
def test_stage_order_and_applies(tmp_path, monkeypatch):
    names = [s.name for s in base.all_stages()]
    assert names.index("prior") < names.index("poses") < names.index("register")
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch, mode="two_pass")
    assert not Poses().applies(ctx)                       # 기본 two_pass: 안 돎
    root, ctx, logs, log, fk = setup(tmp_path / "b", monkeypatch)
    assert Poses().applies(ctx)
    # 직접 둔 바깥 자세 (예전 자리 sections/<s>/external/manifest.json) 가 있으면 안 돎
    (ctx.paths.root / "external").mkdir(parents=True)
    (ctx.paths.root / "external" / "manifest.json").write_text("{}")
    assert not Poses().applies(ctx)
    root, ctx, logs, log, fk = setup(tmp_path / "c", monkeypatch, extra_reg=", external_poses: 'lb/{section}'")
    assert not Poses().applies(ctx)


def test_poses_run_writes_lingbot_output_and_register_reads_it(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    st = Poses()
    assert not st.is_done(ctx)
    r = st.run(ctx)
    assert r.ok, (r.message, logs)
    out = out_dir(ctx.paths)
    assert out == ctx.paths.root / "external" / "lingbot" and (out / DONE).is_file() and st.is_done(ctx)
    c = calls(log)
    assert len(c) == 1
    argv = c[0]["argv"]
    assert argv[argv.index("--images") + 1] == str(ctx.paths.frames)
    assert argv[argv.index("--output") + 1] == str(out)
    assert argv[argv.index("--checkpoint") + 1] == str(fk["ck"] / "model_weights.pt")
    assert argv[argv.index("--config") + 1] == str(fk["ck"] / "config.json")
    assert "--no-depth" in argv and ("--no-compile" in argv) == (os.name == "nt")
    # 이 python 에는 flashinfer 가 없음 -> 대체 모듈이 PYTHONPATH 맨 앞
    assert c[0]["pythonpath"].split(os.pathsep)[0] == str(lb.shim_dir())
    assert Path(c[0]["cwd"]).resolve() == fk["repo"].resolve()
    d = json.loads((out / DONE).read_text(encoding="utf-8"))
    assert d["frames"] == 12 and d["poses"] == 12 and d["frames_fp"] and "BY-NC" in d["license"]
    assert (ctx.project.logs / "s1_poses_lingbot.log").is_file()
    # register 기본 경로 = 이 폴더, 읽으면 사진 12장 모두
    from indoorgs.stages.register import external_path
    assert external_path(ctx) == out
    ep = xp.read_external(out, frames_dir=ctx.paths.frames)
    assert ep.names == sorted(f.name for f in ctx.paths.frames.glob("f_*.jpg"))


def test_poses_compile_flag_and_extra_args(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch, extra_reg=", lingbot_compile: false")
    seen = {}

    def fake_run(cmd, log_file=None, timeout=None, env=None, cwd=None, **kw):
        if "-c" in cmd:                                  # needs_shim 점검
            return runner.ToolResult(0, [lb.PROBE_TAG + json.dumps({"torch": "2.8", "flashinfer": "0.2.5"})])
        seen.update(cmd=cmd, timeout=timeout, env=env)
        return runner.ToolResult(1, ["boom"])
    monkeypatch.setattr(runner, "run", fake_run)
    r = Poses().run(ctx)
    assert not r.ok and "LingBot 실패" in r.message and "boom" in r.message
    assert "--no-compile" in seen["cmd"] and seen["timeout"] == 180 * 60
    if os.name != "nt":                                   # 진짜 flashinfer 가 있으면 대체 모듈 안 씀
        assert str(lb.shim_dir()) not in seen["env"].get("PYTHONPATH", "")


def test_poses_rerun_rules(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    pj = ctx.project
    assert run_all(pj, until="poses", echo=None)
    assert len(calls(log)) == 1
    assert run_all(pj, until="poses", echo=None)          # 끝났으면 건너뜀
    assert len(calls(log)) == 1
    # 설정이 바뀌면 알림만 (다시 안 돎)
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("mode: external", "mode: external, lingbot_args: ['--x']"),
                 encoding="utf-8")
    pj = Project(root)
    sec, paths = pj.sections()[0]
    msgs = []
    assert Poses().is_done(StageContext(pj, sec, paths, msgs.append)) and any("설정이 바뀜" in m for m in msgs)
    y.write_text(y.read_text(encoding="utf-8").replace(", lingbot_args: ['--x']", ""), encoding="utf-8")
    pj = Project(root)
    # --rerun poses: 이전 출력은 lingbot_prev_<시각> 으로, 새 폴더에 다시 (LingBot 은 있는 폴더를 거부)
    assert run_all(pj, until="poses", rerun="poses", echo=None)
    assert len(calls(log)) == 2
    ext = paths.root / "external"
    assert (ext / "lingbot" / DONE).is_file() and len(list(ext.glob("lingbot_prev_*"))) == 1
    # 사진이 바뀌면 알림
    (paths.frames / "f_00001_000000.jpg").write_bytes(b"other-bytes")
    msgs = []
    assert Poses().is_done(StageContext(pj, sec, paths, msgs.append)) and any("사진이 바뀜" in m for m in msgs)


def test_poses_failed_run_moved_aside_next_time(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_LB_MODE", "fail")
    r = Poses().run(ctx)
    assert not r.ok and "CUDA out of memory" in r.message
    out = out_dir(ctx.paths)
    assert out.is_dir() and not (out / DONE).exists()      # 실패 출력은 그대로 (지우지 않음)
    monkeypatch.setenv("FAKE_LB_MODE", "ok")
    r = Poses().run(ctx)
    assert r.ok, r.message
    assert len(list(out.parent.glob("lingbot_failed_*"))) == 1 and (out / DONE).is_file()


def test_poses_adopts_existing_complete_output(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    out = out_dir(ctx.paths)
    out.parent.mkdir(parents=True)
    import subprocess
    subprocess.run([sys.executable, str(fk["repo"] / "infer.py"), "--checkpoint", "x", "--config", "y",
                    "--images", str(ctx.paths.frames), "--output", str(out)], check=True, capture_output=True)
    n = len(calls(log))
    r = Poses().run(ctx)
    assert r.ok and "있던 출력" in r.message and len(calls(log)) == n
    assert json.loads((out / DONE).read_text(encoding="utf-8"))["adopted"] is True


def test_poses_order_check_and_missing_tools(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_LB_MODE", "shuffle")
    r = Poses().run(ctx)
    assert not r.ok and "순서" in r.message
    assert check_order(["a", "b"], ["a", "b", "c"]).startswith("LingBot 입력에 없는")
    assert check_order(["x", "a", "b"], ["a", "b"]) is None
    root2 = make_project(tmp_path / "q", n_frames=3, extra_yaml="register: {mode: external}\n")
    pj = Project(root2)
    sec, paths = pj.sections()[0]
    r = Poses().run(StageContext(pj, sec, paths, lambda m: None))
    assert not r.ok and "LingBot 못 씀" in r.message and "external_poses" in r.message


def test_config_lingbot_fields():
    from indoorgs.config import ConfigError, parse
    base_ = {"sections": [{"name": "s1", "video": "v.mp4"}]}
    c = parse(base_)
    assert c.tools.lingbot_python is None and c.register.mode == "two_pass" and c.register.lingbot_compile is None
    with pytest.raises(ConfigError):
        parse({**base_, "register": {"lingbot_timeout_min": 0}})
    with pytest.raises(ConfigError):
        parse({**base_, "register": {"lingbot_args": "--x"}})


# ---------------------------------------------------------------- 점검·찾기
def test_parse_probe():
    assert lb.parse_probe("hello\nINDOORGS_PROBE {\"torch\": \"2.8.0\", \"cuda\": true}\n") == {"torch": "2.8.0", "cuda": True}
    assert lb.parse_probe("Traceback\nboom") is None
    assert lb.parse_probe("INDOORGS_PROBE {broken") is None


def _tools(fk):
    from indoorgs.config import Tools
    return Tools(lingbot_python=fk["python"], lingbot_repo=str(fk["repo"]), lingbot_checkpoint=str(fk["ck"]))


def test_check_probe_results(tmp_path, monkeypatch):
    fk = fake_lingbot(tmp_path)
    out = {"text": ""}
    monkeypatch.setattr(runner, "run", lambda cmd, **kw: runner.ToolResult(0, out["text"].splitlines()))
    out["text"] = lb.PROBE_TAG + json.dumps({"python": "3.11.9", "torch": "2.8.0+cu128", "cuda": True, "gpu": "RTX 5090",
                                             "gpu_mem_gb": 31.4, "flashinfer_error": "ModuleNotFoundError"})
    c = lb.check(_tools(fk))
    assert c["ok"] and "RTX 5090" in c["summary"] and c["flashinfer"] == "대체 모듈"
    assert any("덜 받았" in w for w in c["warnings"])       # 가짜 가중치 100 바이트
    out["text"] = lb.PROBE_TAG + json.dumps({"torch": "2.8.0+cpu", "cuda": False})
    c = lb.check(_tools(fk))
    assert not c["ok"] and "CUDA 안 됨" in c["summary"]
    out["text"] = lb.PROBE_TAG + json.dumps({"torch_error": "ModuleNotFoundError('torch')"})
    assert "torch 못 읽음" in lb.check(_tools(fk))["summary"]
    out["text"] = "Traceback ...\nSyntaxError"
    assert "점검 실패" in lb.check(_tools(fk))["summary"]
    out["text"] = lb.PROBE_TAG + json.dumps({"torch": "2.8", "cuda": True, "gpu_mem_gb": 8.0})
    assert any("GPU 메모리 8.0" in w for w in lb.check(_tools(fk))["warnings"])
    from indoorgs.config import Tools
    c = lb.check(Tools())
    assert not c["configured"] and c["summary"] == "설정 안 됨"
    c = lb.check(Tools(lingbot_python=str(tmp_path / "nope.exe"), lingbot_repo=str(tmp_path)), run_probe=False)
    assert not c["ok"] and len(c["problems"]) == 4      # python·infer.py·가중치·config


def test_check_probe_real_subprocess(tmp_path):
    """진짜 점검 스크립트를 이 python 으로 (torch 가 없어도 형식은 읽혀야 함)."""
    d = lb.probe(sys.executable)
    assert "python" in d and ("torch" in d or "torch_error" in d)


def test_discover_and_init_yaml(tmp_path):
    fk = fake_lingbot(tmp_path)
    vpy = tmp_path / "lingbot" / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    vpy.parent.mkdir(parents=True)
    vpy.write_text("")
    f = lb.discover([tmp_path], env={})
    assert f == {"lingbot_python": str(vpy), "lingbot_repo": str(fk["repo"]), "lingbot_checkpoint": str(fk["ck"])}
    assert lb.discover([tmp_path / "none"], env={}) == {"lingbot_python": None, "lingbot_repo": None,
                                                        "lingbot_checkpoint": None}
    txt = lb.add_to_yaml("tools:\n  colmap: a\n  lichtfeld: null\ngpu_profile: 8gb\n", f)
    from indoorgs.config import parse
    import yaml
    d = yaml.safe_load(txt)
    assert d["tools"]["lingbot_repo"] == fk["repo"].as_posix() and d["gpu_profile"] == "8gb"
    parse({**d, "sections": [{"name": "s", "video": "v"}]})


def test_cli_check_reports_lingbot(tmp_path, monkeypatch, capsys):
    from indoorgs import cli
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "colmap_version", lambda exe: ("4.2.1", True))
    real = runner.run

    def fake(cmd, **kw):
        if "-c" in cmd:
            return runner.ToolResult(0, [lb.PROBE_TAG + json.dumps({"torch": "2.8.0", "cuda": False})])
        return real(cmd, **kw)
    monkeypatch.setattr(runner, "run", fake)
    cli.main(["check", str(root)])
    o = capsys.readouterr().out
    assert "LingBot  : 못 씀" in o and "CUDA 안 됨" in o and "BY-NC" in o and "poses 단계 실패" in o


# ---------------------------------------------------------------- GUI
def test_gui_lingbot_toggle_and_plan(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch, mode="two_pass")
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8") + "# 끝 주석\n", encoding="utf-8")
    probes = []

    def fake(cmd, **kw):
        probes.append(cmd)
        return runner.ToolResult(0, [lb.PROBE_TAG + json.dumps({"torch": "2.8.0", "cuda": True, "gpu": "RTX 5090",
                                                                "gpu_mem_gb": 31.4})])
    monkeypatch.setattr(runner, "run", fake)
    c = TestClient(create_app(root))
    plan = c.get("/api/run/plan").json()
    rows = {r["stage"]: r for r in plan["sections"][0]["stages"]}
    assert "poses" not in rows and rows["register"]["minutes"] == [120, 420]
    g = c.get("/api/settings/lingbot").json()
    assert g["enabled"] is False and g["available"] is True and "RTX 5090" in g["summary"] and "BY-NC" in g["license"]
    r = c.put("/api/settings/lingbot", json={"enabled": True})
    assert r.status_code == 200 and r.json()["enabled"] is True
    assert len(probes) == 1                                   # 점검은 서버 동안 한 번 (refresh=1 이면 다시)
    txt = y.read_text(encoding="utf-8")
    assert "mode: external" in txt and "# 끝 주석" in txt and Project(root).cfg.register.mode == "external"
    plan = c.get("/api/run/plan").json()
    rows = {r["stage"]: r for r in plan["sections"][0]["stages"]}
    assert rows["poses"]["minutes"] == [3, 15] and rows["register"]["minutes"] == [30, 90]
    assert "LingBot" in rows["poses"]["label"]
    assert c.put("/api/settings/lingbot", json={"enabled": "yes"}).status_code == 400
    r = c.put("/api/settings/lingbot", json={"enabled": False})
    assert r.json()["enabled"] is False and Project(root).cfg.register.mode == "two_pass"
    c.get("/api/settings/lingbot", params={"refresh": 1})
    assert len(probes) == 2
    st = c.get("/api/status").json()
    assert "poses" in st["stages"]
