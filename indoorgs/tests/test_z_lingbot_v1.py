"""LingBot-Map 1.0 fallback (Apache-2.0): version choice, batch_demo.py run + conversion, discovery, check, depth,
fingerprint. Fake 1.0 = small script writing what demo_render/batch_demo.py --no_render --save_predictions writes
(per-frame frame_%06d.npz under <output_folder>/<scene>, keys as demo.postprocess + prepare_for_visualization leave
them). Real 1.0 runs are not verified here (no GPU)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import test_v_lingbot as TV
from a_fixtures import make_project
from indoorgs import lingbot as lb
from indoorgs import lingbot_v1 as v1
from indoorgs.colmap import external_poses as xp
from indoorgs.colmap import runner
from indoorgs.config import ConfigError, Tools, parse
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.poses import DONE, Poses, out_dir

FAKE_BATCH = r'''
import argparse, glob, json, os, sys
import numpy as np
ap = argparse.ArgumentParser()
for k in ("--input_folder", "--output_folder", "--model_path", "--image_extension", "--mode"):
    ap.add_argument(k)
ap.add_argument("--keyframe_interval", type=int, default=1)
for k in ("--no_render", "--save_predictions", "--use_sdpa", "--compile"):
    ap.add_argument(k, action="store_true")
ap.add_argument("--num_scale_frames", type=int, default=8)
a = ap.parse_args()
log = os.environ.get("FAKE_LB_LOG")
if log:
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "v": 1}) + "\n")
mode = os.environ.get("FAKE_LB1_MODE", "ok")
os.makedirs(a.output_folder, exist_ok=True)
if mode == "noscene":
    print("No scenes to process."); sys.exit(0)
paths = []
for ext in a.image_extension.split(","):
    paths += glob.glob(os.path.join(a.input_folder, "*" + ext)) + glob.glob(os.path.join(a.input_folder, "*" + ext.upper()))
paths = sorted(set(paths))
if mode == "short":
    paths = paths[::2]
scene = os.path.basename(os.path.abspath(a.input_folder))
d = os.path.join(a.output_folder, scene)
os.makedirs(d, exist_ok=True)
if mode == "fail":
    print("Error processing %s: CUDA out of memory" % scene)
    json.dump({"results": [{"success": False}]}, open(os.path.join(a.output_folder, "batch_results.json"), "w"))
    sys.exit(1)
h, w = 294, 518
for i, p in enumerate(paths):
    c2w = np.eye(4); c2w[0, 3] = 0.1 * i
    yaw = 0.05 * i
    c2w[:3, :3] = [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]]
    w2c = np.linalg.inv(c2w)[:3, :4]
    K = np.array([[300.0, 0, w / 2], [0, 300.0, h / 2], [0, 0, 1]])
    np.savez(os.path.join(d, "frame_%06d.npz" % i), pose_enc=np.zeros(9, np.float32),
             depth=np.full((h, w, 1), 2.0 + i, np.float32), depth_conf=np.full((h, w), 3.0, np.float32),
             world_points=np.zeros((h, w, 3), np.float32), world_points_conf=np.ones((h, w), np.float32),
             extrinsic=w2c.astype(np.float32), intrinsic=K.astype(np.float32),
             images=np.zeros((3, h, w), np.float32))
json.dump({"results": [{"success": True}]}, open(os.path.join(a.output_folder, "batch_results.json"), "w"))
print("Predictions saved to %s/ (%d frames, 8 keys/frame)" % (d, len(paths)))
'''


def fake_v1(tmp: Path, name="lingbot-map") -> dict:
    repo = tmp / "lingbot" / name
    (repo / "lingbot_map").mkdir(parents=True)
    (repo / "demo_render").mkdir()
    (repo / "demo_render" / "batch_demo.py").write_text(FAKE_BATCH, encoding="utf-8")
    (repo / "demo.py").write_text("")
    ck = repo / "checkpoints"
    ck.mkdir()
    (ck / "lingbot-map.pt").write_bytes(b"w" * 100)
    return {"python": sys.executable, "repo": repo, "ck": ck / "lingbot-map.pt"}


def setup(tmp_path, monkeypatch, with_v2=False, version=None, extra_reg=""):
    fk = fake_v1(tmp_path)
    tools = (f"  lingbot1_python: '{Path(fk['python']).as_posix()}'\n"
             f"  lingbot1_repo: '{fk['repo'].as_posix()}'\n"
             f"  lingbot1_checkpoint: '{fk['ck'].as_posix()}'\n")
    if with_v2:
        f2 = TV.fake_lingbot(tmp_path / "v2")
        tools += (f"  lingbot_python: '{Path(f2['python']).as_posix()}'\n"
                  f"  lingbot_repo: '{f2['repo'].as_posix()}'\n"
                  f"  lingbot_checkpoint: '{f2['ck'].as_posix()}'\n")
    if version is not None:
        tools += f"  lingbot_version: {version}\n"
    root = make_project(tmp_path / "p", n_frames=12, extra_yaml=f"register: {{mode: external{extra_reg}}}\n")
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("tools:\n", "tools:\n" + tools, 1), encoding="utf-8")
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LB_LOG", str(log))
    monkeypatch.setenv("FAKE_LB_MODE", "ok")
    monkeypatch.setenv("FAKE_LB1_MODE", "ok")
    pj = Project(root)
    sec, paths = pj.sections()[0]
    logs: list[str] = []
    return root, StageContext(pj, sec, paths, logs.append), logs, log, fk


def calls(log: Path) -> list[dict]:
    return TV.calls(log)


# ---------------------------------------------------------------- stage: 1.0 run + conversion
def test_auto_falls_back_to_v1_and_register_reads_it(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    r = Poses().run(ctx)
    assert r.ok, (r.message, logs)
    assert any("2.0 unavailable" in m and "using LingBot-Map 1.0" in m for m in logs)
    assert any("LingBot-Map 1.0 (Apache-2.0" in m for m in logs)
    c = calls(log)
    assert len(c) == 1 and c[0]["v"] == 1
    argv = c[0]["argv"]
    out = out_dir(ctx.paths)
    assert argv[argv.index("--input_folder") + 1] == str(ctx.paths.frames)
    assert argv[argv.index("--output_folder") + 1] == str(out / v1.RAW)
    assert argv[argv.index("--model_path") + 1] == str(fk["ck"])
    assert argv[argv.index("--keyframe_interval") + 1] == "1"            # 12 frames <= 320
    assert "--no_render" in argv and "--save_predictions" in argv and "--compile" not in argv
    assert argv[argv.index("--mode") + 1] == "streaming"
    assert "--use_sdpa" in argv                                            # this python has no flashinfer
    assert Path(c[0]["cwd"]).resolve() == fk["repo"].resolve()
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["lingbot_version"] == 1 and man["resize"] == xp.RESIZE_V1 and man["input_wh"] == [518, 294]
    assert man["status"] == "complete" and len(man["image_paths"]) == 12
    ep = xp.read_external(out, frames_dir=ctx.paths.frames)
    assert ep.names == sorted(f.name for f in ctx.paths.frames.glob("f_*.jpg"))
    assert ep.info["lingbot_version"] == 1 and "Apache-2.0" in ep.info["license"]
    # c2w = inverse of the world-to-camera extrinsic the fake wrote
    T = ep.c2w[ep.names[5]]
    assert abs(T[0, 3] - 0.5) < 1e-5 and abs(T[0, 2] - np.sin(0.25)) < 1e-5
    d = json.loads((out / DONE).read_text(encoding="utf-8"))
    assert d["lingbot_version"] == 1 and "Apache" in d["license"] and d["settings"]["version"] == 1
    assert (out / v1.RAW / "frames" / "frame_000011.npz").is_file()       # raw 1.0 output kept


def test_v1_keyframe_interval_rule():
    assert [v1.keyframe_interval(n) for n in (1, 320, 321, 640, 641, 1100)] == [1, 1, 2, 2, 3, 4]
    cmd = v1.command({"python": "py", "script": "c/demo_render/batch_demo.py", "weights": "w.pt"}, Path("f"),
                     Path("o"), 1100, False, True, ["--num_scale_frames", 2])
    assert cmd[:2] == ["py", "c/demo_render/batch_demo.py"] and cmd[cmd.index("--keyframe_interval") + 1] == "4"
    assert "--use_sdpa" not in cmd and "--compile" in cmd and cmd[-2:] == ["--num_scale_frames", "2"]


def test_version_choice(tmp_path, monkeypatch):
    # both installed, auto -> 2.0
    root, ctx, logs, log, fk = setup(tmp_path / "a", monkeypatch, with_v2=True)
    assert lb.select(ctx.project.cfg.tools, ctx.project.root)["version"] == 2
    assert Poses().run(ctx).ok and "v" not in calls(log)[0]                # the 2.0 fake infer.py ran
    # both installed, lingbot_version 1 -> 1.0
    root, ctx, logs, log, fk = setup(tmp_path / "b", monkeypatch, with_v2=True, version=1)
    assert ctx.project.cfg.tools.lingbot_version == "1"
    assert Poses().run(ctx).ok and calls(log)[0]["v"] == 1
    # only 1.0, lingbot_version 2 -> unavailable (no silent swap)
    root, ctx, logs, log, fk = setup(tmp_path / "c", monkeypatch, version=2)
    r = Poses().run(ctx)
    assert not r.ok and "LingBot unavailable" in r.message and "lingbot_python" in r.message and not calls(log)


def test_v2_failure_does_not_switch_to_v1(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch, with_v2=True)
    monkeypatch.setenv("FAKE_LB_MODE", "fail")
    r = Poses().run(ctx)
    assert not r.ok and "CUDA out of memory" in r.message
    assert "1.0 is installed too but was not tried" in r.message and "lingbot_version: 1" in r.message
    assert all("v" not in c for c in calls(log))                           # 1.0 never ran


def test_v1_failures(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_LB1_MODE", "fail")
    r = Poses().run(ctx)
    assert not r.ok and "LingBot failed" in r.message and "out of memory" in r.message
    assert "not tried" not in r.message
    monkeypatch.setenv("FAKE_LB1_MODE", "noscene")                         # exit 0 but nothing saved
    r = Poses().run(ctx)
    assert not r.ok and "no LingBot-Map 1.0 predictions" in r.message
    assert len(list(out_dir(ctx.paths).parent.glob("lingbot_failed_*"))) == 1   # moved aside, not deleted
    monkeypatch.setenv("FAKE_LB1_MODE", "short")                           # fewer predictions than images
    r = Poses().run(ctx)
    assert not r.ok and "6 predictions for 12 images" in r.message


def test_v1_leftover_raw_is_converted_and_adopted(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    out = out_dir(ctx.paths)
    out.mkdir(parents=True)
    import subprocess
    subprocess.run([sys.executable, str(fk["repo"] / v1.SCRIPT), "--input_folder", str(ctx.paths.frames),
                    "--output_folder", str(out / v1.RAW), "--model_path", "x", "--image_extension", ".jpg"],
                   check=True, capture_output=True)
    n = len(calls(log))
    r = Poses().run(ctx)
    assert r.ok and "existing output" in r.message and len(calls(log)) == n
    assert json.loads((out / DONE).read_text(encoding="utf-8"))["adopted"] is True


def test_v1_depth_digest_uses_v1_resize(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch, extra_reg=", lingbot_depth: true, lingbot_depth_stride: 4")
    r = Poses().run(ctx)
    assert r.ok and "depth" in r.message, r.message
    out = out_dir(ctx.paths)
    ds = xp.read_lingbot_depth(out, stride=4, image_wh=(3840, 2160))
    assert ds.info["resize"] == xp.RESIZE_V1 and ds.depth_wh == (518, 294) and len(ds) == 4   # 0, 4, 8 + last
    assert float(ds.depth[1].mean()) == pytest.approx(6.0)                 # image #4: depth 2 + 4
    fresh = xp.read_lingbot_depth(out, stride=4, use_store=False)
    assert fresh.info["resize"] == xp.RESIZE_V1


# ---------------------------------------------------------------- resize math, fingerprint
def test_v1_resize_math():
    sx, sy, left, top = xp.cover_crop((3840, 2160), (518, 294), xp.RESIZE_V1)
    assert (left, top) == (0, 0) and sx == pytest.approx(518 / 3840) and sy == pytest.approx(294 / 2160)
    # 2.0 cover rule on the same sizes would crop 2 px: the modes really differ
    assert xp.cover_crop((3840, 2160), (518, 294))[2] == 2
    # portrait 1080x1920: resized to 518x924, center 518 rows kept
    sx, sy, left, top = xp.cover_crop((1080, 1920), (518, 518), xp.RESIZE_V1)
    assert top == (924 - 518) // 2 and sy == pytest.approx(924 / 1920)
    assert xp.crop_kept((1080, 1920), (518, 518), xp.RESIZE_V1)[1] == pytest.approx(518 / 924)
    K = np.array([[300.0, 0, 259], [0, 300.0, 147], [0, 0, 1]])
    Ko = xp.rescale_K(K, (3840, 2160), (518, 294), xp.RESIZE_V1)
    assert Ko[0, 2] == pytest.approx(1920) and Ko[1, 2] == pytest.approx(1080)
    assert Ko[0, 0] == pytest.approx(300 * 3840 / 518)
    x, y = xp.depth_to_image_px(np.array([0.0]), np.array([0.0]), (3840, 2160), (518, 294), None, xp.RESIZE_V1)
    u, v = xp.image_to_depth_px(x, y, (3840, 2160), (518, 294), None, xp.RESIZE_V1)
    assert abs(u[0]) < 1e-9 and abs(v[0]) < 1e-9


def test_fingerprint_changes_with_version_and_v2_is_unchanged():
    T = {"a.jpg": np.eye(4)}
    old = xp.ExternalPoses("lingbot", ["a.jpg"], T)                       # as written before versions existed
    v2 = xp.ExternalPoses("lingbot", ["a.jpg"], T, info={"lingbot_version": 2})
    one = xp.ExternalPoses("lingbot", ["a.jpg"], T, info={"lingbot_version": 1})
    assert old.fingerprint() == v2.fingerprint() != one.fingerprint()


def test_switching_version_is_a_settings_change(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch, with_v2=True, version=1)
    assert Poses().run(ctx).ok
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("lingbot_version: 1", "lingbot_version: auto"), encoding="utf-8")
    pj = Project(root)
    sec, paths = pj.sections()[0]
    msgs: list[str] = []
    assert Poses().is_done(StageContext(pj, sec, paths, msgs.append)) and any("settings changed" in m for m in msgs)


# ---------------------------------------------------------------- discovery, check, config, trust
def _venv(d: Path) -> Path:
    p = d / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    p.parent.mkdir(parents=True)
    p.write_text("")
    return p


def test_discover_v1_separately_from_v2(tmp_path):
    f2 = TV.fake_lingbot(tmp_path)                       # tmp/lingbot/lingbot-map-v2 (+ tmp/lingbot/checkpoints)
    f1 = fake_v1(tmp_path)                               # tmp/lingbot/lingbot-map
    _venv(tmp_path / "lingbot")                          # shared parent venv: given to neither
    py1 = _venv(f1["repo"])
    d1 = lb.discover([tmp_path], env={}, version=1)
    assert d1 == {"lingbot1_python": str(py1), "lingbot1_repo": str(f1["repo"]), "lingbot1_checkpoint": str(f1["ck"])}
    d2 = lb.discover([tmp_path], env={})
    assert d2 == {"lingbot_python": None, "lingbot_repo": str(f2["repo"]), "lingbot_checkpoint": str(f2["ck"])}
    assert not v1.is_repo(f2["repo"]) and not lb._is_repo(f1["repo"])
    # stage-1 checkpoint is never picked, and is refused when set by hand
    (f1["ck"]).rename(f1["ck"].with_name(v1.NOT_WEIGHTS))
    assert lb.discover([tmp_path], env={}, version=1)["lingbot1_checkpoint"] is None
    r = v1.resolve(Tools(lingbot1_python=sys.executable, lingbot1_repo=str(f1["repo"]),
                         lingbot1_checkpoint=str(f1["ck"].with_name(v1.NOT_WEIGHTS))))
    assert any("stage-1" in x for x in r["problems"])
    txt = lb.add_to_yaml("tools:\n  colmap: a\n  lichtfeld: null\n", d1)
    txt = lb.add_to_yaml(txt, {**d2, "lingbot_python": "/x/python"})
    import yaml
    d = yaml.safe_load(txt)
    assert d["tools"]["lingbot1_repo"] == f1["repo"].as_posix() and d["tools"]["lingbot_repo"] == f2["repo"].as_posix()
    assert "Apache-2.0" in txt and "BY-NC" in txt
    parse({**d, "sections": [{"name": "s", "video": "v"}]})


def test_check_v1_probe(tmp_path, monkeypatch):
    f1 = fake_v1(tmp_path)
    t = Tools(lingbot1_python=f1["python"], lingbot1_repo=str(f1["repo"]), lingbot1_checkpoint=str(f1["ck"]))
    seen = {}

    def fake_run(cmd, **kw):
        seen["code"] = cmd[-1]
        return runner.ToolResult(0, [lb.PROBE_TAG + json.dumps(seen["out"])])
    monkeypatch.setattr(runner, "run", fake_run)
    seen["out"] = {"torch": "2.8.0", "cuda": True, "gpu": "RTX 3060 Ti", "gpu_mem_gb": 8.0, "lingbot_map": True,
                   "viser": "1.0"}
    c = lb.check(t)
    assert c["ok"] and c["version"] == 1 and "Apache-2.0" in c["license"] and "LingBot-Map 1.0" in c["summary"]
    assert "2.0 unavailable" in c["fallback"] and c["flashinfer"] == "sdpa" and "config" not in c["paths"]
    assert "import lingbot_map" in seen["code"] and "import viser" in seen["code"]
    assert any("--num_scale_frames" in w for w in c["warnings"])
    seen["out"] = {"torch": "2.8.0", "cuda": True, "lingbot_map_error": "ModuleNotFoundError", "viser_error": "x"}
    c = lb.check(t)
    assert not c["ok"] and any("lingbot_map does not import" in p for p in c["problems"])
    assert any("[vis]" in p for p in c["problems"])
    # neither installed but both configured: both lists of problems, labelled
    c = lb.check(Tools(lingbot_python="/nope", lingbot1_python="/nope1"), run_probe=False)
    assert not c["ok"] and any(p.startswith("2.0:") for p in c["problems"]) and any(
        p.startswith("1.0:") for p in c["problems"])
    assert "lingbot1_python" in lb.check(Tools())["problems"][0]


def test_cli_check_shows_version_and_license(tmp_path, monkeypatch, capsys):
    from indoorgs import cli
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "colmap_version", lambda exe: ("4.2.1", True))
    monkeypatch.setattr(runner, "run", lambda cmd, **kw: runner.ToolResult(0, [lb.PROBE_TAG + json.dumps(
        {"torch": "2.8.0", "cuda": True, "lingbot_map": True, "viser": "1"})]))
    cli.main(["check", str(root), "--trust"])
    o = capsys.readouterr().out
    assert "version : 1.0 will be used (tools.lingbot_version: auto)" in o
    assert "Apache-2.0" in o and "commercial use allowed" in o


def test_config_and_trust_fields():
    b = {"sections": [{"name": "s1", "video": "v.mp4"}]}
    assert parse(b).tools.lingbot_version == "auto" and parse(b).tools.lingbot1_python is None
    assert parse({**b, "tools": {"lingbot_version": 2}}).tools.lingbot_version == "2"
    for bad in (3, "v1", True):
        with pytest.raises(ConfigError):
            parse({**b, "tools": {"lingbot_version": bad}})
    from indoorgs import trust
    c = parse({**b, "tools": {"lingbot1_python": "/x/py", "lingbot1_repo": "/x/r", "lingbot1_checkpoint": "/x/w.pt"}})
    assert {"lingbot1_python", "lingbot1_repo", "lingbot1_checkpoint"} <= set(trust.program_paths(c))


def test_docs_v1():
    docs = Path(__file__).resolve().parents[1] / "docs"
    t = (docs / "LINGBOT_V1.md").read_text(encoding="utf-8")
    for s in ("huggingface.co/robbyant/lingbot-map", "apache-2.0", "batch_demo.py", "--save_predictions", "unverified"):
        assert s.lower() in t.lower(), s
