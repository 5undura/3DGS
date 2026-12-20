"""LingBot path review (12-20): register redone when external poses change, relative tools.lingbot_* paths, damaged
depth npz, bad intrinsics, timeout vs killed, discover keeps one install, invalid poses dropped."""
from __future__ import annotations

import json
import os
import signal
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

import test_r_external as TR
import test_v_lingbot as TV
from indoorgs import lingbot as lb
from indoorgs.colmap import external_poses as xp
from indoorgs.colmap import runner
from indoorgs.stages.base import StageContext, run_all
from indoorgs.stages.poses import DONE, Poses, failure_message, out_dir
from indoorgs.stages.register import Register

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _traj(n=12):
    R = np.tile(np.eye(3), (n, 1, 1))
    C = np.stack([0.1 * np.arange(n), np.zeros(n), np.zeros(n)], 1)
    return TR.names_for(n), R, C


def _edit_npz(path: Path, **change):
    z = dict(np.load(path))
    for k, f in change.items():
        z[k] = f(z[k]) if callable(f) else f
    np.savez(path, **z)


def _corrupt_member(path: Path, member: str):
    with zipfile.ZipFile(path) as zf:
        off = zf.getinfo(member).header_offset + 120
    b = bytearray(path.read_bytes())
    b[off] ^= 0xFF
    path.write_bytes(bytes(b))


# ---------------------------------------------------------------- 1) register keeps old poses
def test_register_redone_when_external_poses_change(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = TR._ext_setup(tmp_path, monkeypatch)
    assert Register().run(ctx).ok
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["external"]["fingerprint"] and info["external"]["source_id"]
    ctx, logs = TR._ctx(root)
    assert Register().is_done(ctx) and Register().stale_settings(ctx) is None
    d = ctx.paths.root / "external"
    # rewritten with the same poses (new mtime): still done
    _edit_npz(d / "000008_000009.npz")
    ctx, logs = TR._ctx(root)
    assert Register().is_done(ctx) and Register().stale_settings(ctx) is None
    # poses changed: not done, stale_settings says so
    _edit_npz(d / "000008_000009.npz", poses_c2w=lambda P: P + np.array([[0, 0, 0, 5.0]] + [[0] * 4] * 3, np.float32))
    ctx, logs = TR._ctx(root)
    assert not Register().is_done(ctx)
    assert any("external poses changed" in m for m in logs)
    assert "external poses changed" in (Register().stale_settings(ctx) or "")
    # --rerun: still "done" so run_all moves the old result aside itself
    ctx.rerun = True
    assert Register().is_done(ctx)
    # a plain run redoes from matching and keeps the old data aside
    ctx, logs = TR._ctx(root)
    fake.calls.clear()
    assert Register().run(ctx).ok
    assert fake.names()[:2] == ["feature_extractor", "sequential_matcher"]
    assert list(ctx.paths.data.parent.glob("data_*"))
    ctx, logs = TR._ctx(root)
    assert Register().is_done(ctx)


def test_register_done_after_failed_rerun_poses_then_plain_run(tmp_path, monkeypatch):
    """--rerun poses fails, the next plain run makes new LingBot output with other poses: register must not stay done."""
    root, ctx, logs, log, fk = TV.setup(tmp_path, monkeypatch)
    assert Poses().run(ctx).ok
    out = out_dir(ctx.paths)
    ex = {"fingerprint": xp.read_lingbot(out, frames_dir=ctx.paths.frames).fingerprint(), "path": str(out),
          "source_id": "old"}
    ctx.paths.data_model.mkdir(parents=True)
    ctx.paths.colmap.mkdir(parents=True, exist_ok=True)
    (ctx.paths.colmap / "register.json").write_text(json.dumps({"mode": "external", "external": ex}), encoding="utf-8")
    assert Register().is_done(ctx)                        # same poses, other file stamps: compared by content
    monkeypatch.setenv("FAKE_LB_MODE", "fail")
    assert not run_all(ctx.project, until="poses", rerun="poses", echo=None)
    monkeypatch.setenv("FAKE_LB_MODE", "ok")
    infer = fk["repo"] / "infer.py"                       # next LingBot run gives other poses
    infer.write_text(infer.read_text(encoding="utf-8").replace("T[:, 0, 3] = 0.1 *", "T[:, 0, 3] = 0.3 *"),
                     encoding="utf-8")
    assert run_all(ctx.project, until="poses", echo=None)
    msgs = []
    assert not Register().is_done(StageContext(ctx.project, ctx.section, ctx.paths, msgs.append))
    assert any("external poses changed" in m for m in msgs)


# ---------------------------------------------------------------- 2) relative tool paths
def test_relative_lingbot_paths_resolved_absolute(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = TV.setup(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    t = ctx.project.cfg.tools
    t.lingbot_repo = "lingbot/lingbot-map-v2"                         # relative to the current folder only
    t.lingbot_checkpoint = os.path.relpath(fk["ck"], ctx.project.root)   # relative to the project folder
    r = lb.resolve(t, ctx.project.root)
    assert r["problems"] == []
    for k in ("python", "repo", "infer", "weights", "config"):
        assert Path(r[k]).is_absolute(), (k, r[k])
    assert Path(r["weights"]) == (fk["ck"] / lb.WEIGHTS).absolute()
    res = Poses().run(ctx)
    assert res.ok, res.message
    c = TV.calls(log)[-1]
    assert Path(c["cwd"]).resolve() == fk["repo"].resolve()
    a = c["argv"]
    for opt in ("--checkpoint", "--config"):
        assert Path(a[a.index(opt) + 1]).is_absolute() and Path(a[a.index(opt) + 1]).is_file()
    assert lb.abs_path(None) is None and lb.abs_path(str(tmp_path)) == str(tmp_path)


# ---------------------------------------------------------------- 3) damaged depth npz
def test_damaged_depth_is_external_pose_error(tmp_path):
    names, R, C = _traj()
    o = TR.write_lingbot(tmp_path / "f", names, R, C)
    _corrupt_member(o / "000009_000010.npz", "depth.npy")
    assert len(xp.read_lingbot(o)) == 12                  # poses still readable
    with pytest.raises(xp.ExternalPoseError, match="cannot read depth"):
        xp.read_lingbot_depth(o, stride=1)
    # no raw_indices and a name that is not <start>_<end>.npz
    o2 = TR.write_lingbot(tmp_path / "g", names, R, C)
    z = dict(np.load(o2 / "000009_000010.npz"))
    z.pop("raw_indices")
    np.savez(o2 / "odd.npz", **z)
    man = json.loads((o2 / "manifest.json").read_text(encoding="utf-8"))
    man["completed_outputs"] = [f if f != "000009_000010.npz" else "odd.npz" for f in man["completed_outputs"]]
    (o2 / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(xp.ExternalPoseError, match="raw_indices"):
        xp.read_lingbot_depth(o2, stride=1)
    # damaged depth store
    bad = tmp_path / xp.DEPTH_STORE
    bad.write_bytes(b"PK\x03\x04garbage")
    with pytest.raises(xp.ExternalPoseError):
        xp.read_depth_store(bad)


def test_poses_adoption_with_damaged_depth_is_warning_only(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = TV.setup(tmp_path, monkeypatch, extra_reg=", lingbot_depth: true")
    names = sorted(f.name for f in ctx.paths.frames.glob("f_*.jpg"))
    n = len(names)
    out = out_dir(ctx.paths)
    TR.write_lingbot(out, names, np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3)))
    _corrupt_member(out / "000008_000009.npz", "depth.npy")     # image 8: kept by lingbot_depth_stride 4
    r = Poses().run(ctx)
    assert r.ok and "existing output" in r.message, r.message
    assert (out / DONE).is_file()
    assert any("depth digest failed" in m for m in logs)


# ---------------------------------------------------------------- 4) intrinsics
def test_intrinsics_count_and_bad_K(tmp_path):
    names, R, C = _traj()
    o = TR.write_lingbot(tmp_path / "c", names, R, C)
    _edit_npz(o / "000000_000008.npz", intrinsics=lambda K: K[:4])
    with pytest.raises(xp.ExternalPoseError, match="intrinsics has 4 entries"):
        xp.read_lingbot(o)
    o = TR.write_lingbot(tmp_path / "b", names, R, C)

    def nan_first(K):
        K = K.copy()
        K[0] = np.nan
        return K

    def neg_first(K):
        K = K.copy()
        K[0, 0, 0] = -5
        return K
    _edit_npz(o / "000009_000010.npz", intrinsics=nan_first)
    _edit_npz(o / "000010_000011.npz", intrinsics=neg_first)
    ep = xp.read_lingbot(o, image_wh=(512, 288))
    assert ep.focal() == pytest.approx(400.0) and len(ep) == 12 and len(ep.K) == 10
    assert ep.info["bad_K_dropped"] == 2 and any("intrinsics" in m for m in xp.pose_notes(ep))
    ep.K = {"a": np.full((3, 3), np.nan)}
    assert ep.focal() is None


# ---------------------------------------------------------------- 5) timeout vs killed
def test_runner_sets_timed_out_flag():
    r = runner.run([sys.executable, "-c", "import time\ntime.sleep(60)\n"], timeout=0.5)
    assert r.code == -9 and r.timed_out
    r = runner.run([sys.executable, "-c", "print('hi')"], timeout=30)
    assert r.ok and not r.timed_out


def test_poses_sigkill_is_not_called_timeout(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = TV.setup(tmp_path, monkeypatch)
    kill = ("os.kill(os.getpid(), signal.SIGKILL)" if os.name != "nt"
            else "os._exit(137)")                                  # Windows: no SIGKILL; 137 = 128+9 as a shell reports it
    (fk["repo"] / "infer.py").write_text(
        f"import os, signal\nprint('loading')\n{kill}\n", encoding="utf-8")
    r = Poses().run(ctx)
    assert not r.ok and "killed" in r.message and "out of memory" in r.message
    assert "timeout" not in r.message


def test_failure_message_timeout_only_when_timed_out():
    from indoorgs.config import RegisterCfg
    rc = RegisterCfg()
    m = failure_message(runner.ToolResult(-9, ["x", "stopped: timeout"], timed_out=True), rc, "s1", 100)
    assert "timeout" in m and "lingbot_timeout_min" in m
    m = failure_message(runner.ToolResult(-9, ["x"]), rc, "s1", 100)
    assert "killed" in m and "lingbot_timeout_min" not in m
    m = failure_message(runner.ToolResult(1, ["RuntimeError: CUDA out of memory"]), rc, "s1", 100)
    assert "exit code 1" in m and "fewer images" in m


# ---------------------------------------------------------------- 6) discover
def _repo(d: Path, ck_inside=False):
    (d / "lingbot_map2").mkdir(parents=True)
    (d / lb.INFER).write_text("")
    ck = (d if ck_inside else d.parent) / "checkpoints" / "base-streaming"
    ck.mkdir(parents=True, exist_ok=True)
    (ck / lb.WEIGHTS).write_bytes(b"x")
    return ck


def _venv(d: Path) -> Path:
    p = d / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    p.parent.mkdir(parents=True)
    p.write_text("")
    return p


def test_discover_keeps_one_install(tmp_path):
    root = tmp_path / "tools"
    repo = root / "lingbot-map-v2"
    ck = _repo(repo, ck_inside=True)
    _venv(root)                                            # next to the clone: accepted only if none inside
    inner = _venv(repo)
    f = lb.discover([root], env={"PATH": ""})
    assert f == {"lingbot_python": str(inner), "lingbot_repo": str(repo), "lingbot_checkpoint": str(ck)}
    # a lone venv in an earlier root (no clone there) is not mixed with another install's clone
    a = tmp_path / "a" / "lingbot"
    _venv(a)
    b = tmp_path / "b" / "lingbot"
    rb = b / "lingbot-map-v2"
    ckb = _repo(rb)
    f = lb.discover([a, b], env={"PATH": ""})
    assert f == {"lingbot_python": None, "lingbot_repo": str(rb), "lingbot_checkpoint": str(ckb)}
    # a complete install later wins over an incomplete one earlier
    c = tmp_path / "c" / "lingbot"
    rc_ = c / "lingbot-map-v2"
    ckc = _repo(rc_)
    pyc = _venv(c)
    f = lb.discover([b, c], env={"PATH": ""})
    assert f == {"lingbot_python": str(pyc), "lingbot_repo": str(rc_), "lingbot_checkpoint": str(ckc)}
    assert lb.discover([a], env={"PATH": ""}) == {"lingbot_python": None, "lingbot_repo": None,
                                                    "lingbot_checkpoint": None}


# ---------------------------------------------------------------- 7) docs
def test_docs_shim_path_and_lingbot_sections():
    for f in ("USAGE.md", "USAGE_EN.md"):
        t = (DOCS / f).read_text(encoding="utf-8")
        assert "experiments\\lingbot\\flashinfer_shim" not in t and "experiments/lingbot/flashinfer_shim" not in t
        assert "_vendor/flashinfer_shim" in t
    en = (DOCS / "USAGE_EN.md").read_text(encoding="utf-8")
    assert "download_model.py" in en or "model_weights.pt" in en
    tr = (DOCS / "TROUBLESHOOTING.md").read_text(encoding="utf-8")
    for s in ("LingBot unavailable", "poses_c2w", "out of memory"):
        assert s in tr


# ---------------------------------------------------------------- 8) invalid poses dropped
def test_non_rotation_pose_dropped_and_all_invalid_message(tmp_path):
    names, R, C = _traj()
    o = TR.write_lingbot(tmp_path / "d", names, R, C)

    def zero_rot(P):
        P = P.copy()
        P[0, :3, :3] = 0
        return P
    _edit_npz(o / "000009_000010.npz", poses_c2w=zero_rot)
    ep = xp.read_lingbot(o)
    assert len(ep) == 11 and names[9] not in ep.c2w
    assert ep.info["invalid_dropped"] == 1 and any("not rotations" in m for m in xp.pose_notes(ep))
    o = TR.write_lingbot(tmp_path / "a", names, R, C * np.nan)
    with pytest.raises(xp.ExternalPoseError, match="every LingBot pose was invalid"):
        xp.read_lingbot(o)
    # wrong format (no poses_c2w): a clear version / format message
    o = TR.write_lingbot(tmp_path / "v", names, R, C)
    z = dict(np.load(o / "000000_000008.npz"))
    z["poses"] = z.pop("poses_c2w")
    np.savez(o / "000000_000008.npz", **z)
    with pytest.raises(xp.ExternalPoseError, match="not LingBot-Map 2.0"):
        xp.read_lingbot(o)


def test_dropped_pose_count_in_register_json_and_report(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = TR._ext_setup(tmp_path, monkeypatch)
    d = ctx.paths.root / "external"
    for k in range(9, 12):
        _edit_npz(d / f"{k:06d}_{k + 1:06d}.npz", poses_c2w=lambda P: P * np.nan)
    ctx, logs = TR._ctx(root)
    assert Register().run(ctx).ok
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["external"]["input"]["nonfinite_dropped"] == 3
    from indoorgs.stages import report
    html = report.build_html(ctx.project)
    assert "External poses left out" in html
