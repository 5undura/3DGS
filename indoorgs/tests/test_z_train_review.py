"""12-20 training-path review: finishing a trained run without retraining, small-GPU profiles, out-of-memory hint,
--help exit code, trainer version pin, iteration count from extra_args, finetune pass-through and eval leakage,
backdrop colours without eval images, early stop, failed-folder note, atomic copy, orphaned trainers."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from indoorgs import gpu
from indoorgs.colmap import model as cm, runner
from indoorgs.colmap.runner import ToolResult
from indoorgs.project import Project
from indoorgs.stages import finetune as ft
from indoorgs.stages.base import StageContext
from indoorgs.stages.train import (Train, align_intervals, cmd_value, failed_folders_note, link_or_copy,
                                   override_args, RUN_JSON)
from indoorgs.trainers import REGISTRY
from indoorgs.trainers.base import looks_oom, result_iteration
from a_fixtures import FakeRunner, arg, make_model, make_project, write_brush_ply

BRUSH_HELP = " ".join(REGISTRY["brush"].required_options) + " brush 0.3.0"


def setup(tmp_path, preset="fast", eval_split=True, extra=""):
    root = make_project(tmp_path / "p", extra_yaml=f"train: {{trainer: brush, preset: {preset}, "
                                                   f"eval_split: {str(eval_split).lower()}{extra}}}\n")
    p = Project(root)
    sec, paths = p.sections()[0]
    cm.write_model(make_model(10), paths.data_clean / "sparse" / "0")
    img = np.dstack([np.tile(np.linspace(0, 255, 64), (48, 1))] * 3).astype(np.uint8)
    (paths.data_clean / "images").mkdir()
    for i in range(10):
        cv2.imencode(".jpg", img)[1].tofile(str(paths.data_clean / "images" / f"f_{i + 1:05d}_{i * 10:06d}.jpg"))
    logs = []
    return p, StageContext(p, sec, paths, logs.append), img, logs


def brush_fake(img, help_text=BRUSH_HELP, export_at=None, fail=None):
    """Fake Brush: --help / --version answer help_text; training writes export_<N>.ply and one eval render."""
    calls = []

    def brush(cmd):
        if "--help" in cmd or "--version" in cmd:
            return ToolResult(0, [help_text])
        calls.append(cmd)
        if fail is not None:
            return fail
        out = Path(arg(cmd, "--export-path"))
        n = export_at or int(cmd_value(cmd, "--total-steps"))
        write_brush_ply(out / f"export_{n}.ply", 50, opacity_logit=2.0)
        (out / f"eval_{n}").mkdir()
        cv2.imencode(".png", img)[1].tofile(str(out / f"eval_{n}" / "f_00001_000000.png"))
        return 0

    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": brush}
    return fake, calls


# ---------- 1: a finished training is finished, not retrained ----------
def test_failing_evaluation_keeps_run_and_next_run_only_evaluates(tmp_path, monkeypatch):
    p, ctx, img, logs = setup(tmp_path)
    fake, calls = brush_fake(img)
    monkeypatch.setattr(runner, "run", fake)
    ad = REGISTRY["brush"]

    def boom(*a, **k):
        raise RuntimeError("render compare crashed")
    monkeypatch.setattr(ad, "evaluate", boom)
    res = Train().run(ctx)
    run = ctx.paths.train_run("brush", "fast")
    assert not res.ok and "evaluation failed" in res.message and "no retraining" in res.message
    assert (run / "splat.ply").exists() and (run / RUN_JSON).exists()
    assert not (run / "stats.json").exists() and not (run / "eval.json").exists()
    assert not any("_failed_" in d.name for d in ctx.paths.train.iterdir())
    assert not Train().is_done(ctx)
    # fill / merge do not take the half-finished run as a finished one
    assert ctx.paths.latest_train_run("brush", "fast") == run      # only folder (unfinished), as before

    monkeypatch.undo()
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert res.ok, res.message
    assert len(calls) == 1                                          # trained once
    assert any("no retraining" in m for m in logs)
    assert Train().is_done(ctx)
    ev = json.loads((run / "eval.json").read_text())
    st = json.loads((run / "stats.json").read_text())
    assert ev["n_eval"] == 1 and st["count"] == 50 and st["settings"] == Train.settings(ctx)


def test_old_version_crash_after_stats_is_finished_without_retraining(tmp_path, monkeypatch):
    """An older version wrote stats.json before evaluating: splat.ply + export + stats.json, no eval.json."""
    p, ctx, img, logs = setup(tmp_path)
    run = ctx.paths.train_run("brush", "fast")
    run.mkdir(parents=True)
    write_brush_ply(run / "export_5000.ply", 30, opacity_logit=2.0)
    os.link(run / "export_5000.ply", run / "splat.ply")
    (run / "eval_5000").mkdir()
    cv2.imencode(".png", img)[1].tofile(str(run / "eval_5000" / "f_00001_000000.png"))
    (run / "stats.json").write_text(json.dumps({"count": 30, "settings": Train.settings(ctx),
                                                "input_model": Train.input_identity(ctx)}))
    fake, calls = brush_fake(img)
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert res.ok, res.message
    assert calls == [] and (run / "eval.json").exists() and Train().is_done(ctx)


def test_half_finished_run_with_changed_settings_is_retrained(tmp_path, monkeypatch):
    p, ctx, img, logs = setup(tmp_path)
    run = ctx.paths.train_run("brush", "fast")
    run.mkdir(parents=True)
    write_brush_ply(run / "export_5000.ply", 30)
    os.link(run / "export_5000.ply", run / "splat.ply")
    rec = {"settings": {**Train.settings(ctx), "train.sor": True}, "iters": 5000}
    (run / RUN_JSON).write_text(json.dumps(rec))
    fake, calls = brush_fake(img)
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert res.ok and len(calls) == 1
    assert any("settings changed since: train.sor" in m for m in logs)
    assert any(d.name.startswith("brush_fast_failed_") for d in ctx.paths.train.iterdir())


def test_latest_train_run_needs_stats_but_keeps_old_finished_runs(tmp_path):
    p, ctx, _, _ = setup(tmp_path)
    one, two = ctx.paths.train_run("brush", "fast"), ctx.paths.train / "brush_fast_2"
    for d in (one, two):
        d.mkdir(parents=True)
        (d / "splat.ply").write_bytes(b"x")
    (two / RUN_JSON).write_text("{}")                 # this version's run, crashed before stats.json
    assert ctx.paths.latest_train_run("brush", "fast") == one     # one: an older version's run (no record)
    (two / "stats.json").write_text("{}")
    assert ctx.paths.latest_train_run("brush", "fast") == two


def test_half_finished_higher_run_is_the_one_train_finishes(tmp_path):
    p, ctx, _, _ = setup(tmp_path)
    one, two = ctx.paths.train_run("brush", "fast"), ctx.paths.train / "brush_fast_2"
    for d in (one, two):
        d.mkdir(parents=True)
        (d / "splat.ply").write_bytes(b"x")
    for n in ("stats.json", "eval.json"):
        (one / n).write_text("{}")
    assert Train()._run_dir(ctx) == two               # _2 without a record: an older version's run, as before
    (two / RUN_JSON).write_text("{}")
    assert Train()._run_dir(ctx) == two and ctx.paths.latest_train_run("brush", "fast") == one


# ---------- 2 / 15: small-GPU profiles, recorded profile, OOM hint ----------
BASELINE = ["b", "d", "--max-splats", "3000000", "--sh-degree", "2", "--max-resolution", "1920",
            "--total-steps", "30000", "--export-every", "30000", "--export-path", "o",
            "--eval-split-every", "8", "--eval-every", "30000", "--eval-save-to-disk"]


@pytest.mark.parametrize("prof", ["8gb", "12gb", "16gb", "24gb", "32gb"])
def test_brush_baseline_unchanged_for_8gb_and_up(prof):
    ad = REGISTRY["brush"]
    assert ad.command("b", Path("d"), Path("o"), ad.presets()["default"], prof) == BASELINE


@pytest.mark.parametrize("gb,want", [(2, "4gb"), (4, "4gb"), (5, "6gb"), (6, "6gb"), (7, "6gb"), (8, "8gb"),
                                     (11, "12gb")])
def test_small_profiles_only_below_8gb(gb, want):
    assert gpu.profile_for(gb) == want
    assert gpu.resolve("auto", vram_gb=gb) == want


def test_small_profiles_lower_cap_and_resolution():
    b, lf = REGISTRY["brush"], REGISTRY["lichtfeld"]
    c6 = b.command("b", Path("d"), Path("o"), b.presets()["default"], "6gb")
    assert arg(c6, "--max-splats") == "2000000" and arg(c6, "--max-resolution") == "1600"
    c4 = lf.command("l", Path("d"), Path("o"), lf.presets()["default"], "4gb")
    assert "--max-cap=1000000" in c4 and "--max-width=1280" in c4
    assert "--max-width=1920" in lf.command("l", Path("d"), Path("o"), lf.presets()["default"], "8gb")
    assert gpu.max_width("8gb") is None and gpu.max_width("4gb") == 1280


def test_resolved_profile_recorded_and_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("INDOORGS_VRAM_GB", "6")
    p, ctx, img, logs = setup(tmp_path)
    fake, calls = brush_fake(img)
    monkeypatch.setattr(runner, "run", fake)
    assert Train().run(ctx).ok
    st = json.loads((ctx.paths.train_run("brush", "fast") / "stats.json").read_text())
    assert st["gpu"]["profile"] == "6gb" and st["gpu"]["configured"] == "auto"
    assert st["gpu"]["max_splats"] == 1_000_000 and st["gpu"]["max_resolution"] == 1600   # fast preset cap 1M
    assert arg(calls[0], "--max-resolution") == "1600"
    assert any("GPU profile 6gb" in m and "untested" in m for m in logs)
    assert st["settings"]["gpu_profile"] == "auto"        # settings record unchanged (no stale-settings warning)


@pytest.mark.parametrize("line", ["CUDA error: out of memory", "torch.OutOfMemoryError: CUDA out of memory",
                                  "wgpu error: Out of Memory", "Error: OutOfMemory", "CUDA_ERROR_OUT_OF_MEMORY"])
def test_oom_phrases(line):
    assert looks_oom(["x", line]) and not looks_oom(["memory usage 3 GB", "out of range"])


def test_oom_failure_names_settings(tmp_path, monkeypatch):
    p, ctx, img, logs = setup(tmp_path)
    fake, _ = brush_fake(img, fail=ToolResult(101, ["thread panicked", "wgpu: Out of Memory"]))
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert not res.ok and "ran out of memory" in res.message
    assert "gpu_profile" in res.message and "--max-splats=500000" in res.message and "--max-resolution" in res.message


# ---------- 5: --help ----------
def test_help_keeps_all_output_and_reports_failure(tmp_path, monkeypatch):
    exe = tmp_path / "brush.exe"
    exe.write_text("x")
    seen = {}

    def run(cmd, keep=400, **k):
        seen.setdefault("keep", keep)
        if "--help" in cmd:
            return ToolResult(seen.get("code", 0), [BRUSH_HELP] + [f"line {i}" for i in range(2000)])
        return ToolResult(0, ["brush 0.3.0"])
    monkeypatch.setattr(runner, "run", run)
    info = REGISTRY["brush"].detect(str(exe))
    assert seen["keep"] >= 10_000 and info.found and not info.missing_options

    monkeypatch.setattr(runner, "run", lambda cmd, **k: ToolResult(127, ["failed to run: brush.exe (bad exe)"]))
    info = REGISTRY["brush"].detect(str(exe))
    assert not info.found and "could not run" in info.message and "bad exe" in info.message
    assert "missing options" not in info.message


# ---------- 6: version pin ----------
def test_version_differs_from_pin_is_warned_and_recorded(tmp_path, monkeypatch):
    p, ctx, img, logs = setup(tmp_path)
    fake, _ = brush_fake(img, help_text=" ".join(REGISTRY["brush"].required_options) + " brush-cli 0.4.1")
    monkeypatch.setattr(runner, "run", fake)
    assert Train().run(ctx).ok
    st = json.loads((ctx.paths.train_run("brush", "fast") / "stats.json").read_text())
    assert st["trainer"] == {"name": "brush", "version": "0.4.1", "pinned": "0.3.0", "matches_pin": False}
    assert any("not the pinned" in m and "0.3.0" in m for m in logs)


def test_pinned_versions():
    assert REGISTRY["brush"].pinned_version() == "0.3.0"
    assert REGISTRY["lichtfeld"].pinned_version() == "0.5.4.3"


# ---------- 7 / 11: iteration count from extra_args, early stop ----------
def test_extra_iters_moves_export_and_eval_interval():
    ad = REGISTRY["brush"]
    base = ad.command("b", Path("d"), Path("o"), ad.presets()["default"], "8gb")
    cmd = align_intervals(ad, override_args(base, ["--total-steps=8000"]), ["--total-steps=8000"], 30000)
    assert cmd_value(cmd, "--total-steps") == "8000"
    assert arg(cmd, "--export-every") == "8000" and arg(cmd, "--eval-every") == "8000"
    ex = ["--total-steps", "8000", "--export-every", "2000"]
    cmd = align_intervals(ad, override_args(base, ex), ex, 30000)
    assert cmd_value(cmd, "--export-every") == "2000" and arg(cmd, "--eval-every") == "8000"
    assert align_intervals(ad, base, [], 30000) == base


def test_extra_iters_used_by_training(tmp_path, monkeypatch):
    p, ctx, img, logs = setup(tmp_path, extra=", extra_args: ['--total-steps=700']")
    fake, calls = brush_fake(img)
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert res.ok, res.message
    assert arg(calls[0], "--export-every") == "700" and arg(calls[0], "--eval-every") == "700"


def test_export_below_requested_iterations_fails(tmp_path, monkeypatch):
    p, ctx, img, logs = setup(tmp_path)
    fake, _ = brush_fake(img, export_at=3000)
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert not res.ok and "stopped early at iteration 3000 of 5000" in res.message
    assert result_iteration(Path("export_30000.ply")) == 30000 and result_iteration(None) is None


# ---------- 8 / 9: finetune ----------
def _ft_project(tmp_path, extra=""):
    root = make_project(tmp_path / "f", extra_yaml=f"train: {{trainer: brush, eval_split: true{extra}}}\n"
                                                   "finetune: {enabled: true}\n")
    return Project(root)


def test_finetune_fingerprint_unchanged_without_extra_args(tmp_path):
    pr = _ft_project(tmp_path)
    assert ft.fingerprint(pr) == {"trainer": "brush", "preset": "default", "iters": pr.cfg.finetune.iters,
                                  "lr_mean": float(pr.cfg.finetune.lr_mean),
                                  "lr_scale": float(pr.cfg.finetune.lr_scale),
                                  "refine": bool(pr.cfg.finetune.refine), "eval_split": True}
    pr2 = _ft_project(tmp_path / "b", extra=", extra_args: ['--sh-degree=3', '--max-splats', '5', "
                                            "'--max-resolution', '1600']")
    assert ft.fingerprint(pr2)["extra_args"] == ["--sh-degree=3", "--max-resolution", "1600"]
    ad = REGISTRY["brush"]
    cmd = ad.finetune_command("b", Path("d"), Path("o"), ad.presets()["default"], 30000, 1000, 1e-6, 1e-3, False)
    cmd = override_args(cmd, ft.passthrough_args(pr2))
    assert cmd_value(cmd, "--sh-degree") == "3" and cmd_value(cmd, "--max-resolution") == "1600"
    assert "--max-splats" not in cmd


def test_finetune_eval_mismatch(tmp_path):
    pr = _ft_project(tmp_path)
    _, paths = pr.sections()[0]
    run = paths.train_run("brush", "default")
    run.mkdir(parents=True)
    assert "missing" in ft.eval_mismatch(run, pr, paths)
    (run / "eval.json").write_text(json.dumps({"eval_split": False}))
    assert "trained on all images" in ft.eval_mismatch(run, pr, paths)
    (run / "eval.json").write_text(json.dumps({"eval_split": True}))
    assert ft.eval_mismatch(run, pr, paths) is None
    (run / "eval.json").write_text(json.dumps({"eval_split": True, "eval_list": {"spec": "auto", "stable": ["a"]}}))
    assert "pinned eval list" in ft.eval_mismatch(run, pr, paths)
    pr2 = _ft_project(tmp_path / "b", extra=", eval_list: auto")
    _, p2 = pr2.sections()[0]
    r2 = p2.train_run("brush", "default")
    r2.mkdir(parents=True)
    (r2 / "eval.json").write_text(json.dumps({"eval_split": True, "eval_list": {"spec": "auto", "stable": ["a"]}}))
    p2.data_eval.mkdir(parents=True)
    (p2.data_eval / "split.json").write_text(json.dumps({"eval_stable": ["b"]}))
    assert "differ" in ft.eval_mismatch(r2, pr2, p2)
    (p2.data_eval / "split.json").write_text(json.dumps({"eval_stable": ["a"]}))
    assert ft.eval_mismatch(r2, pr2, p2) is None


# ---------- 10: backdrop colours ----------
def test_fill_eval_images(tmp_path):
    from indoorgs.stages.fill import eval_images
    p, ctx, _, _ = setup(tmp_path)
    model = ctx.paths.data_clean / "sparse" / "0"
    run = ctx.paths.train_run("brush", "fast")
    run.mkdir(parents=True)
    names = sorted(im.name for im in cm.read_model(model).images.values())
    (run / "eval.json").write_text(json.dumps({"eval_split": True, "eval_every": 8}))
    got, how = eval_images(p, ctx.paths, model)
    assert got == {names[0], names[8]} and "every 8" in how
    (run / "eval.json").write_text(json.dumps({"eval_split": True, "eval_list": {"stable": ["x.jpg"], "extra": ["y.jpg"],
                                                                                 "dropped": []}}))
    assert eval_images(p, ctx.paths, model)[0] == {"x.jpg", "y.jpg"}
    (run / "eval.json").write_text(json.dumps({"eval_split": False}))
    assert eval_images(p, ctx.paths, model) == (set(), "")


def test_make_fill_colours_without_excluded_images(tmp_path, monkeypatch):
    from indoorgs.fillcore import backdrop as bd
    from indoorgs.stages import fill
    p, ctx, _, _ = setup(tmp_path)
    model = ctx.paths.data_clean / "sparse" / "0"
    seen = {}

    def colorize(sm, ims, cam, *a, **k):
        seen["names"] = [im["name"] for im in ims]
        raise ValueError("stop here")
    monkeypatch.setattr(bd, "samples_from_points", lambda *a, **k: type("S", (), {"P": np.zeros((1, 3)),
                                                                                    "info": {"mode": "x"}})())
    monkeypatch.setattr(bd, "colorize", colorize)
    names = sorted(im.name for im in cm.read_model(model).images.values())
    with pytest.raises(ValueError, match="stop here"):
        fill.make_fill(None, model, ctx.paths.data_clean / "images", None, exclude={names[0]})
    assert names[0] not in seen["names"] and len(seen["names"]) == len(names) - 1


# ---------- 13: failed folders are listed, never deleted ----------
def test_failed_folders_note(tmp_path):
    for i in range(5):
        d = tmp_path / f"brush_default{'_2' if i % 2 else ''}_failed_2026120{i}_120000"
        d.mkdir()
        (d / "a.bin").write_bytes(b"x" * 1000)
        t = time.time() - 100 + i
        os.utime(d, (t, t))
    (tmp_path / "brush_fast_failed_20261201_120000").mkdir()      # other preset: not counted
    note = failed_folders_note(tmp_path, "brush_default")
    assert note and "5 failed" in note and "2 oldest" in note and "20261200" in note and "20261201" in note
    assert len(list(tmp_path.iterdir())) == 6                       # nothing deleted
    assert failed_folders_note(tmp_path, "brush_fast") is None


# ---------- 14: copy fallback is atomic ----------
def test_link_or_copy_fallback_atomic(tmp_path, monkeypatch):
    src = tmp_path / "a.ply"
    src.write_bytes(b"abc")

    def nolink(*a):
        raise OSError("cross-device")
    monkeypatch.setattr(os, "link", nolink)
    link_or_copy(src, tmp_path / "b.ply")
    assert (tmp_path / "b.ply").read_bytes() == b"abc" and not (tmp_path / "b.ply.tmp").exists()
    import shutil

    def bad_copy(s, d):
        Path(d).write_bytes(b"a")
        raise OSError("disk full")
    monkeypatch.setattr(shutil, "copy2", bad_copy)
    with pytest.raises(OSError):
        link_or_copy(src, tmp_path / "c.ply")
    assert not (tmp_path / "c.ply").exists() and not (tmp_path / "c.ply.tmp").exists()


# ---------- 4: trainer dies with IndoorGS ----------
def test_job_object_structure_and_guards():
    import ctypes
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(runner._job_limit_info()) == 144
    if os.name != "nt":
        assert runner._assign_job(subprocess.Popen([sys.executable, "-c", "pass"])) is False
        assert "preexec_fn" in runner._popen_kw() or not sys.platform.startswith("linux")
    else:
        assert runner._popen_kw() == {}
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        assert isinstance(runner._assign_job(p), bool)       # nested jobs (Windows 8+): normally True
        p.wait()
    r = runner.run([sys.executable, "-c", "print('ok')"])
    assert r.ok and r.tail == ["ok"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="parent-death signal is Linux only")
def test_child_dies_with_parent_linux(tmp_path):
    src = Path(runner.__file__).resolve().parents[2]
    code = ("import os, subprocess, sys; sys.path.insert(0, sys.argv[1]); from indoorgs.colmap import runner; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], **runner._popen_kw()); "
            "print(p.pid, flush=True); os._exit(0)")
    out = subprocess.run([sys.executable, "-c", code, str(src)], capture_output=True, text=True, timeout=30)
    pid = int(out.stdout.split()[0])

    def alive():
        try:
            st = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            return False
        return st.rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    t0 = time.time()
    while alive() and time.time() - t0 < 10:
        time.sleep(0.1)
    if alive():
        os.kill(pid, 9)
        pytest.fail("child survived its parent")
