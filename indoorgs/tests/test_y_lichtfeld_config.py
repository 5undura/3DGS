"""train.lichtfeld_overrides (12-05): base training_config.json + overridden keys -> run/lichtfeld_config.json,
--config=."""
import json
import os
import time
from pathlib import Path

import pytest

from indoorgs import config
from indoorgs.colmap import model as cm, runner
from indoorgs.colmap.runner import ToolResult
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.train import Train
from indoorgs.trainers import REGISTRY, lichtfeld as lf
from a_fixtures import FakeRunner, make_model, make_project, write_brush_ply

LF_HELP = " ".join(REGISTRY["lichtfeld"].required_options) + " LichtFeld Studio v0.5.4.3"


def fake_opt(**kw):
    """Mimics the v0.5.4.3 training_config.json optimization table (12 required keys + a few)."""
    o = {k: 0.001 for k in lf.REQUIRED_KEYS}
    o.update(iterations=30000, sh_degree=3, refine_every=163, start_refine=0, stop_refine=28500,
             strategy="mrnf", max_cap=5000000, opacity_decay=0.004, opacity_reg=0.0, pose_opt=True,
             enable_eval=True, headless=True, mip_filter=False, gut=False, eval_steps=[7000, 30000],
             opacity_decay_rendered_only=True)
    o.update(kw)
    return o


def write_cfg(path: Path, opt: dict, mtime=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dataset": {"test_every": 8}, "server": {}, "optimization": opt}), encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def cmd_for(preset="default", eval_split=False):
    a = REGISTRY["lichtfeld"]
    return a.command("lfs.exe", Path("d"), Path("o"), a.presets()[preset], "8gb", eval_split=eval_split)


# ---------------- build_config ----------------
def test_build_config_applies_known_key_and_matches_cli():
    opt = lf.build_config(fake_opt(), {"opacity_decay": 0}, cmd_for("default", eval_split=False))
    assert opt["opacity_decay"] == 0
    assert opt["iterations"] == 80000 and opt["max_cap"] == 3000000 and opt["sh_degree"] == 2   # same as command line
    assert opt["pose_opt"] is True and opt["headless"] is True
    assert opt["enable_eval"] is False          # base was an eval run but this command has no --eval -> off in json too
    assert opt["strategy"] == "mrnf" and opt["eval_steps"] == [7000, 30000] and opt["stop_refine"] == 28500
    # fast preset has no --pose-opt -> json true must be turned off (enable-only flag, CLI can't turn it off)
    assert lf.build_config(fake_opt(), {"opacity_decay": 0}, cmd_for("fast"))["pose_opt"] is False


def test_build_config_rejects_unknown_cli_and_wrong_type():
    with pytest.raises(ValueError, match="unknown key"):
        lf.build_config(fake_opt(), {"opacity_decay_x": 0}, cmd_for())
    for k in ("iterations", "max_cap", "sh_degree", "strategy", "bg_mode", "pose_opt"):
        with pytest.raises(ValueError, match="set by command options"):
            lf.build_config(fake_opt(bg_mode="modulation"), {k: 1}, cmd_for())
    with pytest.raises(ValueError, match="type differs"):
        lf.build_config(fake_opt(), {"opacity_decay": "0"}, cmd_for())
    with pytest.raises(ValueError, match="type differs"):
        lf.build_config(fake_opt(), {"opacity_decay_rendered_only": 1}, cmd_for())   # number for a bool key
    with pytest.raises(ValueError, match="strategy"):
        lf.build_config(fake_opt(strategy="mcmc"), {"opacity_decay": 0}, cmd_for())


def test_read_optimization_needs_required_keys(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"opacity_decay": 0}))
    with pytest.raises(ValueError, match="iterations"):
        lf.read_optimization(f)
    f.write_text(json.dumps(fake_opt()))          # a flat json with only the optimization table also works
    assert lf.read_optimization(f)["opacity_decay"] == 0.004


def test_find_template_newest_and_skips_override_runs(tmp_path):
    td = tmp_path / "train"
    t0 = time.time() - 100
    write_cfg(td / "lichtfeld_default" / "eval" / "training_config.json", fake_opt(), t0)
    write_cfg(td / "lichtfeld_quick" / "training_config.json", fake_opt(), t0 + 10)
    write_cfg(td / "lichtfeld_default_2" / "training_config.json", fake_opt(opacity_decay=0.0), t0 + 20)
    (td / "lichtfeld_default_2" / lf.CONFIG_NAME).write_text("{}")       # run with overrides -> not a base
    write_cfg(td / "brush_default" / "training_config.json", fake_opt(), t0 + 30)
    assert lf.find_template([td]) == td / "lichtfeld_quick" / "training_config.json"
    assert lf.find_template([tmp_path / "none", td], skip=td / "lichtfeld_quick") == \
        td / "lichtfeld_default" / "eval" / "training_config.json"
    assert lf.find_template([tmp_path / "none"]) is None


# ---------------- settings ----------------
def test_config_default_and_validation(tmp_path):
    assert config.TrainCfg().lichtfeld_overrides == {} and config.TrainCfg().lichtfeld_template is None
    base = {"sections": [{"name": "s1", "video": "v.mp4"}]}
    c = config.parse({**base, "train": {"trainer": "lichtfeld", "lichtfeld_overrides": {"opacity_decay": 0}}})
    assert c.train.lichtfeld_overrides == {"opacity_decay": 0}
    with pytest.raises(config.ConfigError, match="lichtfeld"):
        config.parse({**base, "train": {"trainer": "brush", "lichtfeld_overrides": {"opacity_decay": 0}}})
    with pytest.raises(config.ConfigError):
        config.parse({**base, "train": {"trainer": "lichtfeld", "lichtfeld_overrides": [1]}})


# ---------------- training stage ----------------
def lf_setup(tmp_path, yaml):
    root = make_project(tmp_path / "p", extra_yaml=yaml)
    exe = root / "tools" / "lfs.exe"
    exe.write_text("x")
    p = Project(root)
    p.cfg.tools.lichtfeld = str(exe)
    sec, paths = p.sections()[0]
    cm.write_model(make_model(10), paths.data_clean / "sparse" / "0")
    (paths.data_clean / "images").mkdir()
    seen = []

    def lfs(cmd):
        if "--help" in cmd or "--version" in cmd:
            return ToolResult(0, [LF_HELP])
        seen.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1])
        write_brush_ply(out / "splat_5000.ply", 10, opacity_logit=2.0)
        return 0

    fake = FakeRunner()
    fake.key = lambda cmd: "lfs"
    fake.handlers = {"lfs": lfs}
    return p, sec, paths, fake, seen


def test_train_writes_config_and_records(tmp_path, monkeypatch):
    p, sec, paths, fake, seen = lf_setup(
        tmp_path, "train: {trainer: lichtfeld, preset: fast, lichtfeld_overrides: {opacity_decay: 0}}\n")
    write_cfg(paths.train / "lichtfeld_default" / "training_config.json", fake_opt())
    monkeypatch.setattr(runner, "run", fake)
    logs = []
    res = Train().run(StageContext(p, sec, paths, logs.append))
    assert res.ok, res.message
    run = paths.train_run("lichtfeld", "fast")
    gen = json.loads((run / lf.CONFIG_NAME).read_text(encoding="utf-8"))
    assert gen["opacity_decay"] == 0 and gen["iterations"] == 5000 and gen["max_cap"] == 1000000
    assert gen["pose_opt"] is False and gen["enable_eval"] is False
    assert seen[0][-1] == f"--config={run / lf.CONFIG_NAME}"
    for name in ("eval.json", "stats.json"):
        rec = json.loads((run / name).read_text())["lichtfeld_overrides"]
        assert rec["keys"] == {"opacity_decay": 0} and rec["template"].endswith("training_config.json")


def test_train_without_overrides_unchanged(tmp_path, monkeypatch):
    p, sec, paths, fake, seen = lf_setup(tmp_path, "train: {trainer: lichtfeld, preset: fast}\n")
    write_cfg(paths.train / "lichtfeld_default" / "training_config.json", fake_opt())
    monkeypatch.setattr(runner, "run", fake)
    assert Train().run(StageContext(p, sec, paths, lambda m: None)).ok
    assert seen[0] == cmd_for_exe(p, "fast", paths)
    run = paths.train_run("lichtfeld", "fast")
    assert not (run / lf.CONFIG_NAME).exists()
    assert "lichtfeld_overrides" not in json.loads((run / "stats.json").read_text())


def cmd_for_exe(p, preset, paths):
    a = REGISTRY["lichtfeld"]
    return [str(c) for c in a.command(p.cfg.tools.lichtfeld, paths.data_clean, paths.train_run("lichtfeld", preset),
                                      a.presets()[preset], p.cfg.gpu_profile, eval_split=False)]


def test_train_without_template_fails_clearly(tmp_path, monkeypatch):
    p, sec, paths, fake, seen = lf_setup(
        tmp_path, "train: {trainer: lichtfeld, preset: fast, lichtfeld_overrides: {opacity_decay: 0}}\n")
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(StageContext(p, sec, paths, lambda m: None))
    assert not res.ok and "eval_split: true" in res.message and "lichtfeld_template" in res.message
    assert not seen                                   # trainer not run


def test_train_explicit_template_and_unknown_key(tmp_path, monkeypatch):
    p, sec, paths, fake, seen = lf_setup(
        tmp_path, "train: {trainer: lichtfeld, preset: fast, lichtfeld_template: tpl,"
                  " lichtfeld_overrides: {opacity_decay: 0, opacity_reg: 0.01}}\n")
    write_cfg(p.root / "tpl" / "x" / "training_config.json", fake_opt(opacity_reg=0.0))
    monkeypatch.setattr(runner, "run", fake)
    assert Train().run(StageContext(p, sec, paths, lambda m: None)).ok
    gen = json.loads((paths.train_run("lichtfeld", "fast") / lf.CONFIG_NAME).read_text())
    assert gen["opacity_reg"] == 0.01 and gen["opacity_decay"] == 0
    p.cfg.train.lichtfeld_overrides = {"nope": 1}
    res = Train().run(StageContext(p, sec, paths, lambda m: None, rerun=True))
    assert not res.ok and "unknown key" in res.message
