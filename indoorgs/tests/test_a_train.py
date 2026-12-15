import json
from pathlib import Path

import cv2
import numpy as np

from indoorgs.colmap import model as cm, runner
from indoorgs.colmap.runner import ToolResult
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.train import Train, ply_stats, read_ply_fields
from indoorgs.trainers import REGISTRY
from a_fixtures import FakeRunner, arg, make_model, make_project, write_brush_ply

BRUSH_HELP = " ".join(REGISTRY["brush"].required_options) + " brush 0.3.0"


def setup(tmp_path, preset="fast", eval_split=True):
    root = make_project(tmp_path / "p", extra_yaml=f"train: {{trainer: brush, preset: {preset}, "
                                                   f"eval_split: {str(eval_split).lower()}}}\n")
    p = Project(root)
    sec, paths = p.sections()[0]
    cm.write_model(make_model(10), paths.data_clean / "sparse" / "0")
    img = np.dstack([np.tile(np.linspace(0, 255, 64), (48, 1))] * 3).astype(np.uint8)   # smooth image (little JPEG loss)
    (paths.data_clean / "images").mkdir()
    for i in range(10):
        cv2.imencode(".jpg", img)[1].tofile(str(paths.data_clean / "images" / f"f_{i + 1:05d}_{i * 10:06d}.jpg"))
    return p, StageContext(p, sec, paths, lambda m: None), img


def test_ply_by_name(tmp_path):
    f = tmp_path / "a.ply"
    write_brush_ply(f, 10, opacity_logit=-2.0, scales=(-1.0, -4.0, -4.0 + np.log(20)))
    d = read_ply_fields(f, ["x", "opacity"])
    assert d["opacity"][0] == -2.0
    s = ply_stats(f)
    assert s["count"] == 10 and s["translucent_ratio"] == 1.0 and s["needle_ratio"] == 0.0


def test_train_brush(tmp_path, monkeypatch):
    p, ctx, img = setup(tmp_path)

    def brush(cmd):
        if "--help" in cmd:
            return ToolResult(0, [BRUSH_HELP])
        out = Path(arg(cmd, "--export-path"))
        assert Path(cmd[1]) == ctx.paths.data_clean
        assert arg(cmd, "--total-steps") == "5000"
        write_brush_ply(out / "export_5000.ply", 50, opacity_logit=2.0)
        (out / "eval_5000").mkdir()
        cv2.imencode(".png", img)[1].tofile(str(out / "eval_5000" / "f_00001_000000.png"))
        return 0

    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": brush}
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert res.ok, res.message
    run = ctx.paths.train_run("brush", "fast")
    ev = json.loads((run / "eval.json").read_text())
    st = json.loads((run / "stats.json").read_text())
    assert ev["n_eval"] == 1 and ev["psnr"] > 35 and ev["eval_every"] == 8
    assert st["count"] == 50 and st["translucent_ratio"] == 0.0
    assert (run / "splat.ply").exists() and (run / "export_5000.ply").exists()
    assert Train().is_done(ctx)


def test_train_fail_moves_aside(tmp_path, monkeypatch):
    p, ctx, _ = setup(tmp_path)
    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": lambda cmd: ToolResult(0, [BRUSH_HELP]) if "--help" in cmd else ToolResult(1, ["OOM"])}
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert not res.ok and "OOM" in res.message
    assert any(d.name.startswith("brush_fast_failed_") for d in ctx.paths.train.iterdir())


def test_train_detect_missing_option(tmp_path, monkeypatch):
    p, ctx, _ = setup(tmp_path)
    monkeypatch.setattr(runner, "run", lambda cmd, **k: ToolResult(0, ["--max-splats only, v0.4.0"]))
    res = Train().run(ctx)
    assert not res.ok and "missing options" in res.message
    info = REGISTRY["brush"].detect(Project(p.root).cfg.tools.brush)
    assert info.found and info.version == "0.4.0" and "--total-steps" in info.missing_options


def test_lichtfeld_metrics(tmp_path):
    lf = REGISTRY["lichtfeld"]
    (tmp_path / "metrics.csv").write_text(
        "iteration,psnr,ssim,lpips,time_per_image,num_gaussians\n"
        "30000,26.1,0.87,,0.1,100\n80000,26.79,0.885,,0.1,100\n")
    ev = lf.evaluate(tmp_path, tmp_path)
    assert ev["psnr"] == 26.79 and ev["ssim"] == 0.885 and ev["iteration"] == 80000
    assert lf.evaluate(tmp_path / "none", tmp_path) is None


# ---------------- option checks / eval split (training side a, b) ----------------
def _all_commands(ad, eval_split=True):
    from indoorgs.trainers.base import long_options
    out = set()
    for name, pr in ad.presets().items():
        out |= set(long_options(ad.command("exe", Path("d"), Path("o"), pr, "8gb", eval_split=eval_split)))
        if not ad.finetune_unsupported:
            out |= set(long_options(ad.finetune_command("exe", Path("d"), Path("o"), pr, 30000, 1000, 1e-6, 6e-3,
                                                        False, eval_split=eval_split)))
    return out


def test_required_options_cover_every_long_option_used():
    """All long options used in commands (all presets, incl. finetune) must be covered by detect (--help check)"""
    for name, ad in REGISTRY.items():
        used = _all_commands(ad)
        checked = set(ad.required_options) | set(ad.finetune_options)
        assert used <= checked, (name, sorted(used - checked))
    assert {"--eval-every", "--eval-save-to-disk"} <= set(REGISTRY["brush"].required_options)
    assert "--eval" in REGISTRY["lichtfeld"].required_options


def test_has_option_word_boundary():
    from indoorgs.trainers.base import has_option, missing_options
    text = "  --eval-every <N>\n  --test-every=8  --headless"
    assert has_option(text, "--eval-every") and has_option(text, "--test-every")
    assert not has_option(text, "--eval")                       # only a prefix of --eval-every
    assert missing_options(["--eval", "--headless"], text) == ["--eval"]


def test_eval_split_off_drops_eval_options():
    br, lf = REGISTRY["brush"], REGISTRY["lichtfeld"]
    pr = br.presets()["default"]
    on = br.command("exe", Path("d"), Path("o"), pr, "8gb")
    off = br.command("exe", Path("d"), Path("o"), pr, "8gb", eval_split=False)
    assert "--eval-split-every" in on and not {"--eval-split-every", "--eval-every", "--eval-save-to-disk"} & set(off)
    assert [c for c in on if c not in ("--eval-split-every", "8", "--eval-every", "--eval-save-to-disk")
            and c != str(pr.iters)] == [c for c in off if c != str(pr.iters)]   # rest identical (baseline unchanged)
    ft = br.finetune_command("exe", Path("d"), Path("o"), pr, 30000, 1000, 1e-6, 6e-3, False, eval_split=False)
    assert "--eval-split-every" not in ft
    lo = lf.command("exe", Path("d"), Path("o"), lf.presets()["default"], "8gb", eval_split=False)
    assert "--eval" not in lo and not any(c.startswith("--test-every") for c in lo)


def test_train_without_eval_split(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="train: {trainer: brush, preset: fast, eval_split: false}\n")
    p = Project(root)
    sec, paths = p.sections()[0]
    cm.write_model(make_model(10), paths.data_clean / "sparse" / "0")
    (paths.data_clean / "images").mkdir()
    logs, seen = [], {}

    def brush(cmd):
        if "--help" in cmd:
            return ToolResult(0, [BRUSH_HELP])
        seen["cmd"] = cmd
        write_brush_ply(Path(arg(cmd, "--export-path")) / "export_5000.ply", 20, opacity_logit=2.0)
        return 0

    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": brush}
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(StageContext(p, sec, paths, logs.append))
    assert res.ok, res.message
    assert "--eval-split-every" not in seen["cmd"]
    ev = json.loads((paths.train_run("brush", "fast") / "eval.json").read_text())
    assert ev["eval_split"] is False and ev["psnr"] is None
    assert any("all images" in m for m in logs)


def test_eval_split_default_off_trains_all_photos(tmp_path, monkeypatch):
    """12-03 default: final training uses all images (no eval split option, eval.json psnr null, eval_split false)."""
    from indoorgs import config
    assert config.TrainCfg().eval_split is False
    root = make_project(tmp_path / "p", extra_yaml="train: {trainer: brush, preset: fast}\n")
    p = Project(root)
    sec, paths = p.sections()[0]
    assert p.cfg.train.eval_split is False
    cm.write_model(make_model(10), paths.data_clean / "sparse" / "0")
    seen = []

    def brush(cmd):
        if "--help" in cmd:
            return ToolResult(0, [BRUSH_HELP])
        seen.append(cmd)
        write_brush_ply(Path(arg(cmd, "--export-path")) / "export_5000.ply", 5)
        return 0

    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": brush}
    monkeypatch.setattr(runner, "run", fake)
    assert Train().run(StageContext(p, sec, paths, lambda m: None)).ok
    assert seen and "--eval-split-every" not in seen[0]
    ev = json.loads((paths.train_run("brush", "fast") / "eval.json").read_text())
    assert ev["eval_split"] is False and ev["psnr"] is None


def test_first_run_example_is_a_default_multi_section_project():
    """examples/first_run/project.yaml: loads, several sections, Brush default preset (baseline numbers unchanged),
    link / joint / qa on, no personal paths, tools left for init to fill"""
    from indoorgs import config
    f = Path(__file__).resolve().parents[1] / "examples" / "first_run" / "project.yaml"
    c = config.load(f)
    assert (c.train.trainer, c.train.preset) == ("brush", "default") and len(c.sections) >= 2
    pr = REGISTRY["brush"].presets()["default"]
    assert (pr.width, pr.cap, pr.sh, pr.iters) == (1920, 3_000_000, 2, 30_000)
    assert c.link.enabled and c.joint.enabled and c.qa.enabled and c.gpu_profile == "auto"
    assert c.tools.colmap is None and c.tools.brush is None
    assert "Sample" not in f.read_text(encoding="utf-8")


def test_train_extra_args_appended(tmp_path, monkeypatch):
    """train.extra_args are appended to the training command (for LichtFeld --bg-mode=random tests; same-name default options dropped)."""
    root = make_project(tmp_path / "p", extra_yaml="train: {trainer: brush, preset: fast, extra_args: ['--foo=1', '--bar']}\n")
    p = Project(root)
    sec, paths = p.sections()[0]
    cm.write_model(make_model(10), paths.data_clean / "sparse" / "0")
    (paths.data_clean / "images").mkdir()
    logs, seen = [], {}

    def brush(cmd):
        if "--help" in cmd:
            return ToolResult(0, [BRUSH_HELP])
        seen["cmd"] = cmd
        write_brush_ply(Path(arg(cmd, "--export-path")) / "export_5000.ply", 20, opacity_logit=2.0)
        return 0

    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": brush}
    monkeypatch.setattr(runner, "run", fake)
    assert Train().run(StageContext(p, sec, paths, logs.append)).ok
    assert seen["cmd"][-2:] == ["--foo=1", "--bar"]
    from indoorgs.trainers.lichtfeld import LichtFeld
    lf = LichtFeld()
    cmd = lf.command("lfs.exe", Path("d"), Path("o"), lf.presets()["fast"], "12gb")
    assert "--bg-mode=modulation" in cmd     # default. train.py drops it when extra_args has --bg-mode=random


def test_train_extra_args_section_placeholder(tmp_path):
    """{section} in train.extra_args -> section name; a missing per-section file is left out with a log line."""
    from indoorgs.stages.train import section_args
    (tmp_path / "room3_infill.obj").write_text("v 0 0 0\n")
    args = ["--eval-green-infill", f"--noise-infill-mesh={tmp_path.as_posix()}/{{section}}_infill.obj", "--x={section}"]
    logs = []
    assert section_args(args, "room3", logs.append) == [
        "--eval-green-infill", f"--noise-infill-mesh={tmp_path.as_posix()}/room3_infill.obj", "--x=room3"]
    assert section_args(args, "corridor12", logs.append) == ["--eval-green-infill", "--x=corridor12"]
    assert any("left out for corridor12" in m for m in logs)


def test_brush_finetune_growth_keeps_densification_on():
    from pathlib import Path
    from indoorgs.trainers import REGISTRY
    ad = REGISTRY["brush"]
    p = ad.presets()["default"]
    off = ad.finetune_command("b", Path("d"), Path("o"), p, 30000, 2000, 1e-6, 5e-4, False, eval_split=False)
    on = ad.finetune_command("b", Path("d"), Path("o"), p, 30000, 2000, 1e-6, 5e-4, False, eval_split=False, growth=True)
    assert off[off.index("--growth-stop-iter") + 1] == "30000" and "--refine-every" in off
    assert on[on.index("--growth-stop-iter") + 1] == "32000" and "--refine-every" not in on
