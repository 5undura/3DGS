"""F: rerun rules (--rerun, new numbered folder, _prev_), latest training folder, run cancellation."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from indoorgs import cli
from indoorgs.colmap import model as cm, runner
from indoorgs.colmap.runner import ToolResult
from indoorgs.project import Project
from indoorgs.stages import base
from indoorgs.stages.base import Stage, StageContext, StageResult, run_all
from indoorgs.stages import fill, merge
from test_a_train import BRUSH_HELP, setup
from a_fixtures import FakeRunner, arg, write_brush_ply


# ---------------- latest training folder ----------------
def test_latest_and_new_train_run(tmp_path):
    from indoorgs.project import SectionPaths
    sp = SectionPaths(tmp_path / "s")
    assert sp.latest_train_run("brush", "default") == sp.train / "brush_default"
    assert sp.new_train_run("brush", "default") == sp.train / "brush_default"
    for name, done in [("brush_default", True), ("brush_default_2", True), ("brush_default_10", False),
                       ("brush_default_3_failed_20260101_000000", True), ("brush_default_prev_x", True),
                       ("brush_fast_5", True), ("lichtfeld_default", True)]:
        (sp.train / name).mkdir(parents=True)
        if done:
            (sp.train / name / "splat.ply").write_bytes(b"x")
    assert [n for n, _ in sp.train_runs("brush", "default")] == [1, 2, 10]
    assert sp.latest_train_run("brush", "default").name == "brush_default_2"     # highest number among finished ones
    assert sp.new_train_run("brush", "default").name == "brush_default_11"
    (sp.train / "brush_default_10" / "splat.ply").write_bytes(b"x")
    assert sp.latest_train_run("brush", "default").name == "brush_default_10"


def test_fill_merge_use_latest(tmp_path):
    p, ctx, _ = setup(tmp_path)
    for n in ("brush_fast", "brush_fast_2"):
        write_brush_ply(ctx.paths.train / n / "splat.ply", 5)
    assert fill.train_ply(ctx).parent.name == "brush_fast_2"
    assert merge.section_ply(p, ctx.section, ctx.paths).parent.name == "brush_fast_2"


# ---------------- --rerun train (real Train stage, fake Brush) ----------------
def _done_until_train(ctx):
    ps = ctx.paths
    cm.write_model(cm.read_model(ps.data_clean / "sparse" / "0"), ps.data / "sparse" / "0")
    ps.diagnose.write_text(json.dumps({"version": 1, "excluded": []}), encoding="utf-8")


def _fake_brush(monkeypatch, steps):
    def brush(cmd):
        if "--help" in cmd:
            return ToolResult(0, [BRUSH_HELP])
        out = Path(arg(cmd, "--export-path"))
        steps.append(out.name)
        write_brush_ply(out / "export_5000.ply", 10 + len(steps), opacity_logit=2.0)
        return 0
    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": brush}
    monkeypatch.setattr(runner, "run", fake)


def test_rerun_train_new_folder(tmp_path, monkeypatch):
    p, ctx, _ = setup(tmp_path)
    _done_until_train(ctx)
    steps = []
    _fake_brush(monkeypatch, steps)
    run_all(p, until="train", echo=None)
    assert steps == ["brush_fast"]
    first = (ctx.paths.train / "brush_fast" / "splat.ply").read_bytes()
    run_all(p, until="train", echo=None)                      # finished -> not rerun
    assert steps == ["brush_fast"]
    assert run_all(p, until="train", echo=None, rerun="train")
    assert run_all(p, until="train", echo=None, rerun="train")
    assert steps == ["brush_fast", "brush_fast_2", "brush_fast_3"]
    assert (ctx.paths.train / "brush_fast" / "splat.ply").read_bytes() == first    # previous result kept
    assert ctx.paths.latest_train_run("brush", "fast").name == "brush_fast_3"
    # earlier stages don't rerun and previous results aren't moved
    assert not list(ctx.paths.root.glob("*_prev_*"))
    log = (p.logs / "s1_train.log").read_text(encoding="utf-8")
    assert "train: rerun (--rerun)" in log


def test_rerun_cli_option(tmp_path, monkeypatch):
    p, ctx, _ = setup(tmp_path)
    _done_until_train(ctx)
    steps = []
    _fake_brush(monkeypatch, steps)
    assert cli.main(["run", str(p.root), "--until", "train"]) == 0
    assert cli.main(["run", str(p.root), "--until", "train", "--rerun", "train"]) == 0
    assert steps == ["brush_fast", "brush_fast_2"]
    assert cli.main(["run", str(p.root), "--rerun", "zzz"]) == 2           # unknown stage


# ---------------- other stages: _prev_<time> ----------------
class Toy(Stage):
    def __init__(self, name, scope="section", sleep=None):
        self.name, self.scope, self.sleep = name, scope, sleep
        self.runs = 0

    def _dir(self, ctx):
        return (ctx.paths.root if ctx.paths else ctx.project.root) / f"out_{self.name}"

    def outputs(self, ctx):
        return [self._dir(ctx) / "r.txt"]

    def prev_targets(self, ctx):
        return [self._dir(ctx)]

    def run(self, ctx):
        self.runs += 1
        if self.sleep:
            # prints "started" (spelled split so the logged command line does not contain it) before sleeping
            r = runner.run([sys.executable, "-c", f"import time; print('sta' + 'rted', flush=True); time.sleep({self.sleep})"],
                           log_file=self._dir(ctx).parent / "tool.log")
            if not r.ok:
                return StageResult(False, f"code {r.code}")
        self._dir(ctx).mkdir(parents=True, exist_ok=True)
        (self._dir(ctx) / "r.txt").write_text(f"run {self.runs}")
        return StageResult(True)


def toy_project(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "project.yaml").write_text("sections:\n  - {name: s1, video: v.mp4}\n", encoding="utf-8")
    return Project(root)


def test_rerun_moves_prev(tmp_path, monkeypatch):
    st = [Toy("a"), Toy("b"), Toy("c", "project")]
    monkeypatch.setattr(base, "all_stages", lambda: st)
    p = toy_project(tmp_path)
    assert run_all(p, echo=None)
    assert run_all(p, echo=None, rerun="b")
    assert [s.runs for s in st] == [1, 2, 2]
    sec = p.section("s1").root
    prev = list(sec.glob("out_b_prev_*"))
    assert len(prev) == 1 and (prev[0] / "r.txt").read_text() == "run 1"      # previous result kept
    assert (sec / "out_b" / "r.txt").read_text() == "run 2"
    assert not list(sec.glob("out_a_prev_*"))
    assert len(list(p.root.glob("out_c_prev_*"))) == 1
    with pytest.raises(ValueError):
        run_all(p, echo=None, rerun="zzz")


# ---------------- cancel ----------------
def _wait_started(log, limit=60.0) -> bool:
    """Poll until the Toy's tool process has printed "started" (no fixed sleep: slow CI runners start Python late)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        try:
            if "started" in log.read_text(encoding="utf-8"):
                return True
        except OSError:
            pass
        time.sleep(0.02)
    return False


def test_cancel_kills_process(tmp_path, monkeypatch):
    st = [Toy("slow", sleep=60), Toy("after")]
    monkeypatch.setattr(base, "all_stages", lambda: st)
    p = toy_project(tmp_path)
    ev = threading.Event()
    when = {}

    def cancel_once_running():
        when["started"] = _wait_started(p.section("s1").root / "tool.log")
        when["t"] = time.monotonic()
        ev.set()
    threading.Thread(target=cancel_once_running, daemon=True).start()
    assert run_all(p, echo=None, cancel=ev) is False
    assert when["started"], "the tool process never started"
    assert time.monotonic() - when["t"] < 30                  # stopped by the cancel, not by the 60 s sleep ending
    assert st[1].runs == 0                                     # next stage doesn't run
    assert "cancelled" in (p.logs / "s1_slow.log").read_text(encoding="utf-8")
    assert "stopped: cancelled" in (p.section("s1").root / "tool.log").read_text(encoding="utf-8")
    # next run resumes (from the cancelled stage)
    st[0].sleep = None
    assert run_all(p, echo=None)
    assert [x.runs for x in st] == [2, 1]


def test_cancel_before_start(tmp_path, monkeypatch):
    st = [Toy("a")]
    monkeypatch.setattr(base, "all_stages", lambda: st)
    p = toy_project(tmp_path)
    ev = threading.Event()
    ev.set()
    assert run_all(p, echo=None, cancel=ev) is False and st[0].runs == 0


def test_gui_cancel(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    st = [Toy("slow", sleep=60)]
    monkeypatch.setattr(base, "all_stages", lambda: st)
    p = toy_project(tmp_path)
    c = TestClient(create_app(p.root))
    assert c.post("/api/run/cancel").status_code == 409        # not running
    assert c.post("/api/run", json={}).status_code == 200
    assert _wait_started(p.section("s1").root / "tool.log"), "the tool process never started"
    t0 = time.monotonic()
    assert c.post("/api/run/cancel").status_code == 200
    while time.monotonic() - t0 < 60:
        s = c.get("/api/run/state").json()
        if not s["running"]:
            break
        time.sleep(0.05)
    assert not s["running"] and s["ok"] is False and time.monotonic() - t0 < 30   # not the 60 s sleep ending
    assert any("cancelled" in line for line in s["lines"])


def test_unexpected_error_fails_one_section_only(tmp_path, monkeypatch):
    """Review 12-17: an exception in one section's stage used to abort the whole run (other sections never ran)."""
    class Boom(Toy):
        def run(self, ctx):
            if ctx.section.name == "s1":
                raise KeyError("oops")
            return super().run(ctx)

    st = [Boom("a"), Toy("b")]
    monkeypatch.setattr(base, "all_stages", lambda: st)
    root = tmp_path / "p"
    root.mkdir()
    (root / "project.yaml").write_text("sections:\n  - {name: s1, video: v.mp4}\n  - {name: s2, video: w.mp4}\n",
                                       encoding="utf-8")
    p = Project(root)
    assert run_all(p, echo=None) is False
    assert st[1].runs == 1                                               # s2 still ran both stages
    log = (p.logs / "s1_a.log").read_text(encoding="utf-8")
    assert "KeyError" in log and "a: failed unexpected error" in log
