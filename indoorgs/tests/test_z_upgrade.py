"""Upgrade review 0.2.0 -> 0.2.1 (12-20): plan.json that 0.2.0 accepted, trust fingerprint of the automatic LichtFeld
template, legacy merged/layout.json placements, register.json without a pose fingerprint, qa.json without settings,
an export interval that does not divide the training steps, CHANGELOG upgrade notes."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from indoorgs import cli, schemas, trust
from indoorgs.colmap import runner
from indoorgs.project import Project
from indoorgs.stages import merge as mg
from indoorgs.stages.base import StageContext, run_all

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo"


def _demo(tmp_path, name="demo") -> Path:
    root = tmp_path / name
    shutil.copytree(DEMO, root)
    return root


def _edit_plan(root: Path, f) -> None:
    pj = root / "floorplan" / "plan.json"
    d = json.loads(pj.read_text(encoding="utf-8"))
    f(d)
    pj.write_text(json.dumps(d), encoding="utf-8")


# plan.json variants 0.2.0 accepted and 0.2.1 refuses (reviewer drv/plans.py)
def _dup_door(d): d["doors"][1]["id"] = d["doors"][0]["id"]
def _int_door(d): d["doors"][0]["id"] = 3
def _width0(d): d["doors"][0]["width"] = 0
def _bool_z(d): d["rooms"][1]["floor_z"] = True
def _collinear(d):
    d["rooms"][0].pop("box", None)
    d["rooms"][0]["floor"] = [[0, 0], [1, 1], [2, 2]]


OLD_PLANS = {"dup door ids": _dup_door, "numeric door id": _int_door, "door width 0": _width0,
             "bool floor_z": _bool_z, "collinear outline": _collinear}


# ---------------------------------------------------------------- 1) invalid plan.json
@pytest.mark.parametrize("name", sorted(OLD_PLANS))
def test_old_plan_is_reported_plainly_by_check_and_run(tmp_path, capsys, name):
    root = _demo(tmp_path)                                      # the demo plan has 2 doors, 2 rooms
    _edit_plan(root, OLD_PLANS[name])
    p = Project(root)
    why = p.plan_problem()
    assert why and why.startswith("plan.json is invalid: ") and "Fix it in the GUI editor (Floor plan)" in why
    with pytest.raises(schemas.PlanError):
        schemas.load_plan(p.plan_json)
    capsys.readouterr()
    assert cli.main(["check", str(root)]) == 1
    out = capsys.readouterr().out
    assert "space (plan.json): plan.json is invalid" in out and "space (plan.json): ok" not in out
    assert "plan.json" in out.splitlines()[-1]                  # counted as a problem
    assert cli.main(["run", str(root), "--trust"]) == 2
    cap = capsys.readouterr()
    assert "cannot run: plan.json is invalid" in cap.err
    assert "please report" not in cap.out + cap.err and "SchemaError" not in cap.out + cap.err


def test_scope_warning_says_plan_unreadable(tmp_path):
    root = _demo(tmp_path)
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("    video: D:/capture/5.MP4",
                                                       "    video: D:/capture/5.MP4\n    rooms: [r101]", 1),
                 encoding="utf-8")
    _edit_plan(root, _width0)
    w = [x for x in Project(root).scope_warnings() if "capture scope" in x]
    assert w and "plan.json unreadable" in w[0] and "no plan.json" not in w[0]
    (root / "floorplan" / "plan.json").rename(root / "floorplan" / "plan_skip.json")
    w = [x for x in Project(root).scope_warnings() if "capture scope" in x]
    assert w and "no plan.json" in w[0]


def test_valid_plan_has_no_problem_and_bad_json_is_reported(tmp_path):
    root = _demo(tmp_path)
    assert Project(root).plan_problem() is None
    (root / "floorplan" / "plan.json").write_text("{not json", encoding="utf-8")
    assert "not valid JSON" in Project(root).plan_problem()
    shutil.rmtree(root / "floorplan")
    assert Project(root).plan_problem() is None                 # no plan: space features off, not a problem


def test_stage_reading_an_invalid_plan_fails_with_the_plain_message(tmp_path, monkeypatch):
    """A stage that reads plan.json (prior, link, walls, …) when the preflight was skipped (GUI, realign)."""
    from indoorgs.stages.extract import Extract
    root = _demo(tmp_path)
    _edit_plan(root, _width0)
    p = Project(root)

    def reads_plan(self, ctx):
        schemas.load_plan(ctx.project.plan_json)
        raise AssertionError("not reached")
    monkeypatch.setattr(Extract, "run", reads_plan)
    monkeypatch.setattr(Extract, "is_done", lambda self, ctx: False)
    lines: list[str] = []
    assert not run_all(p, until="extract", echo=lines.append)
    text = "\n".join(lines)
    assert "plan.json is invalid" in text and "Fix it in the GUI editor" in text
    assert "please report" not in text and "Traceback" not in text


def test_gui_build_blocked_with_the_plan_message(tmp_path):
    from indoorgs.gui.server import run_blockers
    root = _demo(tmp_path)
    _edit_plan(root, _collinear)
    assert run_blockers(Project(root), None, None).startswith("cannot run: plan.json is invalid")


# ---------------------------------------------------------------- 2) trust: template by content
def test_identical_newer_lichtfeld_template_keeps_trust(tmp_path):
    root = _demo(tmp_path)
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace(
        "train: {trainer: brush, preset: default}",
        "train: {trainer: lichtfeld, preset: default, lichtfeld_overrides: {iterations: 10}}"), encoding="utf-8")
    p = Project(root)
    sec = p.cfg.sections[0].name
    f = root / "sections" / sec / "train" / "lichtfeld_default" / "training_config.json"
    f.parent.mkdir(parents=True)
    f.write_text('{"optimization": {"a": 1}}', encoding="utf-8")
    store = tmp_path / "trusted.json"
    trust.mark(p.root, p.cfg, store)
    fp1 = trust.fingerprint(p.root, p.cfg)
    # a later training writes the same template into a newer folder: path changes, content does not
    g = root / "sections" / sec / "train" / "lichtfeld_default_2" / "training_config.json"
    g.parent.mkdir(parents=True)
    g.write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    t = time.time() + 5
    os.utime(g, (t, t))
    assert trust.fingerprint(p.root, p.cfg) == fp1
    assert trust.is_trusted(p.root, p.cfg, store)
    assert "sha256" in trust.program_paths(p.cfg, p.root)["train.lichtfeld_template (auto)"]   # still shown with path
    g.write_text('{"optimization": {"a": 2}}', encoding="utf-8")
    assert not trust.is_trusted(p.root, p.cfg, store)          # other content asks again


# ---------------------------------------------------------------- 3) legacy layout.json placements
I4 = np.eye(4).tolist()


def _layout(tmp_path, sections: dict) -> Path:
    f = tmp_path / "layout.json"
    f.write_text(json.dumps({"version": 1, "sections": sections}), encoding="utf-8")
    return f


def test_all_legacy_layout_entries_give_the_hint(tmp_path):
    f = _layout(tmp_path, {"a": {"matrix_4x4": I4, "source": "layout.json"},
                           "b": {"matrix_4x4": I4, "source": "layout.json"}})
    out, notes = mg.read_layout(f, ["a", "b"])
    assert set(out) == {"a", "b"}
    assert mg.LEGACY_LAYOUT_HINT in notes and notes.count(mg.LEGACY_LAYOUT_HINT) == 1
    h = mg.LEGACY_LAYOUT_HINT
    assert '"manual"' in h and "--rerun merge" in h and "delete the other" in h


@pytest.mark.parametrize("sections", [
    {"a": {"matrix_4x4": I4, "source": "layout.json"}, "b": {"matrix_4x4": I4, "source": "manual"}},
    {"a": {"matrix_4x4": I4, "source": "layout.json", "written_sha1": {"entry": "x"}}},
    {"a": {"matrix_4x4": I4, "source": "auto_frame"}},
])
def test_no_hint_when_not_every_entry_is_legacy(tmp_path, sections):
    _, notes = mg.read_layout(_layout(tmp_path, sections), list(sections))
    assert mg.LEGACY_LAYOUT_HINT not in notes


# ---------------------------------------------------------------- 4) register.json without external.fingerprint
def _old_register(tmp_path, monkeypatch):
    import test_v_lingbot as TV
    from indoorgs.stages.poses import Poses, out_dir
    root, ctx, logs, log, fk = TV.setup(tmp_path, monkeypatch)
    assert Poses().run(ctx).ok
    out = out_dir(ctx.paths)
    ctx.paths.data_model.mkdir(parents=True)
    ctx.paths.colmap.mkdir(parents=True, exist_ok=True)
    reg = ctx.paths.colmap / "register.json"
    reg.write_text(json.dumps({"mode": "external", "external": {"source": "lingbot", "path": str(out), "poses": 12}}),
                   encoding="utf-8")
    return ctx, out, reg


def test_old_register_json_older_poses_backfills_fingerprint(tmp_path, monkeypatch):
    from indoorgs.stages.register import Register
    ctx, out, reg = _old_register(tmp_path, monkeypatch)
    t = time.time() + 60                                        # register.json newer than every pose file
    os.utime(reg, (t, t))
    before = reg.stat().st_mtime_ns
    assert Register().is_done(ctx)
    ex = json.loads(reg.read_text(encoding="utf-8"))["external"]
    assert ex["fingerprint"] and ex["source_id"] and ex["fingerprint_backfilled"] and ex["poses"] == 12
    assert reg.stat().st_mtime_ns == before                     # later stages compare times with it
    assert Register().is_done(ctx) and Register().stale_settings(ctx) is None


def test_old_register_json_with_newer_poses_redoes_register(tmp_path, monkeypatch):
    from indoorgs.stages.register import Register
    ctx, out, reg = _old_register(tmp_path, monkeypatch)
    t = time.time() - 600
    os.utime(reg, (t, t))                                       # poses written after register.json
    msgs: list[str] = []
    c = StageContext(ctx.project, ctx.section, ctx.paths, msgs.append)
    assert not Register().is_done(c)
    assert any("external poses changed" in m and "newer than register.json" in m for m in msgs)
    assert "fingerprint" not in json.loads(reg.read_text(encoding="utf-8"))["external"]


# ---------------------------------------------------------------- 5) qa.json from 0.2.0
def _qa_project(tmp_path):
    from a_fixtures import write_brush_ply
    from indoorgs.stages.qa import Qa
    root = _demo(tmp_path)
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8") + "\njoint: {enabled: false}\n", encoding="utf-8")
    write_brush_ply(root / "merged" / "building.ply", 500, 3.0)
    p = Project(root)
    assert Qa().run(StageContext(p, None, None, lambda m: None)).ok
    rec = schemas.read_json(p.qa_json)
    rec.pop("settings")                                         # what 0.2.0 wrote
    st = p.qa_json.stat()
    schemas.write_json(p.qa_json, rec)
    os.utime(p.qa_json, ns=(st.st_atime_ns, st.st_mtime_ns))
    return p


def test_old_qa_json_says_older_version(tmp_path):
    from indoorgs.gui import workspace
    from indoorgs.stages.qa import QA_OLD_VERSION, qa_state
    from indoorgs.stages.report import build_html
    p = _qa_project(tmp_path)
    q = qa_state(p)
    assert q["state"] == "stale" and q["legacy"]
    line = cli.qa_status_lines(p)[0]
    assert QA_OLD_VERSION in line and "out of date" not in line
    n = [x for x in workspace.notices(p) if x.get("kind") == "qa"]
    assert len(n) == 1 and QA_OLD_VERSION in n[0]["text"] and "changed" not in n[0]["text"]
    html = build_html(p)
    assert "older version" in html and "QA is out of date" not in html


def test_old_qa_json_with_a_newer_ply_is_out_of_date(tmp_path):
    from indoorgs.stages.qa import qa_state
    p = _qa_project(tmp_path)
    t = time.time() + 5
    os.utime(p.building_ply, (t, t))
    q = qa_state(p)
    assert q["state"] == "stale" and not q["legacy"]
    assert cli.qa_status_lines(p)[0].startswith("qa: out of date")


# ---------------------------------------------------------------- 7) export interval vs training steps
def test_export_every_not_dividing_steps_is_finished_not_stopped_early(tmp_path, monkeypatch):
    import test_z_train_review as TZ
    from indoorgs.stages.train import RUN_JSON, Train
    p, ctx, img, logs = TZ.setup(tmp_path, extra=", extra_args: ['--export-every=3000']")   # fast: 5000 steps
    fake0, calls = TZ.brush_fake(img, export_at=3000)
    seen: list[int] = []

    def fake(cmd, *a, **k):                                     # how many log lines existed when training started
        if "--help" not in cmd and "--version" not in cmd:
            seen.append(len(logs))
        return fake0(cmd, *a, **k)
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert res.ok, res.message
    run = ctx.paths.train_run("brush", "fast")
    assert (run / "splat.ply").exists() and not list(run.parent.glob("*_failed_*"))
    assert json.loads((run / RUN_JSON).read_text(encoding="utf-8"))["last_export"] == 3000
    warn = [k for k, m in enumerate(logs) if "does not divide the 5000 training steps" in m and "step 3000" in m]
    assert warn and seen and warn[0] < seen[0]                   # warned before the trainer started


def test_export_below_the_last_interval_is_still_stopped_early(tmp_path, monkeypatch):
    import test_z_train_review as TZ
    from indoorgs.stages.train import Train
    p, ctx, img, logs = TZ.setup(tmp_path, extra=", extra_args: ['--export-every=2000']")   # last export 4000
    fake, _ = TZ.brush_fake(img, export_at=2000)
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert not res.ok and "stopped early at iteration 2000 of 5000" in res.message and "expected 4000" in res.message


def test_last_export_helper():
    from indoorgs.stages.train import last_export
    from indoorgs.trainers import REGISTRY
    ad = REGISTRY["brush"]
    assert last_export(ad, ["b", "--export-every", "1000"], 5000) == (5000, None)
    assert last_export(ad, ["b", "--export-every=3000"], 5000)[0] == 3000
    n, why = last_export(ad, ["b", "--export-every", "9000"], 5000)
    assert n == 5000 and "more than the 5000" in why
    assert last_export(REGISTRY["lichtfeld"], ["l", "--iter", "5000"], 5000) == (5000, None)


# ---------------------------------------------------------------- 6) CHANGELOG / README
def test_changelog_upgrade_notes():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    un = text.index("## [Unreleased]")
    rel = text.index("## [0.2.1] - 2026-12-20")
    assert "### Upgrading from 0.2.0" not in text[un:rel]               # 0.2.1 notes folded into 0.2.1
    body = text[rel:text.index("## [", rel + 5)]
    up = body.index("### Upgrading from 0.2.0")
    assert up < body.index("### ", up + 5)                               # first subsection of 0.2.1
    for k in ("--trust", "plan.json is invalid", '"manual"', "--rerun merge", "older version", "min_registered",
              "--export-every"):
        assert k in body[up:body.index("### ", up + 5)], k
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Upgrading" in readme and "CHANGELOG.md" in readme
