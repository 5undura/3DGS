"""Report review (12-20): end-user outputs. Summary card and plain gate names, stale qa shown as out of date,
project-relative paths, thresholds that agree with qa, status / GUI qa lines, final PLY first in the viewer list,
units, off stages, light / dark / print CSS, a11y, escaping, map dot downsampling."""
import json
import os
import shutil
import time
from pathlib import Path

from a_fixtures import write_brush_ply

from indoorgs import schemas
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.qa import Qa, gate_info, qa_state, same_ply
from indoorgs.stages.report import MAX_DOTS, _pick_dots, _vr_cell, build_html, summary, collect

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


def _proj(tmp_path, joint=False, yaml_extra=""):
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root)
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8") + f"\njoint: {{enabled: {'true' if joint else 'false'}}}\n"
                 + yaml_extra, encoding="utf-8")
    return root


def _qa(root, n=500, logit=3.0):
    write_brush_ply(root / "merged" / "building.ply", n, logit)
    p = Project(root)
    assert Qa().run(StageContext(p, None, None, lambda m: None)).ok
    return p


def test_qa_json_stores_project_relative_ply_and_gate_info(tmp_path):
    p = _qa(_proj(tmp_path))
    rec = schemas.read_json(p.qa_json)
    assert rec["ply"] == "merged/building.ply"
    assert set(rec["gates"]) >= {"health", "budget", "translucent"}            # keys unchanged, still bools
    assert all(isinstance(v, bool) for v in rec["gates"].values())
    gi = rec["gate_info"]["translucent"]
    assert gi["title"] == "Solid surfaces" and gi["limit"] == "at most 92%" and gi["meaning"] and gi["hint"]
    assert str(tmp_path) not in json.dumps(rec)                                  # no absolute path in qa.json


def test_same_ply_reads_old_absolute_paths(tmp_path):
    p = Project(_proj(tmp_path))
    ply = p.building_ply
    assert same_ply(p, "merged/building.ply", ply) and not same_ply(p, "joint/building.ply", ply)
    assert same_ply(p, str(ply), ply)                                            # old absolute, inside the project
    assert same_ply(p, "/home/someone/old/demo/merged/building.ply", ply)        # project moved or unzipped
    assert same_ply(p, "C:\\Users\\x\\demo\\merged\\building.ply", ply)          # written on Windows
    assert not same_ply(p, "/home/someone/old/demo/joint/building.ply", ply)


def test_moved_project_is_not_reported_as_another_ply(tmp_path):
    root = _proj(tmp_path)
    p = _qa(root)
    rec = schemas.read_json(p.qa_json)
    rec["ply"] = "/elsewhere/user/demo/merged/building.ply"                      # an old absolute path
    schemas.write_json(p.qa_json, rec)
    html = build_html(Project(root))
    assert "another PLY" not in html and "QA is out of date" not in html
    assert str(root) not in html and "Project <b>demo</b>" in html               # folder name only
    assert "<code>merged/building.ply</code>" in html


def test_stale_qa_is_shown_out_of_date_with_greyed_gates(tmp_path):
    root = _proj(tmp_path)
    p = _qa(root)
    assert summary(p, collect(p))["verdict"] == "Good"
    time.sleep(0.05)
    write_brush_ply(root / "merged" / "building.ply", 700, 3.0)
    t = time.time() + 5
    os.utime(root / "merged" / "building.ply", (t, t))
    assert not Qa().is_done(StageContext(p, None, None, lambda m: None))
    assert qa_state(p)["state"] == "stale"
    html = build_html(p)
    assert "QA is out of date" in html and "indoorgs run demo" in html
    assert '<tr class="stale">' in html and "was <span" in html and "Needs attention" in html


def test_summary_verdicts_and_facts(tmp_path):
    root = _proj(tmp_path)
    p = Project(root)
    assert summary(p, collect(p))["verdict"] == "Not finished"                 # no final file
    p = _qa(root, logit=-3.0)                                                    # all splats semi-transparent
    sm = summary(p, collect(p))
    assert sm["verdict"] == "Failed" and any(g["key"] == "translucent" and not g["ok"] for g in sm["gates"])
    facts = dict(sm["facts"])
    assert facts["Final file"] == "<code>merged/building.ply</code>" and "kB" in facts["File size"]
    assert facts["Splats"] == "500" and facts["Semi-transparent (limit 92%)"].startswith("100.0%")
    html = build_html(p)
    assert html.index('class="verdict') < html.index("<h2>Sections")             # verdict on top
    assert "Solid surfaces" in html and "train.trainer: lichtfeld" in html


def test_qa_off_and_stage_off_labels(tmp_path):
    root = _proj(tmp_path, yaml_extra="qa: {enabled: false}\nfinetune: {enabled: false}\n")
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("walls: {enabled: true", "walls: {enabled: false"),
                 encoding="utf-8")
    write_brush_ply(root / "merged" / "building.ply", 50, 3.0)
    p = Project(root)
    html = build_html(p)
    assert "Not checked" in html and "off (project.yaml <code>qa.enabled</code>)" in html
    assert "off (project.yaml <code>walls.enabled</code>)" in html
    assert "off (project.yaml <code>finetune.enabled</code>)" in html
    assert "joint training: <span" in html


def test_columns_units_and_eval_every(tmp_path):
    root = _proj(tmp_path)
    sec = root / "sections" / "corridor1"
    schemas.write_json(sec / "frames" / "done.json", {"version": 1, "fps": 30.0, "count": 100})
    schemas.write_json(sec / "diagnose.json", {"version": 1, "registered": 80, "total": 100, "reproj_error_px": 0.7,
                                               "teleports": [], "outside_space": [], "far_from_prior": [],
                                               "excluded": []})
    run = sec / "train" / "brush_default"
    schemas.write_json(run / "eval.json", {"version": 1, "psnr": 25.0, "eval_every": 4, "eval_split": True})
    schemas.write_json(run / "stats.json", {"version": 1, "count": 1000, "translucent_ratio": 0.5})
    html = build_html(Project(root))
    assert "Registered (final)" in html and "Registered (first pass)" in html
    assert "Trainer_preset" not in html and "Training run" in html and "PSNR (dB)" in html
    assert "20 (1 in every 4)" in html and "Reprojection error (px)" in html
    assert "caution above 80%" in html and "allows up to 92%" in html
    assert "23–29 dB" in html


def test_css_theme_print_and_a11y(tmp_path):
    html = build_html(Project(_proj(tmp_path)))
    assert "prefers-color-scheme:dark" in html and "@media print" in html and 'class="scroll"' in html
    assert "<main>" in html and "<caption>" in html and 'role="img"' in html and '<title id="map-t">' in html
    assert "<th>" not in html                                                    # every header cell has a scope
    assert "http://" not in html.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "<script" not in html and "<link" not in html


def _contrast(a, b):
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_muted_and_status_colours_have_contrast():
    import re
    from indoorgs.stages.report import CSS
    light, dark = CSS.split("@media (prefers-color-scheme:dark)")[:2]
    var = lambda block, k: re.search(rf"--{k}:(#[0-9a-f]{{6}})", block).group(1)  # noqa: E731
    for block in (light, dark):
        for bg in ("bg", "panel"):
            for fg in ("dim", "mute", "bad", "ok", "caution"):
                assert _contrast(var(block, fg), var(block, bg)) >= 4.5, (fg, bg)


def test_svg_escapes_title_and_vr_cell_guards_numbers(tmp_path):
    root = _proj(tmp_path)
    sec = root / "sections" / "corridor1"
    schemas.write_json(sec / "colmap" / "priors.json", {"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": "a.jpg", "t": "<b>x</b>", "xyz": [0.0, 1.0, 1.4], "sigma": [0.5, 0.5, 0.3]}]})
    html = build_html(Project(root))
    assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;" in html
    cell = _vr_cell({"walls_pct_5": "n/a", "worst": {"wall": {"id": "<w>", "pct_9": "high"}}})
    assert "worst wall" not in cell and "-" in cell
    assert "&lt;w&gt;" in _vr_cell({"worst": {"wall": {"id": "<w>", "pct_9": 50}}})


def test_map_dots_are_downsampled_keeping_excluded(tmp_path):
    frames = [{"image": f"f{i}.jpg", "xyz": [i * 0.01, 0, 0]} for i in range(5000)]
    bad = {f"f{i}.jpg" for i in range(0, 5000, 100)}
    keep = _pick_dots(frames, bad)
    assert len(keep) <= MAX_DOTS and bad <= {f["image"] for f in keep}
    root = _proj(tmp_path)
    sec = root / "sections" / "corridor1"
    schemas.write_json(sec / "colmap" / "priors.json", {"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": f["image"], "t": 0.0, "xyz": [f["xyz"][0] - 3, 2.0, 1.4], "sigma": [0.5, 0.5, 0.3]}
        for f in frames]})
    html = build_html(Project(root))
    assert html.count('<circle cx=') <= MAX_DOTS + 10 and "Showing at most 300" in html


def test_status_ends_with_qa_line_and_report_path(tmp_path, capsys):
    from indoorgs import cli
    root = _proj(tmp_path)
    p = _qa(root, logit=-3.0)
    lines = cli.qa_status_lines(p)
    assert lines[0].startswith("qa: 1 gate failed (translucent)")
    assert any("failed: Solid surfaces (translucent): 100.0%, needs at most 92%." in x for x in lines)
    assert not any("report:" in x for x in lines)
    from indoorgs.stages.report import write_report
    write_report(p)
    assert cli.qa_status_lines(p)[-1] == f"report: {p.report}"
    t = time.time() + 5
    os.utime(p.building_ply, (t, t))
    assert cli.qa_status_lines(p)[0].startswith("qa: out of date")


def test_gui_final_ply_first_and_qa_notices(tmp_path):
    from indoorgs.gui import workspace
    root = _proj(tmp_path, joint=True)
    p = _qa(root, logit=-3.0)
    assert workspace.result_plys(p)[0] == {"id": "final", "label": "Final (whole building)",
                                           "path": "merged/building.ply", "final": True}
    write_brush_ply(p.joint_ply, 100, 3.0)
    t = time.time() + 5
    os.utime(p.joint_ply, (t, t))
    plys = workspace.result_plys(p)
    assert plys[0]["path"] == "joint/building.ply" and plys[1]["path"] == "merged/building.ply"
    q = [n for n in workspace.notices(p) if n.get("kind") == "qa"]
    assert len(q) == 1 and "out of date" in q[0]["text"]                       # qa ran on merged, final is joint
    assert Qa().run(StageContext(p, None, None, lambda m: None)).ok
    os.utime(p.qa_json, (t + 1, t + 1))                                          # written after the (future-dated) PLY
    assert [n for n in workspace.notices(p) if n.get("kind") == "qa"] == []
    p2 = _qa(_proj(tmp_path / "b"), logit=-3.0)
    q = [n for n in workspace.notices(p2) if n.get("kind") == "qa"]
    assert q and q[0]["gate"] == "translucent" and "Solid surfaces" in q[0]["text"] and str(p2.root) in q[0]["text"]


def test_gate_info_for_an_old_qa_json(tmp_path):
    p = Project(_proj(tmp_path))
    info = gate_info(p, {"gates": {"placement": False, "mystery": False}})
    assert info["placement"]["title"] == "Section placement" and "--rerun merge" in info["placement"]["hint"]
    assert info["mystery"]["title"] == "mystery"


def test_gui_report_frame_gets_the_dark_theme(tmp_path):
    import pytest
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    c = TestClient(create_app(_proj(tmp_path)))
    r = c.get("/api/report?rebuild=1&theme=dark")
    assert r.status_code == 200 and '<html lang="en" data-theme="dark">' in r.text
    assert "sandbox" in r.headers["content-security-policy"]
    assert 'data-theme="<' not in c.get("/api/report?theme=%3Cx%3E").text and "data-theme" not in \
        c.get("/api/report").text.split("<head>")[0]
    static = Path(__file__).resolve().parents[1] / "src" / "indoorgs" / "gui" / "static" / "results.js"
    assert "contentDocument" not in static.read_text(encoding="utf-8")           # dead style injection removed
