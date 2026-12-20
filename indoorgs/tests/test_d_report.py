import shutil
from pathlib import Path

from indoorgs import schemas
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.report import Report, write_report

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


def _copy(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root)
    return root


def test_report_without_results(tmp_path):
    root = _copy(tmp_path)
    p = Project(root)
    res = Report().run(StageContext(p, None, None, lambda m: None))
    assert res.ok
    html = (root / "report.html").read_text(encoding="utf-8")
    assert "not yet" in html and "corridor1" in html and "<svg" in html     # space exists
    assert "http://" not in html.replace('xmlns="http://www.w3.org/2000/svg"', "")   # no external resources


def test_report_without_space(tmp_path):
    root = _copy(tmp_path)
    (root / "floorplan" / "plan.json").unlink()
    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "<svg" not in html and "no floorplan/plan.json" in html


def test_report_with_results(tmp_path):
    root = _copy(tmp_path)
    sec = root / "sections" / "room_r101"
    schemas.write_json(sec / "frames" / "done.json", {"version": 1, "fps": 24.0, "count": 1540})
    schemas.write_json(sec / "diagnose.json", {"version": 1, "registered": 1072, "total": 1084, "reproj_error_px": 0.96,
                                               "teleports": [], "outside_space": ["f_00002_000024.jpg"],
                                               "far_from_prior": [], "excluded": ["f_00002_000024.jpg"]})
    schemas.write_json(sec / "colmap" / "priors.json", {"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": "f_00001_000000.jpg", "t": 0.0, "xyz": [-2.9, 3.97, 1.4], "sigma": [0.5, 0.5, 0.3]},
        {"image": "f_00002_000024.jpg", "t": 1.0, "xyz": [0.5, 3.97, 1.4], "sigma": [0.5, 0.5, 0.3]}]})
    run = sec / "train" / "brush_default"
    schemas.write_json(run / "eval.json", {"version": 1, "psnr": 26.79, "ssim": 0.885, "n_eval": 133, "eval_every": 8})
    schemas.write_json(run / "stats.json", {"version": 1, "count": 3000000, "translucent_ratio": 0.869, "needle_ratio": 0.01})
    run2 = sec / "train" / "lichtfeld_quality"
    schemas.write_json(run2 / "stats.json", {"version": 1, "count": 2900000, "translucent_ratio": 0.494, "needle_ratio": 0.01})
    (sec / "train" / "brush_x_failed_20260101").mkdir()
    schemas.write_json(root / "merged" / "layout.json", {"version": 1, "sections": {"room_r101": [[1, 0, 0, 0]] * 4}})

    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "1,540" in html and "1,072" in html and "26.79" in html
    assert "86.9%" in html and "above 80%</span>" in html        # section caution (the final-file gate is qa's 92%)
    assert "49.4%" in html and html.count("above 80%</span>") == 1
    assert "lichtfeld_quality" in html and "_failed_" not in html
    assert 'class="bad"><title>f_00002_000024.jpg' in html  # excluded image dot (colour from a CSS variable)
    assert "sections: 1" in html


def test_report_escapes(tmp_path):
    root = _copy(tmp_path)
    plan = schemas.read_json(root / "floorplan" / "plan.json")
    plan["rooms"][0]["name"] = "<script>alert(1)</script>"
    schemas.write_json(root / "floorplan" / "plan.json", plan)
    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_report_shows_seethrough_quality_and_plan_align(tmp_path):
    root = _copy(tmp_path)
    sec = root / "sections" / "corridor1"
    schemas.write_json(sec / "diagnose.json", {
        "version": 1, "registered": 250, "total": 261, "reproj_error_px": 0.8, "teleports": [], "outside_space": [],
        "far_from_prior": [], "excluded": ["a.jpg", "b.jpg", "c.jpg"],
        "rotation_jumps": {"spikes": [{"image": "a.jpg"}], "jumps": []}, "low_observations": ["b.jpg"],
        "high_reproj_error": ["a.jpg", "c.jpg"], "warnings": ["40 images with high reprojection error: over 15%"]})
    run = sec / "train" / "brush_default"
    schemas.write_json(run / "eval.json", {"version": 1, "psnr": 25.75})
    schemas.write_json(run / "stats.json", {"version": 1, "count": 3000000, "translucent_ratio": 0.869,
                                            "wall_seethrough": {"walls_pct": 12.34, "all_pct": 9.0, "novel": {
                                                "walls_pct": 23.45, "floor_pct": 31.2, "walls_pct_strict": 61.0,
                                                "floor_pct_strict": 70.5}}})
    schemas.write_json(sec / "walls" / "planes.json", {"version": 1, "fit": [], "plan_align": {
        "apply": True, "enabled": True, "message": "plan wall transform: scale 1.0621, rot 0.15 deg"}})
    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "Wall see-through (train views)" in html and "12.3%" in html
    assert "Novel-view see-through" in html and "23.4% / 31.2%" in html and "61.0% / 70.5%" in html
    assert "rotation jumps 1" in html and "low observations 1" in html and "high reprojection error 2" in html
    assert "excluded 3" in html
    assert "over 15%" in html
    assert "scale 1.0621" in html and "used by merge" in html


def test_report_photo_counts_recover_fold_and_psnr_note(tmp_path):
    """12-03: image count flow (recovery, diagnose reasons, eval), folded segment, revisit warning, PSNR none display."""
    root = _copy(tmp_path)
    sec = root / "sections" / "corridor1"
    schemas.write_json(sec / "frames" / "done.json", {"version": 1, "fps": 30.0, "count": 1100})
    schemas.write_json(sec / "colmap" / "register.json", {
        "version": 1, "model": "sparse_recovered/0", "aligned": True, "folded": True,
        "pass2_attempts": [{"chosen": True, "why": ["30% of images far from priors"],
                            "fold": {"segments": [{"range": "#300~#349", "bad": 40, "images": 50,
                                                   "resid_median_m": 2.4, "rot_median_deg": 3.0}]}}],
        "recover": {"applied": True, "registered_before": 1017, "recovered": 70, "recovered_unregistered": 62,
                    "recovered_bad": 8, "removed_bad": 2, "rejected": {"no_prediction": 13, "far": 3},
                    "recovered_where": "#300~#349", "rejected_where": "#700~#712"}})
    schemas.write_json(sec / "diagnose.json", {
        "version": 1, "registered": 1085, "total": 1100, "teleports": [], "outside_space": [], "far_from_prior": [],
        "excluded": ["a.jpg", "b.jpg"], "excluded_by": {"teleports": 2}, "position_warnings": 75, "warnings": [],
        "revisit": {"warn": True, "message": "revisit consistency: #250~299 <-> #300~349 20 cm"}})
    run = sec / "train" / "lichtfeld_default"
    schemas.write_json(run / "eval.json", {"version": 1, "psnr": None, "ssim": None, "n_eval": 0, "eval_split": False})
    schemas.write_json(run / "stats.json", {"version": 1, "count": 3000000, "translucent_ratio": 0.45})
    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "Image counts" in html and "1,017" in html and "+70" in html and "1,083" in html
    assert "0 (all images trained)" in html and "none (all images trained)" in html
    assert "62 unregistered images" in html and "teleport 2" in html and "75 images far from route/plan but kept" in html
    assert "Folded" in html and "#300~#349 (40/50 images" in html and "Revisit (place passed twice) mismatch" in html
    assert "no prediction (good neighbors too far) 13" in html
    # training with the eval split on: eval count and training count
    schemas.write_json(run / "eval.json", {"version": 1, "psnr": 27.0, "n_eval": None, "eval_every": 8, "eval_split": True})
    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "136 (1 in every 8)" in html and "<b>947</b>" in html and "27.00" in html
