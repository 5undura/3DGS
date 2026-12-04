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
    assert "아직 없음" in html and "corridor1" in html and "<svg" in html     # 공간은 있음
    assert "http://" not in html.replace('xmlns="http://www.w3.org/2000/svg"', "")   # 외부 리소스 없음


def test_report_without_space(tmp_path):
    root = _copy(tmp_path)
    (root / "floorplan" / "plan.json").unlink()
    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "<svg" not in html and "plan.json 없음" in html


def test_report_with_results(tmp_path):
    root = _copy(tmp_path)
    sec = root / "sections" / "room_b117"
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
    schemas.write_json(root / "merged" / "layout.json", {"version": 1, "sections": {"room_b117": [[1, 0, 0, 0]] * 4}})

    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "1,540" in html and "1,072" in html and "26.79" in html
    assert "86.9%" in html and "VR에서 비칠 수 있음" in html
    assert "49.4%" in html and html.count("VR에서 비칠 수 있음") == 1
    assert "lichtfeld_quality" in html and "_failed_" not in html
    assert 'fill="#dc2626"' in html                     # 제외 사진 빨간 점
    assert "구간 1개" in html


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
        "high_reproj_error": ["a.jpg", "c.jpg"], "warnings": ["재투영 오차 큰 사진 40장: 15% 넘음"]})
    run = sec / "train" / "brush_default"
    schemas.write_json(run / "eval.json", {"version": 1, "psnr": 25.75})
    schemas.write_json(run / "stats.json", {"version": 1, "count": 3000000, "translucent_ratio": 0.869,
                                            "wall_seethrough": {"walls_pct": 12.34, "all_pct": 9.0, "novel": {
                                                "walls_pct": 23.45, "floor_pct": 31.2, "walls_pct_strict": 61.0,
                                                "floor_pct_strict": 70.5}}})
    schemas.write_json(sec / "walls" / "planes.json", {"version": 1, "fit": [], "plan_align": {
        "apply": True, "enabled": True, "message": "도면 기준 변환: 축척 1.0621, 회전 0.15도"}})
    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "벽 비침 (학습 시점)" in html and "12.3%" in html
    assert "새 시점 비침" in html and "23.4% / 31.2%" in html and "61.0% / 70.5%" in html
    assert "회전 튐 1" in html and "관측 부족 1" in html and "재투영 오차 큼 2" in html and "뺀 사진 3" in html
    assert "15% 넘음" in html
    assert "축척 1.0621" in html and "merge 에서 씀" in html


def test_report_photo_counts_recover_fold_and_psnr_note(tmp_path):
    """12-03: 사진 수 흐름 (되살림·진단 이유·평가), 접힘 구간, 재방문 경고, PSNR 없음 표시."""
    root = _copy(tmp_path)
    sec = root / "sections" / "corridor1"
    schemas.write_json(sec / "frames" / "done.json", {"version": 1, "fps": 30.0, "count": 1100})
    schemas.write_json(sec / "colmap" / "register.json", {
        "version": 1, "model": "sparse_recovered/0", "aligned": True, "folded": True,
        "pass2_attempts": [{"chosen": True, "why": ["제약에서 먼 사진 30%"],
                            "fold": {"segments": [{"range": "#300~#349", "bad": 40, "images": 50,
                                                   "resid_median_m": 2.4, "rot_median_deg": 3.0}]}}],
        "recover": {"applied": True, "registered_before": 1017, "recovered": 70, "recovered_unregistered": 62,
                    "recovered_bad": 8, "removed_bad": 2, "rejected": {"no_prediction": 13, "far": 3},
                    "recovered_where": "#300~#349", "rejected_where": "#700~#712"}})
    schemas.write_json(sec / "diagnose.json", {
        "version": 1, "registered": 1085, "total": 1100, "teleports": [], "outside_space": [], "far_from_prior": [],
        "excluded": ["a.jpg", "b.jpg"], "excluded_by": {"teleports": 2}, "position_warnings": 75, "warnings": [],
        "revisit": {"warn": True, "message": "재방문 일관성: #250~299 <-> #300~349 20 cm"}})
    run = sec / "train" / "lichtfeld_default"
    schemas.write_json(run / "eval.json", {"version": 1, "psnr": None, "ssim": None, "n_eval": 0, "eval_split": False})
    schemas.write_json(run / "stats.json", {"version": 1, "count": 3000000, "translucent_ratio": 0.45})
    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "사진 수" in html and "1,017" in html and "+70" in html and "1,083" in html
    assert "0 (사진 전부 학습)" in html and "없음 (사진 전부 학습)" in html
    assert "정합 안 됐던 사진 62장" in html and "순간이동 2" in html and "빼지 않은 사진 75장" in html
    assert "접힘 판정" in html and "#300~#349 (40/50장" in html and "재방문(두 번 지난 곳) 어긋남" in html
    assert "앞뒤 정상 프레임이 멀어 예측 못 함 13" in html
    # 평가 나누기를 켠 학습이면 평가 장수와 학습 장수
    schemas.write_json(run / "eval.json", {"version": 1, "psnr": 27.0, "n_eval": None, "eval_every": 8, "eval_split": True})
    html = write_report(Project(root)).read_text(encoding="utf-8")
    assert "136 (8장마다 1장)" in html and "<b>947</b>" in html and "27.00" in html
