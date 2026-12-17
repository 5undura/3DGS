"""Review 11 (12-17): stages after registration on plan-free data (no floor plan, unknown unit)."""
import pytest
import numpy as np

from indoorgs import plyio, schemas
from indoorgs.colmap import model as cm
from indoorgs.project import Project
from indoorgs.stages import merge as mg, snap, walls as ws
from indoorgs.stages.base import StageContext

import test_p_merge_seams as tp
import test_t_generic as tg
import test_v_seam_image as tv


def room(rng, w=5.0, sp=0.05):
    P = []
    t, z = np.meshgrid(np.arange(-w / 2, w / 2, sp), np.arange(0, 2.6, sp))
    for sx in (-1, 1):
        P.append(np.c_[np.full(t.size, sx * w / 2), t.ravel(), z.ravel()])
        P.append(np.c_[t.ravel(), np.full(t.size, sx * w / 2), z.ravel()])
    x, y = np.meshgrid(np.arange(-w / 2, w / 2, sp), np.arange(-w / 2, w / 2, sp))
    P.append(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)])
    return np.concatenate(P) + rng.normal(0, 0.005, (sum(len(p) for p in P), 3))


def no_floor_project(tmp_path):
    """One section, walls.detect auto, no floor points, slow walk (2 cm per frame), true unit 5 m."""
    root = tmp_path / "p"
    root.mkdir()
    (root / "project.yaml").write_text("tools: {colmap: colmap}\nwalls: {detect: auto, seed: false}\n"
                                       "sections:\n  - {name: a, video: a.mp4}\n", encoding="utf-8")
    pr = Project(root)
    sp = pr.section("a")
    rng = np.random.default_rng(0)
    E = tv.sim3(0.2, 20.0, 5.0, (1.0, 2.0, -3.0))
    m = tg._model(E, floor=False, step=0.02)
    W = np.c_[rng.uniform(-1, 5, 3000), np.full(3000, 2.0), rng.uniform(0.9, 2.6, 3000)]
    pts = {i: cm.Point3D(i, E[:3, :3] @ x + E[:3, 3], np.zeros(3, np.uint8), 0.5,
                         np.array([[1, 0], [2, 0], [3, 0]], np.uint32)) for i, x in enumerate(W, 1)}
    cm.write_model(cm.Model(m.cameras, m.images, pts), sp.data_clean / "sparse" / "0")
    (sp.data_clean / "images").mkdir(parents=True, exist_ok=True)
    schemas.write_json(sp.colmap / "register.json", {"version": 1, "mapper": "mapper"})
    P = room(rng) @ E[:3, :3].T + E[:3, 3]
    plyio.write(sp.train_run("brush", "default") / "splat.ply", tp.splats(P))
    return pr, sp, len(P)


def test_no_floor_detect_frame_is_not_a_unit(tmp_path):
    """1 [high]: the walls.detect frame of a model without a floor holds a frame-spacing guess. Cleanup took it as
    metres and removed every splat; merge hid the 'size is a guess' warning."""
    pr, sp, n = no_floor_project(tmp_path)
    logs = []
    ctx = StageContext(pr, pr.cfg.sections[0], sp, logs.append)
    assert ws.Walls().run(ctx).ok
    fr = schemas.read_json(sp.planes_json).get("frame") or {}
    assert fr.get("unit_known") is False and "m_per_unit" not in fr
    assert snap.model_unit(ctx, cm.read_model(sp.data_clean / "sparse" / "0"))[0] is None
    r = snap.Cleanup().run(ctx)
    assert r.ok and f"{n:,} -> {n:,}" in r.message
    logs.clear()
    assert mg.Merge().run(StageContext(pr, None, None, logs.append)).ok
    assert any("size is a guess" in m for m in logs)


def two_room_project(tmp_path, names=("a", "b")):
    import math
    root = tmp_path / "q"
    root.mkdir()
    (root / "project.yaml").write_text("tools: {colmap: colmap}\nsections:\n"
                                       + "".join(f"  - {{name: {n}, video: {n}.mp4}}\n" for n in names), encoding="utf-8")
    pr = Project(root)
    rng = np.random.default_rng(5)
    n = int(2 * math.pi / 0.08)
    a = np.arange(n) * 0.08
    C, F = np.c_[np.cos(a), np.sin(a), np.full(n, 1.4)], np.c_[np.cos(a), np.sin(a), np.zeros(n)]
    for s in names:
        sp = pr.section(s)
        schemas.write_json(sp.colmap / "register.json", {"version": 1, "mapper": "mapper"})
        tp.write_cams(sp.data_clean / "sparse" / "0", C, F, step=1)
        plyio.write(sp.train_run("brush", "default") / "splat.ply", tp.splats(room(rng)))
    return pr, C, F


def test_merge_reruns_when_a_section_ply_or_the_sections_change(tmp_path, monkeypatch):
    """2 [high]: merge counted as done after a section was retrained or added; building.ply went stale."""
    import os
    from indoorgs.colmap import seam_register as sr
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "no overlap"}))
    pr, C, F = two_room_project(tmp_path)
    assert mg.Merge().run(StageContext(pr, None, None, lambda m: None)).ok
    done = lambda p: mg.Merge().is_done(StageContext(p, None, None, lambda m: None))   # noqa: E731
    assert done(pr)
    ply = pr.section("a").train_run("brush", "default") / "splat.ply"
    t = pr.building_ply.stat().st_mtime
    os.utime(ply, (t + 5, t + 5))                       # retrained after the merge
    assert not done(pr)
    os.utime(ply, (t - 5, t - 5))
    assert done(pr)
    y = pr.root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8") + "  - {name: c, video: c.mp4}\n", encoding="utf-8")
    assert not done(Project(pr.root))


def test_nonfinite_splats_are_left_out(tmp_path, monkeypatch):
    """4 [medium]: one NaN/inf splat crashed cleanup and merge (cKDTree 'must be finite')."""
    from indoorgs.colmap import seam_register as sr
    from indoorgs.walls import cleanup
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "no overlap"}))
    pr, C, F = two_room_project(tmp_path)
    ply = pr.section("b").train_run("brush", "default") / "splat.ply"
    q = plyio.read(ply)
    n = q.n
    q.data["x"][:5] = np.nan
    q.data["y"][5:8] = np.inf
    q.data["scale_0"][8] = -np.inf
    plyio.write(ply, q)
    logs = []
    assert mg.Merge().run(StageContext(pr, None, None, logs.append)).ok
    d = plyio.read(pr.building_ply).data
    assert np.isfinite(np.c_[d["x"], d["y"], d["z"]]).all()
    assert any("9 splats with NaN/inf" in m for m in logs)
    assert plyio.read_header(ply).count == n                     # the section PLY itself is untouched
    info = cleanup.cleanup_file(ply, tmp_path / "c.ply", cameras=C, steps=("floaters",))
    assert info["nonfinite_dropped"] == 9 and info["quality_after"]["count"] <= n - 9


def test_empty_results_fail(tmp_path, monkeypatch):
    """5 [medium]: an emptied result passed every gate (merge of 0 splats ok)."""
    from indoorgs.colmap import seam_register as sr
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "no overlap"}))
    pr, C, F = two_room_project(tmp_path)
    for s in ("a", "b"):
        ply = pr.section(s).train_run("brush", "default") / "splat.ply"
        q = plyio.read(ply)
        plyio.write(ply, plyio.GaussianPly(q.data[:0], q.comments))
    r = mg.Merge().run(StageContext(pr, None, None, lambda m: None))
    assert not r.ok and "no splats" in r.message
    assert not pr.building_ply.exists()


def test_cleanup_that_removes_everything_fails(tmp_path, monkeypatch):
    from indoorgs.walls import cleanup
    pr, sp, n = no_floor_project(tmp_path)
    ctx = StageContext(pr, pr.cfg.sections[0], sp, lambda m: None)
    real = cleanup.cleanup_file

    def wipe(src, out, **kw):
        info = real(src, out, **kw)
        q = plyio.read(out)
        plyio.write(out, plyio.GaussianPly(q.data[:0], q.comments))
        info["quality_after"] = {"count": 0}
        return info
    monkeypatch.setattr(cleanup, "cleanup_file", wipe)
    r = snap.Cleanup().run(ctx)
    assert not r.ok and "removed every splat" in r.message
    assert not snap.Cleanup().is_done(ctx)


def test_tiny_model_frame_has_a_scale():
    """7: a model with fewer than 3 cameras gave a frame record without 'scale' (KeyError in place())."""
    from indoorgs.colmap import auto_place
    m = tg._model(np.eye(4), floor=False, step=0.02)
    m = cm.Model(m.cameras, dict(list(m.images.items())[:2]), m.points)
    M, rec = auto_place.section_frame(m)
    assert rec["scale"] == 1.0 and rec["scale_from"].startswith("none")


def test_known_length_factor_is_not_applied_twice(tmp_path, monkeypatch):
    """6 [medium]: after marking one section manual, the next merge read the scaled matrices and scaled them again."""
    import json
    from indoorgs.colmap import seam_register as sr
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "no overlap"}))
    pr, C, F = two_room_project(tmp_path)
    y = pr.root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8") + "scale:\n  known_length:\n    - {kind: points, value_m: 2.0, "
                 "where: [[0,0,0],[1,0,0]], building_factor: 1.0}\n", encoding="utf-8")
    pr = Project(pr.root)
    sc = lambda M: float(np.cbrt(np.linalg.det(np.array(M)[:3, :3])))   # noqa: E731
    first = None
    for k in range(3):
        if k == 1:
            d = json.loads(pr.layout_json.read_text(encoding="utf-8"))
            d["sections"]["b"]["source"] = "manual"
            pr.layout_json.write_text(json.dumps(d))
        assert mg.Merge().run(StageContext(pr, None, None, lambda m: None)).ok
        lay = schemas.read_json(pr.layout_json)
        now = {n: (sc(e["matrix_4x4"]), e["matrix_4x4"][0][3]) for n, e in lay["sections"].items()}
        first = first or now
        for n in now:
            assert np.allclose(now[n], first[n], atol=1e-3), (k, now, first)


def test_qa_fails_an_empty_building(tmp_path):
    from indoorgs.stages import qa
    pr, C, F = two_room_project(tmp_path, names=("a",))
    plyio.write(pr.building_ply, tp.splats(np.zeros((0, 3))))
    res = qa.evaluate(pr, pr.building_ply)
    assert not res["ok"] and not res["gates"]["health"] and "no splats in the result" in res["warnings"]


def test_one_far_splat_does_not_collapse_the_floater_grid():
    """11 [low]: one splat 200 km out pushed the voxel keys past their range; every faint wall splat was removed."""
    from indoorgs.walls import cleanup
    base = tp.splats(room(np.random.default_rng(0)))
    C = np.c_[np.cos(np.linspace(0, 6, 60)), np.sin(np.linspace(0, 6, 60)), np.full(60, 1.4)]
    for far in (-2e5, 2e5):
        p = plyio.GaussianPly(base.data.copy(), [])
        p.data["opacity"][::7] = -3.0                    # faint splats on the walls
        p.data["x"][0] = far
        _, info = cleanup.remove_floaters(p, cameras=C)
        assert info["n_removed"] <= 1, (far, info["removed_by"])


def test_beside_sections_do_not_overlap_or_split(tmp_path, monkeypatch):
    """3 [medium]: auto_beside used the camera range only, so 5 m rooms walked in a 2 m loop overlapped and the split
    then dropped real wall splats of both."""
    from indoorgs.colmap import seam_register as sr
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "no overlap"}))
    pr, C, F = two_room_project(tmp_path)
    assert mg.Merge().run(StageContext(pr, None, None, lambda m: None)).ok
    lay = schemas.read_json(pr.layout_json)["sections"]
    assert lay["b"]["source"] == "auto_beside"
    s = float(np.cbrt(np.linalg.det(np.array(lay["a"]["matrix_4x4"])[:3, :3])))
    assert lay["b"]["matrix_4x4"][0][3] - lay["a"]["matrix_4x4"][0][3] > 5.0 * s     # room width apart
    assert lay["a"]["count"] == lay["b"]["count"] == plyio.read_header(
        pr.section("a").train_run("brush", "default") / "splat.ply").count


def test_qa_reads_the_placements(tmp_path, monkeypatch):
    """8 [medium]: qa passed a building with a section only put beside the others and sizes from a guess."""
    from indoorgs.colmap import seam_register as sr
    from indoorgs.stages import qa
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "no overlap"}))
    pr, C, F = two_room_project(tmp_path)
    assert mg.Merge().run(StageContext(pr, None, None, lambda m: None)).ok
    res = qa.evaluate(pr, pr.building_ply)
    assert res["gates"]["placement"] is False and not res["ok"]
    assert any("put beside" in w for w in res["warnings"]) and any("size is a guess" in w for w in res["warnings"])


def test_changed_walls_detect_or_cleanup_settings_rerun(tmp_path):
    """10 [low]: is_done ignored a changed camera height / walls.detect_opts and cleanup.steps."""
    pr, sp, n = no_floor_project(tmp_path)
    ctx = StageContext(pr, pr.cfg.sections[0], sp, lambda m: None)
    assert ws.Walls().run(ctx).ok and ws.Walls().is_done(ctx)
    assert snap.Cleanup().run(ctx).ok and snap.Cleanup().is_done(ctx)
    y = pr.root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("tools: {colmap: colmap}", "tools: {colmap: colmap}\n"
                                       "register: {route_free_camera_height: 1.6}\ncleanup: {steps: [floaters, sh]}"),
                 encoding="utf-8")
    pr2 = Project(pr.root)
    ctx2 = StageContext(pr2, pr2.cfg.sections[0], pr2.section("a"), lambda m: None)
    assert not ws.Walls().is_done(ctx2)
    assert not snap.Cleanup().is_done(ctx2)


def test_ends_attach_measures_b_from_a_when_b_size_is_a_guess(tmp_path, monkeypatch):
    """9 [low-medium]: B's guessed size set its residual tolerance and spread; now measured from A and the fit."""
    from indoorgs.colmap import runner, seam_register as sr
    from test_v_seam_image import FakeColmap, pair_setup
    a, b, B, MB0 = pair_setup(tmp_path)
    wrong = np.diag([5.0, 5.0, 5.0, 1.0]) @ MB0                 # B's start placement 5x too big (step guess)
    monkeypatch.setattr(runner, "run", FakeColmap(B, noise=0.004))
    _, good = sr.align_pair("colmap", a, b, np.eye(4), MB0, tmp_path / "w0", sr.Opts(select="ends", max_images=30, min_spread=0.25))
    monkeypatch.setattr(runner, "run", FakeColmap(B, noise=0.004))
    _, bad = sr.align_pair("colmap", a, b, np.eye(4), wrong, tmp_path / "w1", sr.Opts(select="ends", max_images=30, min_spread=0.25))
    monkeypatch.setattr(runner, "run", FakeColmap(B, noise=0.004))
    _, fix = sr.align_pair("colmap", a, b, np.eye(4), wrong, tmp_path / "w2", sr.Opts(select="ends", max_images=30, min_spread=0.25), b_scale_guess=True)
    g, w, f = (r["b_side"]["spread_m"] for r in (good, bad, fix))
    assert abs(w / g - 5) < 0.2                                  # before: B side measured 5x too big
    assert abs(fix["b_scale_vs_guess"] * 5 - f / g) < 0.02        # after: B measured in A's metres
    assert f == pytest.approx(fix["a_side"]["spread_m"], rel=0.15)
    assert fix["b_side"]["resid_cm"]["rms"] < 2 * good["b_side"]["resid_cm"]["rms"] < bad["b_side"]["resid_cm"]["rms"]
