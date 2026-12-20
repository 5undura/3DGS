"""Automatic real size (11-29): floor-plan photo scale estimate (space/plan_scale), camera-height cue
(colmap/scale_cue), register floor shift, merge final size correction. Measured floor plans unchanged."""
import math

import cv2
import numpy as np
import pytest

from indoorgs import config, plyio, schemas
from indoorgs.colmap import scale_cue
from indoorgs.project import Project
from indoorgs.space import import_image, plan_scale
from indoorgs.space.image_import import rect_size_px
from indoorgs.space.plan_synth import photograph, render
from indoorgs.stages.merge import scale_correction
from test_c_merge import project, put_train, run_merge, splats_at


# ---------------- floor-plan scale estimate ----------------
def test_from_doors_halves_double_doors():
    e = plan_scale.from_doors([40, 42, 38, 41, 82])          # 82 = double door
    assert e["ppm"] == pytest.approx(40.5 / plan_scale.DOOR_M, rel=0.03) and e["n"] == 5
    assert plan_scale.from_doors([]) is None


def test_combine_weights_and_range():
    c = plan_scale.combine({"doors": {"ppm": 50, "rel_sigma": 0.2, "n": 6}, "corridors": {"ppm": 40, "rel_sigma": 0.4, "n": 1}})
    assert 45 < c["ppm"] < 50 and c["rel_sigma"] < 0.2 and c["basis"] == "corridors+doors"
    assert c["range"][0] < c["ppm"] < c["range"][1]
    assert plan_scale.combine({"doors": None}) is None


def _flat(lay, style, ppm):
    p = render(lay, style, ppm=ppm, seed=0)
    c = p.corners.astype(int)
    return p, p.image[c[0][1]:c[2][1], c[0][0]:c[2][0]]


def test_import_flat_without_scale_estimates():
    p, img = _flat("long", "thick", 25)
    res = import_image(img)                                   # no real size
    sc = res.model.source["scale"]
    assert sc["source"] == "estimated" and sc["n_doors"] >= 5
    assert res.model.source["px_per_m"] == pytest.approx(25, rel=0.3)
    assert "automatically" in res.warnings[0] and "px" not in res.warnings[0]
    assert sum(1 for x in res.extra["items"] if x["kind"] == "room") >= 8


@pytest.mark.slow    # 5-10 s (plan photo detection / fill backdrop on a synthetic room); CI runs it on the full entry
def test_import_photo_corners_only():
    p = render("T", "thick", ppm=20, seed=0)
    ph, c = photograph(p, seed=0)
    res = import_image(ph, corners=c)                         # four points only, real size unknown
    src = res.model.source
    assert src["scale"]["source"] == "estimated" and src["scale"]["aspect"] in ("focal", "sides")
    w, h = src["size_m"]
    assert w == pytest.approx(p.size_m[0], rel=0.35) and h == pytest.approx(p.size_m[1], rel=0.35)
    assert w / h == pytest.approx(p.size_m[0] / p.size_m[1], rel=0.1)
    assert src["px_per_m"] >= plan_scale.MIN_SEG_PPM - 1e-6
    assert sum(1 for x in res.extra["items"] if x["kind"] == "room") >= 7


def test_measured_scale_unchanged():
    p = render("T", "thin", ppm=20, seed=0)
    ph, c = photograph(p, seed=0)
    res = import_image(ph, corners=c, size_m=p.size_m, px_per_m=20)
    assert res.model.source["scale"] == {"source": "measured", "basis": "size_m"}
    assert res.model.source["px_per_m"] == 20 and res.model.source["size_m"] == list(p.size_m)
    assert not plan_scale.is_estimated(res.model.source)
    assert not plan_scale.is_estimated({"kind": "boxes"})     # old floor plan (no record) = measured


def test_rect_size_pinhole_aspect():
    """1.6:1 rectangle photographed obliquely with a pinhole camera -> aspect recovered via focal length."""
    a, b = math.radians(35), math.radians(15)
    R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]) @ \
        np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    X = np.array([[-0.8, -0.5, 0], [0.8, -0.5, 0], [0.8, 0.5, 0], [-0.8, 0.5, 0]])
    x = X @ R.T + [0.1, 0.05, 3.0]
    pts = np.c_[1500 * x[:, 0] / x[:, 2] + 1000, 1500 * x[:, 1] / x[:, 2] + 560]
    w, h, how = rect_size_px(pts, (1120, 2000))
    assert how == "focal" and w / h == pytest.approx(1.6, rel=0.01)
    w2, h2, how2 = rect_size_px(pts)                          # without image size, side lengths
    assert how2 == "sides"


@pytest.mark.slow    # 5-10 s (plan photo detection / fill backdrop on a synthetic room); CI runs it on the full entry
def test_gui_import_photo_auto(tmp_path):
    from fastapi.testclient import TestClient
    import json
    from indoorgs.gui.server import create_app
    root = tmp_path / "p"
    root.mkdir()
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\n", encoding="utf-8")
    cl = TestClient(create_app(root))
    p = render("T", "thick", ppm=20, seed=0)
    ph, c = photograph(p, seed=0)
    ok, buf = cv2.imencode(".jpg", ph)
    # Korean file name (data, "evacuation map")
    r = cl.post("/api/plan/import", files={"file": ("대피도.jpg", buf.tobytes())},
                data={"options": json.dumps({"corners": c.tolist()})})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["scale"]["source"] == "estimated" and j["plan"]["source"]["scale"]["source"] == "estimated"
    al = j["plan"]["source"]["image_align"]
    assert al["px_per_m"] == pytest.approx(j["plan"]["source"]["px_per_m"])
    # magic wand: rebuild the same rectified image from the imported size (source size_m, px_per_m)
    room = next(x for x in j["items"] if x["kind"] == "room")
    rr = next(r_ for r_ in j["plan"]["rooms"] if r_["id"] == room["rooms"][0])
    w = cl.post("/api/plan/wand", json={"source_file": j["source_file"], "corners": c.tolist(),
                                        "size_m": j["plan"]["source"]["size_m"], "px_per_m": j["plan"]["source"]["px_per_m"],
                                        "point": rr["box"]["center"]})
    assert w.status_code == 200, w.text
    assert w.json()["kind"] == "room"


# ---------------- camera-height cue ----------------
def corridor_points(k=1.0, h=1.45, H=2.7, seed=0, n=6000, z0=0.0):
    """Corridor with floor-plan coords = k x real (floor z0). Camera height h, ceiling H (real m). Wall points spread
    evenly in height."""
    rng = np.random.default_rng(seed)
    L, W = 20 * k, 2.4 * k
    C = np.c_[np.linspace(1, L - 1, 80), rng.normal(0, 0.1, 80), z0 + k * (h + rng.normal(0, 0.02, 80))]
    fl = np.c_[rng.uniform(0, L, n), rng.uniform(-W / 2, W / 2, n), z0 + rng.normal(0, 0.005, n)]
    ce = np.c_[rng.uniform(0, L, n // 3), rng.uniform(-W / 2, W / 2, n // 3), z0 + k * H + rng.normal(0, 0.005, n // 3)]
    wl = np.c_[rng.uniform(0, L, 2 * n), rng.choice([-W / 2, W / 2], 2 * n), z0 + rng.uniform(0, k * H, 2 * n)]
    tab = np.c_[rng.uniform(5, 6, 300), rng.uniform(-0.5, 0.5, 300), z0 + k * 0.75 + rng.normal(0, 0.005, 300)]
    return C, np.concatenate([fl, ce, wl, tab])


@pytest.mark.parametrize("k", [0.7, 1.0, 1.4])
def test_measure_floor_finds_camera_height(k):
    C, X = corridor_points(k=k, z0=1.4 - k * 1.45)          # as after direct fit: mean camera z 1.4
    m = scale_cue.measure_floor(C, X, h_guess=1.4)
    assert m["ok"]
    assert m["cam_height"] == pytest.approx(k * 1.45, rel=0.02)
    assert m["floor_z"] == pytest.approx(1.4 - k * 1.45, abs=0.03)
    assert m["room_height"] == pytest.approx(k * 2.7, rel=0.03)
    cue = scale_cue.camera_cue(m, 1.4, 0.12)
    assert cue["k"] == pytest.approx(k * 1.45 / 1.4, rel=0.02)


def test_measure_floor_no_floor():
    C, X = corridor_points()
    X = X[X[:, 2] > 0.1]                                      # no floor points
    X = X[np.abs(X[:, 2] - 0.75) > 0.05]                      # no desk either
    m = scale_cue.measure_floor(C, X, h_guess=1.4)
    assert not m["ok"] and "floor" in m["reason"]


def test_combine_prior_and_outlier():
    c = scale_cue.combine(0.25, [{"k": 1.1, "rel_sigma": 0.09}])
    assert 1.0 < c["k"] < 1.1 and not c["prior_dropped"]        # pulled slightly toward the prior
    c = scale_cue.combine(0.25, [{"k": 2.2, "rel_sigma": 0.09}])
    assert c["prior_dropped"] and c["k"] == pytest.approx(2.2)  # more than 2.5σ off -> video only
    c = scale_cue.combine(0.25, [])
    assert c["factor"] == 1.0 and c["used"] == 0
    c = scale_cue.combine(0.25, [{"k": 5.0, "rel_sigma": 0.1}])  # implausible values (outside 0.25~4) discarded
    assert c["used"] == 0


# ---------------- merge final size ----------------
def _space(tmp_path, scale_source):
    pr = project(tmp_path / "p", ["a"])
    src = {"kind": "image"}
    if scale_source:
        src["scale"] = {"source": scale_source, "rel_sigma": 0.25}
    schemas.write_json(pr.plan_json, {"version": 1, "units": "m",
        "rooms": [{"id": "A", "box": {"center": [5, 0], "size": [14, 3.4]}, "floor_z": 0, "ceiling_z": 2.7}],
        "doors": [], "source": src})
    schemas.write_json(pr.section("a").priors, {"version": 1, "coordinate_system": "CARTESIAN", "frames": []})
    schemas.write_json(pr.section("a").colmap / "register.json", {
        "version": 1, "mapper": "pose_prior_mapper", "aligned": True,
        "scale_cue": {"ok": True, "cue": {"k": 1.3, "rel_sigma": 0.09, "h_model": 1.82, "h_assumed": 1.4}}})
    return Project(pr.root)


def test_merge_scales_when_estimated(tmp_path):
    pr = _space(tmp_path, "estimated")
    P = np.random.default_rng(0).uniform([0, -1, 0], [10, 1, 2.5], (500, 3))
    put_train(pr, "a", splats_at(P))
    res, logs = run_merge(pr)
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)
    sc = lay["scale"]
    assert sc["applied"] and 1 / 1.3 <= sc["factor"] < 1.0 and sc["sections"]["a"]["used"]
    out = plyio.read(pr.building_ply)
    np.testing.assert_allclose(out.xyz, P * sc["factor"], atol=1e-4)      # about the origin (floor z=0 unchanged)
    assert any("scale from video" in n for n in lay["notes"])
    M = np.array(lay["sections"]["a"]["matrix_4x4"])
    assert M[0, 0] == pytest.approx(sc["factor"], rel=1e-6)


@pytest.mark.parametrize("src", [None, "measured"])
def test_merge_measured_unchanged(tmp_path, src):
    pr = _space(tmp_path, src)
    P = np.random.default_rng(1).uniform([0, -1, 0], [10, 1, 2.5], (300, 3))
    put_train(pr, "a", splats_at(P))
    res, _ = run_merge(pr)
    assert res.ok
    lay = schemas.read_json(pr.layout_json)
    assert not lay["scale"]["applied"] and "warn" in lay["scale"]       # 1.3x difference: informational warning only
    np.testing.assert_allclose(plyio.read(pr.building_ply).xyz, P, atol=1e-5)


def test_merge_scale_off(tmp_path):
    pr = _space(tmp_path, "estimated")
    (pr.root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\nscale: {auto: false}\n", encoding="utf-8")
    pr = Project(pr.root)
    put_train(pr, "a", splats_at(np.zeros((10, 3)) + 1))
    res, _ = run_merge(pr)
    assert res.ok and not schemas.read_json(pr.layout_json)["scale"]["applied"]


def test_scale_correction_uses_section_scale(tmp_path):
    """Value including plan_align scale (section transform) is floor plan / real."""
    pr = _space(tmp_path, "estimated")
    secs = pr.sections()
    M = np.diag([1.05, 1.05, 1.05, 1.0])
    rec = scale_correction(pr, secs, ["a"], {"a": {"matrix": M}})
    assert rec["sections"]["a"]["k_plan"] == pytest.approx(1.3 * 1.05, rel=1e-4)


def test_config_scale():
    cfg = config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "scale": {"camera_height_sigma": 0.2}})
    assert cfg.scale.auto and cfg.scale.camera_height_sigma == 0.2
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "scale": {"auto": "yes"}})


def test_plan_for_section_heights(tmp_path):
    plan = schemas.load_plan_dict({"version": 1, "rooms": [{"id": "A", "box": {"center": [0, 0], "size": [4, 3]},
                                                             "floor_z": 0, "ceiling_z": 2.7}],
                                   "doors": [{"id": "d", "rooms": ["A"], "center": [2, 0], "width": 1, "height": 2.1}]}) \
        if hasattr(schemas, "load_plan_dict") else None
    if plan is None:
        f = tmp_path / "plan.json"
        schemas.write_json(f, {"version": 1, "rooms": [{"id": "A", "box": {"center": [0, 0], "size": [4, 3]},
                                                         "floor_z": 0, "ceiling_z": 2.7}],
                               "doors": [{"id": "d", "rooms": ["A"], "center": [2, 0], "width": 1, "height": 2.1}]})
        plan = schemas.load_plan(f)
    col = tmp_path / "colmap"
    col.mkdir()
    p2, k = scale_cue.plan_for_section(plan, col)                       # no register.json -> unchanged
    assert k is None and p2 is plan
    schemas.write_json(col / "register.json", {"version": 1, "scale_cue": {"applied": True, "cue": {"k": 1.3}}})
    p2, k = scale_cue.plan_for_section(plan, col)
    assert k == 1.3 and p2.rooms[0].ceiling_z == pytest.approx(2.7 * 1.3) and p2.doors[0].height == pytest.approx(2.73)
    assert plan.rooms[0].ceiling_z == 2.7                                 # original unchanged
    assert p2.rooms[0].floor == plan.rooms[0].floor
