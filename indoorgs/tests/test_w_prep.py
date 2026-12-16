"""trainers/prep.py: exposure gains from SfM tracks, SOR of SfM points, flat wall seeds in init.ply, data_prep folder,
train stage wiring."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from a_fixtures import FakeRunner, arg, make_project, write_brush_ply

from indoorgs import config, plyio
from indoorgs.colmap import model as cm
from indoorgs.colmap import runner
from indoorgs.colmap.runner import ToolResult
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.train import Train
from indoorgs.trainers import REGISTRY, prep

W, H = 96, 64


def scene(n_img=8, n_pts=40, gains=None, seed=0):
    """n_pts points seen by every image at fixed pixels; image k shows point colors x gains[k] (linear light),
    drawn as 9x9 squares on a mid-grey background. -> (model, images {name: bgr}, true point colors)"""
    rng = np.random.default_rng(seed)
    col = rng.uniform(0.05, 0.55, (n_pts, 3))                    # linear
    gains = np.ones((n_img, 3)) if gains is None else np.asarray(gains, float)
    grid = np.stack(np.meshgrid(np.arange(6, W - 4, 12), np.arange(6, H - 4, 12)), -1).reshape(-1, 2)
    xy = grid[:n_pts].astype(float) + 0.5                          # 9x9 squares 12 px apart: no overlap
    assert len(xy) == n_pts
    images, files, points = {}, {}, {}
    for k in range(n_img):
        name = f"f_{k + 1:05d}_{k:06d}.jpg"
        img = np.full((H, W, 3), 0.18) * gains[k]                  # the background is a surface too
        for j in range(n_pts):
            x, y = int(xy[j, 0]), int(xy[j, 1])
            img[y - 4:y + 5, x - 4:x + 5] = col[j] * gains[k]
        files[name] = prep._lin_to_srgb8(img)[:, :, ::-1].copy()
        images[k + 1] = cm.Image(k + 1, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, name, xy.copy(),
                                 np.arange(1, n_pts + 1, dtype=np.int64))
    for j in range(n_pts):
        tr = np.array([[k + 1, j] for k in range(n_img)], np.uint32)
        points[j + 1] = cm.Point3D(j + 1, rng.normal(size=3), np.array([100, 100, 100], np.uint8), 0.5, tr)
    return cm.Model({1: cm.Camera(1, 1, W, H, np.array([50.0, 50, W / 2, H / 2]))}, images, points), files, col


def write_data(d: Path, model, files):
    (d / "images").mkdir(parents=True)
    for n, img in files.items():
        cv2.imencode(".png" if n.endswith(".png") else ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tofile(
            str(d / "images" / n))
    cm.write_model(model, d / "sparse" / "0")


def test_solve_gains_recovers_relative_exposure():
    rng = np.random.default_rng(3)
    n_img, n_pts = 12, 80
    g = np.exp(rng.normal(0, 0.3, (n_img, 3)))
    col = rng.uniform(0.05, 0.6, (n_pts, 3))
    I = np.repeat(np.arange(n_img), n_pts)
    P = np.tile(np.arange(n_pts), n_img)
    V = col[P] * g[I]
    V[::97] *= 4.0                                                 # a few bad observations (specular, occlusion)
    est = prep.solve_gains(I, P, V, n_img)
    rel = np.log(est) - np.log(g)
    assert np.abs(rel - rel.mean(0)).max() < 0.01                  # right up to one common factor per channel
    assert np.abs(np.log(est).mean(0)).max() < 1e-6                # mean log gain 0


def test_exposure_evens_out_brightness(tmp_path):
    g = np.ones((8, 3))
    g[4:] = [1.6, 1.5, 1.4]                                        # second half brighter and warmer
    m, files, _ = scene(gains=g)
    write_data(tmp_path / "d", m, files)
    rec = prep.build(tmp_path / "d", tmp_path / "o", {"exposure": True, "exposure_mode": "rgb"})
    e = rec["exposure"]
    assert e["applied"] and e["corrected"] == 8 and e["mode"] == "rgb"
    est = np.array([e["gains"][n] for n in sorted(files)])
    assert np.allclose(est[4:] / est[:4].mean(0), [1.6, 1.5, 1.4], rtol=0.04)

    def patch(name):
        img = cv2.imread(str(tmp_path / "o" / "images" / name)).astype(float)
        x, y = m.images[1].xy[0].astype(int)
        return img[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3).mean(0)
    a, b = patch("f_00001_000000.jpg"), patch("f_00008_000007.jpg")
    assert np.abs(a - b).max() < 4                                 # same 8-bit color after correction
    raw = cv2.imread(str(tmp_path / "d" / "images" / "f_00008_000007.jpg")).astype(float)
    x, y = m.images[1].xy[0].astype(int)
    assert np.abs(raw[y, x] - a).max() > 15                        # it was not before
    assert json.loads((tmp_path / "o" / "prep.json").read_text())["source_model"]


def test_exposure_luma_keeps_color(tmp_path):
    g = np.ones((8, 3))
    g[4:] = [1.6, 1.5, 1.4]
    m, files, _ = scene(gains=g)
    write_data(tmp_path / "d", m, files)
    e = prep.build(tmp_path / "d", tmp_path / "o", {"exposure": True})["exposure"]     # luma is the default
    assert e["mode"] == "luma"
    est = np.array([e["gains"][n] for n in sorted(files)])
    assert np.ptp(est, axis=1).max() < 1e-6                        # one gain per image: no color shift
    assert np.allclose(est[4:, 0] / est[:4, 0].mean(), np.exp(np.log([1.6, 1.5, 1.4]).mean()), rtol=0.04)


def test_max_size_rescales_images_and_model(tmp_path):
    m, files, _ = scene()
    write_data(tmp_path / "d", m, files)
    rec = prep.build(tmp_path / "d", tmp_path / "o", {"exposure": True, "max_size": 48})
    assert rec["resized"] == {"1": [48, 32]}
    img = cv2.imread(str(tmp_path / "o" / "images" / "f_00001_000000.jpg"))
    assert img.shape[:2] == (32, 48)
    m2 = cm.read_model(tmp_path / "o" / "sparse" / "0")
    c = m2.cameras[1]
    assert (c.width, c.height) == (48, 32) and np.allclose(c.params, [25, 25, 24, 16])
    assert np.allclose(m2.images[1].xy, m.images[1].xy / 2)
    # SIMPLE_RADIAL: f, cx, cy scaled, k untouched
    mm = cm.Model({1: cm.Camera(1, 2, 100, 50, np.array([80.0, 50, 25, 0.1]))}, {}, {})
    prep.rescale_model(mm, prep.target_sizes(mm, 50))
    assert np.allclose(mm.cameras[1].params, [40, 25, 12.5, 0.1]) and mm.cameras[1].width == 50


def test_exposure_leaves_even_images_linked(tmp_path):
    m, files, _ = scene()
    write_data(tmp_path / "d", m, files)
    rec = prep.build(tmp_path / "d", tmp_path / "o", {"exposure": True})
    assert rec["exposure"]["corrected"] == 0
    f = "f_00003_000002.jpg"
    assert (tmp_path / "o" / "images" / f).read_bytes() == (tmp_path / "d" / "images" / f).read_bytes()


def test_sor_drops_far_points_and_keeps_seeds():
    rng = np.random.default_rng(0)
    pts = {}
    tr = np.array([[1, 0], [2, 0]], np.uint32)
    for i in range(300):
        pts[i + 1] = cm.Point3D(i + 1, rng.uniform(0, 1, 3), np.zeros(3, np.uint8), 0.5, tr)
    pts[301] = cm.Point3D(301, np.array([9.0, 9, 9]), np.zeros(3, np.uint8), 0.5, tr)      # SfM outlier
    pts[302] = cm.Point3D(302, np.array([-9.0, 9, 9]), np.zeros(3, np.uint8), 0.0, np.zeros((0, 2), np.uint32))  # seed
    im = cm.Image(1, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, "a.jpg", np.zeros((2, 2)), np.array([301, 5], np.int64))
    m = cm.Model({}, {1: im}, pts)
    m2, rec = prep.sor(m, 5, 1.3)
    assert 301 not in m2.points and 302 in m2.points and rec["removed"] >= 1
    assert rec["removed"] < 30                                     # only the far tail
    assert m2.images[1].pid.tolist() == [-1, 5]


def test_flat_seed_ply_makes_seeds_flat_and_opaque(tmp_path):
    rng = np.random.default_rng(1)
    pts = {}
    tr = np.array([[1, 0], [2, 0]], np.uint32)
    for i in range(100):
        pts[i + 1] = cm.Point3D(i + 1, rng.uniform(0, 3, 3), np.array([200, 10, 10], np.uint8), 0.5, tr)
    g = np.stack(np.meshgrid(np.arange(0, 2, 0.08), np.arange(0, 2, 0.08)), -1).reshape(-1, 2)
    for j, (y, z) in enumerate(g):                                 # wall x = 5 (normal along x)
        pts[1000 + j] = cm.Point3D(1000 + j, np.array([5.0, y, z]), np.array([250, 250, 250], np.uint8), 0.0,
                                   np.zeros((0, 2), np.uint32))
    rec = prep.flat_seed_ply(cm.Model({}, {}, pts), tmp_path / "init.ply", spacing=0.08, opacity=0.9)
    assert rec["seeds"] == len(g)
    p = plyio.read(tmp_path / "init.ply")
    d = p.data
    seed = np.isclose(d["x"], 5.0)
    assert seed.sum() == len(g)
    sc = np.exp(np.stack([d[f"scale_{i}"] for i in range(3)], 1))
    assert np.allclose(sc[seed], [0.08, 0.08, 0.005], rtol=1e-4)
    R = plyio.quat_to_mat(np.stack([d[f"rot_{i}"] for i in range(4)], 1)[seed].astype(float))
    assert np.abs(np.abs(R[:, 0, 2]) - 1).max() < 1e-3             # thin axis (local z) along the wall normal (x)
    assert np.allclose(p.opacity()[seed], 0.9, atol=1e-4)
    o = p.opacity()[~seed]
    assert o.min() >= 0.1 - 1e-4 and o.max() <= 0.25 + 1e-4        # others as Brush starts them
    assert np.ptp(sc[~seed], axis=1).max() < 1e-6                  # isotropic


def test_build_reuses_and_rebuilds(tmp_path):
    m, files, _ = scene()
    write_data(tmp_path / "d", m, files)
    prep.build(tmp_path / "d", tmp_path / "o", {"sor": True, "sor_k": 5, "sor_beta": 1.3})
    t = (tmp_path / "o" / "prep.json").stat().st_mtime_ns
    logs = []
    prep.build(tmp_path / "d", tmp_path / "o", {"sor": True, "sor_k": 5, "sor_beta": 1.3}, log=logs.append)
    assert (tmp_path / "o" / "prep.json").stat().st_mtime_ns == t and "up to date" in logs[0]
    rec = prep.build(tmp_path / "d", tmp_path / "o", {"sor": True, "sor_k": 5, "sor_beta": 2.0})
    assert rec["sor"]["beta"] == 2.0
    (tmp_path / "x").mkdir()
    with pytest.raises(FileExistsError):
        prep.build(tmp_path / "d", tmp_path / "x", {"sor": True})


def test_config_checks():
    config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "train": {"exposure": True, "sor": True},
                  "joint": {"exposure": True}})
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "train": {"sor_k": 0}})
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "train": {"flat_seed_opacity": 1.0}})
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "train": {"exposure": "yes"}})
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "joint": {"exposure_mode": "hsv"}})


def test_train_stage_trains_on_data_prep(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="train: {trainer: brush, preset: fast, exposure: true, sor: true}\n")
    pr = Project(root)
    sec, paths = pr.sections()[0]
    g = np.ones((8, 3))
    g[4:] = 1.5
    m, files, _ = scene(gains=g)
    write_data(paths.data_clean, m, files)
    ctx = StageContext(pr, sec, paths, lambda msg: None)
    seen = {}

    def brush(cmd):
        if "--help" in cmd:
            return ToolResult(0, [" ".join(REGISTRY["brush"].required_options) + " brush 0.3.0"])
        seen["data"] = Path(cmd[1])
        write_brush_ply(Path(arg(cmd, "--export-path")) / "export_5000.ply", 20, opacity_logit=2.0)
        return 0
    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": brush}
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert res.ok, res.message
    assert seen["data"] == paths.root / "data_prep"
    st = json.loads((paths.train_run("brush", "fast") / "stats.json").read_text())
    assert st["prep"]["exposure"]["corrected"] == 8 and "gains" not in st["prep"]["exposure"]
    assert "removed" in st["prep"]["sor"]


def test_finetune_ignores_top_level_init_ply(tmp_path):
    from indoorgs.stages import finetune
    (tmp_path / "images").mkdir()
    (tmp_path / "init.ply").write_bytes(b"x")          # data_prep flat_seed start: left out of the view
    assert finetune._has_init_ply(tmp_path) == []
    (tmp_path / "images" / "init.ply").write_bytes(b"x")
    assert finetune._has_init_ply(tmp_path)


def test_read_missing_or_rotated(tmp_path):
    assert prep._read(tmp_path / "nope.jpg", 1) is None


def test_tmp_folder_without_marker_is_refused(tmp_path):
    m, files, _ = scene()
    write_data(tmp_path / "d", m, files)
    (tmp_path / "o_tmp").mkdir()
    with pytest.raises(FileExistsError):
        prep.build(tmp_path / "d", tmp_path / "o", {"sor": True})
    (tmp_path / "o_tmp" / prep.TMP_MARK).write_text("")
    prep.build(tmp_path / "d", tmp_path / "o", {"sor": True})
    assert not (tmp_path / "o_tmp").exists() and not (tmp_path / "o" / prep.TMP_MARK).exists()


def test_no_brightness_tie_across_sections():
    # images 0, 1 share points (1 is 2x brighter); image 2 has no observations: only the neighbour tie sets its gain
    P = np.tile(np.arange(20), 2)
    I = np.repeat([0, 1], 20)
    V = np.full((40, 3), 0.2)
    V[20:] *= 2
    tied = prep.solve_gains(I, P, V, 3)
    cut = prep.solve_gains(I, P, V, 3, cuts=[False, True])      # image 2 starts another section
    assert abs(np.log(tied[2, 0] / tied[1, 0])) < 0.05
    assert abs(np.log(cut[2, 0] / cut[1, 0])) > 0.3
    # a cut before the last pair (rows must be renumbered; corridor12 c1_/c2_ failed here, queue 8)
    P4, I4 = np.tile(np.arange(20), 4), np.repeat(np.arange(4), 20)
    V4 = np.full((80, 3), 0.2)
    g4 = prep.solve_gains(I4, P4, V4, 6, cuts=[False, True, False, False, False])
    assert g4.shape == (6, 3) and np.isfinite(g4).all()


def test_flat_seed_with_no_points_is_a_clear_error(tmp_path):
    from indoorgs.colmap import model as cm
    from indoorgs.trainers import prep
    m = cm.Model({}, {}, {})
    with pytest.raises(ValueError, match="flat_seed"):
        prep.flat_seed_ply(m, tmp_path / "init.ply", 0.08, 0.9)
