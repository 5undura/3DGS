"""train.eval_list: pin eval images by frame index (trainers/evalsplit.py, 12-04 N5)."""
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from indoorgs import config
from indoorgs.colmap import model as cm, runner
from indoorgs.colmap.runner import ToolResult
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.train import Train
from indoorgs.trainers import REGISTRY, evalsplit
from a_fixtures import FakeRunner, arg, make_model, make_project, write_brush_ply

EVERY = 8


def brush_pick(names, every=EVERY):
    """Brush v0.3.0 colmap.rs: sort images.bin by name, enumerate, i % every == 0 -> eval
    (LichtFeld: same name order and rule)."""
    return {n for i, n in enumerate(sorted(names)) if i % every == 0}


def data_dir(tmp_path, model):
    d = tmp_path / "data"
    cm.write_model(model, d / "sparse" / "0")
    (d / "images").mkdir(parents=True)
    for im in model.images.values():
        (d / "images" / im.name).write_bytes(b"x")
    return d


def test_frame_index():
    assert evalsplit.frame_index("f_00016_000150.jpg") == 16
    assert evalsplit.frame_index("img_0042.png") == 42
    assert evalsplit.frame_index("abc.jpg") is None


@pytest.mark.parametrize("drop", [set(), {3, 4, 9, 17, 18, 30}, {1, 9, 17, 25, 33}])
def test_slots_match_every_n_rule(drop):
    """Even if the registered count changes, images picked by the trainer's every-N rule = pinned list
    (+ extras recorded in eval_extra)."""
    names = [f"f_{i:05d}_{i * 7:06d}.jpg" for i in range(1, 60) if i not in drop]
    ev = evalsplit.pick_eval(names, "auto", EVERY)
    assert ev == {n for n in names if evalsplit.frame_index(n) % EVERY == 0}
    pairs, info = evalsplit.plan_slots(names, ev, EVERY)
    new = [b for _, b in pairs]
    back = dict((b, a) for a, b in pairs)
    picked = {back[n] for n in brush_pick(new)}
    assert picked == set(info["eval_stable"]) | set(info["eval_extra"])
    assert set(info["eval_stable"]) == ev - set(info["eval_dropped"])
    assert not (picked & (set(names) - ev - set(info["eval_extra"])))       # training images don't leak into eval
    assert len(info["eval_extra"]) + len(info["eval_dropped"]) <= 2


def test_stable_across_registrations():
    a = [f"f_{i:05d}_{i:06d}.jpg" for i in range(1, 200)]
    b = [n for n in a if zlib.crc32(n.encode()) % 7]                       # run where some are unregistered (fixed: hash() is salted per run)
    sa = set(evalsplit.plan_slots(a, evalsplit.pick_eval(a, "auto", EVERY), EVERY)[1]["eval_stable"])
    sb = set(evalsplit.plan_slots(b, evalsplit.pick_eval(b, "auto", EVERY), EVERY)[1]["eval_stable"])
    assert sb <= sa and len(sb) >= 0.7 * len(sa)
    # the old rule (registration index) differs almost everywhere
    old_a, old_b = brush_pick(a), brush_pick(b)
    assert len(old_a & old_b) < 0.5 * len(old_b)


def test_prefixed_captures_keep_index_rule():
    """c1_/c2_ captures in one section share frame numbers: still the index rule, stable when one image drops out
    (12-17: the collision fallback to name order changed corridor12's eval set, only 35 of 268 kept)."""
    a = [f"c{c}_f_{i:05d}_{i * 50:06d}.jpg" for c in (1, 2) for i in range(1, 120)]
    b = a[:5] + a[6:]
    sa, sb = evalsplit.pick_eval(a, "auto", EVERY), evalsplit.pick_eval(b, "auto", EVERY)
    assert all(evalsplit.frame_index(n) % EVERY == 0 for n in sa)
    assert sb == sa - {a[5]} and len(sa) == 2 * (119 // EVERY)


def test_seed_points_survive_eval_drop():
    """Points without a track (wall seeds in data_seed) are kept when images are removed."""
    from a_fixtures import make_model as mm
    m = mm(12)
    seed = cm.Point3D(10 ** 6, np.array([0.0, 1.0, 1.0]), np.array([200, 200, 200]), 0.0, np.zeros((0, 2), np.int64))
    m.points[seed.id] = seed
    new, n = cm.remove_images(m, {m.images[1].name, m.images[2].name})
    assert n == 2 and seed.id in new.points


def test_list_file(tmp_path):
    (tmp_path / "eval.txt").write_text("# eval\nf_00002_000020\nf_00005_000050.jpg\n", encoding="utf-8")
    names = [f"f_{i:05d}_{i * 10:06d}.jpg" for i in range(1, 10)]
    assert evalsplit.pick_eval(names, "eval.txt", EVERY, base=tmp_path) == {"f_00002_000020.jpg", "f_00005_000050.jpg"}


def test_build_folder(tmp_path):
    m = make_model(40)
    d = data_dir(tmp_path, m)
    (d / "init.ply").write_bytes(b"ply")
    rec = evalsplit.build(d, tmp_path / "data_eval", "auto", EVERY)
    out = cm.read_model(tmp_path / "data_eval" / "sparse" / "0")
    names = [im.name for im in out.images.values()]
    assert all((tmp_path / "data_eval" / "images" / n).exists() for n in names)
    assert (tmp_path / "data_eval" / "init.ply").exists()
    orig = {im.id: im for im in m.images.values()}
    for im in out.images.values():                                         # poses unchanged, names only
        np.testing.assert_allclose(im.t, orig[im.id].t)
        assert rec["rename"][im.name] == orig[im.id].name
    picked = {rec["rename"][n] for n in brush_pick(names)}
    assert set(rec["eval_stable"]) <= picked
    assert all(evalsplit.frame_index(n) % EVERY == 0 for n in rec["eval_stable"])
    assert len(out.points) == len(m.points)
    evalsplit.build(d, tmp_path / "data_eval", "auto", EVERY)               # rebuild (marker present)
    (tmp_path / "other").mkdir()
    with pytest.raises(FileExistsError):
        evalsplit.build(d, tmp_path / "other", "auto", EVERY)
    with pytest.raises(ValueError):
        evalsplit.build(d, tmp_path / "data_eval2", ["nope"], EVERY)


def test_config_eval_list():
    base = {"sections": [{"name": "a", "video": "a.mp4"}]}
    assert config.parse(base).train.eval_list is None
    assert config.parse({**base, "train": {"eval_list": "auto"}}).train.eval_list == "auto"
    assert config.parse({**base, "train": {"eval_list": ["f_00008_000080"]}}).train.eval_list == ["f_00008_000080"]
    for bad in (3, [], [1], ""):
        with pytest.raises(config.ConfigError):
            config.parse({**base, "train": {"eval_list": bad}})


def test_train_with_eval_list(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="train: {trainer: brush, preset: fast, eval_split: true, eval_list: auto}\n")
    p = Project(root)
    sec, paths = p.sections()[0]
    cm.write_model(make_model(20), paths.data_clean / "sparse" / "0")
    img = np.dstack([np.tile(np.linspace(0, 255, 64), (48, 1))] * 3).astype(np.uint8)
    (paths.data_clean / "images").mkdir()
    for i in range(20):
        cv2.imencode(".jpg", img)[1].tofile(str(paths.data_clean / "images" / f"f_{i + 1:05d}_{i * 10:06d}.jpg"))
    ctx = StageContext(p, sec, paths, lambda m: None)
    help_txt = " ".join(REGISTRY["brush"].required_options) + " brush 0.3.0"

    def brush(cmd):
        if "--help" in cmd:
            return ToolResult(0, [help_txt])
        data = Path(cmd[1])
        assert data == paths.data_eval and arg(cmd, "--eval-split-every") == "8"
        out = Path(arg(cmd, "--export-path"))
        write_brush_ply(out / "export_5000.ply", 50, opacity_logit=2.0)
        (out / "eval_5000").mkdir()
        names = sorted(im.name for im in cm.read_model(data / "sparse" / "0").images.values())
        for i, n in enumerate(names):                                     # eval renders per the Brush rule
            if i % 8 == 0:
                cv2.imencode(".png", img)[1].tofile(str(out / "eval_5000" / (Path(n).stem + ".png")))
        return 0

    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": brush}
    monkeypatch.setattr(runner, "run", fake)
    res = Train().run(ctx)
    assert res.ok, res.message
    ev = json.loads((paths.train_run("brush", "fast") / "eval.json").read_text())
    assert ev["eval_list"]["stable"] == ["f_00008_000070.jpg", "f_00016_000150.jpg"]
    assert ev["n_eval"] == 2 and ev["psnr"] > 35
    assert all(w.startswith("f_") for w in ev["worst"])                   # original names
    assert (paths.data_clean / "images" / "f_00001_000000.jpg").exists()   # source untouched
