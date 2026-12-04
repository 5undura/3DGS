"""train.eval_list: 평가 사진을 프레임 순번으로 고정 (trainers/evalsplit.py, 12-04 N5)."""
import json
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
    """Brush v0.3.0 colmap.rs: images.bin 이름순 정렬 후 enumerate, i % every == 0 -> 평가 (LichtFeld 도 이름순·같은 규칙)."""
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
    """등록 장수가 바뀌어도 학습기 every-N 규칙이 고른 사진 = 고정 목록 (+ 목록 밖은 eval_extra 로 기록)."""
    names = [f"f_{i:05d}_{i * 7:06d}.jpg" for i in range(1, 60) if i not in drop]
    ev = evalsplit.pick_eval(names, "auto", EVERY)
    assert ev == {n for n in names if evalsplit.frame_index(n) % EVERY == 0}
    pairs, info = evalsplit.plan_slots(names, ev, EVERY)
    new = [b for _, b in pairs]
    back = dict((b, a) for a, b in pairs)
    picked = {back[n] for n in brush_pick(new)}
    assert picked == set(info["eval_stable"]) | set(info["eval_extra"])
    assert set(info["eval_stable"]) == ev - set(info["eval_dropped"])
    assert not (picked & (set(names) - ev - set(info["eval_extra"])))       # 학습 사진이 평가로 새지 않음
    assert len(info["eval_extra"]) + len(info["eval_dropped"]) <= 2


def test_stable_across_registrations():
    a = [f"f_{i:05d}_{i:06d}.jpg" for i in range(1, 200)]
    b = [n for n in a if hash(n) % 7]                                      # 일부가 등록 안 된 실행
    sa = set(evalsplit.plan_slots(a, evalsplit.pick_eval(a, "auto", EVERY), EVERY)[1]["eval_stable"])
    sb = set(evalsplit.plan_slots(b, evalsplit.pick_eval(b, "auto", EVERY), EVERY)[1]["eval_stable"])
    assert sb <= sa and len(sb) >= 0.7 * len(sa)
    # 예전 규칙 (등록 순번)은 거의 다 달라짐
    old_a, old_b = brush_pick(a), brush_pick(b)
    assert len(old_a & old_b) < 0.5 * len(old_b)


def test_list_file(tmp_path):
    (tmp_path / "eval.txt").write_text("# 평가\nf_00002_000020\nf_00005_000050.jpg\n", encoding="utf-8")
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
    for im in out.images.values():                                         # 자세는 그대로, 이름만
        np.testing.assert_allclose(im.t, orig[im.id].t)
        assert rec["rename"][im.name] == orig[im.id].name
    picked = {rec["rename"][n] for n in brush_pick(names)}
    assert set(rec["eval_stable"]) <= picked
    assert all(evalsplit.frame_index(n) % EVERY == 0 for n in rec["eval_stable"])
    assert len(out.points) == len(m.points)
    evalsplit.build(d, tmp_path / "data_eval", "auto", EVERY)               # 다시 만들기 (표시 있음)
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
        for i, n in enumerate(names):                                     # Brush 규칙대로 평가 렌더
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
    assert all(w.startswith("f_") for w in ev["worst"])                   # 원래 이름으로
    assert (paths.data_clean / "images" / "f_00001_000000.jpg").exists()   # 원본 그대로
