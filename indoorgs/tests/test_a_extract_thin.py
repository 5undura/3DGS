"""extract frame-limit thinning (thin_candidates) + path.json allowing both point and s."""
import json

import numpy as np
import pytest

from indoorgs import schemas
from indoorgs.config import ConfigError, parse
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.extract import Extract, PickArgs, pick_frames, thin_candidates

from test_a_extract import make_video


def _cands(n=3000, fps=30.0, step=2, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(n) * step
    sharp = rng.uniform(50, 150, n)
    forced = np.zeros(n, bool)
    return idx, sharp, forced, fps


def test_budget_and_gap():
    idx, sharp, forced, fps = _cands()
    keep, info = thin_candidates(idx, sharp, forced, fps, 500)
    assert len(keep) <= 500 and len(keep) >= 450            # uses almost the whole budget
    assert info["applied"] and info["kept"] == len(keep) and not info["over_budget"]
    t = np.array([idx[0]] + keep + [idx[-1]]) / fps
    assert np.diff(t).max() <= info["gap_limit_s"] + 1e-9
    assert keep == sorted(keep) and set(keep) <= set(idx.tolist())


def test_under_budget_keeps_all():
    idx, sharp, forced, fps = _cands(n=300)
    keep, info = thin_candidates(idx, sharp, forced, fps, 500)
    assert keep == idx.tolist() and not info["applied"]


def test_sharpness_preferred():
    # two frames per spot: sharp (even) and blurry (odd)
    n = 2000
    idx = np.arange(n) * 3
    sharp = np.where(np.arange(n) % 2 == 0, 100.0, 20.0)
    keep, _ = thin_candidates(idx, sharp, np.zeros(n, bool), 30.0, 400)
    pos = {int(v): k for k, v in enumerate(idx)}
    assert all(pos[k] % 2 == 0 for k in keep)


def test_forced_only_when_needed():
    n = 2000
    idx = np.arange(n) * 3
    forced = np.arange(n) % 2 == 1
    sharp = np.full(n, 100.0)                          # at equal sharpness, forced candidates are picked less
    keep, info = thin_candidates(idx, sharp, forced, 30.0, 400)
    assert info["forced_kept"] < 0.1 * len(keep)


def test_turning_gets_more():
    # middle third has 5x motion (inter-frame difference) = turning
    idx, sharp, forced, fps = _cands()
    total = idx[-1] + 1
    mot = np.ones(total)
    mot[total // 3: 2 * total // 3] = 5.0
    keep, info = thin_candidates(idx, sharp, forced, fps, 600, np.cumsum(mot))
    k = np.array(keep)
    mid = ((k >= total // 3) & (k < 2 * total // 3)).sum()
    assert mid > 0.45 * len(keep)                     # 1/3 if time only
    t = np.array([idx[0]] + keep + [idx[-1]]) / fps
    assert np.diff(t).max() <= info["gap_limit_s"] + 1e-9   # straight spans also within the gap limit


def test_deterministic_and_order_free():
    idx, sharp, forced, fps = _cands(seed=3)
    mot = np.cumsum(np.random.default_rng(4).uniform(0, 3, idx[-1] + 1))
    a = thin_candidates(idx, sharp, forced, fps, 700, mot)
    p = np.random.default_rng(5).permutation(len(idx))
    b = thin_candidates(idx[p], sharp[p], forced[p], fps, 700, mot)
    assert a == b


def test_candidate_gap_cannot_be_filled():
    # candidates themselves have a 10 s gap -> can't fill it, but the budget holds
    idx = np.concatenate([np.arange(0, 3000, 2), np.arange(3300, 6300, 2)])
    keep, info = thin_candidates(idx, np.full(len(idx), 100.0), np.zeros(len(idx), bool), 30.0, 300)
    assert len(keep) <= 300 and info["cand_max_gap_s"] == pytest.approx(10.0, abs=0.1)
    assert info["max_gap_s"] >= 10.0


def test_pick_frames_budget(tmp_path):
    v = tmp_path / "v.avi"
    make_video(v, n=60)
    free = pick_frames(str(v), tmp_path / "a", PickArgs(min_diff=1))
    assert free["count"] > 12
    done = pick_frames(str(v), tmp_path / "b", PickArgs(min_diff=1, max_frames=10))
    files = sorted((tmp_path / "b").glob("f_*.jpg"))
    assert done["count"] == len(files) <= 10 and done["candidates"] == free["count"]
    assert done["thin"]["applied"] and done["args"]["max_frames"] == 10
    assert [f.name[:7] for f in files] == [f"f_{i:05d}" for i in range(1, len(files) + 1)]   # contiguous indices
    # picked source indices are a subset of the unlimited candidates
    a = {f.stem.split("_")[2] for f in (tmp_path / "a").glob("f_*.jpg")}
    assert {f.stem.split("_")[2] for f in files} <= a
    again = pick_frames(str(v), tmp_path / "c", PickArgs(min_diff=1, max_frames=10))
    assert sorted(f.name for f in (tmp_path / "c").glob("f_*.jpg")) == [f.name for f in files]


def test_stage_writes_budget(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    v = root / "v.avi"
    make_video(v, n=60)
    (root / "project.yaml").write_text(
        f"sections:\n  - name: s1\n    video: {v.as_posix()}\nextract: {{min_diff: 1, max_frames: 50}}\n", encoding="utf-8")
    p = Project(root)
    sec, paths = p.sections()[0]
    msgs = []
    ctx = StageContext(p, sec, paths, msgs.append)
    assert Extract().run(ctx).ok
    d = json.loads(paths.frames_done.read_text(encoding="utf-8"))
    assert d["args"]["max_frames"] == 50 and d["thin"]["budget"] == 50 and d["count"] <= 50


def test_max_frames_config():
    base = {"sections": [{"name": "a", "video": "x"}]}
    assert parse(base).extract.max_frames == 1100
    assert parse({**base, "extract": {"max_frames": 0}}).extract.max_frames == 0
    for bad in (-1, 10, 1.5, True):
        with pytest.raises(ConfigError):
            parse({**base, "extract": {"max_frames": bad}})


def test_anchor_point_and_s_prefers_point():
    d = {"version": 1, "stroke": [[0, 0], [10, 0]],
         "anchors": [{"t": 0, "point": [0, 0], "s": 3.0}, {"t": 10, "s": 10}, {"t": 12, "point": None, "s": 10}]}
    p = schemas.parse_path(d)
    assert p.anchors[0].point == (0.0, 0.0) and p.anchors[0].s is None
    assert p.anchors[1].s == 10 and p.anchors[2].point is None
    assert len(p.notes) == 1 and "point" in p.notes[0]
    with pytest.raises(schemas.SchemaError):
        schemas.parse_path({"version": 1, "stroke": [[0, 0], [1, 0]], "anchors": [{"t": 0}, {"t": 1, "s": 1}]})


def test_sparse_frames_after_limit_warn(tmp_path):
    """P14-6: a limit that leaves frames > 0.7 s apart (long video) is said in the log."""
    v = tmp_path / "v.avi"
    make_video(v, n=60)                                  # 10 fps, 6 s
    logs = []
    pick_frames(str(v), tmp_path / "a", PickArgs(min_diff=1, max_frames=5), log=logs.append)
    assert any("frames are sparse" in s for s in logs), logs
    logs.clear()
    pick_frames(str(v), tmp_path / "b", PickArgs(min_diff=1, max_frames=30), log=logs.append)
    assert not any("frames are sparse" in s for s in logs)


def test_photo_limit_is_max_photos(tmp_path):
    """P14-5: photo folders keep all photos by default (extract.max_frames is for videos)."""
    from indoorgs import config
    base = {"sections": [{"name": "a", "images": "x"}]}
    assert config.parse(base).extract.max_photos == 0
    with pytest.raises(config.ConfigError, match="max_photos"):
        config.parse({**base, "extract": {"max_photos": 10}})
