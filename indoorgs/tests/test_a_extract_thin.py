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


def _jpeg_with_exif(path, model: str | None, focal: float | None, w=64, h=48, big_endian=False):
    """cv2 JPEG + a hand-built APP1 EXIF (IFD0 Model, Exif IFD FocalLength)."""
    import struct
    import cv2
    import numpy as np
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))
    jpg = buf.tobytes()
    if model is None and focal is None:
        path.write_bytes(jpg)
        return
    bo = ">" if big_endian else "<"
    mb = (model or "").encode() + b"\0"
    # layout: header(8) | IFD0 at 8: 2 entries (12 each) + next(4) = 30 -> 38 | ExifIFD at 38: 1 entry = 18 -> 56 |
    # model string at 56 | rational after it
    ifd0_n = (1 if model else 0) + 1
    ifd0_size = 2 + 12 * ifd0_n + 4
    exif_off = 8 + ifd0_size
    exif_size = 2 + 12 * (1 if focal else 0) + 4
    data_off = exif_off + exif_size
    model_off = data_off
    rat_off = model_off + len(mb)
    t = (b"MM" if big_endian else b"II") + struct.pack(bo + "HI", 42, 8)
    t += struct.pack(bo + "H", ifd0_n)
    if model:
        t += struct.pack(bo + "HHII", 0x0110, 2, len(mb), model_off)
    t += struct.pack(bo + "HHII", 0x8769, 4, 1, exif_off) + struct.pack(bo + "I", 0)
    t += struct.pack(bo + "H", 1 if focal else 0)
    if focal:
        t += struct.pack(bo + "HHII", 0x920A, 5, 1, rat_off)
    t += struct.pack(bo + "I", 0)
    t += mb
    if focal:
        t += struct.pack(bo + "II", int(round(focal * 100)), 100)
    seg = b"Exif\0\0" + t
    path.write_bytes(jpg[:2] + b"\xff\xe1" + struct.pack(">H", len(seg) + 2) + seg + jpg[2:])


def test_exif_camera_info(tmp_path):
    from indoorgs import exif
    p = tmp_path / "a.jpg"
    _jpeg_with_exif(p, "Pixel 8", 6.9)
    assert exif.camera_info(p) == {"model": "Pixel 8", "focal": 6.9}
    _jpeg_with_exif(p, "iPhone", 2.2, big_endian=True)
    assert exif.camera_key(exif.camera_info(p)) == ("iPhone", 2.2)
    _jpeg_with_exif(p, None, None)
    assert exif.camera_info(p) == {} and exif.camera_key({}) is None
    (tmp_path / "b.jpg").write_bytes(b"\xff\xd8\xff\xe1\xff\xff garbage")
    assert exif.camera_info(tmp_path / "b.jpg") == {}


def test_pick_photos_mixed_cameras(tmp_path):
    """P14-4: phone 1x + 0.5x in one folder -> keep the largest group (no-EXIF photos kept); 'all' only warns."""
    from indoorgs.stages.extract import pick_photos
    src = tmp_path / "photos"
    src.mkdir()
    for i in range(6):
        _jpeg_with_exif(src / f"a{i}.jpg", "Phone", 6.9)
    for i in range(3):
        _jpeg_with_exif(src / f"b{i}.jpg", "Phone", 2.2)
    _jpeg_with_exif(src / "c.jpg", None, None)
    logs = []
    d = pick_photos(src, tmp_path / "f1", 0, logs.append)
    assert d["count"] == 7 and d["left_out"]["other_camera"] == 3
    assert d["cameras"][0] == ["Phone", 6.9, 6] and not any(n.startswith("b") for n in d["names"])
    assert any("2 cameras/lenses" in m and "left out 3" in m for m in logs)
    logs.clear()
    d = pick_photos(src, tmp_path / "f2", 0, logs.append, mixed_cameras="all")
    assert d["count"] == 10 and d["left_out"]["other_camera"] == 0 and any("warning" in m for m in logs)
    # zoom: no group with half the photos -> keep all, warn
    for i in range(4):
        _jpeg_with_exif(src / f"z{i}.jpg", "Phone", 10 + i)
    for i in range(2, 6):
        (src / f"a{i}.jpg").unlink()
    logs.clear()
    d = pick_photos(src, tmp_path / "f3", 0, logs.append)
    assert d["left_out"]["other_camera"] == 0 and any("zoom" in m for m in logs)


def test_mixed_cameras_config():
    base = {"sections": [{"name": "a", "video": "x"}]}
    assert parse(base).extract.mixed_cameras == "largest"
    with pytest.raises(ConfigError):
        parse({**base, "extract": {"mixed_cameras": "first"}})


def test_exif_wrong_type_focal_is_ignored(tmp_path):
    """Review: FocalLength stored as ASCII must not stop the photo import (treated as absent)."""
    import struct
    import cv2
    import numpy as np
    from indoorgs import exif
    from indoorgs.stages.extract import camera_groups
    ok, buf = cv2.imencode(".jpg", np.full((8, 8, 3), 100, np.uint8))
    jpg = buf.tobytes()
    bo = "<"
    t = b"II" + struct.pack(bo + "HI", 42, 8)
    t += struct.pack(bo + "H", 1) + struct.pack(bo + "HHII", 0x8769, 4, 1, 26) + struct.pack(bo + "I", 0)
    t += struct.pack(bo + "H", 1) + struct.pack(bo + "HHI", 0x920A, 2, 4) + b"abc\0" + struct.pack(bo + "I", 0)
    seg = b"Exif\0\0" + t
    p = tmp_path / "x.jpg"
    p.write_bytes(jpg[:2] + b"\xff\xe1" + struct.pack(">H", len(seg) + 2) + seg + jpg[2:])
    assert exif.camera_info(p) == {} and exif.camera_key(exif.camera_info(p)) is None
    assert camera_groups([p])["groups"] == []
