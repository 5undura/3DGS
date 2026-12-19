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
    # review 12-17: digital zoom (same lens and focal, 2x the 35 mm equivalent) is its own group
    k1 = exif.camera_key({"model": "P", "focal": 6.9, "focal35": 24})
    k2 = exif.camera_key({"model": "P", "focal": 6.9, "focal35": 48})
    assert k1 != k2 and k1[:2] == k2[:2] == ("P", 6.9)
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
    assert d["count"] == 10 and d["left_out"]["other_camera"] == 0
    assert any("one COLMAP camera per group" in m for m in logs)
    # every kept frame knows its group (no EXIF -> largest); names match the files written
    assert set(d["camera_of"]) == {f.name for f in (tmp_path / "f2").glob("*.jpg")}
    assert sorted(d["camera_of"].values()).count(1) == 3 and len(d["camera_focal35"]) == 2
    # zoom: no group with half the photos -> keep all, warn
    for i in range(4):
        _jpeg_with_exif(src / f"z{i}.jpg", "Phone", 10 + i)
    for i in range(2, 6):
        (src / f"a{i}.jpg").unlink()
    logs.clear()
    d = pick_photos(src, tmp_path / "f3", 0, logs.append)
    assert d["left_out"]["other_camera"] == 0 and any("zoom" in m for m in logs)


def test_split_cameras_db(tmp_path):
    """P14-4 M: after feature_extractor (single_camera 1) each photo group gets its own COLMAP camera; a group with a
    35 mm-equivalent focal length starts there, the others keep the shared start value."""
    import sqlite3
    from contextlib import closing
    import numpy as np
    from indoorgs.colmap.database import split_cameras
    db = tmp_path / "db.db"
    with closing(sqlite3.connect(str(db))) as c, c:
        c.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, model INTEGER NOT NULL,"
                  " width INTEGER NOT NULL, height INTEGER NOT NULL, params BLOB, prior_focal_length INTEGER NOT NULL)")
        c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, name TEXT NOT NULL UNIQUE,"
                  " camera_id INTEGER NOT NULL)")
        c.execute("INSERT INTO cameras VALUES (1, 4, 4000, 3000, ?, 0)",
                  (np.array([4800, 4800, 2000, 1500, 0, 0, 0, 0], np.float64).tobytes(),))
        for i in range(6):
            c.execute("INSERT INTO images (name, camera_id) VALUES (?, 1)", (f"f_{i + 1:05d}_{i:06d}.jpg",))
    groups = {f"f_{i + 1:05d}_{i:06d}.jpg": (0 if i < 4 else 1) for i in range(6)}
    out = split_cameras(db, groups, [None, 13.0])
    assert out == {"cameras": 2, "images": {0: 4, 1: 2}}
    with closing(sqlite3.connect(str(db))) as c:
        cams = {cid: (np.frombuffer(p, np.float64), pr) for cid, p, pr in
                c.execute("SELECT camera_id, params, prior_focal_length FROM cameras")}
        by = dict(c.execute("SELECT name, camera_id FROM images"))
    assert len(cams) == 2
    assert cams[1][0][0] == 4800 and cams[1][1] == 0                      # group 0 keeps the shared camera
    other = next(k for k in cams if k != 1)
    import pytest
    assert cams[other][0][:2].tolist() == pytest.approx([13 / 43.27 * 5000] * 2) and cams[other][1] == 1  # diagonal
    assert cams[other][0][2:4].tolist() == [2000, 1500]
    assert {n for n, cid in by.items() if cid == other} == {n for n, g in groups.items() if g == 1}


def test_split_cameras_prior_stays_with_first_image_group(tmp_path):
    """The shared camera's EXIF focal (prior 1) came from the first image: only that image's group keeps it as a prior;
    group 0 gets prior 0 when the first image belongs to another lens (review 12-18)."""
    import sqlite3
    from contextlib import closing
    import numpy as np
    from indoorgs.colmap.database import split_cameras
    db = tmp_path / "db.db"
    with closing(sqlite3.connect(str(db))) as c, c:
        c.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, model INTEGER NOT NULL,"
                  " width INTEGER NOT NULL, height INTEGER NOT NULL, params BLOB, prior_focal_length INTEGER NOT NULL)")
        c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, name TEXT NOT NULL UNIQUE,"
                  " camera_id INTEGER NOT NULL)")
        c.execute("INSERT INTO cameras VALUES (1, 2, 4000, 3000, ?, 1)", (np.array([3000, 2000, 1500, 0.0]).tobytes(),))
        for n in ("a.jpg", "b.jpg", "c.jpg"):
            c.execute("INSERT INTO images (name, camera_id) VALUES (?, 1)", (n,))
    split_cameras(db, {"a.jpg": 1, "b.jpg": 0, "c.jpg": 0})              # no 35 mm focal for either group
    with closing(sqlite3.connect(str(db))) as c:
        pr = dict(c.execute("SELECT i.name, k.prior_focal_length FROM images i JOIN cameras k USING (camera_id)"))
    assert pr == {"a.jpg": 1, "b.jpg": 0, "c.jpg": 0}


def test_multi_camera_photo_folder_skips_anchored(tmp_path):
    """anchored undistorts with one camera: off when the photo folder gets one camera per lens."""
    import json
    from types import SimpleNamespace
    from indoorgs.stages.register import photo_camera_groups
    done = tmp_path / "done.json"
    p = SimpleNamespace(frames_done=done)
    assert photo_camera_groups(p) == 1                                    # no done.json
    done.write_text(json.dumps({"version": 1, "camera_of": {"a.jpg": 0, "b.jpg": 1}}), encoding="utf-8")
    assert photo_camera_groups(p) == 2
    done.write_text(json.dumps({"version": 1}), encoding="utf-8")
    assert photo_camera_groups(p) == 1


def test_register_splits_photo_cameras(tmp_path):
    """register calls split only when frames/done.json camera_of has 2+ groups (video frames untouched)."""
    from types import SimpleNamespace
    from indoorgs import schemas
    from indoorgs.stages import register
    calls = []
    orig = register.database.split_cameras
    register.database.split_cameras = lambda db, co, f35=None: calls.append((co, f35)) or {"cameras": 2, "images": {0: 1, 1: 1}}
    try:
        (tmp_path / "frames").mkdir()
        p = SimpleNamespace(frames_done=tmp_path / "frames" / "done.json")
        assert register.split_photo_cameras(p, tmp_path / "db.db", print) is None          # no done.json
        schemas.write_json(p.frames_done, {"source": "video", "count": 3})
        assert register.split_photo_cameras(p, tmp_path / "db.db", print) is None
        schemas.write_json(p.frames_done, {"source": "images", "cameras": [["P", 6.9, 1], ["P", 2.2, 1]],
                                           "camera_focal35": [24, 13], "camera_of": {"a.jpg": 0, "b.jpg": 1}})
        logs = []
        assert register.split_photo_cameras(p, tmp_path / "db.db", logs.append)["cameras"] == 2
        assert calls == [({"a.jpg": 0, "b.jpg": 1}, [24, 13])] and "2 COLMAP cameras" in logs[0]
        assert register.photo_camera_groups(p) == 2       # review 12-17: external/self stop early on it (anchored falls back)
    finally:
        register.database.split_cameras = orig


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


def test_fill_colorize_per_camera(tmp_path):
    """P14-4: fill's backdrop colors project each photo with its own camera when the section has more than one."""
    import cv2
    import numpy as np
    from indoorgs.fillcore.backdrop import Samples, colorize
    img = np.zeros((400, 400, 3), np.uint8)
    img[:, 200:240] = (255, 0, 0)           # blue where camera 1 (f 100) sees the sample (u 220)
    img[:, 260:300] = (0, 0, 255)           # red where camera 2 (f 400) sees it (u 280)
    cv2.imwrite(str(tmp_path / "b.jpg"), img)
    sm = Samples(P=np.array([[1.0, 0, 5]]), N=np.array([[0, 0, -1.0]]), kind=np.zeros(1, int), up=np.array([0, -1.0, 0]),
                 ax1=np.array([1.0, 0, 0]), S=1.0, SP=0.1)
    cams = {1: {"model": 1, "params": [100, 100, 200, 200], "w": 400, "h": 400},
            2: {"model": 1, "params": [400, 400, 200, 200], "w": 400, "h": 400}}
    ims = [{"name": "b.jpg", "R": np.eye(3), "t": np.zeros(3), "cam": 2}]
    one = colorize(sm, ims, cams[1], tmp_path, step=1)
    per = colorize(sm, ims, cams[1], tmp_path, step=1, cams=cams)
    assert one[0, 2] > 0.8 and one[0, 0] < 0.2          # old: wrong camera -> blue
    assert per[0, 0] > 0.8 and per[0, 2] < 0.2          # its own camera -> red


def test_split_cameras_moves_frames_to_new_rigs(tmp_path):
    """Review: COLMAP 4.x keeps rigs/frames/frame_data; a split that only changes images.camera_id made
    incremental_mapping stop ("frame.HasDataId(image.DataId())"). Each new camera gets its own rig."""
    import sqlite3
    from contextlib import closing
    import numpy as np
    from indoorgs.colmap.database import split_cameras
    db = tmp_path / "db.db"
    with closing(sqlite3.connect(str(db))) as c, c:
        c.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, model INTEGER NOT NULL,"
                  " width INTEGER NOT NULL, height INTEGER NOT NULL, params BLOB, prior_focal_length INTEGER NOT NULL)")
        c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, name TEXT NOT NULL UNIQUE,"
                  " camera_id INTEGER NOT NULL)")
        c.execute("CREATE TABLE rigs (rig_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, ref_sensor_id INTEGER NOT NULL,"
                  " ref_sensor_type INTEGER NOT NULL)")
        c.execute("CREATE TABLE frames (frame_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, rig_id INTEGER NOT NULL)")
        c.execute("CREATE TABLE frame_data (frame_id INTEGER NOT NULL, data_id INTEGER NOT NULL, sensor_id INTEGER NOT"
                  " NULL, sensor_type INTEGER NOT NULL)")
        c.execute("INSERT INTO cameras VALUES (1, 2, 800, 600, ?, 1)", (np.array([960, 400, 300, 0.0]).tobytes(),))
        c.execute("INSERT INTO rigs VALUES (1, 1, 0)")
        for i in range(4):
            c.execute("INSERT INTO images (name, camera_id) VALUES (?, 1)", (f"f{i}.jpg",))
            c.execute("INSERT INTO frames (rig_id) VALUES (1)")
            c.execute("INSERT INTO frame_data VALUES (?, ?, 1, 0)", (i + 1, i + 1))
    out = split_cameras(db, {"f2.jpg": 1, "f3.jpg": 1}, [None, None])
    assert out["cameras"] == 2
    with closing(sqlite3.connect(str(db))) as c:
        cam = dict(c.execute("SELECT name, camera_id FROM images"))
        rig_cam = dict(c.execute("SELECT rig_id, ref_sensor_id FROM rigs"))
        fd = {d: s for _, d, s, _ in c.execute("SELECT * FROM frame_data")}
        fr = dict(c.execute("SELECT frame_id, rig_id FROM frames"))
        prior = dict(c.execute("SELECT camera_id, prior_focal_length FROM cameras"))
    new = cam["f3.jpg"]
    assert new != 1 and cam["f2.jpg"] == new and cam["f0.jpg"] == 1
    assert fd == {1: 1, 2: 1, 3: new, 4: new}                         # frame_data.sensor_id follows the camera
    assert rig_cam[fr[3]] == new and rig_cam[fr[1]] == 1               # and the frame sits in that camera's rig
    assert prior == {1: 1, new: 0}         # the other lens's copied focal is a guess, not a known EXIF value


def _map_best(pycolmap, db, img, tmp_path, tries=5):
    """(registered images, cameras) of the best model. COLMAP's mapping is not deterministic (RANSAC, threads; fixed
    seeds did not make it so): on these tiny synthetic sets about 1 run in 3 registered one image less, so a few tries
    are allowed; a split that breaks the cameras fails every try."""
    best = (0, 0)
    for k in range(tries):
        recs = pycolmap.incremental_mapping(db, img, tmp_path / f"sparse{k}")
        best = max([best, *((r.num_reg_images(), r.num_cameras()) for r in recs.values())])
        if best[0] == len(list(img.iterdir())):
            break
    return best


def test_split_cameras_real_colmap(tmp_path):
    """With pycolmap 4.2.1 installed: extract (single camera) -> split -> match -> incremental mapping registers every
    image with two cameras. Skipped where pycolmap is not installed (CI)."""
    pycolmap = pytest.importorskip("pycolmap")
    import cv2
    import numpy as np
    from indoorgs.colmap.database import split_cameras
    img = tmp_path / "img"
    img.mkdir()
    base = cv2.GaussianBlur((np.random.default_rng(0).random((600, 800, 3)) * 255).astype(np.uint8), (5, 5), 0)
    names = [f"f_{k + 1:05d}_{k:06d}.jpg" for k in range(4)]
    for k, n in enumerate(names):
        cv2.imwrite(str(img / n), np.roll(base, 20 * k, axis=1))
    db = tmp_path / "db.db"
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "SIMPLE_RADIAL"
    pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro,
                              device=pycolmap.Device.cpu)
    split_cameras(db, {n: (0 if i < 2 else 1) for i, n in enumerate(names)}, [26.0, 13.0])
    pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
    assert _map_best(pycolmap, db, img, tmp_path) == (4, 2)


def test_extract_stale_when_section_input_changes(tmp_path):
    """Review 12-17: pointing a section at another video / photo folder after extract finished is reported
    (run skips the done stage and would keep the old frames)."""
    import json
    from types import SimpleNamespace
    from indoorgs.stages.extract import Extract
    done = tmp_path / "done.json"
    ctx = SimpleNamespace(paths=SimpleNamespace(frames_done=done),
                          section=SimpleNamespace(video=str(tmp_path / "a.mp4"), images=None))
    done.write_text(json.dumps({"video": str(tmp_path / "a.mp4")}))
    assert Extract().stale_settings(ctx) is None
    ctx.section.video = str(tmp_path / "b.mp4")
    assert "sections[].video" in Extract().stale_settings(ctx)
    ctx.section.video = str(tmp_path / "moved" / "a.mp4")                 # project folder moved: same input
    assert Extract().stale_settings(ctx) is None
    (tmp_path / "a.mp4").write_bytes(b"x")                                   # the old one still there: another file
    assert "sections[].video" in Extract().stale_settings(ctx)
    ctx.section.images = str(tmp_path / "photos")
    assert "sections[].images" in Extract().stale_settings(ctx)
    done.write_text(json.dumps({"source": "images", "folder": str(tmp_path / "photos")}))
    assert Extract().stale_settings(ctx) is None


def test_split_cameras_real_colmap_portrait_and_landscape(tmp_path):
    """Photos held both ways: extract with one camera per image (single_camera 0), split folds them into one camera
    per group with each group's own size; mapping registers all of them. Skipped without pycolmap (CI)."""
    pycolmap = pytest.importorskip("pycolmap")
    import sqlite3
    from contextlib import closing
    import cv2
    import numpy as np
    from indoorgs.colmap.database import split_cameras
    img = tmp_path / "img"
    img.mkdir()
    base = cv2.GaussianBlur((np.random.default_rng(0).random((600, 800, 3)) * 255).astype(np.uint8), (5, 5), 0)
    names = [f"f_{k + 1:05d}_{k:06d}.jpg" for k in range(6)]
    for k, n in enumerate(names):
        im = np.roll(base, 20 * k, axis=1)
        cv2.imwrite(str(img / n), cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE) if k % 2 else im)
    db = tmp_path / "db.db"
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "SIMPLE_RADIAL"
    pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.PER_IMAGE, reader_options=ro,
                              device=pycolmap.Device.cpu)
    out = split_cameras(db, {n: k % 2 for k, n in enumerate(names)})
    assert out == {"cameras": 2, "images": {0: 3, 1: 3}}
    with closing(sqlite3.connect(str(db))) as c:
        assert sorted(c.execute("SELECT width, height FROM cameras")) == [(600, 800), (800, 600)]
        assert c.execute("SELECT COUNT(*) FROM rigs").fetchone()[0] == 2
    pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
    assert _map_best(pycolmap, db, img, tmp_path) == (6, 2)
