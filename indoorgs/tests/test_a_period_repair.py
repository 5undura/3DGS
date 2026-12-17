"""colmap/period_repair: plan, cross-shift points, the keep-only-if-better gate (point_triangulator faked)."""
import sqlite3

import numpy as np

from a_fixtures import make_model
from indoorgs.colmap import model as cm
from indoorgs.colmap import period_repair as pr
from indoorgs.colmap.runner import ToolResult

SHIFT = np.array([4.6, 0.0, 0.0])


def shifted_model(n=90, lo=30, hi=60, lookalike=60):
    m = make_model(n)
    for im in m.images.values():                        # images lo+1..hi one look-alike stretch further on
        if lo <= im.id - 1 < hi:
            im.t = im.t - SHIFT
    for k in range(lookalike):                          # points the mapper made from both look-alike places
        pid = max(m.points) + 1
        m.points[pid] = cm.Point3D(pid, np.zeros(3), np.zeros(3, np.uint8), 0.5,
                                   np.array([[lo + 1 + k % 20, 0], [hi + 1 + k % 20, 0]], np.uint32))
    return m


def fake_db(tmp_path):
    db = tmp_path / "db.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
    con.commit()
    con.close()
    return db


def fake_triangulator(points_from_init: int, error: float, cross: bool = False):
    """point_triangulator stand-in: copies the input poses and adds points (cross: tracks join both levels)."""
    def colmap(*args):
        a = dict(zip(args[1::2], args[2::2]))
        m = cm.read_model(a["--input_path"])
        ids = sorted(m.images)
        pts = {}
        for k in range(points_from_init):
            i = ids[k % (len(ids) - 1)]
            j = i if not cross else ids[(k % (len(ids) - 1) + 40) % len(ids)]   # same image: never crosses
            pts[k + 1] = cm.Point3D(k + 1, np.zeros(3), np.zeros(3, np.uint8), error,
                                    np.array([[i, 0], [j, 0]], np.uint32))
        cm.write_model(cm.Model(m.cameras, m.images, pts), a["--output_path"])
        return ToolResult(0)
    return colmap


def test_plan_none_for_a_clean_walk():
    assert pr.plan(make_model(90)) is None


def test_plan_levels_the_block():
    pl = pr.plan(shifted_model())
    assert pl is not None
    lv = pl["level"]
    moved = {n for n, v in lv.items() if v != lv["f_00001_000000.jpg"]}
    assert len(moved) == 30 and "f_00031_000300.jpg" in moved and "f_00061_000600.jpg" not in moved


def test_spanning_points_counts_tracks_across_levels():
    m = shifted_model()
    pl = pr.plan(m)
    # make_model: each point seen by 3 consecutive images -> only the tracks over the two block edges cross levels
    assert pr.spanning_points(m, pl["level"]) == 4 + 60


def test_repair_used_when_better(tmp_path):
    m = shifted_model()
    src = tmp_path / "sparse0"
    cm.write_model(m, src)
    res = pr.repair(fake_triangulator(200, 0.5), fake_db(tmp_path), tmp_path, src, tmp_path / "fix", lambda s: None)
    assert res["applied"], res
    m2 = cm.read_model(res["output"])
    C = np.array([im.center for im in m2.images.values()])
    assert np.all(np.diff(C[np.argsort([im.name for im in m2.images.values()])][:, 0]) < 1.0)   # no jump left
    assert not (tmp_path / "fix" / "db.db").exists()


def test_repair_rejected_when_lookalike_points_remain(tmp_path):
    m = shifted_model()
    src = tmp_path / "sparse0"
    cm.write_model(m, src)
    res = pr.repair(fake_triangulator(200, 0.5, cross=True), fake_db(tmp_path), tmp_path, src, tmp_path / "fix",
                    lambda s: None)
    assert not res["applied"] and "look-alike points not cut" in res["reason"]


def test_repair_rejected_on_reprojection(tmp_path):
    m = shifted_model()
    src = tmp_path / "sparse0"
    cm.write_model(m, src)
    res = pr.repair(fake_triangulator(200, 0.9), fake_db(tmp_path), tmp_path, src, tmp_path / "fix", lambda s: None)
    assert not res["applied"] and "reprojection" in res["reason"]


def test_repair_skipped_without_block(tmp_path):
    src = tmp_path / "sparse0"
    cm.write_model(make_model(90), src)
    res = pr.repair(fake_triangulator(200, 0.5), fake_db(tmp_path), tmp_path, src, tmp_path / "fix", lambda s: None)
    assert not res["applied"] and not (tmp_path / "fix").exists()


def test_repair_rejected_without_lookalike_points(tmp_path):
    m = shifted_model(lookalike=0)
    src = tmp_path / "sparse0"
    cm.write_model(m, src)
    res = pr.repair(fake_triangulator(200, 0.5), fake_db(tmp_path), tmp_path, src, tmp_path / "fix", lambda s: None)
    assert not res["applied"] and "no look-alike points" in res["reason"]


def test_config_period_repair_off_by_default_and_checked():
    import pytest
    from indoorgs import config
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    assert config.parse(base).register.period_repair is False
    assert config.parse({**base, "register": {"period_repair": True}}).register.period_repair is True
    with pytest.raises(config.ConfigError):
        config.parse({**base, "register": {"period_repair": "yes"}})


def test_register_step_uses_repaired_model_and_records_it(tmp_path):
    import json
    from types import SimpleNamespace
    from indoorgs.stages.register import INFO, SPARSE_PERIOD_FIX, Register
    col = tmp_path / "colmap"
    src = col / "sparse" / "0"
    cm.write_model(shifted_model(), src)
    fake_db(col)
    (col / INFO).write_text(json.dumps({"mapper": "colmap"}), encoding="utf-8")
    logs = []
    ctx = SimpleNamespace(paths=SimpleNamespace(colmap=col, db=col / "db.db", frames=tmp_path), log=logs.append)
    info = {}
    out = Register()._period_repair_step(ctx, fake_triangulator(200, 0.5), info, src)
    assert out == col / SPARSE_PERIOD_FIX / "0"
    rec = json.loads((col / INFO).read_text(encoding="utf-8"))["period_repair"]
    assert rec["applied"] and rec["input"] == "sparse/0" and rec["output"] == "sparse_period_fix/0"
    assert info["period_repair"] == rec
    # a worse result keeps the mapper's model
    out = Register()._period_repair_step(ctx, fake_triangulator(200, 0.9), {}, src)
    assert out == src and any("period repair not used" in s for s in logs)


def test_diagnose_revisit_reads_the_repaired_model(tmp_path):
    from types import SimpleNamespace
    from indoorgs.stages import diagnose
    col = tmp_path / "colmap"
    paths = SimpleNamespace(colmap=col, sparse=col / "sparse", db=col / "missing.db")
    ctx = SimpleNamespace(paths=paths, project=SimpleNamespace(cfg=SimpleNamespace(diagnose=None)))
    (col / "sparse_period_fix" / "0").mkdir(parents=True)
    reg = {"model": "sparse_refined/0", "period_repair": {"applied": True, "output": "sparse_period_fix/0"}}
    assert diagnose.revisit_check(ctx, reg) == {"skipped": "no db.db"}       # found the repaired model folder
    reg["period_repair"]["applied"] = False
    assert diagnose.revisit_check(ctx, reg) == {"skipped": "no registered model"}   # sparse_refined/0 absent
