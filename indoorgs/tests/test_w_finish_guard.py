"""Finish registration only near the prediction (register.finish_guard, 12-04 pass 3,
experiments/lingbot/RESULTS_fix.md pass 3)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from a_fixtures import arg
from indoorgs.colmap import excursion as xc
from indoorgs.colmap import model as cm
from indoorgs.colmap import pose_compare as pc
from indoorgs.colmap import recover as rcv
from indoorgs.colmap.pair_verify import MAX_ID, pair_id, rot2qvec
from test_r_external import _ext_setup

WEAK = {"f_00010_000090.jpg", "f_00011_000100.jpg", "f_00012_000110.jpg"}   # too few obs in fixed-pose triangulation
WRONG = "f_00012_000110.jpg"            # image_registrator puts it at a lookalike place (#27)
LOOK = "f_00027_000260.jpg"


def _walk(n=30):
    return {f"f_{i + 1:05d}_{i * 10:06d}.jpg": (np.eye(3), np.array([0.1 * i, 0.0, 1.4])) for i in range(n)}


# ---------------------------------------------------------------- pure functions
def test_prior_predict_follows_local_ba_shift():
    prior = _walk()
    names = sorted(prior)
    # BA shifts the back half 0.2 m sideways (fixes slow drift) -> predictions for missing back-half images follow
    model = {n: (R, C + (np.array([0, 0.2, 0]) if k >= 15 else 0)) for k, (n, (R, C)) in enumerate(prior.items())
             if n not in (names[3], names[24])}
    pr = xc.prior_predict(model, prior, [names[3], names[24], "missing.jpg"])
    assert set(pr) == {names[3], names[24]}
    assert np.linalg.norm(pr[names[24]]["C"] - (prior[names[24]][1] + [0, 0.2, 0])) < 0.05
    assert np.linalg.norm(pr[names[3]]["C"] - prior[names[3]][1]) < 0.05
    assert pr[names[3]]["how"] == "prior"


def test_chunk_far_catches_block_drift_only():
    prior = _walk()
    names = sorted(prior)
    ok = {n: (R, C + np.array([0.01 * (k % 3), 0, 0])) for k, (n, (R, C)) in enumerate(prior.items())}
    assert xc.chunk_far(ok, prior) == []
    bad = {n: (R, C + (np.array([0, 2.0, 0]) if 12 <= k <= 21 else 0)) for k, (n, (R, C)) in enumerate(prior.items())}
    assert set(xc.chunk_far(bad, prior)) == set(names[12:22])


def _db(path: Path, names, pairs):
    with closing(sqlite3.connect(str(path))) as c:
        c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        c.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
        c.executemany("INSERT INTO images VALUES (?, ?, 1)", [(i + 1, n) for i, n in enumerate(names)])
        c.executemany("INSERT INTO two_view_geometries VALUES (?, 50)", [(pair_id(a + 1, b + 1),) for a, b in pairs])
        c.commit()


def _pairs_of(path: Path):
    with closing(sqlite3.connect(str(path))) as c:
        out = set()
        for (p,) in c.execute("SELECT pair_id FROM two_view_geometries"):
            b = p % MAX_ID
            out.add(((p - b) // MAX_ID, b))
        return out


def test_restrict_db_keep_leaves_free_image_pairs(tmp_path):
    names = sorted(_walk(6))
    full = tmp_path / "full.db"
    _db(full, names, [(0, 1), (1, 2), (0, 4), (4, 5), (3, 5), (2, 3)])
    dbr = tmp_path / "r.db"
    _db(dbr, names, [(0, 1), (1, 2), (0, 4), (4, 5), (3, 5), (2, 3)])
    good = {n: np.zeros(3) for n in names[:3]}
    rcv.restrict_db(dbr, full, names, good, {}, 1, 1.0, keep=[names[4]])
    # keep only normal pairs + keep(#5)-normal(#1) pairs; delete keep-keep pairs and non-target ones (#4·#6)
    assert _pairs_of(dbr) == {(1, 2), (2, 3), (1, 5)}


# ---------------------------------------------------------------- register external flow (fake COLMAP)
def _model_from(poses: dict, ids: dict, cams, obs_skip=()):
    """poses {name: (R_wc, C)} -> model. 40 points per consecutive image pair (obs_skip images get no observations)."""
    names = sorted(poses)
    keep = [n for n in names if n not in obs_skip]
    obs = {n: [] for n in names}
    pts, pid = {}, 1
    for a, b in zip(keep, keep[1:]):
        for _ in range(40):
            tr = np.array([[ids[a], len(obs[a])], [ids[b], len(obs[b])]], np.uint32)
            obs[a].append(pid)
            obs[b].append(pid)
            pts[pid] = cm.Point3D(pid, np.array([0.0, 2.0, 1.0]), np.array([1, 2, 3], np.uint8), 0.5, tr)
            pid += 1
    ims = {}
    for n in names:
        R, C = poses[n]
        Rcw = R.T
        k = max(1, len(obs[n]))
        p_ = np.array(obs[n] or [-1], np.int64)
        ims[ids[n]] = cm.Image(ids[n], rot2qvec(Rcw), -Rcw @ C, 1, n, np.zeros((k, 2)), p_)
    return cm.Model(cams, ims, pts)


def _guard_setup(tmp_path, monkeypatch, ba_drift_round=None):
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch, guard=True,
                                                         yaml=", recover_neighbors: false")
    col = ctx.paths.colmap
    ids = {n: i + 1 for i, n in enumerate(names)}
    h = fake.handlers
    feat0 = h["feature_extractor"]

    def feat(cmd):
        feat0(cmd)
        pairs = [(i, j) for i in range(30) for j in range(i + 1, min(30, i + 4))] + [(names.index(WRONG), names.index(LOOK))]
        with closing(sqlite3.connect(arg(cmd, "--database_path"))) as c:
            c.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
            c.executemany("INSERT INTO two_view_geometries VALUES (?, 50)", [(pair_id(a + 1, b + 1),) for a, b in pairs])
            c.commit()

    def poses_in(path):
        return pc.from_model(cm.read_model(Path(path)))

    def tri(cmd):
        src = Path(arg(cmd, "--input_path"))
        m = cm.read_model(src)
        skip = WEAK if src.name == "init" else ()
        cm.write_model(_model_from(pc.from_model(m), ids, m.cameras, skip), Path(arg(cmd, "--output_path")))

    nba = [0]

    def ba(cmd):
        nba[0] += 1
        p = poses_in(arg(cmd, "--input_path"))
        if nba[0] == ba_drift_round:                  # block drift (like synthetic seed 1)
            p = {n: (R, C + (np.array([0, 2.0, 0]) if 15 <= names.index(n) <= 25 else 0)) for n, (R, C) in p.items()}
        cm.write_model(_model_from(p, ids, cm.read_model(Path(arg(cmd, "--input_path"))).cameras),
                       Path(arg(cmd, "--output_path")))

    regs = []

    def reg(cmd):
        db = arg(cmd, "--database_path")
        regs.append(Path(db).name)
        m = cm.read_model(Path(arg(cmd, "--input_path")))
        have = pc.from_model(m)
        truth = poses_in(col / "external" / "init")
        paired = {n for a, b in _pairs_of(Path(db)) for n in (names[a - 1], names[b - 1])}
        new = dict(have)
        for n in names:
            if n in have or n not in paired:
                continue
            R, C = truth[n]
            if n == WRONG:                          # via lookalike pairs, next to #27 (over 1.5 m)
                R, C = R, truth[LOOK][1] + np.array([0, 0.3, 0])
            new[n] = (R, C)
        cm.write_model(_model_from(new, ids, m.cameras), Path(arg(cmd, "--output_path")))

    h.update({"feature_extractor": feat, "point_triangulator": tri, "bundle_adjuster": ba, "image_registrator": reg})
    return ctx, logs, names, fake, regs


def test_finish_guard_rejects_lookalike_registration(tmp_path, monkeypatch):
    ctx, logs, names, fake, regs = _guard_setup(tmp_path, monkeypatch)
    from indoorgs.stages.register import Register
    r = Register().run(ctx)
    assert r.ok, (r.message, logs)
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    fr = info["external"]["final_register"]
    pre, fin = fr["pre"], fr["final"]
    assert pre["tried"] == 3 and pre["accepted"] == 2 and pre["rejected"] == 1
    assert pre["reasons"] == {"far": 1} and pre["rejected_list"][0]["image"] == WRONG
    assert pre["predicted"]["prior"] == 3
    assert fin["tried"] == 1 and fin["accepted"] == 0 and fin["reasons"] == {"far": 1}
    assert [c["used"] for c in fr["ba_check"]] == [True, True]
    assert regs and all(x in ("db_pre.db", "db_final.db") for x in regs)
    # lookalike pairs (#12-#27) are deleted from db_pre.db (far in order and from the prediction);
    # neighbor pairs of accepted #10 remain (dropped #12 loses all its pairs)
    pp = _pairs_of(col / "external" / "db_pre.db")
    w, lk = names.index(WRONG) + 1, names.index(LOOK) + 1
    assert (w, lk) not in pp and (w - 3, w - 2) in pp and not any(w in x for x in pp)
    final = cm.read_model(col / "sparse" / "0")
    got = {im.name for im in final.images.values()}
    assert WRONG not in got and len(got) == 29
    assert any("near prediction only" in ln and "dropped 1" in ln for ln in logs)
    assert info["external_settings"]["finish_guard"] is True


def test_finish_guard_skips_ba_round_that_moves_a_block(tmp_path, monkeypatch):
    ctx, logs, names, fake, regs = _guard_setup(tmp_path, monkeypatch, ba_drift_round=2)
    from indoorgs.stages.register import Register
    r = Register().run(ctx)
    assert r.ok, (r.message, logs)
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    chk = info["external"]["final_register"]["ba_check"]
    assert chk[0]["used"] and not chk[1]["used"] and chk[1]["far"] >= 10
    final = pc.from_model(cm.read_model(col / "sparse" / "0"))
    init = pc.from_model(cm.read_model(col / "external" / "init"))
    d = [np.linalg.norm(final[n][1] - init[n][1]) for n in final if n in init]
    assert max(d) < 0.05                               # drifted BA is not used
    assert any("this BA result discarded" in ln for ln in logs)


def test_finish_guard_off_keeps_old_free_registration(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch)        # guard=False default
    from indoorgs.stages.register import Register
    assert Register().run(ctx).ok
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["external"]["final_register"] is None
    assert info["external_settings"]["finish_guard"] is False
