"""register.mode self: join the parts of a neighbor-pairs-only COLMAP pass (colmap/self_join.py, P14-1)."""
import numpy as np

from indoorgs.colmap import model as cm
from indoorgs.colmap import pair_verify as pv
from indoorgs.colmap import self_join as SJ


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _walk():
    """Out along x (frames 0..49, 0.2 m steps, looking +x), a turn in place (50..55, never registered), back (56..105,
    looking -x). R_world_from_cam: camera z forward."""
    names = [f"f_{k:05d}.jpg" for k in range(106)]
    out = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]]).T          # cam z -> +x
    back = _rot("z", 180) @ out
    poses = {}
    for k in range(50):
        poses[names[k]] = (out, np.array([0.2 * k, 0.0, 1.4]))
    for k in range(56, 106):
        poses[names[k]] = (back, np.array([0.2 * (105 - k), 0.3, 1.4]))
    return names, poses


def _move(poses, s, R, t):
    """Into another similarity frame: X' = s R X + t."""
    return {nm: (R @ Rw, s * R @ C + t) for nm, (Rw, C) in poses.items()}


def _err(poses, truth):
    nm = sorted(poses)
    f = SJ.fit_sim3_poses(np.array([poses[n][0] for n in nm]), np.array([poses[n][1] for n in nm]),
                          np.array([truth[n][0] for n in nm]), np.array([truth[n][1] for n in nm]), 0.5, 10)
    s, R, t, _ = f
    return max(float(np.linalg.norm(s * R @ poses[n][1] + t - truth[n][1])) for n in nm)


def test_fit_sim3_on_a_straight_corridor_recovers_roll():
    """Centers on one line leave the roll about the line free: the camera rotations fix it."""
    names, truth = _walk()
    a = {n: truth[n] for n in names[:20]}
    R = _rot("x", 35) @ _rot("z", 20)
    b = _move(a, 2.5, R, np.array([1.0, -2, 0.5]))
    nm = sorted(a)
    s, R2, t, inl = SJ.fit_sim3_poses(np.array([b[n][0] for n in nm]), np.array([b[n][1] for n in nm]),
                                      np.array([a[n][0] for n in nm]), np.array([a[n][1] for n in nm]))
    assert inl.all() and abs(s - 0.4) < 1e-6 and np.allclose(R2, R.T, atol=1e-6)


def test_scale_break_found_and_a_stop_is_not_one():
    names, truth = _walk()
    run = {n: truth[n] for n in names[:50]}
    C = np.array([run[n][1] for n in names[:50]])
    C[30:] = C[29] + 8.0 * (C[30:] - C[29])                          # mapper went on 8x too large from frame 30
    parts, br = SJ.split_scale(names, {n: (run[n][0], C[k]) for k, n in enumerate(names[:50])})
    assert [len(p) for p in parts] == [30, 20] and br[0]["at"] == 30
    C2 = np.array([run[n][1] for n in names[:50]])
    C2[20:30] = C2[20]                                                # walker stands still for 10 frames
    C2[30:] -= C2[30] - C2[20]
    assert SJ.scale_breaks(names[:50], C2) == []


def test_split_gaps():
    names, truth = _walk()
    pc = {n: truth[n] for n in names[:20] + names[23:40]}          # 3 frames missing
    assert [len(r) for r in SJ.split_gaps(names, pc, 3)] == [37]
    assert [len(r) for r in SJ.split_gaps(names, pc, 2)] == [20, 17]


def test_join_through_shared_images():
    names, truth = _walk()
    a = {n: truth[n] for n in names[:30]}
    b = _move({n: truth[n] for n in names[25:50]}, 0.3, _rot("z", 70) @ _rot("x", 10), np.array([5.0, 1, 2]))
    poses, info = SJ.join_pieces(names, [a, b])
    assert len(poses) == 50 and info["joins"][0]["by"] == "shared images" and _err(poses, truth) < 1e-6


def _models(names, truth, ta, tb, rng):
    """Two COLMAP models (out leg in frame ta, back leg in frame tb) with 3D points on the corridor walls, and far
    matches between them: true ones on a few pairs, and more from a lookalike place 8 m along the corridor."""
    W = np.c_[rng.uniform(0, 10, 400), rng.choice([-1.0, 1.3], 400), rng.uniform(0, 2.5, 400)]
    cams = {1: cm.Camera(1, 1, 640, 480, np.array([500.0, 500, 320, 240]))}

    def model(keys, T):
        s, R, t = T
        pts = {i + 1: cm.Point3D(i + 1, s * R @ W[i] + t, np.zeros(3, np.uint8), 0.5, np.zeros((0, 2), np.uint32))
               for i in range(len(W))}
        ims = {}
        for k, n in enumerate(keys):
            Rw, C = truth[n]
            Rw2, C2 = R @ Rw, s * R @ C + t
            Rcw = Rw2.T
            ims[k + 1] = cm.Image(k + 1, pv.rot2qvec(Rcw), -Rcw @ C2, 1, n,
                                  np.zeros((len(W), 2)), np.arange(1, len(W) + 1))
        return cm.Model(cams, ims, pts)

    out_names, back_names = names[:50], names[56:]
    ma, mb = model(out_names, ta), model(back_names, tb)
    near = lambda x: np.flatnonzero(np.abs(W[:, 0] - x) < 1.5)            # noqa: E731
    shift = {i: int(np.argmin(np.linalg.norm(W - (W[i] + [8.0, 0, 0]), axis=1))) for i in range(len(W))}
    matches = []
    for k in range(0, 50, 7):                                              # true: same wall points
        xa = truth[out_names[k]][1][0]
        j = int(np.argmin([abs(truth[n][1][0] - xa) for n in back_names]))
        ids = near(xa)[:30]
        matches.append((out_names[k], back_names[j], np.c_[ids, ids].astype(np.uint32)))
    for k in range(0, 50, 2):                                              # lookalike: point i <-> point 8 m on
        xa = truth[out_names[k]][1][0]
        if xa > 2.0:
            continue
        ids = near(xa)
        ids = np.array([i for i in ids if np.linalg.norm(W[shift[i]] - W[i] - [8.0, 0, 0]) < 0.05])[:30]
        if len(ids) < 3:
            continue
        for j in range(0, 50, 3):
            matches.append((out_names[k], back_names[j], np.c_[ids, [shift[i] for i in ids]].astype(np.uint32)))
    return ma, mb, matches


def test_join_through_points_rejects_a_lookalike_by_continuity():
    names, truth = _walk()
    rng = np.random.default_rng(0)
    ta = (1.0, np.eye(3), np.zeros(3))
    tb = (0.5, _rot("z", 50), np.array([3.0, 4, 0]))
    ma, mb, matches = _models(names, truth, ta, tb, rng)
    pieces = [{im.name: (im.R.T, im.center) for im in m.images.values()} for m in (ma, mb)]
    poses, info = SJ.join_pieces(names, pieces, models=[ma, mb], matches=matches)
    assert len(poses) == 100 and _err(poses, truth) < 0.05, info["point_hypotheses"]
    hyp = info["point_hypotheses"]
    assert hyp[0]["continuity"]["bad"] and hyp[0]["inliers"] > info["joins"][-1]["inliers"]   # strongest was wrong
    # without matches the two legs stay apart: only the larger one is returned
    p2, i2 = SJ.join_pieces(names, pieces)
    assert len(p2) == 50 and i2["groups_left"] == [50]


def test_bridge_pairs_budget():
    names = [f"f_{k:05d}.jpg" for k in range(200)]
    pairs = SJ.bridge_pairs(names, [names[:100], names[120:], names[100:102]], budget=400)
    assert 0 < len(pairs) <= 400 and all(i < j for i, j in pairs)
    assert all(not (i < 100 and j < 100) for i, j in pairs)               # never inside one part
    # review 12-17: dense pairs where the walk passes from one part to the next, and the budget holds with many parts
    long = [f"f_{k:05d}.jpg" for k in range(2000)]
    two = SJ.bridge_pairs(long, [long[:1000], long[1000:]], 1500)
    near = [q for q in two if q[0] >= 990 and q[1] < 1010]
    assert len(near) >= 25 and len(two) <= 1500
    many = [[f"f_{k:05d}.jpg" for k in range(10 * g, 10 * g + 10)] for g in range(60)]
    allnames = [nm for g in many for nm in g]
    assert len(SJ.bridge_pairs(allnames, many, 1500)) <= 1500


def test_keep_neighbor_pairs(tmp_path):
    """The self pass runs on a copy with neighbor pairs only: far pairs of an earlier run must not reach its mapper."""
    import sqlite3
    from contextlib import closing

    from indoorgs.colmap.pair_verify import MAX_ID
    db = tmp_path / "d.db"
    with closing(sqlite3.connect(str(db))) as c, c:
        c.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
        c.execute("CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER)")
        c.execute("CREATE TABLE matches (pair_id INTEGER, rows INTEGER)")
        c.executemany("INSERT INTO images VALUES (?, ?)", [(i, f"f_{20 - i:03d}.jpg") for i in range(1, 21)])
        pids = [i * MAX_ID + j for i, j in [(1, 2), (1, 5), (1, 15), (3, 20), (10, 12)]]
        for t in ("two_view_geometries", "matches"):
            c.executemany(f"INSERT INTO {t} VALUES (?, 30)", [(p,) for p in pids])  # noqa: S608
    assert SJ.keep_neighbor_pairs(db, 5) == 2
    with closing(sqlite3.connect(str(db))) as c:
        left = sorted(p for (p,) in c.execute("SELECT pair_id FROM two_view_geometries"))
        assert left == sorted(pids[:2] + pids[4:]) and c.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 3


def test_join_handles_strided_pass_and_empty_input():
    """Review 12-17: step length was 0 with every 4th image (gap limit 3); no usable run returned a partial info."""
    names, truth = _walk()
    g = SJ._Group({n: truth[n] for n in names[:48:4]}, None)
    assert abs(g.step({n: k for k, n in enumerate(names)}) - 0.2) < 1e-9
    poses, info = SJ.join_pieces(names, [{names[0]: truth[names[0]]}])
    assert poses == {} and info["group_names"] == [] and info["base_model"] is None


def test_speed_change_is_not_a_scale_break():
    """Review 12-17: 40 slow then 40 fast frames in one correct model. Steps jump 5x but the depth to the seen points
    stays: walking speed, not a wrong scale -> no cut. With depth jumping along (a wrong scale) it is still cut."""
    import numpy as np
    from indoorgs.colmap.self_join import scale_breaks
    st = np.r_[np.full(40, 0.2), np.full(40, 1.0)]
    C = np.c_[np.r_[0, np.cumsum(st)], np.zeros(81), np.zeros(81)]
    names = [f"f{k:03d}" for k in range(81)]
    assert scale_breaks(names, C)                                              # steps alone: a break
    assert scale_breaks(names, C, depth=np.full(81, 3.0)) == []                # same depth: speed change
    assert scale_breaks(names, C, depth=np.r_[np.full(41, 3.0), np.full(40, 15.0)])   # depth x5 too: wrong scale
