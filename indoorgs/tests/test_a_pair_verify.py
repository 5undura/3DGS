"""colmap/pair_verify.py: pair verification (delete false pairs, keep real and sequential pairs), pass-1 reference
poses, direct fit to priors."""
import math
import shutil
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from indoorgs.colmap import model as cm
from indoorgs.colmap import pair_verify as pv

K = np.array([[500.0, 0, 480.0], [0, 500.0, 270.0], [0, 0, 1.0]])
W, H = 960, 540
# camera looks +y (camera x = world x, camera y = world -z, camera z = world y)
R_CW0 = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def Rz(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]])


def Rx(deg):
    t = math.radians(deg)
    return np.array([[1.0, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])


def name(i):
    return f"f_{i:05d}_{i * 10:06d}.jpg"


def project(R_cw, C, X):
    Xc = (X - C) @ R_cw.T
    uv = Xc[:, :2] / Xc[:, 2:3] @ K[:2, :2].T + K[:2, 2]
    ok = (Xc[:, 2] > 0.5) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
    return uv, ok


# ---------------------------------------------------------------- verify_pairs
def _center(i):
    return np.array([0.3 * (i - 1), 0.0, 1.4])


def _make_db(path, rng):
    n = 30
    X = np.column_stack([rng.uniform(-5, 15, 4000), rng.uniform(5, 9, 4000), rng.uniform(0, 2.7, 4000)])
    kps = {i: [] for i in range(1, n + 1)}

    def add(i, uv):
        k0 = len(kps[i])
        kps[i].extend((uv + rng.normal(0, 0.3, uv.shape)).tolist())
        return np.arange(k0, k0 + len(uv))

    def real_pair(i1, cam1, i2, cam2, m=200):
        uv1, ok1 = project(*cam1, X)
        uv2, ok2 = project(*cam2, X)
        sel = np.where(ok1 & ok2)[0][:m]
        assert len(sel) >= 50
        return np.column_stack([add(i1, uv1[sel]), add(i2, uv2[sel])])

    true = {i: (R_CW0, _center(i)) for i in range(1, n + 1)}
    pairs = {
        (1, 20): real_pair(1, true[1], 20, true[20]),                       # real, 5.7 m
        (3, 25): real_pair(3, true[3], 25, true[25]),                       # real, 6.6 m
        # false: matches as if shot 3 m left of image 1 (reference says 6.3 m right) -> wrong direction
        (1, 22): real_pair(1, true[1], 22, (R_CW0, _center(1) + [-3.0, 0, 0])),
        # false: matches like a camera rotated 50° -> wrong rotation
        (2, 24): real_pair(2, true[2], 24, (R_CW0 @ Rz(-50).T, _center(2) + [1.5, 0, 0])),
        (5, 30): real_pair(5, true[5], 30, true[30]),                       # image 30 has no reference pose
    }
    g = rng.uniform([0, 0], [W, H], (40, 2))                                # sequential pair: kept even if bogus
    pairs[(4, 8)] = np.column_stack([add(4, g), add(8, g[::-1])])
    with closing(sqlite3.connect(str(path))) as c, c:
        c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        c.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        c.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER,"
                  " data BLOB, config INTEGER)")
        for i in range(1, n + 1):
            c.execute("INSERT INTO images VALUES (?,?,1)", (i, name(i)))
            a = np.zeros((len(kps[i]), 6), np.float32)
            if kps[i]:
                a[:, :2] = kps[i]
                a[:, 2] = a[:, 5] = 1.0
            c.execute("INSERT INTO keypoints VALUES (?,?,?,?)", (i, len(a), 6, a.tobytes()))
        for (i1, i2), m in pairs.items():
            c.execute("INSERT INTO two_view_geometries VALUES (?,?,?,?,2)",
                      (pv.pair_id(i1, i2), len(m), 2, m.astype(np.uint32).tobytes()))
    ref = pv.Reference({name(i): (R_CW0.T, _center(i)) for i in range(1, n)}, K, np.zeros(4))
    return ref


def _pairs_left(path):
    with closing(sqlite3.connect(str(path))) as c:
        ids = [r[0] for r in c.execute("SELECT pair_id FROM two_view_geometries")]
    return {(p // pv.MAX_ID, p % pv.MAX_ID) for p in ids}


def test_verify_pairs_removes_fake_keeps_true_and_sequential(tmp_path):
    db = tmp_path / "db_verified.db"
    ref = _make_db(db, np.random.default_rng(0))
    st = pv.verify_pairs(db, ref)
    assert _pairs_left(db) == {(1, 20), (3, 25), (4, 8)}
    assert st["pairs"] == 6 and st["dropped"] == 3
    assert (st["kept"], st["kept_sequential"]) == (2, 1)
    assert (st["drop_dir"], st["drop_rot"], st["drop_unknown"], st["drop_no_pose"]) == (1, 1, 1, 0)


def test_verify_pairs_keep_unknown_and_tolerance(tmp_path):
    db = tmp_path / "a.db"
    ref = _make_db(db, np.random.default_rng(1))
    db2 = tmp_path / "b.db"
    shutil.copy2(db, db2)
    st = pv.verify_pairs(db, ref, drop_unknown=False)
    assert (5, 30) in _pairs_left(db) and st["drop_unknown"] == 0
    # widening rotation tolerance to 60° lets the 50° false pair pass the rotation check (may still fail the direction
    # check)
    st2 = pv.verify_pairs(db2, ref, rot_tol_deg=60.0)
    assert st2["drop_rot"] == 0


def test_verify_pairs_unknown_loose_reference_and_route_distance(tmp_path):
    """12-01: pairs without reference pose (image 30) — same check if a loose reference exists, else route distance
    (keep if near, delete if far)."""
    rng = np.random.default_rng(0)
    dbs = [tmp_path / f"{k}.db" for k in "abcd"]
    ref = _make_db(dbs[0], rng)
    for d in dbs[1:]:
        shutil.copy2(dbs[0], d)
    loose = pv.Reference({**ref.poses, name(30): (R_CW0.T, _center(30))}, K, np.zeros(4))
    st = pv.verify_pairs(dbs[0], ref, ref_loose=loose)
    assert (5, 30) in _pairs_left(dbs[0]) and st["kept_loose"] == 1 and st["drop_unknown"] == 0
    bad = pv.Reference({**ref.poses, name(30): (R_CW0.T @ Rz(-60).T, _center(30))}, K, np.zeros(4))
    st = pv.verify_pairs(dbs[1], ref, ref_loose=bad)                   # rotation disagrees with loose reference
    assert (5, 30) not in _pairs_left(dbs[1]) and st["drop_loose"] == 1
    near = {name(i): _center(i) for i in range(1, 31)}
    near[name(30)] = _center(5) + [2.0, 0.5, 0]                         # 2.1 m on the route -> kept
    st = pv.verify_pairs(dbs[2], ref, prior_pos=near, unknown_max_m=3.0)
    assert (5, 30) in _pairs_left(dbs[2]) and st["kept_prior"] == 1 and st["drop_unknown"] == 0
    st = pv.verify_pairs(dbs[3], ref, prior_pos={name(i): _center(i) for i in range(1, 31)}, unknown_max_m=3.0)
    assert (5, 30) not in _pairs_left(dbs[3]) and st["drop_prior_far"] == 1          # actual route distance 7.5 m
    # heading: both walking +x -> kept; if 30 walks the opposite way (-x) (matches look the same way) -> deleted
    for k, (yaw30, keep) in enumerate(((0.0, True), (np.pi, False))):
        d = tmp_path / f"y{k}.db"
        _make_db(d, np.random.default_rng(0))
        yaw = {name(i): 0.0 for i in range(1, 31)}
        yaw[name(30)] = yaw30
        st = pv.verify_pairs(d, ref, prior_pos=near, unknown_max_m=3.0, route_yaw=yaw)
        assert ((5, 30) in _pairs_left(d)) == keep and st["drop_prior_yaw"] == (0 if keep else 1)
    hd = pv.route_headings({"frames": [{"image": name(i), "xyz": [0.1 * i, 0, 1.4]} for i in range(1, 21)]
                            + [{"image": name(i), "xyz": [2.0, 0, 1.4]} for i in range(21, 40)]})
    assert abs(hd[name(5)]) < 1e-9 and name(35) not in hd                             # stops have no heading


# ---------------------------------------------------------------- model building
def _corridor(n=40, yaw_wiggle=20.0, rng=None, x0=0.0, back=True):
    """Camera walking an x-axis corridor (out and back), yaw jittered. Returns (names, R_cw list, centers)."""
    rng = rng or np.random.default_rng(0)
    Rs, Cs = [], []
    for k in range(n):
        half = back and k >= n // 2
        x = x0 + (k if not half else n - 1 - k) * 0.25
        yaw = (180.0 if half else 0.0) - 90.0 + rng.uniform(-yaw_wiggle, yaw_wiggle)   # looks along heading (±x)
        R_wc = Rz(yaw) @ R_CW0.T
        Rs.append(R_wc.T)
        Cs.append(np.array([x, rng.uniform(-0.3, 0.3), 1.4 + rng.uniform(-0.05, 0.05)]))
    return Rs, np.array(Cs)


def _model(Rs, Cs, names, rng, n_pts=50):
    cams = {1: cm.Camera(1, 4, W, H, np.array([500.0, 500.0, 480.0, 270.0, 0.01, -0.002, 0, 0]))}
    images, frames = {}, []
    for k, (R, C, nm) in enumerate(zip(Rs, Cs, names)):
        q, t = pv.rot2qvec(R), -R @ C
        images[k + 1] = cm.Image(k + 1, q, t, 1, nm, np.zeros((0, 2)), np.zeros(0, np.int64))
        frames.append(cm.Frame(k + 1, 1, tuple(map(float, (*q, *t))), [(0, 1, k + 1)]))
    pts = {i + 1: cm.Point3D(i + 1, rng.uniform([-1, -1.2, 0], [12, 1.2, 2.7]), np.array([1, 2, 3], np.uint8), 0.5,
                             np.array([[1, 0], [2, 0]], np.uint32)) for i in range(n_pts)}
    return cm.Model(cams, images, pts, frames, b"rig")


def _priors(names, Cs):
    return {"version": 1, "coordinate_system": "CARTESIAN",
            "frames": [{"image": n, "xyz": c.tolist(), "sigma": [0.5, 0.5, 0.3]} for n, c in zip(names, Cs)]}


# ---------------------------------------------------------------- align_model_to_priors
def test_align_model_to_priors_recovers_similarity_with_roll(tmp_path):
    rng = np.random.default_rng(3)
    Rs, Cs = _corridor(rng=rng)
    names = [name(i + 1) for i in range(len(Cs))]
    truth = _model(Rs, Cs, names, rng)
    # like COLMAP's placement: 35° tilt about the corridor axis (x) + yaw 70° + scale 0.37 + shift
    s0, A0, b0 = 0.37, Rz(70) @ Rx(35), np.array([4.0, -2.0, 7.0])
    dist = pv.transform_model(truth, s0, A0, b0)
    im = dist.images[5]
    assert np.allclose(im.center, s0 * A0 @ Cs[4] + b0)                       # check the transform formula itself
    assert np.allclose(cm.qvec2rot(dist.frames[4].pose[:4]), im.R)            # frames.bin pose too

    new, st = pv.align_model_to_priors(dist, _priors(names, Cs))
    for k, im in new.images.items():
        assert np.allclose(im.center, Cs[k - 1], atol=1e-6)
        assert np.allclose(im.R, Rs[k - 1], atol=1e-6)
        fr = new.frames[k - 1]
        assert np.allclose(fr.pose[:4], im.q) and np.allclose(fr.pose[4:], im.t)
    for pid, p in new.points.items():
        assert np.allclose(p.xyz, truth.points[pid].xyz, atol=1e-6)
    assert st["scale"] == pytest.approx(1 / s0, rel=1e-6)
    assert st["leveled_deg"] == pytest.approx(35.0, abs=1e-3)
    assert st["far_1m"] == 0 and st["resid_median_m"] < 1e-6
    # same after write and re-read (undistort input)
    cm.write_model(new, tmp_path / "a" / "0")
    back = cm.read_model(tmp_path / "a" / "0")
    assert np.allclose(back.images[3].center, Cs[2], atol=1e-6)


def test_align_without_level_keeps_roll():
    """Without leveling, position priors alone cannot resolve tilt about the corridor axis (RESULTS 7)."""
    rng = np.random.default_rng(4)
    Rs, Cs = _corridor(rng=rng)
    names = [name(i + 1) for i in range(len(Cs))]
    dist = pv.transform_model(_model(Rs, Cs, names, rng), 1.0, Rx(30), np.zeros(3))
    new, st = pv.align_model_to_priors(dist, _priors(names, Cs), level=False)
    up = np.array([new.images[k].R.T @ [0, -1.0, 0] for k in new.images])   # camera up axis (world)
    assert np.degrees(np.arccos(np.clip(up[:, 2], -1, 1))).mean() > 20


def test_align_needs_three_priors():
    rng = np.random.default_rng(5)
    Rs, Cs = _corridor(n=10, rng=rng)
    names = [name(i + 1) for i in range(10)]
    with pytest.raises(ValueError):
        pv.align_model_to_priors(_model(Rs, Cs, names, rng), _priors(names[:2], Cs[:2]))


# ---------------------------------------------------------------- load_reference
def test_load_reference_levels_fragments_and_drops_far(tmp_path):
    rng = np.random.default_rng(6)
    Rs, Cs = _corridor(n=60, back=False, rng=rng)
    names = [name(i + 1) for i in range(60)]
    pri = _priors(names, Cs)
    sp = tmp_path / "sparse_pass1"
    # two pieces (different tilt, scale, coords; one flipped) + a small piece
    Cbad = Cs.copy()
    Cbad[10] += [0, 3.0, 0]                                           # image misplaced in pass 1
    m0 = pv.transform_model(_model(Rs[:35], Cbad[:35], names[:35], rng), 2.0, Rz(30) @ Rx(20), np.array([1, 2, 3.0]))
    m1 = pv.transform_model(_model(Rs[30:], Cs[30:], names[30:], rng), 0.5, Rx(170), np.array([-5, 0, 1.0]))
    m2 = _model(Rs[:5], Cs[:5], names[:5], rng)
    cm.write_model(m0, sp / "0")
    cm.write_model(m1, sp / "1")
    cm.write_model(m2, sp / "2")
    ref = pv.load_reference(sp, pri)
    assert ref.info["models"] == [35, 30]                            # pieces under 10 images are unused
    assert ref.info["far_dropped"] == 1 and names[10] not in ref.poses
    assert len(ref.poses) == 59
    for k, nm in enumerate(names):
        if nm in ref.poses:
            R, C = ref.poses[nm]
            assert np.linalg.norm(C - Cs[k]) < 0.15, nm
            assert np.allclose(R, Rs[k].T, atol=0.02), nm
    assert ref.K[0, 0] == 500.0 and ref.dist[0] == pytest.approx(0.01)


# ---------------------------------------------------------------- route with constant yaw (walking one way only)
def _straight_walk(rng, n=200, roll_noise=1.0, pitch=-10.0):
    """Walk straight along x with yaw jitter of only ±1°, gimbal level error roll_noise°. Returns (R_wc (N,3,3),
    centers)."""
    R = np.array([Rz(-90 + rng.uniform(-1, 1)) @ R_CW0.T @ Rx(rng.normal(pitch, 3)) @ Rz(rng.normal(0, roll_noise))
                  for _ in range(n)])
    C = np.column_stack([np.arange(n) * 0.1, rng.uniform(-0.3, 0.3, n), 1.4 + rng.uniform(-0.05, 0.05, n)])
    return R, C


def test_level_straight_walk_uses_path_not_noise():
    """With yaw nearly constant, right axes alone leave up undetermined (pose noise set it, tens of degrees
    off) -> direction in which the route is level."""
    A = Rz(40) @ Rx(35)
    for seed in range(10):
        R, C = _straight_walk(np.random.default_rng(seed))
        Rm, Cm = np.einsum("ij,njk->nik", A, R), C @ A.T
        g, how = pv.up_direction(Rm, Cm)
        assert how == "path_level"
        up = pv.level_rotation(Rm, Cm) @ A @ [0, 0, 1.0]
        assert math.degrees(math.acos(min(1.0, up[2]))) < 1.0, seed
        # without centers: mean camera up axis, off only by the camera pitch (10°)
        g2, how2 = pv.up_direction(Rm)
        assert how2 == "camera_up" and math.degrees(math.acos(min(1.0, g2 @ A[:, 2]))) < 15.0


def test_align_straight_walk_model():
    rng = np.random.default_rng(11)
    R, C = _straight_walk(rng, n=60)
    names = [name(i + 1) for i in range(60)]
    truth = _model([r.T for r in R], C, names, rng)
    dist = pv.transform_model(truth, 0.5, Rz(20) @ Rx(140), np.array([1.0, 2.0, 3.0]))    # placed flipped
    new, st = pv.align_model_to_priors(dist, _priors(names, C))
    assert st["level_method"] == "path_level"
    err = [np.linalg.norm(new.images[k + 1].center - C[k]) for k in range(60)]
    assert max(err) < 0.1 and st["far_1m"] == 0


def test_level_method_normal_walk_is_right_axes():
    rng = np.random.default_rng(12)
    Rs, Cs = _corridor(rng=rng)
    assert pv.up_direction(np.array([r.T for r in Rs]), Cs)[1] == "right_axes"


# ---------------------------------------------------------------- pass 1 on every Nth image (pass1_stride):
# interpolation
def test_slerp_pose_midpoint_and_ends():
    Ra, Rb = Rz(10) @ R_CW0.T, Rz(50) @ R_CW0.T
    Ca, Cb = np.array([0.0, 0, 1.4]), np.array([2.0, 1.0, 1.4])
    R0, C0 = pv.slerp_pose(Ra, Ca, Rb, Cb, 0.0)
    R1, C1 = pv.slerp_pose(Ra, Ca, Rb, Cb, 1.0)
    Rm, Cm = pv.slerp_pose(Ra, Ca, Rb, Cb, 0.25)
    assert np.allclose(R0, Ra) and np.allclose(R1, Rb, atol=1e-9) and np.allclose(C0, Ca) and np.allclose(C1, Cb)
    assert np.allclose(Rm, Rz(20) @ R_CW0.T, atol=1e-9)           # rotation 1/4 by angle (= geodesic)
    assert np.allclose(Cm, [0.5, 0.25, 1.4])


def test_interpolate_gaps_limit_and_skip():
    order = [name(i) for i in range(1, 21)]
    pose = {n: (Rz(4.0 * k) @ R_CW0.T, np.array([0.25 * k, 0, 1.4])) for k, n in enumerate(order)}
    # every 4th + 0,4,8 / 16 (12 missing -> 8~16 gap 8) / 19
    have = {order[k]: pose[order[k]] for k in (0, 4, 8, 16, 19)}
    got = pv.interpolate_gaps(have, order, max_gap=8, skip={order[2]})
    assert order[2] not in got                                        # skip is not created
    for k in (1, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18):
        R, C = got[order[k]]
        assert np.allclose(C, pose[order[k]][1], atol=1e-9), k
        assert np.allclose(R, pose[order[k]][0], atol=1e-9), k
    assert len(got) == 14
    got7 = pv.interpolate_gaps(have, order, max_gap=7)                # gap 8 not filled
    assert all(order[k] not in got7 for k in range(9, 16)) and order[1] in got7 and order[17] in got7


def test_load_reference_interpolates_within_model_only(tmp_path):
    """Two pieces of a pass-1 model run on every 3rd image: gaps within a piece are interpolated, not across pieces
    (different models), gap limit."""
    rng = np.random.default_rng(11)
    Rs, Cs = _corridor(n=90, back=False, yaw_wiggle=5.0, rng=rng)
    names = [name(i + 1) for i in range(90)]
    pri = _priors(names, Cs)
    sp = tmp_path / "sparse_pass1"
    a = [k for k in range(0, 30, 3)]                                   # 0..27
    b = [k for k in range(33, 90, 3) if k not in (60, 63)]             # 33..87, 60 and 63 missing (57~66 gap 9 > 6)
    cm.write_model(pv.transform_model(_model([Rs[k] for k in a], Cs[a], [names[k] for k in a], rng),
                                      1.7, Rz(40) @ Rx(25), np.array([3, -1, 2.0])), sp / "0")
    cm.write_model(pv.transform_model(_model([Rs[k] for k in b], Cs[b], [names[k] for k in b], rng),
                                      0.6, Rx(160), np.array([-2, 0, 5.0])), sp / "1")
    plain = pv.load_reference(sp, pri)
    assert len(plain.poses) == len(a) + len(b) and plain.info["interpolated"] == 0
    ref = pv.load_reference(sp, pri, order=names, interp_max_gap=6)
    missing = set(range(28, 33)) | set(range(58, 66)) | {88, 89}       # between pieces, gap 9, past the end
    assert set(ref.poses) == {names[k] for k in range(90) if k not in missing}
    assert ref.info["interpolated"] == len(ref.poses) - len(a) - len(b)
    direct = {names[k] for k in a + b}
    for k in range(90):
        if names[k] in ref.poses:
            R, C = ref.poses[names[k]]
            # truth sways ±0.3 m sideways and ±5° yaw -> interpolated ones may differ that much (heading x is exact)
            tol_c, tol_r = (0.15, 1.0) if names[k] in direct else (0.65, 10.5)
            assert abs(C[0] - Cs[k][0]) < 0.05 and np.linalg.norm(C - Cs[k]) < tol_c, k
            assert pv._rot_deg(R @ Rs[k]) < tol_r, k


def test_load_reference_interpolated_far_from_prior_dropped(tmp_path):
    rng = np.random.default_rng(12)
    Rs, Cs = _corridor(n=30, back=False, yaw_wiggle=2.0, rng=rng)
    names = [name(i + 1) for i in range(30)]
    P = Cs.copy()
    P[4] += [0, 2.5, 0]                                               # this image's prior is 2.5 m off
    keep = list(range(0, 30, 3))
    cm.write_model(_model([Rs[k] for k in keep], Cs[keep], [names[k] for k in keep], rng), tmp_path / "sp" / "0")
    ref = pv.load_reference(tmp_path / "sp", _priors(names, P), order=names, interp_max_gap=6)
    assert names[4] not in ref.poses and ref.info["interp_far_dropped"] == 1
    assert ref.info["interpolated"] == 30 - len(keep) - 1 - 2          # ends (28, 29) have no later neighbor
