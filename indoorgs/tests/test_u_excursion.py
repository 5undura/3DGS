"""Out-and-back pose sections (colmap/excursion.py): fixing external poses + diagnose (12-04, corridor 1 external
#612~618)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from a_fixtures import make_project
from indoorgs.colmap import anchored as A
from indoorgs.colmap import excursion as xc
from indoorgs.colmap import model as cm
from indoorgs.colmap.pair_verify import rot2qvec

from test_r_external import _ext_setup, loop_traj, names_for


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def corridor(n=240, seed=0):
    """Mimics corridor 1: walk, stop (cm jitter), turn 90°, fast 180° turn in place, slow look-around. (names, R_wc,
    C)."""
    rng = np.random.default_rng(seed)
    R, C = [], []
    pos, yaw = np.array([0.0, 0.0, 1.4]), 0.0
    for k in range(n):
        if 40 <= k < 60:                      # stop (3 mm jitter)
            v, dyaw = 0.0, 0.0
        elif 80 <= k < 86:                    # 90° turn while walking (15°/image)
            v, dyaw = 0.03, 15.0
        elif 120 <= k < 126:                  # fast 180° turn in place (30°/image)
            v, dyaw = 0.0, 30.0
        elif 160 <= k < 180:                  # slow look-around (±25°)
            v, dyaw = 0.01, 25.0 * math.cos((k - 160) / 20 * 2 * math.pi) * (2 * math.pi / 20)
        else:
            v, dyaw = 0.04, 0.0
        yaw += dyaw
        pos = pos + v * np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
        R.append(_rz(yaw) @ A.yaw_pitch_to_R(0.0))
        C.append(pos + rng.normal(0, 0.003, 3))
    return names_for(n), np.array(R), np.array(C)


def inject_excursion(R, C, a, b, dm=1.4, yaw=40.0):
    R, C = R.copy(), C.copy()
    for k in range(a, b + 1):
        R[k] = _rz(yaw) @ R[k]
        C[k] = C[k] + np.array([dm / math.sqrt(2), dm / math.sqrt(2), 0.0])
    return R, C


def rotate_block(R, C, a, n, yaw=90.0):
    R, C = R.copy(), C.copy()
    piv = C[a].copy()
    for k in range(a, a + n):
        R[k] = _rz(yaw) @ R[k]
        C[k] = piv + _rz(yaw) @ (C[k] - piv)
    return R, C


# ---------------------------------------------------------------- 1. finding
def test_no_false_positive_on_normal_motion():
    for seed in range(3):
        nm, R, C = corridor(seed=seed)
        r = xc.find_excursions(nm, R, C)
        assert r["short"] == [] and r["long"] == [], r
    R, C = loop_traj(120, laps=2)
    r = xc.find_excursions(names_for(120), R, C)
    assert r["short"] == [] and r["long"] == []


def test_finds_five_frame_excursion_and_rotated_block():
    nm, R, C = corridor()
    R1, C1 = inject_excursion(R, C, 100, 104)               # neighbors within cm, 5 images off 1.4 m / 40°
    R1, C1 = rotate_block(R1, C1, 190, 24)                  # 10% rotated 90° (corridor 2)
    r = xc.find_excursions(nm, R1, C1)
    assert len(r["short"]) == 1 and len(r["long"]) == 1
    s, lg = r["short"][0], r["long"][0]
    assert s["images"] == nm[100:105] and s["kind"] == "both" and s["enter_ratio"] > 6 and s["leave_ratio"] > 6
    assert lg["images"] == nm[190:214] and lg["kind"] in ("rot", "both") and lg["enter_deg"] == pytest.approx(90, abs=3)
    # short rotation-only section (position correct)
    R2 = R.copy()
    for k in range(30, 33):
        R2[k] = _rz(40.0) @ R2[k]
    r = xc.find_excursions(nm, R2, C)
    assert [x["images"] for x in r["short"]] == [nm[30:33]] and r["short"][0]["kind"] == "rot"


def test_unordered_input_and_frame_gaps():
    nm, R, C = corridor()
    R1, C1 = inject_excursion(R, C, 100, 104)
    keep = [k for k in range(len(nm)) if k % 7 != 3]                    # unregistered images (index gap 2)
    perm = np.random.default_rng(1).permutation(keep)
    r = xc.find_excursions([nm[k] for k in perm], R1[perm], C1[perm])
    assert len(r["short"]) == 1 and set(r["short"][0]["images"]) == {nm[k] for k in range(100, 105) if k in keep}


# ---------------------------------------------------------------- 2. fixing external poses
def test_clean_external_interpolates_short_and_long_only_warns_without_db():
    nm, R, C = corridor()
    R1, C1 = rotate_block(*inject_excursion(R, C, 100, 104), 190, 24)
    E = {n: (R1[k], C1[k]) for k, n in enumerate(nm)}
    # no DB: short interpolated from trajectory alone, long warn only (12-04 round 2)
    E2, unc, st = xc.clean_external(E, nm)
    assert st["short"] == 1 and st["long"] == 1 and st["interpolated"] == 5 and st["uncertain"] == 0
    assert unc == set() and st["long_warn"] == 1 and st["long_mode"] == "db"
    for k in range(100, 105):
        assert np.linalg.norm(E2[nm[k]][1] - C[k]) < 0.05
        assert xc.rot_err_deg(E2[nm[k]][0], R[k]) < 2.0
    assert all(E2[n] is E[n] for n in nm if n not in set(nm[100:105]))
    assert {s["action"] for s in st["segments"]} == {"interpolated", "warn"}
    E3, unc3, st3 = xc.clean_external(E, nm, long_mode="always")             # round-1 behavior (experimental)
    assert unc3 == set(nm[190:214]) and st3["uncertain"] == 24
    # clean poses unchanged
    E0 = {n: (R[k], C[k]) for k, n in enumerate(nm)}
    E4, unc4, st4 = xc.clean_external(E0, nm)
    assert unc4 == set() and st4["interpolated"] == 0 and all(E4[n] is E0[n] for n in nm)


def _dbd(nm, R, C, f=500.0, n_pts=60, seq=3, seed=0):
    """anchored.DbData with matches for sequential pairs (index gap <= seq) (projected with ground-truth poses)."""
    rng = np.random.default_rng(seed)
    K = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1.0]])
    kp, geoms = {k + 1: [] for k in range(len(nm))}, {}
    cnt = {k + 1: 0 for k in range(len(nm))}
    for i in range(len(nm)):
        for j in range(i + 1, min(len(nm), i + seq + 1)):
            X = C[i] + np.c_[rng.uniform(-1.5, 1.5, (n_pts, 2)), rng.uniform(2, 5, n_pts)] @ R[i].T
            xs, ok = [], np.ones(n_pts, bool)
            for k in (i, j):
                Xc = (X - C[k]) @ R[k]
                ok &= Xc[:, 2] > 0.5
                uv = (Xc[:, :2] / np.maximum(Xc[:, 2:], 1e-6)) * f + K[:2, 2]
                # only points visible in both images
                ok &= (np.abs(uv[:, 0] - 320) < 320) & (np.abs(uv[:, 1] - 240) < 240)
                xs.append(uv)
            k_ = int(ok.sum())
            if k_ < 30:
                continue
            xs = [x[ok] for x in xs]
            m = np.c_[np.arange(cnt[i + 1], cnt[i + 1] + k_), np.arange(cnt[j + 1], cnt[j + 1] + k_)]
            kp[i + 1].append(xs[0])
            kp[j + 1].append(xs[1])
            cnt[i + 1] += k_
            cnt[j + 1] += k_
            geoms[(i + 1, j + 1)] = {"m": m.astype(np.uint32), "config": 2, "F": None}
    kp = {k: np.concatenate(v) for k, v in kp.items() if v}
    return A.DbData({k + 1: n for k, n in enumerate(nm)}, (1, 1, 640, 480, np.array([f, f, 320, 240])),
                    {k + 1: 1 for k in range(len(nm))}, kp, geoms), K


def test_db_rotation_check_finds_wrong_rotation_steps_not_fast_turns():
    nm, R, C = corridor(n=150)
    dbd, K = _dbd(nm, R, C)
    good = xc.db_rotation_check(dbd, nm, {n: R[k] for k, n in enumerate(nm)}, K, np.zeros(4))
    # fast turns (30°/image) not flagged either
    assert good["pairs"] > 300 and good["bad"] == 0 and good["steps"] == set()
    # external poses 30° off at #60~#69 (per-step rotation blurred small: invisible from the trajectory alone)
    Rb = R.copy()
    for k in range(60, 70):
        Rb[k] = _rz(30.0) @ Rb[k]
    bad = xc.db_rotation_check(dbd, nm, {n: Rb[k] for k, n in enumerate(nm)}, K, np.zeros(4))
    assert bad["steps"] == {(nm[59], nm[60]), (nm[69], nm[70])}
    r = xc.find_excursions(nm, Rb, C, extra_rot=bad["steps"])
    assert [s["images"] for s in r["short"]] == [nm[60:70]]


def _err(nm, Rtrue, Ctrue, Rext, Cext, seed=0, **kw):
    dbd, K = _dbd(nm, Rtrue, Ctrue, seed=seed, **kw)
    return xc.db_pair_errors(dbd, nm, {n: Rext[k] for k, n in enumerate(nm)}, K, np.zeros(4),
                             C={n: Cext[k] for k, n in enumerate(nm)})


def test_clean_external_db_confirms_short_and_strong_long():
    nm, R, C = corridor()
    R1, C1 = rotate_block(*inject_excursion(R, C, 100, 104), 190, 24)
    # matches = ground truth -> external jump disagrees with images
    err = _err(nm, R, C, R1, C1)
    E = {n: (R1[k], C1[k]) for k, n in enumerate(nm)}
    E2, unc, st = xc.clean_external(E, nm, db_err=err)
    sg = {s["first"]: s for s in st["segments"]}
    assert sg[nm[100]]["db"] == "confirmed" and sg[nm[100]]["action"] == "interpolated"
    assert sg[nm[190]]["db_strong"] and sg[nm[190]]["action"] == "uncertain" and unc == set(nm[190:214])
    assert st["interpolated"] == 5
    sm = xc.db_bad_summary(err)
    assert sm["pairs"] > 500 and 0 < sm["bad"] < 40


def test_clean_external_db_keeps_real_glance_and_real_block():
    """Real motion (quick head turn and back / trajectory that looks like a block rotation) moves the matches too, so it
    is not fixed."""
    nm, R, C = corridor()
    Rg = R.copy()
    for k in range(30, 34):                               # turn head 35°, look for 4 images, turn back (real)
        Rg[k] = _rz(35.0) @ Rg[k]
    Rg, Cg = rotate_block(Rg, C, 190, 24)                 # external poses = images (DB follows the same trajectory)
    r = xc.find_excursions(nm, Rg, Cg)
    assert [x["images"] for x in r["short"]] == [nm[30:34]] and len(r["long"]) == 1      # flagged from trajectory alone
    err = _err(nm, Rg, Cg, Rg, Cg, f=300.0, n_pts=200)     # wide field of view (Osmo-like)
    E = {n: (Rg[k], Cg[k]) for k, n in enumerate(nm)}
    E2, unc, st = xc.clean_external(E, nm, db_err=err)
    assert st["interpolated"] == 0 and unc == set() and st["kept_rot"] == 1 and st["long_warn"] == 1
    assert all(E2[n] is E[n] for n in nm)
    sg = {s["first"]: s for s in st["segments"]}
    assert sg[nm[30]]["db"] == "contradicted"
    # real 90° turn has no overlap, undecidable -> warn only
    assert sg[nm[190]]["db"] == "unknown" and not sg[nm[190]]["db_strong"]
    # even without DB, rotation-only sections are not fixed (corridor 2 head turns)
    _, unc2, st2 = xc.clean_external(E, nm)
    assert st2["interpolated"] == 0 and unc2 == set() and st2["kept_rot"] == 1


def _head_turns(n=240, seed=0):
    """Mimics corridor 2: walking (4 cm/image) with quick head turns — turn 30~50° over 2 images, look for 3~6 images,
    turn back. Gimbal center sways 3 cm while turning."""
    rng = np.random.default_rng(seed)
    R, C, yaw, pos = [], [], 0.0, np.array([0.0, 0.0, 1.4])
    turns = {40: (35.0, 4), 90: (-50.0, 6), 150: (30.0, 3), 200: (45.0, 5)}
    off, left = 0.0, 0
    for k in range(n):
        if k in turns:
            amp, hold = turns[k]
            left = 2 + hold + 2
        if left:
            t = (2 + turns[max(x for x in turns if x <= k)][1] + 2) - left
            amp, hold = turns[max(x for x in turns if x <= k)]
            off = amp * min(1.0, (t + 1) / 2, max(0.0, (2 + hold + 2 - t - 1) / 2))
            left -= 1
        else:
            off = 0.0
        pos = pos + 0.04 * np.array([1.0, 0, 0])
        R.append(_rz(yaw + off) @ A.yaw_pitch_to_R(0.0))
        C.append(pos + rng.normal(0, 0.003, 3) + 0.03 * np.array([0, math.sin(math.radians(off)), 0]))
    return names_for(n), np.array(R), np.array(C)


def test_fast_head_turns_not_interpolated_and_not_excluded(tmp_path):
    """Corridor 2 real case: interpolating head turns (rotation-only 30~50° in and out) gave 25~46°
    error -> rotation-only sections are neither fixed nor dropped."""
    from indoorgs.stages.diagnose import diagnose_model, find_excursion_images
    nm, R, C = _head_turns()
    r = xc.find_excursions(nm, R, C)
    assert len(r["short"]) >= 3 and {s["kind"] for s in r["short"]} == {"rot"}        # flagged from trajectory alone
    E = {n: (R[k], C[k]) for k, n in enumerate(nm)}
    for err in (None, _err(nm, R, C, R, C, f=300.0, n_pts=200)):
        E2, unc, st = xc.clean_external(E, nm, db_err=err)
        assert st["interpolated"] == 0 and unc == set() and all(E2[n] is E[n] for n in nm)
    m = _model(nm, R, C)
    ims = list(m.images.values())
    assert find_excursion_images([i.name for i in ims], [i.R for i in ims], np.array([i.center for i in ims])) == set()
    d = diagnose_model(m)
    assert {s["kind"] for s in d["excursions"]["short"]} == {"rot"}      # still recorded (diagnose warns only)


def _bump(n, a, D=1.3, yaw=35.0):
    """9 images from a: shifted sideways by D and yaw by 0.3, 0.65, 1 x5, 0.65, 0.3 (per step too small for the jump
    check)."""
    prof = [0.3, 0.65, 1, 1, 1, 1, 1, 0.65, 0.3]
    return {a + k: (w * D, w * yaw) for k, w in enumerate(prof)}


def test_drift_guard_flags_drifted_block_not_clean_or_lingbot_drift():
    nm, R, C = corridor()
    rng = np.random.default_rng(3)
    # external poses = ground truth in other coords (scale 0.4, yaw 50°, shift) + jitter + slow drift
    drift = np.cumsum(rng.normal(0, 0.01, (len(nm), 3)), 0)
    A_ = _rz(50.0)
    ext = {n: (A_ @ xc_rot(rng, 0.5) @ R[k], 0.4 * A_ @ (C[k] + rng.normal(0, 0.02, 3) + drift[k]) + np.array([3, -1, 0.5]))
           for k, n in enumerate(nm)}
    model = {n: (R[k], C[k]) for k, n in enumerate(nm)}
    g = xc.drift_guard(model, ext)
    assert g["flagged"] == [] and g["dev_pos"]["p95"] < 0.15 and g["far_abs"] == 0
    # #140~#148 drift during finishing (too small for the jump check at the synthetic scene's 0.18 m step, run_fix.py
    # --drift)
    Rm, Cm = R.copy(), C.copy()
    for k, (dm, yw) in _bump(len(nm), 140).items():
        Rm[k] = _rz(yw) @ Rm[k]
        Cm[k] = Cm[k] + np.array([0.0, dm, 0.0])
    model2 = {n: (Rm[k], Cm[k]) for k, n in enumerate(nm)}
    g2 = xc.drift_guard(model2, ext)
    assert g2["flagged"] == nm[140:149]
    # prediction (external pose + neighbor difference) near ground truth
    for k in range(140, 149):
        p = g2["pred"][nm[k]]
        assert np.linalg.norm(p["C"] - C[k]) < 0.15 and xc.rot_err_deg(p["R"], R[k]) < 3.0
    # untrusted images (interpolated / uncertain) are not checked
    g3 = xc.drift_guard(model2, ext, trusted=set(nm) - set(nm[140:149]))
    assert g3["flagged"] == []


def xc_rot(rng, deg):
    import cv2
    w = rng.normal(0, math.radians(deg), 3)
    return cv2.Rodrigues(w)[0]


# ---------------------------------------------------------------- 3. diagnose
def _model(nm, R, C):
    cam = cm.Camera(1, 1, 64, 48, np.array([50.0, 50.0, 32.0, 24.0]))
    ims = {}
    for k, (r, c, n) in enumerate(zip(R, C, nm)):
        Rcw = r.T
        ims[k + 1] = cm.Image(k + 1, rot2qvec(Rcw), -Rcw @ c, 1, n, np.array([[1.0, 2.0]]), np.array([-1], np.int64))
    return cm.Model({1: cam}, ims, {})


def test_diagnose_catches_excursion_old_teleport_check_misses(tmp_path):
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.diagnose import Diagnose, find_rotation_jumps, find_teleports
    nm, R, C = corridor(n=120)
    # uneven source frame number spacing (pick_best: skips over 1 s at blurry spots) -> the entering step spans 30
    # frames
    nm = [f"f_{k + 1:05d}_{(k * 6 + (24 if k >= 60 else 0) + (24 if k >= 66 else 0)):06d}.jpg" for k in range(120)]
    R1, C1 = inject_excursion(R, C, 60, 65, dm=1.3, yaw=40.0)
    m = _model(nm, R1, C1)
    ims = list(m.images.values())
    old_t = find_teleports([i.name for i in ims], np.array([i.center for i in ims]))
    old_r = find_rotation_jumps([i.name for i in ims], [i.R for i in ims])
    old = {x["from"] for x in old_t} | {x["to"] for x in old_t} | {x["image"] for x in old_r["spikes"]}
    for t in old_r["jumps"]:
        old |= {t["from"], t["to"]}
    assert not set(nm[60:66]) <= old                       # old checks alone cannot drop all 6 images
    root = make_project(tmp_path / "p", n_frames=120)
    p = Project(root)
    sec, paths = p.sections()[0]
    for f in paths.frames.glob("*.jpg"):
        f.unlink()
    for n in nm:
        (paths.frames / n).write_bytes(b"x")
    cm.write_model(m, paths.data_model)
    (paths.data / "images").mkdir()
    paths.colmap.mkdir(parents=True, exist_ok=True)
    (paths.colmap / "register.json").write_text(json.dumps({"version": 1, "mapper": "mapper"}))
    logs = []
    res = Diagnose().run(StageContext(p, sec, paths, logs.append))
    assert res.ok, res.message
    d = json.loads(paths.diagnose.read_text(encoding="utf-8"))
    assert set(nm[60:66]) <= set(d["excluded"]) and d["excluded_by"]["excursions"] == 6
    assert d["excursions"]["images"] == nm[60:66] and d["excursions"]["short"][0]["n"] == 6
    assert "excursions 1" in res.message
    # correct images are not dropped (unlike the old teleport check, which dropped both neighbors)
    assert nm[59] not in d["excursions"]["images"] and nm[66] not in d["excursions"]["images"]


def test_diagnose_normal_turns_no_excursion(tmp_path):
    from indoorgs.stages.diagnose import diagnose_model
    for seed in range(3):
        nm, R, C = corridor(seed=seed)
        r = diagnose_model(_model(nm, R, C))
        assert r["excursions"]["short"] == [] and r["excursions"]["long"] == []


def test_recover_suspects_include_excursion():
    from indoorgs.colmap import recover as rcv
    from indoorgs.stages.diagnose import find_excursion_images
    nm, R, C = corridor(n=120)
    R1, C1 = inject_excursion(R, C, 60, 64)
    m = _model(nm, R1, C1)
    ims = list(m.images.values())
    sus = find_excursion_images([i.name for i in ims], [i.R for i in ims], np.array([i.center for i in ims]))
    assert sus == set(nm[60:65])
    bad, ok, unk = rcv.split_suspects(m, nm, sus, 12, 3, 0.3, 10.0)
    # 1.4 m off the prediction from good neighbors -> re-attach targets
    assert bad == set(nm[60:65]) and not ok and not unk


# ---------------------------------------------------------------- 4. register.mode external
def _excursion_mutate(R, C):
    R, C = R.copy(), C.copy()
    for k in range(10, 15):
        R[k] = _rz(40.0) @ R[k]
        C[k] = C[k] + np.array([1.0, 1.0, 0.0])
    return R, C


def test_register_external_cleans_excursion_before_init(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch, mutate=_excursion_mutate,
                                                          yaml=", external_clean: true")
    from indoorgs.stages.register import Register
    r = Register().run(ctx)
    assert r.ok, (r.message, logs)
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    ex = info["external"]
    assert ex["cleaned"]["short"] == 1 and ex["cleaned"]["interpolated"] == 5 and ex["cleaned"]["where"] == "#11~#15"
    assert ex["uncertain"]["images"] == 0
    assert ex["cleaned"]["segments"][0]["action"] == "interpolated"
    init = cm.read_model(col / "external" / "init")
    Cs = np.array([im.center for im in sorted(init.images.values(), key=lambda i: i.name)])
    np.testing.assert_allclose(Cs[:, 0], 0.1 * np.arange(30), atol=1e-3)          # the 5 images return onto the line
    np.testing.assert_allclose(Cs[:, 1], 0.0, atol=1e-3)
    # interpolated images excluded from the pair-cleanup reference (their pairs kept)
    assert len(vp[0][1].poses) == 25
    # with interpolated / uncertain images, image_registrator attaches them before BA
    nm_ = fake.names()
    assert nm_.index("image_registrator") < nm_.index("bundle_adjuster") and nm_.count("image_registrator") == 2
    assert (col / "external" / "pre_registered").is_dir()
    assert any("external pose fixes" in m and "#11~#15" in m for m in logs)
    assert info["external_settings"]["external_clean"] is True


def test_register_external_long_block_uncertain_and_clean_off(tmp_path, monkeypatch):
    def block(R, C):
        R, C = R.copy(), C.copy()
        piv = C[12].copy()
        for k in range(12, 20):
            R[k] = _rz(90.0) @ R[k]
            C[k] = piv + _rz(90.0) @ (C[k] - piv)
        return R, C
    from indoorgs.stages.register import Register
    orig = xc.clean_external
    monkeypatch.setattr(xc, "clean_external", lambda E, order, max_short=4, **kw: orig(E, order, max_short=4, **kw))
    # default (long db): no DB evidence (fake DB has no matches) -> warn only, all go into the initial model
    root0, ctx0, logs0, *_ = _ext_setup(tmp_path / "def", monkeypatch, mutate=block, yaml=", external_clean: true")
    assert Register().run(ctx0).ok
    ex0 = json.loads((ctx0.paths.colmap / "register.json").read_text(encoding="utf-8"))["external"]
    assert ex0["cleaned"]["long"] == 1 and ex0["cleaned"]["long_warn"] == 1 and ex0["uncertain"]["images"] == 0
    assert ex0["db_check"]["pairs"] == 0
    assert len(cm.read_model(ctx0.paths.colmap / "external" / "init").images) == 30
    assert any("long external pose jump" in m and "kept, no strong DB evidence" in m for m in logs0)
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch, mutate=block,
                                                          yaml=", external_clean: true, external_clean_long: always")
    assert Register().run(ctx).ok
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    ex = info["external"]
    assert ex["cleaned"]["long"] == 1 and ex["uncertain"]["images"] == 8 and "bad_steps" not in ex["db_check"]
    init = cm.read_model(ctx.paths.colmap / "external" / "init")
    # excluded from the initial model
    assert {im.name for im in init.images.values()} == set(names) - set(names[12:20])
    # FakeRunner's finished model has all 30 images (as if attached by image_registrator)
    assert ex["uncertain"]["registered"] == 8
    # off: same as before
    # off by default (after corridor 2)
    root2, ctx2, logs2, names2, *_ = _ext_setup(tmp_path / "off", monkeypatch, mutate=block)
    assert Register().run(ctx2).ok
    ex2 = json.loads((ctx2.paths.colmap / "register.json").read_text(encoding="utf-8"))["external"]
    assert "cleaned" not in ex2 and len(cm.read_model(ctx2.paths.colmap / "external" / "init").images) == 30


def test_config_external_clean_validation(tmp_path):
    from indoorgs.config import ConfigError
    from indoorgs.project import Project
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: external, external_clean: 1}\n")
    with pytest.raises(ConfigError):
        Project(root)


# ---------------------------------------------------------------- 5. comparison with external poses after
# finishing -> neighbor-frame re-registration (12-04 round 2)
def _guard_case():
    nm, R, C = corridor()
    rng = np.random.default_rng(5)
    ext = {n: (xc_rot(rng, 0.3) @ R[k], C[k] + rng.normal(0, 0.01, 3)) for k, n in enumerate(nm)}
    Rm, Cm = R.copy(), C.copy()
    for k, (dm, yw) in _bump(len(nm), 140).items():
        Rm[k] = _rz(yw) @ Rm[k]
        Cm[k] = Cm[k] + np.array([0.0, dm, 0.0])
    return nm, ext, Rm, Cm


def test_register_guard_reads_external_plan(tmp_path):
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.register import EXT_DIR, EXT_PLAN, Register
    nm, ext, Rm, Cm = _guard_case()
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: external}\n")
    p = Project(root)
    sec, paths = p.sections()[0]
    logs = []
    ctx = StageContext(p, sec, paths, logs.append)
    (paths.colmap / EXT_DIR).mkdir(parents=True)
    plan = {"names": nm, "R": [ext[n][0].tolist() for n in nm], "C": [ext[n][1].tolist() for n in nm],
            "untrusted": nm[:5]}
    (paths.colmap / EXT_DIR / EXT_PLAN).write_text(json.dumps(plan), encoding="utf-8")
    reg = Register()
    g = reg._guard(ctx, {"mode": "external"}, _model(nm, Rm, Cm))
    assert g["flagged"] == nm[140:149] and not g.get("warn_only") and any("external pose check" in m for m in logs)
    assert reg._guard(ctx, {"mode": "two_pass"}, _model(nm, Rm, Cm)) is None
    # too many differ (external poses wholly off) -> warn only
    Rw, Cw = Rm.copy(), Cm.copy()
    for k in range(0, 240, 6):
        Cw[k] = Cw[k] + np.array([0.0, 1.0, 0.0])
    g2 = reg._guard(ctx, {"mode": "external"}, _model(nm, Rw, Cw))
    assert g2["warn_only"]


def test_recover_reregisters_guard_flagged_image(tmp_path, monkeypatch):
    """Neighbor-frame re-registration: an image 0.4 m off, invisible to teleport / rotation jump / excursion checks, is
    re-attached if caught by the external-pose comparison."""
    import test_t_recover as T
    from indoorgs.stages.register import Register
    root, ctx, logs, fake, seen = T._setup(tmp_path, monkeypatch)

    def mapper(cmd):
        cm.write_model(T.gt_model(T.BASE_IDS, {T.TELE: [0, 2.0, 0], 20: [0.4, 0, 0]}), __import__("pathlib").Path(
            T.arg(cmd, "--output_path")) / "0")
    fake.handlers["mapper"] = fake.handlers["pose_prior_mapper"] = mapper
    flagged = []
    monkeypatch.setattr(Register, "_guard", lambda self, ctx, info, base: (
        {"flagged": list(flagged), "pred": {}, "checked": len(base.images), "core": len(flagged)} if flagged else None))
    assert Register().run(ctx).ok
    col = ctx.paths.colmap
    rv = json.loads((col / "register.json").read_text(encoding="utf-8"))["recover"]
    # without comparison only TELE (20 not flagged)
    assert rv["bad_pose"] == 1 and rv["recovered_bad"] == 1 and "guard" not in rv
    # if the comparison flags 20, it is re-attached
    import shutil
    flagged.append(T._name(20))
    (root / "project.yaml").write_text((root / "project.yaml").read_text().replace(
        "register: {refine_revisits: false}", "register: {refine_revisits: false, recover_rounds: 3}"))
    ctx, logs = T._ctx(root)
    shutil.rmtree(ctx.paths.data)
    assert Register().run(ctx).ok
    rv = json.loads((col / "register.json").read_text(encoding="utf-8"))["recover"]
    assert rv["guard"]["flagged"] == 1 and rv["guard"]["bad"] == 1 and rv["bad_pose"] == 2 and rv["recovered_bad"] == 2
    assert T._name(20) in rv["recovered_where"] or "#20" in rv["recovered_where"]
