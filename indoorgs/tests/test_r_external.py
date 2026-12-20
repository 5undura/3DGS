"""Reading external poses (LingBot-Map 2.0 format), pose comparison tools, register.mode external (12-02)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from a_fixtures import FakeRunner, arg, colmap_handlers, make_model, make_project
from indoorgs.colmap import anchored as A
from indoorgs.colmap import external_poses as xp
from indoorgs.colmap import model as cm
from indoorgs.colmap import pose_compare as pc
from indoorgs.colmap import revisit, runner
from indoorgs.colmap.pair_verify import rot2qvec

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- synthetic data
def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def loop_traj(n=120, laps=2, w=6.0, h=3.0, z=1.4):
    """Gimbal camera going around a rectangle laps times (world z up). Returns (R_wc (n,3,3), C (n,3)). Second lap
    = revisit."""
    per = 2 * (w + h)
    s = np.linspace(0, laps * per, n, endpoint=False) % per
    C, yaw = [], []
    for d in s:
        if d < w:
            C.append([d, 0, z]); yaw.append(0.0)
        elif d < w + h:
            C.append([w, d - w, z]); yaw.append(math.pi / 2)
        elif d < 2 * w + h:
            C.append([w - (d - w - h), h, z]); yaw.append(math.pi)
        else:
            C.append([0, h - (d - 2 * w - h), z]); yaw.append(-math.pi / 2)
    R = np.array([A.yaw_pitch_to_R(y) for y in yaw])
    return R, np.array(C, float)


def names_for(n):
    return [f"f_{i + 1:05d}_{i * 10:06d}.jpg" for i in range(n)]


def to_lingbot_frame(R, C, s=0.37, ang=0.8, t=(2.0, -1.0, 0.5)):
    """Arbitrary coordinates of an external source: world z up -> y down like the first camera + scale, rotation,
    translation."""
    Q = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]) @ _rz(ang)          # z up -> -y up (y down)
    return np.array([Q @ r for r in R]), s * C @ Q.T + np.asarray(t), (s, Q, np.asarray(t))


def write_lingbot(out: Path, names, R, C, *, in_wh=(512, 288), fx=400.0, status="complete", first=8,
                  win_paths=True, drop_files=0):
    """Mimics LingBot infer.py output: manifest.json + npz of first images in the first batch, then 1 at a time."""
    out.mkdir(parents=True, exist_ok=True)
    n = len(names)
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = C
    K = np.array([[fx, 0, in_wh[0] / 2], [0, fx, in_wh[1] / 2], [0, 0, 1.0]])
    files, start = [], 0
    groups = [first] + [1] * (n - first)
    for g in groups:
        fn = f"{start:06d}_{start + g:06d}.npz"
        np.savez(out / fn, poses_c2w=T[start:start + g].astype(np.float32), intrinsics=np.tile(K, (g, 1, 1)),
                 raw_indices=np.arange(start, start + g), depth=np.zeros((g, 2, 2, 1), np.float32))
        files.append(fn)
        start += g
    for fn in files[len(files) - drop_files:] if drop_files else []:
        (out / fn).unlink()
    pre = "C:\\\\frames\\\\" if win_paths else "/mnt/f/frames/"
    man = {"status": status, "image_paths": [pre.replace("\\\\", "\\") + nm for nm in names],
           "input_wh": list(in_wh), "pose_convention": "C2W", "scene_scale": "arbitrary",
           "persistent_raw_ids": list(range(first)), "keyframe_interval": 1, "completed_outputs": files}
    if status == "failed":
        man["error"] = "RuntimeError: boom"
    (out / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return out


def model_from(R, C, names, cam=None) -> cm.Model:
    cam = cam or cm.Camera(1, 4, 512, 288, np.array([400.0, 400, 256, 144, 0, 0, 0, 0]))
    ims = {}
    for k, (r, c, nm) in enumerate(zip(R, C, names)):
        Rcw = r.T
        ims[k + 1] = cm.Image(k + 1, rot2qvec(Rcw), -Rcw @ c, cam.id, nm)
    return cm.Model({cam.id: cam}, ims, {})


# ---------------------------------------------------------------- 1. reading
def test_read_lingbot_names_poses_and_K_rescale(tmp_path):
    R, C = loop_traj(20, laps=1)
    nm = names_for(20)
    RL, CL, _ = to_lingbot_frame(R, C)
    d = write_lingbot(tmp_path / "lb", nm, RL, CL)
    ep = xp.read_external(d, image_wh=(3840, 2160))
    assert ep.source == "lingbot" and ep.names == nm and len(ep) == 20
    np.testing.assert_allclose(ep.c2w[nm[5]][:3, 3], CL[5], atol=1e-5)
    np.testing.assert_allclose(ep.c2w[nm[5]][:3, :3], RL[5], atol=1e-5)
    K = ep.K[nm[0]]
    assert K[0, 0] == pytest.approx(400 * 7.5) and K[0, 2] == pytest.approx(1920) and K[1, 2] == pytest.approx(1080)
    assert ep.info["K_scaled"] and not ep.info["aspect_cropped"] and "CC BY-NC" in ep.info["license"]
    assert ep.focal() == pytest.approx(3000)


def test_rescale_K_center_crop_keeps_principal_point_centered():
    # 4:3 source -> 512x288: top and bottom cropped. Center principal point maps back to the original center
    K = np.array([[300.0, 0, 256], [0, 300, 144], [0, 0, 1]])
    K2 = xp.rescale_K(K, (1920, 1440), (512, 288))
    sx, sy, left, top = xp.cover_crop((1920, 1440), (512, 288))
    assert left == 0 and top == 48
    assert K2[0, 2] == pytest.approx(960) and K2[1, 2] == pytest.approx(720) and K2[0, 0] == pytest.approx(300 / sx)


def test_read_lingbot_status_and_errors(tmp_path):
    R, C = loop_traj(12, laps=1)
    nm = names_for(12)
    with pytest.raises(xp.ExternalPoseError, match="did not finish"):
        xp.read_lingbot(write_lingbot(tmp_path / "a", nm, R, C, status="running"))
    with pytest.raises(xp.ExternalPoseError, match="boom"):
        xp.read_lingbot(write_lingbot(tmp_path / "b", nm, R, C, status="failed"))
    with pytest.raises(xp.ExternalPoseError, match="missing"):
        xp.read_lingbot(write_lingbot(tmp_path / "c", nm, R, C, drop_files=1))
    with pytest.raises(xp.ExternalPoseError, match="manifest.json missing"):
        (tmp_path / "e").mkdir()
        xp.read_lingbot(tmp_path / "e")
    with pytest.raises(xp.ExternalPoseError, match="Duplicate"):
        xp.read_lingbot(write_lingbot(tmp_path / "f", [nm[0]] * 12, R, C))
    bad = R.copy()
    bad[3] = bad[3] * 3.0
    # one non-rotation pose is dropped like a nan pose (12-20 review), not fatal
    ep = xp.read_lingbot(write_lingbot(tmp_path / "g", nm, bad, C))
    assert len(ep) == 11 and nm[3] not in ep.c2w and ep.info["invalid_dropped"] == 1
    # incomplete output is read as far as it goes with allow_incomplete
    d = write_lingbot(tmp_path / "h", nm, R, C, status="running")
    m = json.loads((d / "manifest.json").read_text())
    (d / m["completed_outputs"][-1]).unlink()
    m["completed_outputs"] = m["completed_outputs"][:-1]
    (d / "manifest.json").write_text(json.dumps(m))
    ep = xp.read_lingbot(d, allow_incomplete=True)
    assert len(ep) == 11 and ep.info["missing"] == 1 and not ep.info["K_scaled"]
    with pytest.raises(xp.ExternalPoseError, match="path not found"):
        xp.read_external(tmp_path / "nope")


def test_pose_json_roundtrip_and_scale_K_to(tmp_path):
    R, C = loop_traj(10, laps=1)
    nm = names_for(10)
    ep = xp.read_lingbot(write_lingbot(tmp_path / "lb", nm, R, C))     # no images -> K stays at processing size
    assert not ep.info["K_scaled"] and ep.focal() == pytest.approx(400)
    ep.scale_K_to((1024, 576))
    assert ep.focal() == pytest.approx(800) and ep.K[nm[0]][0, 2] == pytest.approx(512)
    xp.write_pose_json(ep, tmp_path / "x" / "poses.json")
    ep2 = xp.read_external(tmp_path / "x")
    assert ep2.names == nm and ep2.image_wh == (1024, 576) and ep2.focal() == pytest.approx(800)
    np.testing.assert_allclose(ep2.c2w[nm[3]], ep.c2w[nm[3]], atol=1e-6)
    assert ep2.source == "lingbot"


def test_read_lingbot_image_size_from_frames(tmp_path):
    import cv2
    R, C = loop_traj(10, laps=1)
    nm = names_for(10)
    fr = tmp_path / "frames"
    fr.mkdir()
    cv2.imwrite(str(fr / nm[0]), np.zeros((144, 256, 3), np.uint8))
    ep = xp.read_external(write_lingbot(tmp_path / "lb", nm, R, C), frames_dir=fr)
    assert ep.image_wh == (256, 144) and ep.focal() == pytest.approx(200)


# ---------------------------------------------------------------- 2. comparison core
def test_align_sim3_recovers_similarity_with_outliers():
    R, C = loop_traj(80, laps=1)
    nm = names_for(80)
    RL, CL, (s, Q, t) = to_lingbot_frame(R, C)
    CL[10] += 5.0                                    # external source teleport
    src = {n: (RL[k], CL[k]) for k, n in enumerate(nm)}
    dst = {n: (R[k], C[k]) for k, n in enumerate(nm)}
    s2, A2, b2, st = pc.align_sim3(src, dst)
    assert s2 == pytest.approx(1 / s, rel=1e-6) and st["inliers"] == 79
    np.testing.assert_allclose(A2, Q.T, atol=1e-6)
    err = pc.pose_errors(pc.apply_sim(src, s2, A2, b2), dst)
    assert err["pos"]["median"] < 1e-6 and err["worst"][0]["image"] == nm[10] and err["rot_deg"]["max"] < 1e-3
    s3, _, _, st3 = pc.align_sim3(src, dst, use_rotation=False)
    assert s3 == pytest.approx(1 / s, rel=1e-4) and st3["method"] == "umeyama"
    with pytest.raises(ValueError):
        pc.align_sim3({nm[0]: src[nm[0]]}, dst)


def test_align_to_priors_levels_and_scales():
    R, C = loop_traj(60, laps=1)
    nm = names_for(60)
    RL, CL, (s, Q, t) = to_lingbot_frame(R, C)
    pri = {"frames": [{"image": n, "xyz": C[k].tolist()} for k, n in enumerate(nm)]}
    s2, A2, b2, st = pc.align_to_priors({n: (RL[k], CL[k]) for k, n in enumerate(nm)}, pri)
    assert s2 == pytest.approx(1 / s, rel=1e-4) and st["resid_median_m"] < 1e-3 and st["far_1m"] == 0


def test_teleports_and_rotation_jumps():
    R, C = loop_traj(60, laps=1)
    nm = names_for(60)
    C2 = C.copy()
    C2[30:] += [0, 3.0, 0]                           # one jump, offset from then on
    R2 = R.copy()
    R2[45] = A.yaw_pitch_to_R(2.5)
    t = pc.teleports({n: (R2[k], C2[k]) for k, n in enumerate(nm)})
    assert t["teleports"] == 1 and t["list"][0]["b"] == nm[30]
    assert t["rot_jumps"] >= 2 and any(x["b"] == nm[45] for x in t["rot_list"])
    # missing indices (unregistered images) are divided by the gap
    keep = [k for k in range(60) if k % 7 != 3]
    t2 = pc.teleports({nm[k]: (R[k], C[k]) for k in keep})
    assert t2["teleports"] == 0


def test_revisit_pairs_and_relative_drift():
    R, C = loop_traj(120, laps=2)
    nm = names_for(120)
    P = {n: (R[k], C[k]) for k, n in enumerate(nm)}
    pairs = pc.revisit_pairs(P, min_gap=30, radius=0.3)
    assert pairs and all(abs(nm.index(a) - nm.index(b)) > 30 for a, b in pairs)
    assert pc.revisit_relative(P, P, pairs)["trans"]["max"] < 1e-9
    D = {n: (R[k], C[k] + (np.array([0.2, 0, 0]) if k >= 60 else 0)) for k, n in enumerate(nm)}   # second lap 20 cm
    rr = pc.revisit_relative(D, P, pairs)
    assert rr["pairs"] == len(pairs) and rr["trans"]["median"] == pytest.approx(0.2, abs=1e-6)


def test_chunk_scale_detects_drift():
    R, C = loop_traj(200, laps=1, w=20, h=10)
    nm = names_for(200)
    ref = {n: C[k] for k, n in enumerate(nm)}
    Cd = C.copy()
    Cd[100:] = Cd[99] + 0.7 * (C[100:] - C[99])      # scale of the back half 30% smaller
    a = pc.chunk_scale({n: (R[k], C[k]) for k, n in enumerate(nm)}, ref, chunk=50)
    b = pc.chunk_scale({n: (R[k], Cd[k]) for k, n in enumerate(nm)}, ref, chunk=50)
    assert a["spread"] < 1e-6 and b["spread"] == pytest.approx(1 / 0.7 - 1, rel=1e-3)


def _pair_data(R, C, names, pairs, f=400.0, n_pts=40, seed=0):
    """Normalized-coordinate matches of 3D points seen by both images -> revisit.PairData."""
    rng = np.random.default_rng(seed)
    kp, prs = {}, {}
    idx = {n: k + 1 for k, n in enumerate(names)}
    for pid, (a, b) in enumerate(pairs, 1):
        ka, kb = names.index(a), names.index(b)
        X = C[ka] + np.c_[rng.uniform(-1, 1, (n_pts, 2)), rng.uniform(2, 4, n_pts)] @ R[ka].T
        xs = []
        for k in (ka, kb):
            Xc = (X - C[k]) @ R[k]
            xs.append(Xc[:, :2] / Xc[:, 2:])
        ia, ib = idx[a], idx[b]
        kp.setdefault(ia, []).append(xs[0])
        kp.setdefault(ib, []).append(xs[1])
        prs[pid] = (ia, ib, xs)
    out_kp, pairs_m, off = {}, {}, {}
    for i, lst in kp.items():
        out_kp[i] = np.concatenate(lst)
    cnt = {i: 0 for i in kp}
    for pid, (ia, ib, xs) in prs.items():
        n0, n1 = cnt[ia], cnt[ib]
        m = np.c_[np.arange(n0, n0 + len(xs[0])), np.arange(n1, n1 + len(xs[1]))].astype(np.uint32)
        cnt[ia] += len(xs[0])
        cnt[ib] += len(xs[1])
        pairs_m[pid] = (ia, ib, m)
    nmap = {k + 1: n for k, n in enumerate(names)}
    return revisit.PairData(nmap, {k + 1: k for k in range(len(names))}, out_kp, pairs_m)


def test_revisit_epipolar_true_poses_low_drifted_high():
    R, C = loop_traj(110, laps=2)                    # second lap slightly off the first (has baseline)
    nm = names_for(110)
    P = {n: (R[k], C[k]) for k, n in enumerate(nm)}
    pairs = pc.revisit_pairs(P, min_gap=30, radius=1.0)
    pairs = [(a, b) for a, b in pairs if np.linalg.norm(C[nm.index(a)] - C[nm.index(b)]) > 0.1][:30]
    assert len(pairs) >= 10
    pd = _pair_data(R, C, nm, pairs)
    good = pc.revisit_epipolar(P, pd, 400.0)
    assert good["pairs"] == len(pairs) and good["median_px"] < 1e-3 and good["ok_frac"] == 1.0
    D = {n: (_rz(math.radians(3)) @ R[k] if k >= 55 else R[k],
             C[k] + (np.array([0.0, 0.3, 0]) if k >= 55 else 0)) for k, n in enumerate(nm)}   # second lap 3° / 30 cm
    bad = pc.revisit_epipolar(D, pd, 400.0)
    assert bad["median_px"] > 5 and bad["ok_frac"] < 0.5
    cm_ = pc.common_epipolar({"a": good, "b": bad})
    # short-baseline pairs excluded
    assert 10 <= cm_["pairs"] <= len(pairs) and cm_["a"]["median_px"] < cm_["b"]["median_px"]


# ---------------------------------------------------------------- 3. comparison tool
# (experiments/lingbot/compare_poses.py)
def _load_tool():
    spec = importlib.util.spec_from_file_location("compare_poses", ROOT / "experiments" / "lingbot" / "compare_poses.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_compare_tool_end_to_end(tmp_path, monkeypatch):
    tool = _load_tool()
    n = 120
    R, C = loop_traj(n, laps=2)
    nm = names_for(n)
    RL, CL, _ = to_lingbot_frame(R, C)
    # LingBot second-lap drift (external coords 0.08 = about 22 cm floor-plan)
    CL[60:] += np.array([0.0, 0.0, 0.08])
    CL[90] += 2.0                                    # one teleport
    lb = write_lingbot(tmp_path / "lb", nm, RL, CL)
    # project: priors + COLMAP model (ground-truth poses)
    proj = tmp_path / "proj"
    col = proj / "sections" / "corridor1" / "colmap"
    col.mkdir(parents=True)
    pri = {"version": 1, "frames": [{"image": a, "t": 0.1 * k, "xyz": C[k].tolist(), "sigma": [0.5, 0.5, 0.3]}
                                    for k, a in enumerate(nm)]}
    (col / "priors.json").write_text(json.dumps(pri), encoding="utf-8")
    cm.write_model(model_from(R, C, nm), col / "sparse_aligned" / "0")
    (col / "register.json").write_text(json.dumps({"model": "sparse_aligned/0"}), encoding="utf-8")
    monkeypatch.setitem(__import__("sys").modules, "matplotlib", None)       # hand-written SVG path
    out = tool.run(["--lingbot", str(lb), "--project", str(proj), "--out", str(tmp_path / "cmp")])
    res = json.loads((out / "compare.json").read_text(encoding="utf-8"))
    assert res["frame"] == "colmap" and res["inputs"]["colmap"].endswith("0")
    assert res["align_to_colmap"]["common"] == n
    assert res["teleports"]["LingBot"]["teleports"] >= 1 and res["teleports"]["COLMAP"]["teleports"] == 0
    assert res["vs_colmap"]["pos"]["max"] > 1.0
    assert res["revisit_relative"]["pairs"] > 0 and res["revisit_relative"]["trans"]["median"] > 0.1
    assert res["vs_priors"]["COLMAP"]["resid_median_m"] < 1e-3
    assert res["scale"]["external_to_plan"] == pytest.approx(1 / 0.37, rel=0.05)
    txt = (out / "summary.txt").read_text(encoding="utf-8")
    assert "판단" in txt and "순간이동 LingBot" in txt and "CC BY-NC" in txt
    svg = (out / "trajectories.svg").read_text(encoding="utf-8")
    assert svg.startswith("<svg") and "polyline" in svg and "<circle" in svg
    # same --out gives a new folder (no overwrite)
    out2 = tool.run(["--lingbot", str(lb), "--colmap", str(col / "sparse_aligned" / "0"), "--out", str(tmp_path / "cmp")])
    assert out2.name == "cmp_2"


def test_compare_verdict_rules():
    tool = _load_tool()
    base = {"external": {}, "frame": "colmap",
            "teleports": {"LingBot": {"teleports": 0, "rot_jumps": 0, "list": []},
                          "COLMAP": {"teleports": 3, "rot_jumps": 1, "list": []}},
            "revisit_epipolar": {"common": {"pairs": 100, "LingBot": {"median_px": 1.0, "ok_frac": 0.8},
                                            "COLMAP": {"median_px": 6.0, "ok_frac": 0.4}}}}
    v, why = tool.verdict(base)
    assert v.startswith("LingBot 이 나아") and len(why) == 2
    base["revisit_epipolar"]["common"]["LingBot"] = {"median_px": 9.0, "ok_frac": 0.2}
    base["teleports"]["LingBot"]["teleports"] = 9
    assert tool.verdict(base)[0].startswith("COLMAP 이 나아")
    assert tool.verdict({"external": {}, "frame": "external"})[0].startswith("판단 못 함")


# ---------------------------------------------------------------- 4. register.mode external
def _ctx(root):
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    pj = Project(root)
    sec, paths = pj.sections()[0]
    logs = []
    return StageContext(pj, sec, paths, logs.append), logs


def _priors(ctx, n=30):
    names = sorted(f.name for f in ctx.paths.frames.glob("f_*.jpg"))
    ctx.paths.colmap.mkdir(parents=True, exist_ok=True)
    fr = [{"image": nm, "t": 0.1 * k, "xyz": [0.1 * k, 0.0, 1.4], "sigma": [0.5, 0.5, 0.3]} for k, nm in enumerate(names)]
    ctx.paths.priors.write_text(json.dumps({"version": 1, "coordinate_system": "CARTESIAN", "frames": fr}),
                                encoding="utf-8")
    return names


def _ext_setup(tmp_path, monkeypatch, yaml="", priors=True, n_ext=30, where=None, mutate=None, guard=False):
    # guard=False: old finish flow (finish_guard off, for command-order checks). The enabled flow is in
    # test_w_finish_guard
    yaml = yaml if guard else ", finish_guard: false" + yaml
    root = make_project(tmp_path / "p", extra_yaml=f"register: {{mode: external, refine_revisits: false{yaml}}}\n")
    ctx, logs = _ctx(root)
    names = _priors(ctx) if priors else sorted(f.name for f in ctx.paths.frames.glob("f_*.jpg"))
    n = len(names)
    R = np.array([A.yaw_pitch_to_R(0.0) for _ in range(n)])
    C = np.stack([0.1 * np.arange(n), np.zeros(n), np.full(n, 1.4)], 1)
    if mutate:                                        # corrupt external poses (test_u_excursion)
        R, C = mutate(R, C)
    RL, CL, _ = to_lingbot_frame(R, C)
    write_lingbot(where or (ctx.paths.root / "external"), names[:n_ext], RL[:n_ext], CL[:n_ext])
    h = colmap_handlers()

    def copy_model(cmd):
        cm.write_model(make_model(30), arg(cmd, "--output_path"))
    for k in ("point_triangulator", "bundle_adjuster", "image_registrator", "pose_prior_mapper"):
        h[k] = copy_model
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    dbd = A.DbData({i + 1: nm for i, nm in enumerate(names)}, (1, 4, 512, 288, np.array([600.0, 600, 256, 144, 0, 0, 0, 0])),
                   {i + 1: 1 for i in range(n)}, {})
    monkeypatch.setattr(A, "read_db", lambda db, **kw: dbd)
    vp = []
    monkeypatch.setattr("indoorgs.colmap.pair_verify.verify_pairs",
                        lambda db, ref, **kw: vp.append((str(db), ref, kw)) or
                        {"pairs": 5, "dropped": 1, "drop_rot": 1, "drop_no_pose": 0})
    wrote = []
    monkeypatch.setattr("indoorgs.colmap.database.write_pose_priors",
                        lambda db, pri: wrote.append((str(db), pri["frames"][0]["sigma"])) or (n, []))
    return root, ctx, logs, names, fake, vp, wrote


def test_register_external_flow_with_priors(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch)
    from indoorgs.stages.register import Register
    r = Register().run(ctx)
    assert r.ok, (r.message, logs)
    assert fake.names() == ["feature_extractor", "sequential_matcher", "matches_importer",
                            "point_triangulator", "bundle_adjuster", "point_triangulator", "bundle_adjuster",
                            "point_triangulator", "image_registrator", "point_triangulator", "image_undistorter"]
    col = ctx.paths.colmap
    seq = fake.calls[1]
    assert arg(seq, "--SequentialMatching.loop_detection") == "0"
    imp = fake.calls[2]
    assert arg(imp, "--match_list_path") == str(col / "external_pairs.txt") and arg(imp, "--match_type") == "pairs"
    for ln in filter(None, (col / "external_pairs.txt").read_text(encoding="utf-8").split("\n")):
        a, b = ln.split()
        assert names.index(b) - names.index(a) > 20
    tri = fake.calls[3]
    assert arg(tri, "--database_path") == str(col / "db_external.db") and arg(tri, "--input_path") == str(col / "external" / "init")
    # initial model = external poses fit to the route; focal from external poses (processing size 400 px -> DB camera
    # 512x288 as is)
    init = cm.read_model(col / "external" / "init")
    assert next(iter(init.cameras.values())).params[0] == pytest.approx(400.0)
    Cs = np.array([init.images[i + 1].center for i in range(30)])
    np.testing.assert_allclose(Cs[:, 0], 0.1 * np.arange(30), atol=1e-3)
    np.testing.assert_allclose(Cs[:, 2], 1.4, atol=1e-3)
    assert vp and vp[0][0] == str(col / "db_external.db") and vp[0][2]["drop_unknown"] is False
    assert len(vp[0][1].poses) == 30
    assert wrote == []                                 # ba finish: no position priors written
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["mode"] == "external" and info["mapper"] == "external" and info["aligned"]
    assert info["model"] == "sparse_aligned/0" and info["external_finish"] == "ba"
    ex = info["external"]
    assert ex["to_plan"]["how"] == "priors" and ex["to_plan"]["scale"] == pytest.approx(1 / 0.37, rel=1e-3)
    assert ex["poses"] == 30 and ex["pairs"] > 0 and ex["focal"] == pytest.approx(400.0)
    assert (col / "external" / "external.json").exists() and (ctx.paths.data_model / "images.bin").exists()
    assert any("CC BY-NC" in m for m in logs)
    from indoorgs.stages.diagnose import model_in_plan_coords
    assert model_in_plan_coords(ctx)


def test_register_external_rerun_rules(tmp_path, monkeypatch):
    import shutil
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch, yaml=", anchored_ba_rounds: 1")
    from indoorgs.stages.register import Register
    assert Register().run(ctx).ok
    # changing only finish settings redoes from the initial model
    shutil.move(str(ctx.paths.data), str(ctx.paths.data.parent / "data_prev"))
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("anchored_ba_rounds: 1", "anchored_ba_rounds: 1, external_finish: none"),
                 encoding="utf-8")
    ctx, logs = _ctx(root)
    fake.calls.clear()
    assert Register().run(ctx).ok
    assert fake.names() == ["point_triangulator", "image_registrator", "point_triangulator", "image_undistorter"]
    assert any("external-pose settings changed" in m for m in logs)
    # changed external poses redo from matching (pairs already in db.db)
    shutil.move(str(ctx.paths.data), str(ctx.paths.data.parent / "data_prev2"))
    d = ctx.paths.root / "external"
    z = dict(np.load(d / "000008_000009.npz"))
    z["poses_c2w"][0, 0, 3] += 0.5
    np.savez(d / "000008_000009.npz", **z)
    ctx, logs = _ctx(root)
    fake.calls.clear()
    assert Register().run(ctx).ok
    assert fake.names()[:3] == ["feature_extractor", "sequential_matcher", "matches_importer"]
    assert any("external poses or pair candidate settings changed" in m for m in logs)


def test_register_external_prior_mapper_finish_uses_loose_route_priors(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch, yaml=", external_finish: prior_mapper")
    from indoorgs.stages.register import Register
    assert Register().run(ctx).ok
    col = ctx.paths.colmap
    assert fake.names()[3:] == ["point_triangulator", "pose_prior_mapper", "image_undistorter"]
    assert wrote == [(str(col / "db_external.db"), [2.0, 2.0, 1.2])]
    pm = fake.calls[4]
    assert arg(pm, "--input_path") == str(col / "external" / "kept")


def test_register_external_without_priors_and_custom_path(tmp_path, monkeypatch):
    where = tmp_path / "lingbot_out" / "s1"
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(
        tmp_path, monkeypatch, yaml=f", external_poses: '{(tmp_path / 'lingbot_out').as_posix()}/{{section}}', "
                                     "external_finish: prior_mapper, external_scale: 2.0", priors=False, where=where)
    from indoorgs.stages.register import Register
    r = Register().run(ctx)
    assert r.ok, (r.message, logs)
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert not info["aligned"] and info["model"] == "sparse/0" and info["external_finish"] == "ba"
    assert info["external"]["to_plan"] == {"how": "level_only", "scale": 2.0}
    assert any("needs a route (priors.json)" in m for m in logs)
    init = cm.read_model(ctx.paths.colmap / "external" / "init")
    C = np.array([init.images[i + 1].center for i in range(30)])
    assert np.linalg.norm(C[-1] - C[0]) == pytest.approx(2.0 * 0.37 * 2.9, rel=1e-6)
    assert np.ptp(C[:, 2]) < 1e-6                     # leveling: constant height


def test_register_external_refine_step_runs(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch)
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("refine_revisits: false", "refine_revisits: true"), encoding="utf-8")
    ctx, logs = _ctx(root)
    from indoorgs.stages.register import Register
    seen = []
    monkeypatch.setattr(Register, "_refine", lambda self, ctx_, colmap, base: seen.append(base.name) or
                        {"applied": False, "rejected": "test"})
    assert Register().run(ctx).ok
    assert seen == ["0"]
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["refine"]["input"] == "sparse_aligned/0"


def test_register_external_fails_early_without_poses(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch)
    import shutil
    shutil.rmtree(ctx.paths.root / "external")
    from indoorgs.stages.register import Register
    r = Register().run(ctx)
    assert not r.ok and "external poses" in r.message and fake.calls == []


def test_register_external_fails_on_low_coverage(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch, n_ext=10)
    from indoorgs.stages.register import Register
    r = Register().run(ctx)
    assert not r.ok and "10/30" in r.message and fake.calls == []


def test_config_external_options():
    from indoorgs.config import ConfigError, parse
    base = {"sections": [{"name": "s1", "video": "v.mp4"}]}
    c = parse({**base, "register": {"mode": "external", "external_poses": "lingbot/{section}"}})
    assert c.register.mode == "external" and c.register.external_finish == "ba" and c.register.external_scale is None
    for bad in ({"external_finish": "windowed"}, {"external_scale": -1}, {"external_min_frac": 0},
                {"external_poses": 3}):
        with pytest.raises(ConfigError):
            parse({**base, "register": bad})
