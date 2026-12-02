"""재방문 보정 (colmap/revisit.py, register refine_revisits) + diagnose 재방문 일관성 + fold 문턱 (12-01 실제 영상 고침)."""
import json
import shutil
import sqlite3
import struct
import threading
import time
import sys
from pathlib import Path

import numpy as np
import pytest

from indoorgs.colmap import fold, model as cm, pair_verify, revisit, runner
from indoorgs.stages.base import StageContext
from indoorgs.stages.register import Register, fold_retries
from a_fixtures import FakeRunner, arg, make_project

F, W, H = 500.0, 640, 480
N_IMG = 40                       # 1~20 = 1번째 방문, 21~40 = 같은 자리 다시 (x 0~9.5, +y 를 봄)
SHIFT = np.array([0.12, 0.0, 0.15])   # 2번째 방문이 모델에서 어긋난 정도 (19 cm, 복도 1: 15~20 cm)


def _name(i):                      # make_project 의 사진 이름 (1부터)
    return f"f_{i:05d}_{(i - 1) * 10:06d}.jpg"


def _wall_points():
    xs, zs = np.meshgrid(np.arange(-1.0, 11.0, 0.25), np.arange(0.2, 2.6, 0.25))
    return np.c_[xs.ravel(), np.full(xs.size, 3.0), zs.ravel()]


R_LOOK = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])      # cam_from_world: +y 를 봄, 위 = +z


def _center(i):
    k = (i - 1) % 20
    return np.array([0.5 * k, 0.0 if i <= 20 else 0.15, 1.4])


def _project(C, X):
    Xc = (X - C) @ R_LOOK.T
    uv = F * Xc[:, :2] / Xc[:, 2:3] + [W / 2, H / 2]
    vis = (Xc[:, 2] > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv, vis


def make_db(path: Path, lookalike=True):
    """정답 자세로 만든 특징점 (특징점 k = 벽 점 k) + 보이는 점이 15개 이상인 모든 짝. lookalike: 사진 2 와 38 을
    8 m 떨어진 다른 점끼리 이은 가짜 짝 (대피도처럼 닮은 다른 곳)."""
    P = _wall_points()
    with sqlite3.connect(str(path)) as c:
        c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        c.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
        c.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        vis = {}
        for i in range(1, N_IMG + 1):
            uv, v = _project(_center(i), P)
            vis[i] = v
            c.execute("INSERT INTO images VALUES (?, ?, 1)", (i, _name(i)))
            kp = np.c_[uv, np.ones(len(uv)), np.zeros((len(uv), 3))].astype(np.float32)
            c.execute("INSERT INTO keypoints VALUES (?, ?, 6, ?)", (i, len(kp), kp.tobytes()))
        for i in range(1, N_IMG + 1):
            for j in range(i + 1, N_IMG + 1):
                k = np.where(vis[i] & vis[j])[0]
                if len(k) >= 15:
                    m = np.c_[k, k].astype(np.uint32)
                    c.execute("INSERT INTO two_view_geometries VALUES (?, ?, 2, ?)",
                              (pair_verify.pair_id(i, j), len(m), m.tobytes()))
        if lookalike:
            ka, kb = np.where(vis[2])[0][:40], np.where(vis[38])[0][-40:]
            m = np.c_[ka, kb].astype(np.uint32)
            c.execute("INSERT OR REPLACE INTO two_view_geometries VALUES (?, ?, 2, ?)",
                      (pair_verify.pair_id(2, 38), len(m), m.tobytes()))
    return P


def make_model(shift=SHIFT) -> cm.Model:
    """2번째 방문(21~40)과 그 사진들의 3D 점이 shift 만큼 어긋난 모델 (방문마다 따로 삼각측량된 이중상)."""
    P = _wall_points()
    cams = {1: cm.Camera(1, 1, W, H, np.array([F, F, W / 2, H / 2]))}
    images, points = {}, {}
    tracks: dict[int, list] = {}
    for i in range(1, N_IMG + 1):
        C = _center(i) + (shift if i > 20 else 0)
        uv, v = _project(_center(i), P)
        pid = np.where(v, np.arange(len(P)) + (1 if i <= 20 else 1 + len(P)), -1).astype(np.int64)
        for k in np.where(v)[0]:
            tracks.setdefault(int(pid[k]), []).append((i, k))
        images[i] = cm.Image(i, pair_verify.rot2qvec(R_LOOK), -R_LOOK @ C, 1, _name(i), uv, pid)
    for q, tr in tracks.items():
        X = P[(q - 1) % len(P)] + (shift if q > len(P) else 0)
        points[q] = cm.Point3D(q, X, np.array([128, 128, 128], np.uint8), 0.5, np.array(tr, np.uint32))
    frames = [cm.Frame(i, 1, (1.0, 0, 0, 0, 0, 0, 0), [(0, 1, i)]) for i in images]
    return cm.Model(cams, images, points, frames, struct.pack("<QIIiI", 1, 1, 1, 0, 1))


# ---------------------------------------------------------------- colmap/revisit.py
def test_revisit_assess_finds_double_image_and_lookalike(tmp_path):
    make_db(tmp_path / "db.db")
    m = make_model()
    pd = revisit.read_pairs(tmp_path / "db.db", m.cameras[1], min_gap=10)
    assert all(abs(pd.order[a] - pd.order[b]) > 10 for a, b, _ in pd.pairs.values())
    recs = revisit.assess(m, pd, max_offset=0.6)
    kind = {(r["a"], r["b"]): r for r in recs}
    look = kind[(2, 38)]
    assert look["kind"] == "lookalike" and look["off"] > 1.0
    same = [r for r in recs if r["kind"] == "same"]
    assert len(same) > 20 and all(abs(r["off"] - np.linalg.norm(SHIFT)) < 0.01 for r in same)
    s = revisit.summarize(recs)
    assert s["median_px"] > 10                                  # 19 cm 어긋남 -> 에피폴라 오차 큼
    bl = revisit.blocks(recs, pd.names, block=10, warn_px=5)
    assert bl and bl[0]["median_px"] > 10 and bl[0]["a"].startswith("#")
    drop, keep, st = revisit.select(recs, 8.0)
    assert pair_verify.pair_id(2, 38) in drop and st["drop_lookalike"] == 1
    assert set(keep) == {r["pid"] for r in same}
    # 어긋남이 없으면 같은 곳 짝 오차 ~0
    good = revisit.assess(make_model(shift=np.zeros(3)), pd, 0.6)
    assert revisit.summarize(good)["median_px"] < 0.5 and not revisit.blocks(good, pd.names, block=10)


def test_revisit_align_back_ignores_moved_cameras():
    good = make_model(shift=np.zeros(3))
    ims = dict(good.images)
    for i in range(33, 41):                                     # 8/40 장만 보정에서 움직임
        im = ims[i]
        ims[i] = cm.Image(im.id, im.q, im.t - im.R @ SHIFT, im.camera_id, im.name, im.xy, im.pid)
    base = cm.Model(good.cameras, ims, good.points, good.frames, good.rigs_bytes)
    new = pair_verify.transform_model(good, 2.0, np.eye(3), np.array([5.0, 0, 0]))
    ali, st = revisit.align_back(new, base)
    c = np.array([ali.images[i].center for i in range(1, 33)])
    b = np.array([base.images[i].center for i in range(1, 33)])
    assert np.abs(c - b).max() < 1e-6 and abs(st["scale"] - 0.5) < 1e-6
    assert abs(st["moved_max"] - np.linalg.norm(SHIFT)) < 1e-3 and st["moved_median"] < 1e-3


# ---------------------------------------------------------------- register 7) 재방문 보정
def _ctx(root):
    from indoorgs.project import Project
    p = Project(root)
    sec, paths = p.sections()[0]
    logs = []
    return StageContext(p, sec, paths, logs.append), logs


def _priors(ctx):
    names = sorted(f.name for f in ctx.paths.frames.glob("*.jpg"))
    ctx.paths.colmap.mkdir(parents=True, exist_ok=True)
    ctx.paths.priors.write_text(json.dumps({"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": nm, "xyz": _center(i + 1).tolist(), "sigma": [0.5, 0.5, 0.3]} for i, nm in enumerate(names)]}))
    return names


def _handlers(ba_model):
    def feat(cmd):
        make_db(Path(arg(cmd, "--database_path")))

    def mapper(cmd):
        cm.write_model(make_model(), Path(arg(cmd, "--output_path")) / "0")

    def tri(cmd):
        out = Path(arg(cmd, "--output_path"))
        assert out.is_dir()
        cm.write_model(cm.read_model(Path(arg(cmd, "--input_path"))), out)

    def ba(cmd):
        cm.write_model(ba_model(), Path(arg(cmd, "--output_path")))

    def undist(cmd):
        out = Path(arg(cmd, "--output_path"))
        (out / "images").mkdir(parents=True)
        cm.write_model(cm.read_model(Path(arg(cmd, "--input_path"))), out / "sparse")
    return {"feature_extractor": feat, "mapper": mapper, "pose_prior_mapper": mapper, "point_triangulator": tri,
            "bundle_adjuster": ba, "image_undistorter": undist}


def _patch(monkeypatch, names):
    def load_ref(sparse_dir, priors, max_far_m=1.5, min_model=10, level=True, **kw):
        poses = {nm: (np.eye(3), np.zeros(3)) for nm in names}
        return pair_verify.Reference(poses, np.eye(3), np.zeros(4), {"models": [40], "poses": 40})

    monkeypatch.setattr(pair_verify, "load_reference", load_ref)
    monkeypatch.setattr(pair_verify, "verify_pairs", lambda db, ref, **kw: {
        "pairs": 1, "kept_sequential": 0, "kept": 1, "drop_rot": 0, "drop_dir": 0, "drop_unknown": 0, "drop_no_pose": 0,
        "dropped": 0})
    monkeypatch.setattr(pair_verify, "align_model_to_priors",
                        lambda model, priors, level=True: (model, {"scale": 1.0, "resid_median_m": 0.1, "n_priors": 40,
                                                                    "leveled_deg": 0.0, "far_1m": 0, "transform": {}}))
    # 이 장면은 2번째 방문이 x 0 으로 순간 이동함 (실제 영상엔 없는 끊김) -> 앞뒤 프레임 재정합은 test_t_recover.py 에서
    monkeypatch.setattr(Register, "_recover_step", lambda self, ctx, colmap, info, mk, old: info)


def test_register_refine_revisits_flow_and_rerun(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", n_frames=N_IMG)
    ctx, logs = _ctx(root)
    names = _priors(ctx)
    fake = FakeRunner(_handlers(lambda: make_model(shift=np.zeros(3))))
    monkeypatch.setattr(runner, "run", fake)
    _patch(monkeypatch, names)
    # 이 합성 장면은 보정 전 어긋남이 커서 시작 허용 자동(refine_auto_start)이면 단계가 앞에 붙음 -> 고정 목록 흐름만 봄
    # (자동 단계 자체는 test_refine_schedule.py)
    import indoorgs.stages.register as reg_mod
    monkeypatch.setattr(reg_mod, "refine_schedule_for", lambda s, *a, **k: [float(v) for v in s])
    res = Register().run(ctx)
    assert res.ok, res.message
    n = fake.names()
    assert n[:5] == ["feature_extractor", "sequential_matcher", "pose_prior_mapper", "spatial_matcher",
                     "pose_prior_mapper"]
    assert n[5:15] == ["point_triangulator", "bundle_adjuster"] * 5 and n[15:] == ["image_undistorter"]
    tri, ba = fake.calls[5], fake.calls[6]
    col = ctx.paths.colmap
    assert arg(tri, "--database_path").endswith("db_refine.db") and arg(tri, "--input_path").replace("\\", "/") \
        .endswith("sparse_aligned/0")
    assert arg(tri, "--Mapper.filter_max_reproj_error") == "80" and arg(tri, "--Mapper.tri_create_max_angle_error") == "4"
    assert arg(tri, "--clear_points") == "1" and arg(tri, "--refine_intrinsics") == "0"
    assert arg(fake.calls[13], "--Mapper.filter_max_reproj_error") == "4"
    assert arg(fake.calls[13], "--input_path").replace("\\", "/").endswith("refine/it4_ba")
    for k in ("--BundleAdjustment.refine_focal_length", "--BundleAdjustment.refine_extra_params",
              "--BundleAdjustment.refine_principal_point"):
        assert arg(ba, k) == "0"
    # db_refine.db: 닮은 다른 곳 짝은 지우고 같은 곳 짝은 남김 (db.db 는 그대로)
    with sqlite3.connect(str(col / "db_refine.db")) as c:
        left = {r[0] for r in c.execute("SELECT pair_id FROM two_view_geometries")}
    with sqlite3.connect(str(col / "db.db")) as c:
        assert c.execute("SELECT count(*) FROM two_view_geometries WHERE pair_id=?",
                         (pair_verify.pair_id(2, 38),)).fetchone()[0] == 1
    assert pair_verify.pair_id(2, 38) not in left and pair_verify.pair_id(5, 25) in left
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    rf = info["refine"]
    assert info["model"] == "sparse_refined/0" and rf["applied"] and rf["input"] == "sparse_aligned/0"
    assert rf["before"]["median_px"] > 10 and rf["after"]["median_px"] < 1 and rf["pairs"]["drop_lookalike"] == 1
    assert rf["blocks_before"] and not rf["blocks_after"]
    assert (col / "refine.done").exists() and (col / "sparse_refined" / "0" / "images.bin").exists()
    assert arg(fake.calls[-1], "--input_path").replace("\\", "/").endswith("sparse_refined/0")
    assert "재방문 보정" in res.message

    # data 만 옆으로 -> 다시 실행: 정합·보정은 건너뛰고 undistort 만
    shutil.rmtree(ctx.paths.data)
    fake.calls.clear()
    assert Register().run(ctx).ok and fake.names() == ["image_undistorter"]

    # 보정 설정만 바뀜 -> 보정만 다시 (정합 안 함), 이전 보정 결과는 옆으로
    (root / "project.yaml").write_text((root / "project.yaml").read_text() + "register: {refine_schedule: [10, 4]}\n")
    ctx, logs = _ctx(root)
    shutil.rmtree(ctx.paths.data)
    fake.calls.clear()
    assert Register().run(ctx).ok
    assert fake.names() == ["point_triangulator", "bundle_adjuster"] * 2 + ["image_undistorter"]
    assert arg(fake.calls[0], "--input_path").replace("\\", "/").endswith("sparse_aligned/0")   # 보정 전 모델에서
    assert any(x.name.startswith("sparse_refined_") for x in col.iterdir())
    assert any("보정만 다시" in m for m in logs)

    # 끄면 보정 전 모델로
    (root / "project.yaml").write_text((root / "project.yaml").read_text().replace(
        "register: {refine_schedule: [10, 4]}", "register: {refine_revisits: false}"))
    ctx, logs = _ctx(root)
    shutil.rmtree(ctx.paths.data)
    fake.calls.clear()
    assert Register().run(ctx).ok and fake.names() == ["image_undistorter"]
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["model"] == "sparse_aligned/0" and "refine" not in info and not (col / "refine.done").exists()


def test_register_refine_rejected_when_worse(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", n_frames=N_IMG)
    ctx, logs = _ctx(root)
    names = _priors(ctx)
    fake = FakeRunner(_handlers(lambda: make_model(shift=np.array([0.5, 0.0, 0.3]))))     # 더 어긋남
    monkeypatch.setattr(runner, "run", fake)
    _patch(monkeypatch, names)
    assert Register().run(ctx).ok
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["model"] == "sparse_aligned/0" and info["refine"]["applied"] is False
    assert "늘어남" in info["refine"]["rejected"] and not (col / "sparse_refined").exists()
    assert (col / "refine.done").exists()                       # 판정까지 끝남 -> 다시 실행해도 같은 보정 안 함


def test_register_refine_failure_keeps_model_and_retries_next_time(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", n_frames=N_IMG)
    ctx, logs = _ctx(root)
    names = _priors(ctx)
    h = _handlers(lambda: make_model(shift=np.zeros(3)))
    good_ba = h["bundle_adjuster"]
    h["bundle_adjuster"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch(monkeypatch, names)
    assert Register().run(ctx).ok
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["model"] == "sparse_aligned/0" and "bundle_adjuster 실패" in info["refine"]["failed"]
    assert not (col / "refine.done").exists() and any("재방문 보정 실패" in m for m in logs)
    h["bundle_adjuster"] = good_ba
    shutil.rmtree(ctx.paths.data)
    fake.calls.clear()
    assert Register().run(ctx).ok
    assert fake.names().count("bundle_adjuster") == 5
    assert json.loads((col / "register.json").read_text(encoding="utf-8"))["model"] == "sparse_refined/0"
    assert any(x.name.startswith("refine_failed_") for x in col.iterdir())     # 실패한 중간 결과는 옆으로


def test_register_refine_off_and_plain_mode_untouched(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", n_frames=N_IMG, extra_yaml="register: {refine_revisits: false}\n")
    ctx, _ = _ctx(root)
    names = _priors(ctx)
    fake = FakeRunner(_handlers(lambda: make_model()))
    monkeypatch.setattr(runner, "run", fake)
    _patch(monkeypatch, names)
    assert Register().run(ctx).ok
    assert "point_triangulator" not in fake.names()


# ---------------------------------------------------------------- 접힘 문턱 (동선 오차에 맞춤) + 문제 구간
def _line_model(n=100, bad=None, d=3.0):
    from a_fixtures import make_model as mm
    m = mm(n, step=0.1)
    if bad:
        ims = dict(m.images)
        for i in range(*bad):
            im = ims[i + 1]
            ims[i + 1] = cm.Image(im.id, im.q, im.t - np.array([0, d, 0]), im.camera_id, im.name, im.xy, im.pid)
        m = cm.Model(m.cameras, ims, m.points, m.frames, m.rigs_bytes)
    return m


def _route_priors(m, err, sigma=0.5, seed=0):
    """대충 그린 동선: 사진마다 위치에 부드러운 오차 (크기 err 정도)."""
    rng = np.random.default_rng(seed)
    ims = sorted(m.images.values(), key=lambda im: im.name)
    t = np.linspace(0, 1, len(ims))
    ph = rng.uniform(0, 2 * np.pi, 2)
    off = np.c_[err * np.sin(2 * np.pi * t + ph[0]), err * np.cos(3 * np.pi * t + ph[1]), np.zeros(len(t))]
    return {"frames": [{"image": im.name, "xyz": (np.array([0.1 * k, 0, 1.4]) + o).tolist(), "sigma": [sigma, sigma, 0.3]}
                       for k, (im, o) in enumerate(zip(ims, off))]}


def test_fold_rough_route_no_false_alarm_but_true_fold_caught():
    good = _line_model()
    pri = _route_priors(good, 1.0)                              # 0.7~1 m 오차 동선
    al = {"n_priors": 100, "far_1m": 0, "resid_median_m": 0}
    m = fold.fold_metrics(good, al, priors=pri)
    old_far = m["far_1m"] / 100
    assert old_far > 0.2                                        # 예전 문턱(1 m, 20%)이면 헛경고
    assert m["far_m"] > 1.0 and fold.judge(m, 0.2, 1.0, 5, 0.2) == []
    # 진짜 접힘: 30장이 4 m 옆으로 -> 잡음, 문제 구간이 그 사진 번호
    bad = _line_model(bad=(40, 70), d=4.0)
    mb = fold.fold_metrics(bad, al, priors=pri)
    why = fold.judge(mb, 0.2, 1.0, 5, 0.2)
    assert why and mb["segments"][0]["range"] == "#41~#70" and mb["segments"][0]["resid_median_m"] > 3
    assert "#41~#70" in fold.where(mb)
    # 정확한 동선(sigma 0.5)에서는 예전처럼 1.5 m (작은 잔차가 문턱을 1 m 아래로 내리지 않음)
    mg = fold.fold_metrics(good, al, priors=_route_priors(good, 0.1))
    assert mg["far_m"] == 1.5 and mg["sigma_eff"] == 0.5


def test_fold_rotation_group_yaw_removed():
    m = _line_model(60)
    yaw = pair_verify._rotation_to_z(np.array([0, 0, 1.0]))     # 단위
    rz = fold._rz(np.radians(40))
    # 1차 조각 0 (사진 1~30) 은 요가 40° 틀리게 동선에 맞춰짐, 조각 1 은 맞음 -> 접힘 아님
    ref = {im.name: ((rz if k < 30 else yaw) @ im.R.T, im.center)
           for k, im in enumerate(sorted(m.images.values(), key=lambda im: im.name))}
    grp = {nm: (0 if k < 30 else 1) for k, nm in enumerate(sorted(ref))}
    r_old = fold.fold_metrics(m, {"n_priors": 60}, ref)
    r_new = fold.fold_metrics(m, {"n_priors": 60}, ref, ref_group=grp)
    assert r_old["rot_frac"] == 0.5 and r_new["rot_frac"] == 0.0 and r_new["rot_bad_raw"] == 30
    assert abs(abs(r_new["group_yaw_deg"]["0"]) - 40) < 0.5
    # 조각 안에서 일부만 반대로 놓임 (진짜 접힘) -> 그대로 잡음
    flip = np.diag([-1.0, -1.0, 1.0])
    ref2 = {nm: ((flip if 35 <= k < 55 else yaw) @ R, C) for k, (nm, (R, C)) in enumerate(sorted(ref.items()))}
    for k, nm in enumerate(sorted(ref)):
        if k < 30:
            ref2[nm] = (yaw @ m.images[k + 1].R.T, ref2[nm][1])
    r2 = fold.fold_metrics(m, {"n_priors": 60}, ref2, ref_group={nm: 0 for nm in ref2})
    assert r2["rot_bad"] == 20 and r2["segments"][0]["range"] == "#36~#55"


def test_fold_same_result_and_auto_retries():
    a = {"resid_median_m": 0.80, "far_frac": 0.30, "teleports": 1}
    assert fold.same_result(a, {"resid_median_m": 0.78, "far_frac": 0.31, "teleports": 2})
    assert not fold.same_result(a, {"resid_median_m": 0.40, "far_frac": 0.30, "teleports": 1})
    from indoorgs.config import parse
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    assert fold_retries(parse(base).register) == 0                       # pose_prior_mapper 2차
    assert fold_retries(parse({**base, "register": {"pass2_priors": False}}).register) == 1
    assert fold_retries(parse({**base, "register": {"pass2_mapper": "global"}}).register) == 1
    assert fold_retries(parse({**base, "register": {"fold_retries": 3}}).register) == 3


def test_config_refine_and_diagnose_checked():
    from indoorgs.config import ConfigError, parse
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    c = parse(base)
    assert c.register.refine_revisits and c.register.refine_schedule == [80.0, 40.0, 20.0, 10.0, 4.0]
    assert c.register.verify_unknown == "loose" and c.diagnose.revisit_check and c.diagnose.revisit_warn_px == 5.0
    assert c.diagnose.revisit_warn_m == 0.08
    for bad in ({"register": {"verify_unknown": "maybe"}}, {"register": {"refine_schedule": []}},
                {"register": {"refine_schedule": [10, -1]}}, {"register": {"verify_loose_gap": 1}},
                {"register": {"fold_retries": -1}}, {"diagnose": {"revisit_min_gap": 0}},
                {"diagnose": {"revisit_warn_px": "x"}}, {"diagnose": {"revisit_warn_m": 0}}, {"diagnose": {"nope": 1}},
                {"register": {"verify_unknown_max_m": -1}}):
        with pytest.raises(ConfigError):
            parse({**base, **bad})


# ---------------------------------------------------------------- diagnose 재방문 일관성
def test_diagnose_revisit_check_warns_on_double_image(tmp_path):
    from indoorgs.stages.diagnose import Diagnose
    root = make_project(tmp_path / "p", n_frames=N_IMG, extra_yaml="diagnose: {revisit_min_gap: 10}\n")
    ctx, logs = _ctx(root)
    col = ctx.paths.colmap
    col.mkdir(parents=True, exist_ok=True)
    make_db(ctx.paths.db)
    cm.write_model(make_model(), col / "sparse_aligned" / "0")
    cm.write_model(make_model(), ctx.paths.data_model)
    (ctx.paths.data / "images").mkdir(parents=True)
    (col / "register.json").write_text(json.dumps({"aligned": True, "mapper": "pose_prior_mapper",
                                                   "model": "sparse_aligned/0"}))
    res = Diagnose().run(ctx)
    assert res.ok, res.message
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    rv = d["revisit"]
    assert rv["warn"] and rv["median_px"] > 10 and rv["kinds"]["lookalike"] == 1 and rv["blocks"]
    assert any("이중상" in w for w in d["warnings"])
    assert len(d["excluded"]) < N_IMG / 2                          # 사진은 이 검사로 안 뺌
    # 어긋남 없는 모델 -> 통과
    cm.write_model(make_model(shift=np.zeros(3)), col / "sparse_ok" / "0")
    (col / "register.json").write_text(json.dumps({"aligned": True, "mapper": "pose_prior_mapper", "model": "sparse_ok/0"}))
    shutil.rmtree(ctx.paths.data_clean)
    assert Diagnose().run(ctx).ok
    rv = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))["revisit"]
    assert not rv["warn"] and rv["median_px"] < 1 and "통과" in rv["message"]


def test_diagnose_reports_register_fold_location(tmp_path):
    from indoorgs.stages.diagnose import Diagnose
    root = make_project(tmp_path / "p", n_frames=N_IMG, extra_yaml="diagnose: {revisit_check: false}\n")
    ctx, _ = _ctx(root)
    col = ctx.paths.colmap
    col.mkdir(parents=True, exist_ok=True)
    cm.write_model(make_model(shift=np.zeros(3)), ctx.paths.data_model)
    (ctx.paths.data / "images").mkdir(parents=True)
    seg = [{"range": "#300~#349", "bad": 40, "images": 50, "resid_median_m": 1.8, "rot_median_deg": None}]
    (col / "register.json").write_text(json.dumps({"aligned": True, "folded": True, "pass2_attempts": [
        {"chosen": True, "why": ["제약에서 2 m 넘는 사진 30% > 20%"], "fold": {"segments": seg}}]}))
    assert Diagnose().run(ctx).ok
    d = json.loads(ctx.paths.diagnose.read_text(encoding="utf-8"))
    assert any("접힘" in w and "#300~#349" in w for w in d["warnings"]) and d["revisit"] is None


# ---------------------------------------------------------------- runner: 로그를 줄마다 바로 씀
def test_runner_log_written_while_running(tmp_path):
    log = tmp_path / "t.log"
    code = "import time; print('first', flush=True); time.sleep(3); print('second', flush=True)"
    th = threading.Thread(target=runner.run, args=([sys.executable, "-c", code],), kwargs={"log_file": log})
    th.start()
    seen = False
    t0 = time.time()
    while time.time() - t0 < 2.5:
        if log.exists() and "first" in log.read_text(encoding="utf-8"):
            seen = True
            break
        time.sleep(0.05)
    th.join()
    assert seen, "실행 중에 로그에 줄이 안 써짐"
    assert "second" in log.read_text(encoding="utf-8")


def test_revisit_offset_along_baseline_seen_by_3d_not_epipolar(tmp_path):
    """복도 방향(기선 방향) 어긋남은 에피폴라로는 안 보임 -> 두 방문 3D 점 거리로 잡음 (합성 재방문 A1 seed 1: 20 cm, 0.5 px)."""
    make_db(tmp_path / "db.db", lookalike=False)
    m = make_model(shift=np.array([0.2, 0.0, 0.0]))
    pd = revisit.read_pairs(tmp_path / "db.db", m.cameras[1], min_gap=10)
    recs = revisit.assess(m, pd, 0.6)
    s = revisit.summarize(recs)
    assert s["median_px"] < 5 and abs(s["off_median_m"] - 0.2) < 0.01
    assert not revisit.blocks(recs, pd.names, block=10, warn_px=5)                       # 에피폴라만이면 놓침
    bl = revisit.blocks(recs, pd.names, block=10, warn_px=5, warn_m=0.08)
    assert bl and abs(bl[0]["off_median_m"] - 0.2) < 0.01
