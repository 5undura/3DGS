"""갔다가 돌아오는 자세 구간 (colmap/excursion.py): 바깥 자세 고치기 + 진단 (12-04, 복도 1 external #612~618)."""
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
    """복도 1 흉내: 걷다가 멈추고(cm 떨림), 90° 돌고, 제자리에서 빨리 180° 돌기, 천천히 둘러보기. (names, R_wc, C)."""
    rng = np.random.default_rng(seed)
    R, C = [], []
    pos, yaw = np.array([0.0, 0.0, 1.4]), 0.0
    for k in range(n):
        if 40 <= k < 60:                      # 멈춤 (떨림 3 mm)
            v, dyaw = 0.0, 0.0
        elif 80 <= k < 86:                    # 걸으며 90° 꺾기 (15°/장)
            v, dyaw = 0.03, 15.0
        elif 120 <= k < 126:                  # 제자리 180° 빨리 돌기 (30°/장)
            v, dyaw = 0.0, 30.0
        elif 160 <= k < 180:                  # 천천히 둘러보기 (좌우 25°)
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


# ---------------------------------------------------------------- 1. 찾기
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
    R1, C1 = inject_excursion(R, C, 100, 104)               # 이웃은 cm, 5장이 1.4 m·40°
    R1, C1 = rotate_block(R1, C1, 190, 24)                  # 10% 가 90° (복도 2)
    r = xc.find_excursions(nm, R1, C1)
    assert len(r["short"]) == 1 and len(r["long"]) == 1
    s, lg = r["short"][0], r["long"][0]
    assert s["images"] == nm[100:105] and s["kind"] == "both" and s["enter_ratio"] > 6 and s["leave_ratio"] > 6
    assert lg["images"] == nm[190:214] and lg["kind"] in ("rot", "both") and lg["enter_deg"] == pytest.approx(90, abs=3)
    # 회전만 틀린 짧은 구간 (위치는 맞음)
    R2 = R.copy()
    for k in range(30, 33):
        R2[k] = _rz(40.0) @ R2[k]
    r = xc.find_excursions(nm, R2, C)
    assert [x["images"] for x in r["short"]] == [nm[30:33]] and r["short"][0]["kind"] == "rot"


def test_unordered_input_and_frame_gaps():
    nm, R, C = corridor()
    R1, C1 = inject_excursion(R, C, 100, 104)
    keep = [k for k in range(len(nm)) if k % 7 != 3]                    # 정합 안 된 사진 (순번 간격 2)
    perm = np.random.default_rng(1).permutation(keep)
    r = xc.find_excursions([nm[k] for k in perm], R1[perm], C1[perm])
    assert len(r["short"]) == 1 and set(r["short"][0]["images"]) == {nm[k] for k in range(100, 105) if k in keep}


# ---------------------------------------------------------------- 2. 바깥 자세 고치기
def test_clean_external_interpolates_short_and_marks_long_uncertain():
    nm, R, C = corridor()
    R1, C1 = rotate_block(*inject_excursion(R, C, 100, 104), 190, 24)
    E = {n: (R1[k], C1[k]) for k, n in enumerate(nm)}
    E2, unc, st = xc.clean_external(E, nm)
    assert st["short"] == 1 and st["long"] == 1 and st["interpolated"] == 5 and st["uncertain"] == 24
    assert unc == set(nm[190:214])
    for k in range(100, 105):
        assert np.linalg.norm(E2[nm[k]][1] - C[k]) < 0.05
        assert xc.rot_err_deg(E2[nm[k]][0], R[k]) < 2.0
    assert all(E2[n] is E[n] for n in nm if n not in set(nm[100:105]))
    assert {s["action"] for s in st["segments"]} == {"interpolated", "uncertain"}
    # 깨끗한 자세는 그대로
    E0 = {n: (R[k], C[k]) for k, n in enumerate(nm)}
    E3, unc3, st3 = xc.clean_external(E0, nm)
    assert unc3 == set() and st3["interpolated"] == 0 and all(E3[n] is E0[n] for n in nm)


def _dbd(nm, R, C, f=500.0, n_pts=60, seq=3, seed=0):
    """앞뒤 짝(순번 seq 안) 일치점이 든 anchored.DbData (정답 자세로 투영)."""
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
                ok &= (np.abs(uv[:, 0] - 320) < 320) & (np.abs(uv[:, 1] - 240) < 240)      # 두 사진에 다 보이는 점만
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
    assert good["pairs"] > 300 and good["bad"] == 0 and good["steps"] == set()       # 빠른 돌기(30°/장)도 안 걸림
    # 바깥 자세가 #60~#69 에서 30° 틀림 (걸음마다 회전은 작게 흐려 둠: 궤적만으로는 안 보이는 경우)
    Rb = R.copy()
    for k in range(60, 70):
        Rb[k] = _rz(30.0) @ Rb[k]
    bad = xc.db_rotation_check(dbd, nm, {n: Rb[k] for k, n in enumerate(nm)}, K, np.zeros(4))
    assert bad["steps"] == {(nm[59], nm[60]), (nm[69], nm[70])}
    r = xc.find_excursions(nm, Rb, C, extra_rot=bad["steps"])
    assert [s["images"] for s in r["short"]] == [nm[60:70]]


# ---------------------------------------------------------------- 3. 진단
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
    # 원본 프레임 번호 간격이 고르지 않음 (pick_best: 흐린 곳은 1초 넘게 건너뜀) -> 들어가는 걸음이 30 프레임 간격
    nm = [f"f_{k + 1:05d}_{(k * 6 + (24 if k >= 60 else 0) + (24 if k >= 66 else 0)):06d}.jpg" for k in range(120)]
    R1, C1 = inject_excursion(R, C, 60, 65, dm=1.3, yaw=40.0)
    m = _model(nm, R1, C1)
    ims = list(m.images.values())
    old_t = find_teleports([i.name for i in ims], np.array([i.center for i in ims]))
    old_r = find_rotation_jumps([i.name for i in ims], [i.R for i in ims])
    old = {x["from"] for x in old_t} | {x["to"] for x in old_t} | {x["image"] for x in old_r["spikes"]}
    for t in old_r["jumps"]:
        old |= {t["from"], t["to"]}
    assert not set(nm[60:66]) <= old                       # 예전 검사만으로는 6장을 다 못 뺌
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
    assert "갔다 온 구간 1곳" in res.message
    # 맞는 사진은 안 뺌 (예전 순간이동 검사가 앞뒤 양쪽을 빼던 것과 달리)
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
    assert bad == set(nm[60:65]) and not ok and not unk          # 앞뒤 정상 사진 예측과 1.4 m 다름 -> 다시 붙일 대상


# ---------------------------------------------------------------- 4. register.mode external
def _excursion_mutate(R, C):
    R, C = R.copy(), C.copy()
    for k in range(10, 15):
        R[k] = _rz(40.0) @ R[k]
        C[k] = C[k] + np.array([1.0, 1.0, 0.0])
    return R, C


def test_register_external_cleans_excursion_before_init(tmp_path, monkeypatch):
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch, mutate=_excursion_mutate)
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
    np.testing.assert_allclose(Cs[:, 0], 0.1 * np.arange(30), atol=1e-3)          # 5장이 직선 위로 돌아옴
    np.testing.assert_allclose(Cs[:, 1], 0.0, atol=1e-3)
    assert len(vp[0][1].poses) == 25                    # 보간한 사진은 짝 정리 기준에서 뺌 (그 짝은 남김)
    nm_ = fake.names()                                  # 보간·uncertain 이 있으면 BA 전에 image_registrator 로 먼저 붙임
    assert nm_.index("image_registrator") < nm_.index("bundle_adjuster") and nm_.count("image_registrator") == 2
    assert (col / "external" / "pre_registered").is_dir()
    assert any("바깥 자세 고치기" in m and "#11~#15" in m for m in logs)
    assert info["external_settings"]["external_clean"] is True


def test_register_external_long_block_uncertain_and_clean_off(tmp_path, monkeypatch):
    def block(R, C):
        R, C = R.copy(), C.copy()
        piv = C[12].copy()
        for k in range(12, 20):
            R[k] = _rz(90.0) @ R[k]
            C[k] = piv + _rz(90.0) @ (C[k] - piv)
        return R, C
    root, ctx, logs, names, fake, vp, wrote = _ext_setup(tmp_path, monkeypatch, mutate=block,
                                                          yaml=", external_clean_db: false")
    from indoorgs.stages.register import Register
    orig = xc.clean_external
    monkeypatch.setattr(xc, "clean_external", lambda E, order, extra_rot=None: orig(E, order, extra_rot, max_short=4))
    assert Register().run(ctx).ok
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    ex = info["external"]
    assert ex["cleaned"]["long"] == 1 and ex["uncertain"]["images"] == 8 and "db_check" not in ex
    init = cm.read_model(ctx.paths.colmap / "external" / "init")
    assert {im.name for im in init.images.values()} == set(names) - set(names[12:20])   # 초기 모델에서 뺌
    assert ex["uncertain"]["registered"] == 8          # FakeRunner 의 마무리 모델은 30장 다 있음 (image_registrator 가 붙인 셈)
    # 끄면 예전 그대로
    root2, ctx2, logs2, names2, *_ = _ext_setup(tmp_path / "off", monkeypatch, mutate=block,
                                                yaml=", external_clean: false")
    assert Register().run(ctx2).ok
    ex2 = json.loads((ctx2.paths.colmap / "register.json").read_text(encoding="utf-8"))["external"]
    assert "cleaned" not in ex2 and len(cm.read_model(ctx2.paths.colmap / "external" / "init").images) == 30


def test_config_external_clean_validation(tmp_path):
    from indoorgs.config import ConfigError
    from indoorgs.project import Project
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: external, external_clean: 1}\n")
    with pytest.raises(ConfigError):
        Project(root)
