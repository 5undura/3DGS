"""12-01 실제 영상(복도 1·2) 뒤 고침: 합치기 이음부(seams.py: 바닥 수평·벽 방향·이음부 이동·촬영 위치 나누기),
LichtFeld 정리 기본 끔(cleanup.enabled auto), fill 입력 대조, GUI 만들기 전 확인(run/plan)."""
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from indoorgs import config, plyio, schemas, seams
from indoorgs.colmap import model as cm
from indoorgs.fillcore import align
from indoorgs.project import Project

PLAN = {"version": 1, "units": "m", "rooms": [
    {"id": "A", "floor": [[0, 0], [22, 0], [22, 2], [0, 2]], "floor_z": 0, "ceiling_z": 2.6},
    {"id": "B", "floor": [[20, 2], [22, 2], [22, 12], [20, 12]], "floor_z": 0, "ceiling_z": 2.6}],
    "doors": [{"id": "AB", "rooms": ["A", "B"], "center": [21, 2], "width": 2.0, "height": 2.4}]}
WALLS = [((0, 0), (22, 0)), ((0, 2), (20, 2)), ((0, 0), (0, 2)), ((22, 0), (22, 12)), ((20, 2), (20, 12)),
         ((20, 12), (22, 12))]


def scene(rng, sp=0.05, noise=0.01, xmin=0.0, ymax=12.0):
    """ㄱ자 복도 (A x 0~22 y 0~2, B x 20~22 y 2~12) 벽·바닥 점. 게시판 두 개 (5 cm 튀어나옴)."""
    P = []
    for a, b in WALLS:
        a, b = np.array(a, float), np.array(b, float)
        L = np.linalg.norm(b - a)
        t, z = np.meshgrid(np.arange(0, L, sp), np.arange(0, 2.6, sp))
        X = a + np.outer(t.ravel() / L, b - a)
        P.append(np.c_[X, z.ravel()])
    for x0, x1, y0, y1 in ((0, 22, 0, 2), (20, 22, 2, 12)):
        x, y = np.meshgrid(np.arange(x0, x1, sp), np.arange(y0, y1, sp))
        P.append(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)])
    y, z = np.meshgrid(np.arange(5, 6, sp), np.arange(0.9, 1.7, sp))
    P.append(np.c_[np.full(y.size, 21.95), y.ravel(), z.ravel()])               # 게시판 (B 동쪽 벽)
    x, z = np.meshgrid(np.arange(15, 16.2, sp), np.arange(0.9, 1.7, sp))
    P.append(np.c_[x.ravel(), np.full(x.size, 0.05), z.ravel()])               # 게시판 (A 남쪽 벽)
    P = np.concatenate(P)
    P = P[(P[:, 0] >= xmin) & (P[:, 1] <= ymax)]
    return P + rng.normal(0, noise, P.shape)


def rigid(yaw=0.0, tilt=0.0, dz=0.0, shift=(0.0, 0.0), pivot=(21.0, 1.0, 0.0)):
    E = seams.rot_z(yaw, pivot)
    a = math.radians(tilt)
    R = np.eye(4)
    R[1:3, 1:3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    c = np.asarray(pivot, float)
    R[:3, 3] = c - R[:3, :3] @ c
    S = np.eye(4)
    S[:2, 3] = shift
    S[2, 3] = dz
    return S @ R @ E


PLAN_OBJ = schemas.parse_plan(PLAN)


# ---------------- 1) 바닥 수평 ----------------
def test_level_floor_recovers_tilt_and_height():
    rng = np.random.default_rng(0)
    P = scene(rng)
    E = rigid(tilt=0.4, dz=0.12, pivot=(10, 1, 0))
    L, rec = seams.level_floor(align.apply(E, P), PLAN_OBJ)
    assert rec["applied"] and rec["tilt_deg"] == pytest.approx(0.4, abs=0.03) and rec["dz_m"] == pytest.approx(-0.12, abs=0.03)
    M = L @ E
    floor = P[np.abs(P[:, 2]) < 0.03]
    Z = align.apply(M, floor)[:, 2] - floor[:, 2]
    assert np.abs(np.median(Z)) < 0.005 and np.percentile(np.abs(Z), 95) < 0.01
    assert math.degrees(math.acos(M[2, 2])) < 0.03


def test_level_floor_corridor_only_and_refusals():
    rng = np.random.default_rng(1)
    P = scene(rng, ymax=2.0)
    P = P[P[:, 0] < 19]                                     # 곧은 복도만 (폭 2 m)
    _, rec = seams.level_floor(align.apply(rigid(tilt=0.4, pivot=(10, 1, 0)), P), PLAN_OBJ)
    assert rec["applied"]                                   # 옆 기울기도 (폭 2 m = 0.5 m 칸 4개)
    _, rec = seams.level_floor(align.apply(rigid(dz=0.5), P), PLAN_OBJ)         # 0.45 m 창 밖 -> 바닥 못 찾음
    assert not rec["applied"]
    U = np.c_[rng.uniform(0, 20, 50000), rng.uniform(0, 2, 50000), rng.uniform(0, 2.6, 50000)]
    L, rec = seams.level_floor(U, PLAN_OBJ)                 # 바닥 봉우리 없는 점 -> 안 고침
    assert not rec["applied"] and np.allclose(L, np.eye(4))


# ---------------- 2) 수평 회전 ----------------
def test_yaw_to_plan():
    rng = np.random.default_rng(2)
    P = scene(rng)
    for yaw in (4.9, -3.0):
        Q = seams.wall_band(align.apply(rigid(yaw=yaw, pivot=(10, 1, 0)), P), PLAN_OBJ)
        got, rec = seams.yaw_to_plan(Q, PLAN_OBJ)
        assert rec["applied"] and got == pytest.approx(-yaw, abs=0.1), rec
    got, rec = seams.yaw_to_plan(seams.wall_band(align.apply(rigid(yaw=12), P), PLAN_OBJ), PLAN_OBJ)
    assert got == 0 and not rec["applied"] and "한도" in rec["reason"]
    assert seams.plan_angles(PLAN_OBJ) == pytest.approx([0.0, 90.0], abs=0.05) or \
        sorted(seams.plan_angles(PLAN_OBJ)) == pytest.approx([0.0, 90.0], abs=0.05)


# ---------------- 3) 이음부 이동 ----------------
def test_seam_shift_recovers_corner_and_refuses_corridor_axis():
    rng = np.random.default_rng(3)
    A = seams.wall_band(scene(rng, ymax=6), PLAN_OBJ)                  # 복도 A + B 아래쪽
    B = seams.wall_band(scene(rng, xmin=14), PLAN_OBJ)                 # 이음부 근처 A + B
    d, rec = seams.seam_shift(B + [0.3, 1.2], A, 0.0)
    assert rec["applied"] and rec["used_uv"] == [True, True]
    assert d == pytest.approx([-0.3, -1.2], abs=0.02)
    # 곧은 복도만 겹치면 길이 방향(x)은 안 정해짐 -> 그 축은 0, 폭 방향만
    C1 = seams.wall_band(scene(rng, ymax=2.0), PLAN_OBJ)
    C1 = C1[(C1[:, 0] > 2) & (C1[:, 0] < 12)]
    C2 = C1 + rng.normal(0, 0.01, C1.shape)
    C2 = C2[(C2[:, 0] > 5) & (C2[:, 0] < 9)]
    d, rec = seams.seam_shift(C2 + [0.5, 0.15], C1, 0.0)
    assert rec["used_uv"] == [False, True] and d[0] == 0.0 and d[1] == pytest.approx(-0.15, abs=0.02)
    d, rec = seams.seam_shift(B + [30, 0], A, 0.0)                     # 겹치지 않음
    assert not rec["applied"] and "부족" in rec["reason"]


def test_planar_drops_tilt_and_height():
    T = rigid(yaw=1.0, tilt=0.5, dz=0.12, shift=(0.05, -0.03), pivot=(0, 0, 1))
    M = seams.planar(T, (0.0, 0.0, 1.0))
    assert M[2, 3] == 0 and np.allclose(M[2, :3], [0, 0, 1]) and np.allclose(M[:3, 2], [0, 0, 1])
    assert math.degrees(math.atan2(M[1, 0], M[0, 0])) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(align.apply(M, np.array([[0, 0, 1.0]]))[0, :2],
                               align.apply(T, np.array([[0, 0, 1.0]]))[0, :2], atol=1e-9)


# ---------------- 4) 나누기 ----------------
def track(kind, step=0.05):
    s = np.arange(0, 20.0001, step)
    if kind == "A":
        x = np.r_[1 + s, 21 - s]
        return np.c_[x, np.ones(len(x)), np.full(len(x), 1.4)], np.r_[np.tile([1.0, 0, 0], (len(s), 1)),
                                                                        np.tile([-1.0, 0, 0], (len(s), 1))]
    s = s[s <= 10]
    y = np.r_[1.5 + s, 11.5 - s]
    return np.c_[np.full(len(y), 21.0), y, np.full(len(y), 1.4)], np.r_[np.tile([0, 1.0, 0], (len(s), 1)),
                                                                         np.tile([0, -1.0, 0], (len(s), 1))]


def test_split_owner_nearest_trajectory_band_and_bias():
    cams = [track("A"), track("B")]
    P = np.array([[5.0, 0.0, 1.0], [21.0, 8.0, 1.0], [15.0, 1.0, 1.0], [21.0, 11.9, 1.0]])
    o, rec = seams.split_owner(P, cams, band=0.0)
    assert o.tolist() == [0, 1, 0, 1] and rec["seam_points"] == 0
    o, _ = seams.split_owner(P, [cams[0], None], band=0.5)            # 카메라 없는 구간은 주인이 못 됨
    assert o.tolist() == [0, 0, 0, 0]
    assert (seams.split_owner(P, [None, None])[0] == -1).all()
    # 이음부: 거리 차이 0.17 m -> 본 시점이 많은 쪽. A 끝 벽(x 22)은 A 가 정면으로 오래 봄 (16), B 는 옆으로 지나감 (12)
    Q = np.array([[21.95, 1.6, 1.2]])
    o0, _ = seams.split_owner(Q, cams, band=0.0)
    o1, rec = seams.split_owner(Q, cams, band=0.5)
    assert o0.tolist() == [1] and o1.tolist() == [0] and rec["seam_by_views"] == 1
    # bias: B 거리에서 2 m 빼면 A 끝 근처도 B 것
    o2, _ = seams.split_owner(np.array([[19.5, 1.0, 1.0]]), cams, band=0.0, bias=[0.0, -2.0])
    assert o2.tolist() == [1]


def test_thin_views():
    C, F = track("A")
    c2, f2 = seams.thin_views(C, F)
    assert len(c2) < len(C) / 4 and len(c2) >= 2 * 80                 # 25 cm x 방향 2개 (왕복)


# ---------------- merge 통합: 카메라(정합 모델)가 있는 두 구간 ----------------
def look_R(f):
    f = np.asarray(f, float)
    down = np.array([0, 0, -1.0])
    right = np.cross(down, f)
    return np.array([right, down, f])                                  # 행 = 카메라 축의 월드 방향 (cam_from_world)


def write_cams(folder: Path, C, F, step=10):
    cams = {1: cm.Camera(1, 1, 64, 48, np.array([50.0, 50.0, 32.0, 24.0]))}
    images = {}
    for i, (c, f) in enumerate(zip(C[::step], F[::step])):
        R = look_R(f)
        q = plyio.mat_to_quat(R[None])[0]
        images[i + 1] = cm.Image(i + 1, q, -R @ c, 1, f"f_{i + 1:05d}.jpg", np.zeros((0, 2)), np.zeros(0, np.int64))
    cm.write_model(cm.Model(cams, images, {}, None, None), folder)


def splats(P):
    p = plyio.make(len(P), plyio.brush_names(0))
    for i, k in enumerate("xyz"):
        p.data[k] = P[:, i]
    p.data["opacity"] = 4.0
    p.data["rot_0"] = 1
    return p


def seam_project(tmp_path, extra=""):
    root = tmp_path / "p"
    root.mkdir(parents=True)
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\n  - {name: b, video: b.mp4}\n" + extra,
                                       encoding="utf-8")
    pr = Project(root)
    schemas.write_json(pr.plan_json, PLAN)
    rng = np.random.default_rng(5)
    E = rigid(yaw=5.0, tilt=0.4, dz=0.12, shift=(0.3, 1.2))           # b 정합 오차 (실제 복도 1 과 같은 크기)
    for n, kw, M in (("a", dict(ymax=6), np.eye(4)), ("b", dict(xmin=14), E)):
        sp = pr.section(n)
        schemas.write_json(sp.colmap / "register.json", {"version": 1, "mapper": "pose_prior_mapper"})
        C, F = track(n.upper())
        Cm, Fm = align.apply(M, C), F @ M[:3, :3].T
        write_cams(sp.data_clean / "sparse" / "0", Cm, Fm)
        plyio.write(sp.train_run("brush", "default") / "splat.ply", splats(align.apply(M, scene(rng, **kw))))
    return Project(root), E


def test_merge_aligns_and_splits(tmp_path):
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.merge import Merge
    # 1.2 m 어긋남 = 체크포인트 전(12-01) 크기 -> 예전 한도 2.5 m 로 (기본 0.5 는 12-03 5차 기준)
    pr, E = seam_project(tmp_path, "merge: {seam_max_shift: 2.5, seam_max_yaw: 8.0}\n")
    logs = []
    res = Merge().run(StageContext(pr, None, None, logs.append))
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)
    a, b = lay["sections"]["a"], lay["sections"]["b"]
    assert b["level"]["applied"] and b["seam"]["yaw"]["applied"] and b["seam"]["shift"]["applied"]
    assert "+seam" in b["source"]
    M = np.array(b["matrix_4x4"]) @ E                                  # b 의 남은 오차 (정답 = 단위 행렬)
    G = scene(np.random.default_rng(9), xmin=19, ymax=5)
    err = np.linalg.norm(align.apply(M, G) - G, axis=1)
    assert np.median(err) < 0.03 and np.percentile(err, 95) < 0.05, (np.median(err), b)
    # 나누기: 각자 카메라 가까운 쪽만, 개수 기록, 합친 수 = 남긴 수 합
    for s in (a, b):
        assert s["split"]["applied"] and s["split"]["kept"] == s["count"] and s["split"]["dropped"] > 0
    assert lay["count"] == a["count"] + b["count"]
    out = plyio.read(pr.building_ply).xyz
    xa, xb = out[:a["count"]], out[a["count"]:]
    assert not np.any((xa[:, 1] > 4.5))                                # B 복도 깊은 곳은 a 에서 빠짐
    assert not np.any((xb[:, 0] < 17))                                 # A 복도 먼 곳은 b 에서 빠짐
    assert any("나누기" in n for n in lay["notes"])


def test_merge_split_off_and_old_crop(tmp_path):
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.merge import Merge
    pr, _ = seam_project(tmp_path, "merge: {split: off, seam_align: false, level_floor: false, door_icp: false}\n")
    assert Merge().run(StageContext(pr, None, None, lambda m: None)).ok
    lay = schemas.read_json(pr.layout_json)
    assert "split" not in lay["sections"]["a"] and lay["sections"]["b"]["source"] == "floorplan"
    assert any("merge.split off" in n for n in lay["notes"])
    n_all = lay["count"]
    pr2, _ = seam_project(tmp_path / "x", "merge: {crop_to_scope: true}\n")      # 예전 방 자르기 + 나누기
    assert Merge().run(StageContext(pr2, None, None, lambda m: None)).ok
    lay2 = schemas.read_json(pr2.layout_json)
    s = lay2["sections"]["a"]
    assert s["crop"]["applied"] and s["split"]["kept"] == s["count"] and lay2["count"] < n_all


# ---------------- 정리: 학습기별 기본 ----------------
def test_cleanup_auto_by_trainer():
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    c = config.parse(base)
    assert c.cleanup.enabled == "auto" and config.cleanup_on(c)                       # Brush: 켬 (예전 그대로)
    c = config.parse({**base, "train": {"trainer": "lichtfeld"}})
    assert not config.cleanup_on(c)                                                     # LichtFeld: 끔 (벽 번짐)
    c = config.parse({**base, "train": {"trainer": "lichtfeld"}, "cleanup": {"enabled": True}})
    assert config.cleanup_on(c)                                                         # 적으면 그대로
    assert not config.cleanup_on(config.parse({**base, "cleanup": {"enabled": False}}))
    assert config.parse({**base, "cleanup": {"enabled": None}}).cleanup.enabled == "auto"
    with pytest.raises(config.ConfigError, match="cleanup.enabled"):
        config.parse({**base, "cleanup": {"enabled": "maybe"}})


def test_lichtfeld_skips_cleanup_and_fill_uses_raw(tmp_path):
    """LichtFeld 기본: cleanup 건너뜀 -> fill·merge 입력 = splat.ply. 예전에 정리한 것으로 만든 fill 은 낡은 것으로 봄."""
    from indoorgs.stages import finetune, snap
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.fill import Fill, fill_valid
    root = tmp_path / "p"
    root.mkdir()
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\ntrain: {trainer: lichtfeld}\n",
                                       encoding="utf-8")
    pr = Project(root)
    sp = pr.section("a")
    run = sp.train_run("lichtfeld", "default")
    plyio.write(run / "splat.ply", splats(np.zeros((3, 3))))
    plyio.write(run / snap.CLEAN_PLY, splats(np.zeros((2, 3))))                       # 예전 (정리 켰을 때)
    schemas.write_json(run / snap.CLEAN_JSON, {"version": 1, "input": "splat.ply"})
    ctx = StageContext(pr, pr.cfg.sections[0], sp, lambda m: None)
    assert not snap.Cleanup().applies(ctx)
    assert snap.train_ply(ctx) == run / "splat.ply"
    plyio.write(sp.fill_ply, splats(np.zeros((4, 3))))
    schemas.write_json(sp.fill / "fill.json", {"version": 1, "source": str(run / snap.CLEAN_PLY)})
    assert not fill_valid(pr, sp) and not Fill().is_done(ctx)
    assert finetune.section_ply(pr, sp) == run / "splat.ply"                          # merge 도 원본
    schemas.write_json(sp.fill / "fill.json", {"version": 1, "source": "C:\\x\\" + run.name + "\\splat.ply"})
    os.utime(sp.fill_ply, (run.stat().st_mtime + 10,) * 2)
    assert fill_valid(pr, sp) and finetune.section_ply(pr, sp) == sp.fill_ply           # Windows 경로도 같은 파일로 봄


# ---------------- GUI: 만들기 전 확인 ----------------
def test_run_plan_warns_restart(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from indoorgs.gui import workspace
    from indoorgs.gui.server import create_app
    root = tmp_path / "demo"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "demo", root)
    pr = Project(root)
    pr.logs.mkdir(parents=True, exist_ok=True)
    (pr.logs / "room_b117_register.log").write_text("[10:00:00] register: 시작\n", encoding="utf-8")   # 중단된 정합
    plan = workspace.run_plan(pr)
    txt = {s["section"]: s["text"] for s in plan["sections"]}
    assert "사진 위치 맞추기 처음부터 다시 (2시간~7시간)" in txt["room_b117"]
    assert "사진 위치 맞추기 처음부터 (2시간~7시간)" in txt["corridor1"]
    assert plan["long"] and plan["text"].endswith(plan["text"].splitlines()[-1]) and "대략" in plan["text"]
    one = workspace.run_plan(pr, "room_b117", "register")
    assert [s["section"] for s in one["sections"]] == ["room_b117"]
    assert [r["stage"] for r in one["sections"][0]["stages"]][-1] == "register"
    c = TestClient(create_app(root))
    r = c.get("/api/run/plan", params={"section": "room_b117"})
    assert r.status_code == 200 and "처음부터 다시" in r.json()["text"]
    assert c.get("/api/run/plan", params={"section": "zz"}).status_code == 404
    assert c.get("/api/run/plan", params={"until": "zz"}).status_code == 400


def test_gui_cleanup_auto_setting(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    root = tmp_path / "demo"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "demo", root)
    c = TestClient(create_app(root))
    s = c.get("/api/settings/post").json()["cleanup"]
    assert s["enabled"] is True and s["effective"] and s["auto_trainers"] == ["brush"]     # 데모는 true 로 적혀 있음
    r = c.put("/api/settings/post", json={"cleanup": {"enabled": False}})
    assert r.status_code == 200 and r.json()["cleanup"]["enabled"] is False and not r.json()["cleanup"]["effective"]
    r = c.put("/api/settings/post", json={"cleanup": {"enabled": "auto"}})
    assert r.status_code == 200 and r.json()["cleanup"]["enabled"] == "auto"
    assert config.load(root / "project.yaml").cleanup.enabled == "auto"
    assert c.put("/api/settings/post", json={"cleanup": {"enabled": "x"}}).status_code == 400
