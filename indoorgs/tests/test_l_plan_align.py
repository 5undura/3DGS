"""5번: 도면 벽을 축척·수평 기준으로 (walls/plan_align.py) + walls 기록 + merge 적용."""
import json
import math

import numpy as np
import pytest

from indoorgs import plyio, schemas
from indoorgs.colmap import model as cm
from indoorgs.project import Project
from indoorgs.schemas import parse_plan
from indoorgs.stages.base import StageContext
from indoorgs.stages.merge import Merge, plan_align_matrix
from indoorgs.stages.walls import model_identity
from indoorgs.walls import plan_align as pa
from indoorgs.walls.planes import planes_from_plan, plane_to_json
from a_fixtures import make_model

PLAN = {"version": 1, "units": "m", "rooms": [
    {"id": "A", "floor": [[0, 0], [12, 0], [12, 2.5], [0, 2.5]], "floor_z": 0.0, "ceiling_z": 2.6}], "doors": []}


def rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def sim(s, R, t):
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = t
    return M


def scene(s=0.952, tilt=1.0, t=(0.1, -0.05, 0.03), ids=None):
    """도면 면 -> 모델 좌표 면 (모델 = 도면을 Minv 로 옮긴 것: 동선 축척 오차 4.8%, 복도 축 둘레 tilt 도)."""
    planes = planes_from_plan(parse_plan(PLAN))
    Minv = sim(s, rot([1, 0.2, 0], tilt), np.asarray(t, float))
    fitted = [pa.apply_to_plane(Minv, p) for p in planes]
    infos = [{"id": p.id, "source": "fit" if ids is None or p.id in ids else "plan", "coverage": 0.8} for p in planes]
    cams = np.array([[x, 1.25, 1.4] for x in np.linspace(1, 11, 30)]) @ Minv[:3, :3].T + Minv[:3, 3]
    return planes, fitted, infos, cams, Minv


def test_recovers_scale_and_tilt():
    planes, fitted, infos, cams, Minv = scene()
    r = pa.fit_plan_align(planes, fitted, infos, centers=cams)
    assert r["apply"], r["message"]
    M = np.array(r["matrix_4x4"])
    E = M @ Minv                                         # 단위 행렬이어야 함
    np.testing.assert_allclose(E, np.eye(4), atol=2e-3)
    assert r["scale"] == pytest.approx(1 / 0.952, abs=1e-3)
    assert r["rot_deg"] == pytest.approx(1.0, abs=0.02)
    assert r["tilt_before_deg"] > 0.5 and r["tilt_after_deg"] < 0.02
    assert r["rms_before_m"] > 0.03 and r["rms_after_m"] < 0.002
    assert len(r["pairs"]) == 3                          # 옆벽, 끝벽, 바닥-천장
    # 변환한 면은 도면 면과 겹침
    for p, q in zip(planes, fitted):
        q2 = pa.apply_to_plane(M, q)
        assert abs(p.signed_dist(pa._center(q2))) < 3e-3 and float(p.n @ q2.n) > 0.99999


def test_offset_only_faces_do_not_set_rotation():
    """기울기를 안 맞춘 면(offset_only: 법선 = 도면 법선)은 회전에 안 씀 -> 회전은 나머지 면으로"""
    planes, fitted, infos, cams, Minv = scene(tilt=1.0)
    for i, q in zip(infos, fitted):
        if i["id"] in ("A:w0", "A:w2"):
            i["offset_only"] = True
    r = pa.fit_plan_align(planes, fitted, infos, centers=cams)
    assert r["rot_deg"] == pytest.approx(1.0, abs=0.05)


def test_wrong_face_dropped():
    planes, fitted, infos, cams, Minv = scene()
    k = next(i for i, p in enumerate(fitted) if p.id == "A:w1")
    fitted[k] = fitted[k].shifted(0.4)                   # 유리문 등 잘못 잡은 면 (40 cm 앞)
    r = pa.fit_plan_align(planes, fitted, infos, centers=cams)
    assert [d["id"] for d in r["dropped"]] == ["A:w1"]
    assert r["apply"] and r["scale"] == pytest.approx(1 / 0.952, abs=2e-3)


def test_needs_opposite_pair_and_sane_scale():
    planes, fitted, infos, cams, _ = scene(ids={"A:w0", "A:w1", "A:floor"})     # 쌍 없음
    r = pa.fit_plan_align(planes, fitted, infos, centers=cams)
    assert not r["apply"] and "쌍 없음" in r["message"]
    planes, fitted, infos, cams, _ = scene(s=0.7)
    r = pa.fit_plan_align(planes, fitted, infos, centers=cams)
    assert not r["apply"] and "축척" in r["message"]
    planes, fitted, infos, cams, _ = scene(ids=set())
    r = pa.fit_plan_align(planes, fitted, infos, centers=cams)
    assert not r["apply"] and r["matrix_4x4"] == np.eye(4).tolist()


def test_big_rotation_not_applied():
    planes, fitted, infos, cams, _ = scene(tilt=8.0)
    r = pa.fit_plan_align(planes, fitted, infos, centers=cams)
    assert r["rot_deg"] == 0.0 and "회전 안 함" in r["message"]


# ---------------- walls 단계 기록 ----------------
def test_walls_stage_records_plan_align(tmp_path, monkeypatch):
    from test_h_walls_stages import setup
    from indoorgs.stages import walls as walls_stage
    from indoorgs.walls import seed as seed_mod
    p, ctx, logs = setup(tmp_path, extra="walls: {seed: false}")
    res = walls_stage.Walls().run(ctx)
    assert res.ok, res.message
    d = schemas.read_json(ctx.paths.planes_json)
    pal = d["plan_align"]
    assert pal["enabled"] is True and "matrix_4x4" in pal and "rms_before_m" in pal
    assert any("도면 기준 변환" in m for m in logs)
    # 북쪽 벽만 5 cm 바깥 (폭 3.05 / 도면 3.0) -> 축척 1 근처, 회전 거의 0
    assert abs(pal["scale"] - 1) < 0.03 and pal["rot_deg"] < 0.5


# ---------------- merge 적용 ----------------
def merge_project(tmp_path, extra=""):
    root = tmp_path / "p"
    root.mkdir(parents=True)
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\n" + extra, encoding="utf-8")
    pr = Project(root)
    schemas.write_json(pr.plan_json, PLAN)
    sp = pr.section("a")
    schemas.write_json(sp.colmap / "register.json", {"version": 1, "mapper": "pose_prior_mapper"})
    cm.write_model(make_model(10), sp.data_clean / "sparse" / "0")
    planes, fitted, infos, cams, Minv = scene()
    r = pa.fit_plan_align(planes, fitted, infos, centers=cams)
    sp.walls.mkdir(parents=True, exist_ok=True)
    schemas.write_json(sp.planes_json, {"version": 1, "planes": [plane_to_json(q) for q in fitted], "fit": infos,
                                        "source_identity": model_identity(sp.data_clean / "sparse" / "0"),
                                        "plan_align": {**r, "enabled": True}})
    P = np.array([[1.0, 1.0, 1.0], [5.0, 2.0, 0.5], [10.0, 0.5, 2.0]]) @ Minv[:3, :3].T + Minv[:3, 3]
    ply = plyio.make(len(P), plyio.brush_names(0))
    for i, k in enumerate("xyz"):
        ply.data[k] = P[:, i]
    ply.data["opacity"] = 4.0
    ply.data["rot_0"] = 1
    ply.data["scale_0"] = ply.data["scale_1"] = ply.data["scale_2"] = np.log(0.01)
    plyio.write(sp.train_run("brush", "default") / "splat.ply", ply)
    return Project(root), Minv


def test_merge_applies_plan_align(tmp_path):
    pr, Minv = merge_project(tmp_path, extra="merge: {far_crop: false}\n")  # 가짜 카메라가 x=10 점과 8 m 넘게 떨어짐
    res = Merge().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)["sections"]["a"]
    assert lay["source"] == "floorplan+walls" and "축척" in lay["plan_align"]
    out = plyio.read(pr.building_ply)
    np.testing.assert_allclose(out.xyz, [[1.0, 1.0, 1.0], [5.0, 2.0, 0.5], [10.0, 0.5, 2.0]], atol=5e-3)
    # 가우시안 크기도 축척만큼 (log 에 더함)
    assert float(np.exp(out.data["scale_0"][0])) == pytest.approx(0.01 / 0.952, rel=1e-3)


def test_merge_skips_plan_align_when_scale_far(tmp_path):
    # 도면이 거칠어 축척이 1 에서 많이 벗어나면 안 씀 (12-03 5차 복도 2: x1.119 -> 이음부 2 m 어긋남)
    pr, _ = merge_project(tmp_path, extra="merge: {plan_align_max_scale: 0.03}\n")
    res = Merge().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)
    assert lay["sections"]["a"]["source"] == "floorplan" and "안 씀" in lay["sections"]["a"]["plan_align"]


def test_merge_skips_plan_align_when_off_or_stale(tmp_path):
    pr, _ = merge_project(tmp_path, extra="walls: {plan_align: false}\n")
    M, why = plan_align_matrix(pr, pr.section("a"))
    assert M is None and "꺼짐" in why
    res = Merge().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok
    assert schemas.read_json(pr.layout_json)["sections"]["a"]["source"] == "floorplan"
    pr2, _ = merge_project(tmp_path / "x")
    cm.write_model(make_model(9), pr2.section("a").data_clean / "sparse" / "0")    # diagnose 를 다시 돌림
    M, why = plan_align_matrix(pr2, pr2.section("a"))
    assert M is None and "다름" in why


def test_seethrough_stats_in_train_stats(tmp_path):
    """도면 좌표 구간이면 학습 PLY 의 벽 비침 % (맞춘 면만). planes.json 이 낡았으면 None."""
    from test_h_walls_stages import setup
    from indoorgs.stages import walls as walls_stage
    p, ctx, logs = setup(tmp_path, extra="walls: {seed: false}")
    assert walls_stage.Walls().run(ctx).ok
    ply = plyio.make(10, plyio.brush_names(0))          # 거의 빈 PLY -> 보이는 벽은 거의 다 비침
    ply.data["rot_0"] = 1
    ply.data["opacity"] = 4.0
    ply.data["scale_0"] = ply.data["scale_1"] = ply.data["scale_2"] = np.log(0.01)
    f = tmp_path / "s.ply"
    plyio.write(f, ply)
    see = walls_stage.seethrough_stats(ctx, f)
    assert see is not None and see["walls_pct"] > 95 and see["faces"]
    nv = see["novel"]                                   # 12-04: 새 시점 비침 (면 종류별)
    assert nv["walls_pct"] > 95 and nv["views"] > 0 and nv["strict_cover"] == 0.9
    assert {"walls_pct", "floor_pct", "ceiling_pct", "all_pct", "walls_pct_strict", "faces"} <= set(nv)
    assert "per_view" not in nv
    cm.write_model(make_model(9), ctx.paths.data_clean / "sparse" / "0")     # diagnose 다시 -> planes.json 낡음
    assert walls_stage.seethrough_stats(ctx, f) is None
