"""12-02 사람이 고치는 흐름: 접힌 사진 구간 알림(시간·구간) -> 체크포인트 -> 이 구간만 다시 맞추기(realign.py, 매칭 그대로),
이음부 2.5 m 넘게 어긋남 -> 위치 손보기(manual_offset.json, merge 가 자동 맞춤 앞에 곱함)."""
import json
import os
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from indoorgs import realign, schemas, seams
from indoorgs.colmap import runner
from indoorgs.fillcore import align
from indoorgs.gui import workspace
from indoorgs.project import Project
from indoorgs.stages import register as reg
from indoorgs.stages.base import StageContext
from indoorgs.stages.merge import Merge, manual_matrix
from a_fixtures import FakeRunner, arg, colmap_handlers, make_project
from test_a_register import MATCHERS, _patch_verify, _write_priors, ctx_of
from test_p_merge_seams import scene, seam_project

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


def test_marker_names_match_register():
    for k, v in realign.marker_names().items():
        assert getattr(reg, k) == v, k


# ---------------- 접힌 구간 -> 알림 (사진 번호 -> 영상 시간) ----------------
def folded_register(sp, segs, folded=True):
    schemas.write_json(sp.colmap / "register.json", {
        "version": 1, "mode": "pair_verify", "mapper": "pose_prior_mapper", "aligned": True, "folded": folded,
        "pair_verify": {"pairs": 10}, "pass2_attempts": [
            {"seed": None, "folded": True, "fold": {"segments": [{"range": "#1~#2", "from": "f_00001_000000.jpg",
                                                                  "to": "f_00002_000010.jpg", "images": 2, "bad": 2}]}},
            {"seed": 1, "chosen": True, "folded": folded, "fold": {"segments": segs}}]})


def test_fold_notice_times(tmp_path):
    root = make_project(tmp_path / "p", n_frames=120)                  # f_<순번>_<원본 = (순번-1) x 10>, fps 10
    pr = Project(root)
    sp = pr.section("s1")
    folded_register(sp, [{"from": "f_00064_000630.jpg", "to": "f_00105_001040.jpg", "range": "#64~#105",
                          "images": 42, "bad": 42, "resid_median_m": 4.56},
                         {"range": "#110~#115", "images": 6, "bad": 6}])           # 이름 없음 -> 번호로 frames 에서
    items = workspace.fix_items(pr)
    assert [i["kind"] for i in items] == ["fold", "fold"]                           # 고른 시도 것만
    a, b = items
    assert (a["range"], a["t0"], a["t1"], a["first"], a["last"]) == ("#64~#105", 63.0, 104.0, 64, 105)
    assert (b["t0"], b["t1"]) == (109.0, 114.0)
    texts = [n["text"] for n in workspace.notices(pr) if n.get("fix")]
    assert texts[0] == "s1: 사진 #64~#105 구간 위치가 이상해요 → 그 구간에 체크포인트 하나 더 찍어 주세요"
    assert not a["path_changed"]
    # 안 접혔으면 알림 없음
    folded_register(sp, [{"range": "#64~#105", "images": 42, "bad": 42}], folded=False)
    assert workspace.fix_items(pr) == []


def test_revisit_and_seam_notices(tmp_path):
    root = make_project(tmp_path / "p", n_frames=60)
    pr = Project(root)
    sp = pr.section("s1")
    schemas.write_json(sp.diagnose, {"version": 1, "revisit": {"warn": True, "blocks": [
        {"a": "#0~9", "b": "#40~49", "pairs": 5, "median_px": 9.0, "off_median_m": 0.3}]}})
    schemas.write_json(pr.layout_json, {"version": 1, "sections": {"s1": {"seam": {"shift": {
        "applied": False, "reason": "상관 봉우리가 뚜렷하지 않음"}}}}})
    items = workspace.fix_items(pr)
    rv = next(i for i in items if i["kind"] == "revisit")
    assert rv["range"] == "#40~#49" and rv["t0"] == 39.0 and rv["other"] == "#0~9"
    assert any(i["kind"] == "seam" and i["section"] == "s1" for i in items)
    assert any("위치 손보기" in n["text"] for n in workspace.notices(pr))
    workspace.write_offset(sp, {"dx": 1.0})                                       # 손 위치 저장 뒤엔 합칠 때까지 안 알림
    t = pr.layout_json.stat().st_mtime + 5
    os.utime(sp.root / "manual_offset.json", (t, t))
    assert not any(i["kind"] == "seam" for i in workspace.fix_items(pr))


# ---------------- 이 구간만 다시 맞추기 ----------------
def test_realign_keeps_matching_and_redoes_pass2(tmp_path, monkeypatch):
    """실제 register.py 로: 다 끝난 정합 -> 새 동선 -> prepare -> register 는 특징점·매칭·1차·후보 짝 없이 2차부터."""
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert reg.Register().run(ctx).ok
    col = ctx.paths.colmap
    pass1_before = (col / "pass1.done").read_text()
    # 체크포인트를 더 찍어 동선이 바뀜 (prior 가 새 priors.json 을 씀)
    pri = json.loads(ctx.paths.priors.read_text())
    for f in pri["frames"]:
        f["xyz"][1] = 0.5
    ctx.paths.priors.write_text(json.dumps(pri))
    info = realign.prepare(ctx.project, "s1", logs.append)
    assert info["priors"] == 30 and info["moved"]["data"].startswith("data_prev_")
    assert not ctx.paths.data.exists() and (ctx.paths.root / info["moved"]["data"]).exists()
    for m in ("verify.done", "mapper.done", "refine.done"):
        assert not (col / m).exists()
    assert (col / "pass1.done").read_text() != pass1_before
    with sqlite3.connect(str(col / "db.db")) as c:                        # DB 위치 제약이 새 동선
        ys = [np.frombuffer(b, np.float64)[1] for (b,) in c.execute("SELECT position FROM pose_priors")]
    assert len(ys) == 30 and np.allclose(ys, 0.5)
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    seen = _patch_verify(monkeypatch, names, fake2)
    res = reg.Register().run(ctx)
    assert res.ok, res.message
    called = fake2.names()
    assert "feature_extractor" not in called and not (set(called) & MATCHERS), called
    assert called[0] == "pose_prior_mapper" and arg(fake2.calls[0], "--database_path").endswith("db_verified.db")
    assert seen["verify_db"].endswith("db_verified.db")                    # 짝 검증은 다시
    assert ctx.paths.data_model.exists()
    assert any("sparse_prev" in f.name or "sparse_" in f.name for f in col.iterdir() if f.is_dir() and f.name != "sparse")
    assert not any("매칭부터 다시" in m for m in logs)


def realign_project(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root)
    pr = Project(root)
    sp = pr.section("room_b117")
    col = sp.colmap
    col.mkdir(parents=True)
    for m in ("matching.done", "pass1.done", "candidates.done", "verify.done", "mapper.done", "db.db"):
        (col / m).write_text("x")
    (col / "sparse_pass1").mkdir()
    schemas.write_json(col / "register.json", {"version": 1, "mode": "pair_verify", "pair_verify": {"pairs": 1}})
    schemas.write_json(sp.priors, {"version": 1, "frames": []})
    sp.data_model.mkdir(parents=True)
    old = sp.priors.stat().st_mtime - 100
    os.utime(sp.path_json, (old, old))
    return pr, sp


def test_realign_check_and_run_order(tmp_path, monkeypatch):
    pr, sp = realign_project(tmp_path)
    c = realign.check(pr, "room_b117")
    assert not c["ok"] and "체크포인트를 아직" in c["reason"]
    os.utime(sp.path_json, None)
    os.utime(sp.priors, (sp.path_json.stat().st_mtime - 10,) * 2)
    assert realign.check(pr, "room_b117")["ok"]
    assert "길" in realign.check(pr, "corridor1")["reason"]                           # 동선 없음
    schemas.write_json(sp.colmap / "register.json", {"version": 1, "mode": "anchored"})
    assert not realign.check(pr, "room_b117")["ok"]
    schemas.write_json(sp.colmap / "register.json", {"version": 1, "mode": "pair_verify", "pair_verify": {"pairs": 1}})
    p = realign.plan(pr, "room_b117")
    assert p["ok"] and p["realign"] and p["sections"][0]["stages"][1]["stage"] == "register"
    assert p["sections"][0]["stages"][1]["minutes"] == list(realign.REGISTER_MINUTES)
    assert "2차 정합부터" in p["text"] and "합치기는 나중에" in p["text"]       # corridor1 이 안 끝남
    calls = []

    def fake_run_all(project, only_section=None, until=None, echo=None, rerun=None, cancel=None):
        calls.append((only_section, until, rerun))
        return True
    from indoorgs.stages import base
    monkeypatch.setattr(base, "run_all", fake_run_all)
    monkeypatch.setattr(realign, "prepare", lambda project, section, log=print: calls.append("prepare"))
    assert realign.run(pr, "room_b117", echo=None)
    assert calls == [("room_b117", "prior", "prior"), "prepare", ("room_b117", None, "diagnose")]
    monkeypatch.setattr(realign, "others_done", lambda project, section: True)
    calls.clear()
    assert realign.run(pr, "room_b117", echo=None)
    assert calls[-1] == (None, None, "merge")
    os.utime(sp.priors, None)
    os.utime(sp.path_json, (sp.priors.stat().st_mtime - 5,) * 2)
    with pytest.raises(realign.RealignError):
        realign.run(pr, "room_b117", echo=None)


def test_gui_realign_and_offset_api(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    pr, sp = realign_project(tmp_path)
    cl = TestClient(create_app(pr.root))
    j = cl.get("/api/run/plan", params={"section": "room_b117", "realign": 1}).json()
    assert j["realign"] and not j["ok"] and j["reason"]
    r = cl.post("/api/run/realign", json={"section": "room_b117"})
    assert r.status_code == 400 and "체크포인트" in r.json()["detail"]
    assert cl.post("/api/run/realign", json={"section": "nope"}).status_code == 404
    # 손 위치
    assert cl.get("/api/sections/room_b117/offset").json()["exists"] is False
    r = cl.put("/api/sections/room_b117/offset", json={"dx": 1.234, "dy": -0.06, "yaw_deg": 12.6, "pivot": [1, 2]})
    assert r.status_code == 200 and (r.json()["dx"], r.json()["dy"], r.json()["yaw_deg"]) == (1.2, -0.1, 13.0)
    g = cl.get("/api/sections/room_b117/offset").json()
    assert g["exists"] and g["pivot"] == [1.0, 2.0]
    assert cl.put("/api/sections/room_b117/offset", json={"dx": "a"}).status_code == 400
    assert cl.put("/api/sections/room_b117/offset", json={"dx": 99}).status_code == 400


# ---------------- 위치 손보기 -> merge ----------------
def test_manual_matrix(tmp_path):
    class P:
        root = tmp_path
    assert manual_matrix(P) == (None, {})
    schemas.write_json(tmp_path / "manual_offset.json", {"version": 1, "dx": 1.0, "dy": -2.0, "yaw_deg": 90.0, "pivot": [1, 1]})
    M, rec = manual_matrix(P)
    assert np.allclose(align.apply(M, np.array([[2.0, 1.0, 0.5]])), [[2.0, 0.0, 0.5]])   # (1,1) 중심 90도 -> (1,2) + (1,-2)
    assert rec["yaw_deg"] == 90.0


def test_merge_applies_manual_offset_before_seams(tmp_path):
    """b 가 3 m 옆·20도 더 틀어짐 (자동 한도 2.5 m·8도 밖). 손으로 대충 되돌리면 자동 이음부 맞춤이 나머지를 맞춤."""
    pr, E = seam_project(tmp_path, "merge: {seam_max_shift: 2.5, seam_max_yaw: 8.0}\n")       # 예전 한도 (기본은 12-03 부터 0.5)
    piv = (21.0, 1.0, 0.0)
    X = np.eye(4)
    X[0, 3] = 3.0
    X = X @ seams.rot_z(20.0, piv)                                      # 추가 오차
    sp = pr.section("b")
    from indoorgs import plyio
    from indoorgs.colmap import model as cm
    run = sp.train_run("brush", "default")
    ply = plyio.read(run / "splat.ply")
    ply.data["x"], ply.data["y"], ply.data["z"] = align.apply(X, ply.xyz).T
    plyio.write(run / "splat.ply", ply)
    mdir = sp.data_clean / "sparse" / "0"
    mod = cm.read_model(mdir)
    for im in mod.images.values():                                       # 카메라도 같이 옮김
        R, C = im.R, im.center
        R2 = R @ X[:3, :3].T
        im.q = plyio.mat_to_quat(R2[None])[0]
        im.t = -R2 @ align.apply(X, C[None])[0]
    cm.write_model(mod, mdir)
    G = scene(np.random.default_rng(9), xmin=19, ymax=5)

    def err():
        lay = schemas.read_json(pr.layout_json)["sections"]["b"]
        M = np.array(lay["matrix_4x4"]) @ X @ E
        return float(np.median(np.linalg.norm(align.apply(M, G) - G, axis=1))), lay

    assert Merge().run(StageContext(pr, None, None, lambda m: None)).ok
    e0, lay0 = err()
    assert e0 > 1.0 and "+manual" not in lay0["source"]                  # 자동만으로는 못 맞춤
    ctx = StageContext(pr, None, None, lambda m: None)
    assert Merge().is_done(ctx)
    # 손 위치: 20도 되돌리고 3 m 옆으로 (0.1 m·1° 단위면 충분)
    t = pr.building_ply.stat().st_mtime + 5
    workspace.write_offset(sp, {"dx": -3.0, "dy": 0.0, "yaw_deg": -20.0, "pivot": [24.0, 1.0]})
    os.utime(sp.root / "manual_offset.json", (t, t))
    assert not Merge().is_done(ctx)                                      # 손 위치가 더 새것 -> 다시
    logs = []
    assert Merge().run(StageContext(pr, None, None, logs.append)).ok
    assert any(f.name.startswith("building_prev_") for f in pr.merged.iterdir())   # 이전 결과 보존
    e1, lay1 = err()
    assert "+manual" in lay1["source"] and lay1["manual"]["dx"] == -3.0
    assert lay1["seam"]["shift"]["applied"], lay1["seam"]
    assert e1 < 0.05, (e1, lay1)
    assert any("손 위치 적용" in m for m in logs)
    os.utime(pr.building_ply, (t + 1, t + 1))
    assert Merge().is_done(StageContext(pr, None, None, lambda m: None))
