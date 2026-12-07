"""예전 정합 가져오기 (sections[].import_model) + layout_v4(y-down) -> 도면 + 방 힌트 배치 + 길 없이 진행 판정 (12-05).
합성 = experiments/import_layout/synth.py (복도 도면 좌표 + 방 4개 제멋대로 좌표)."""
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from indoorgs import config, placement, schemas
from indoorgs.colmap import import_model as im, model as cm, seam_register
from indoorgs.project import Project
from indoorgs.stages.base import StageContext, run_all, status
from indoorgs.stages.merge import Merge

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
_spec = importlib.util.spec_from_file_location("il_synth", ROOT / "experiments" / "import_layout" / "synth.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)


def _merge(pr, models):
    orig = seam_register.align_pair
    seam_register.align_pair = synth.fake_align_pair(models)
    try:
        logs = []
        res = Merge().run(StageContext(pr, None, None, logs.append))
    finally:
        seam_register.align_pair = orig
    return res, logs


@pytest.fixture
def built(tmp_path):
    synth.CLUTTER = 0.0
    models = synth.make_project(tmp_path / "p", seed=0, seam=False)
    pr = Project(tmp_path / "p")
    for rid in synth.ROOMS:
        assert run_all(pr, only_section=rid, until="register", echo=None)
    return pr, models


# ---------------------------------------------------------------- 설정·판정
def test_config_import_section_without_video():
    cfg = config.parse({"sections": [{"name": "r3", "import_model": "old/{section}/data"}, {"name": "c1", "video": "a.mp4"}]})
    assert cfg.sections[0].video == "" and cfg.sections[0].import_model == "old/{section}/data"
    from indoorgs.gui.workspace import is_placeholder
    assert not is_placeholder(cfg.sections[0])
    assert cfg.merge.layout_axes == "auto" and cfg.merge.layout_to_plan == "auto" and cfg.merge.room_hint
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "merge": {"layout_axes": "x"}})


def test_stage_skips_for_import_and_route_free_external(built, tmp_path):
    pr, _ = built
    rows = {(s, st): v for s, st, v in status(pr)}
    assert rows[("r3", "extract")] == "skip" and rows[("r3", "prior")] == "skip" and rows[("r3", "poses")] == "skip"
    assert rows[("r3", "register")] == "done" and rows[("r3", "walls")] == "skip"
    from indoorgs.stages.register import route_free
    sec, sp = next((s, p) for s, p in pr.sections() if s.name == "r3")
    assert route_free(SimpleNamespace(project=pr, section=sec, paths=sp)) == "import"
    # mode external + 동선 없음 -> 길 없이 진행, prior 안 돎
    root = tmp_path / "e"
    root.mkdir()
    (root / "floorplan").mkdir()
    schemas.write_json(root / "floorplan" / "plan.json", synth.plan_dict())
    (root / "project.yaml").write_text("register: {mode: external}\nsections:\n  - {name: s1, video: a.mp4}\n", encoding="utf-8")
    pe = Project(root)
    sec, sp = pe.sections()[0]
    ns = SimpleNamespace(project=pe, section=sec, paths=sp)
    assert route_free(ns) == "external"
    sp.root.mkdir(parents=True, exist_ok=True)
    schemas.write_json(sp.path_json, {"version": 1, "stroke": [[0, 0], [5, 0], [5, 5]],
                                      "anchors": [{"t": 0, "point": [0, 0]}, {"t": 30, "point": [5, 5]}]})
    assert route_free(ns) == "external"          # 90° 꺾인 곳 체크포인트 없음
    from indoorgs.stages.prior import Prior
    assert not Prior().applies(StageContext(pe, sec, sp, print))
    schemas.write_json(sp.path_json, {"version": 1, "stroke": [[0, 0], [5, 0], [5, 5]],
                                      "anchors": [{"t": 0, "point": [0, 0]}, {"t": 15, "point": [5, 0]},
                                                  {"t": 30, "point": [5, 5]}]})
    assert route_free(ns) is None and Prior().applies(StageContext(pe, sec, sp, print))


# ---------------------------------------------------------------- 가져오기
def test_import_links_images_and_writes_register_json(built):
    pr, models = built
    sp = pr.section("r4")
    reg = schemas.read_json(sp.colmap / "register.json")
    assert reg["mode"] == "import" and reg["aligned"] is False and reg["import"]["registered"] == len(models["r4"][0])
    assert reg["import"]["linked"] + reg["import"]["copied"] == len(models["r4"][0])
    m = cm.read_model(sp.data_model)
    assert len(m.images) == len(models["r4"][0])
    assert all((sp.data / "images" / i.name).is_file() for i in m.images.values())
    # 원본은 그대로
    assert (pr.root / "old" / "r4" / "data" / "sparse" / "0" / "images.bin").is_file()


def test_import_missing_images_and_distorted(tmp_path):
    rng = np.random.default_rng(0)
    C, R, X = synth.section_scene("r3", rng)
    m = synth.build_model(C, R, X[:200], rng)
    src = tmp_path / "old" / "data"
    cm.write_model(m, src / "sparse" / "0")
    (src / "images").mkdir()
    names = sorted(i.name for i in m.images.values())
    for n in names[:-3]:
        (src / "images" / n).write_bytes(b"j")
    logs = []
    rec = im.import_model(str(src), tmp_path, "r3", tmp_path / "data", log=logs.append)
    assert rec["missing"] == 3 and rec["registered"] == len(names) - 3
    assert len(cm.read_model(tmp_path / "data" / "sparse" / "0").images) == len(names) - 3
    with pytest.raises(im.ImportError_):            # 이미 있음
        im.import_model(str(src), tmp_path, "r3", tmp_path / "data")
    for n in names[: len(names) // 2]:
        (src / "images" / n).unlink()
    with pytest.raises(im.ImportError_, match="장만"):
        im.import_model(str(src), tmp_path, "r3", tmp_path / "data2")
    # 왜곡 카메라 + COLMAP 없음 -> 알림
    m.cameras[1] = cm.Camera(1, 4, 640, 360, np.array([500.0, 500, 320, 180, 0.01, 0, 0, 0]))
    src2 = tmp_path / "old2"
    cm.write_model(m, src2 / "sparse" / "0")
    (src2 / "images").mkdir()
    for n in names:
        (src2 / "images" / n).write_bytes(b"j")
    with pytest.raises(im.ImportError_, match="왜곡"):
        im.import_model(str(src2), tmp_path, "r3", tmp_path / "data3", exe=None)


# ---------------------------------------------------------------- layout_v4 축·도면
def test_layout_v4_convention_and_axes():
    v4 = json.loads((REPO / "tools" / "layout_v4.json").read_text(encoding="utf-8"))
    assert placement.up_axis(v4) == "-y"
    AX = placement.AX_Y_DOWN
    assert np.linalg.det(AX[:3, :3]) == pytest.approx(1.0)
    # y-down 에서 바닥 위 1.4 m (Y = -1.4) -> z = 1.4, 수평 X·Z -> x·y
    assert np.allclose(AX[:3, :3] @ [2.0, -1.4, 3.0], [2.0, 3.0, 1.4])
    assert placement.up_axis({"up_axis": "z"}) == "z" and placement.up_axis({}) is None
    # 실제 v4 행렬: 모델 -> 예전 건물. 바꾼 뒤에도 닮음 변환, 축척 그대로
    from indoorgs import plyio
    for k in ("3", "4", "5", "6"):
        M = AX @ np.asarray(v4[k]["matrix_4x4"], float)
        s, _, _ = plyio.similarity_parts(M)
        assert s == pytest.approx(v4[k]["scale"], rel=2e-3)


def test_fit_to_plan_rooms_recovers_and_drops_outlier():
    G = placement.rot_z(-63.0)
    G[:2, 3] = [5.0, 2.0]
    rng = np.random.default_rng(1)
    src = rng.uniform(-10, 10, (5, 2))
    dst = src @ G[:2, :2].T + G[:2, 3] + rng.normal(0, 0.2, (5, 2))
    dst[2] += [4.0, 0.0]                             # 방을 잘못 고른 구간
    pairs = [(f"s{i}", np.r_[src[i], 1.0], dst[i], 0.0) for i in range(5)]
    M, rec = placement.fit_to_plan_rooms(pairs)
    assert rec["dropped"] == ["s2"] and abs(rec["yaw_deg"] + 63.0) < 2.5
    assert np.allclose(M[:2, 3], [5.0, 2.0], atol=0.5)
    M1, r1 = placement.fit_to_plan_rooms(pairs[:1])
    assert r1["how"] == "rooms_shift_only" and np.allclose(M1[:2, :2], np.eye(2))
    M2, r2 = placement.fit_to_plan_rooms([])
    assert M2 is None


def test_to_plan_given_overrides_rooms():
    M, rec = placement.to_plan_given({"to_plan": {"yaw_deg": 90, "shift": [1, 2]}})
    assert np.allclose(M @ [1, 0, 0, 1], [1, 3, 0, 1]) and rec["how"] == "given"


def test_merge_import_layout_v4_room_hint_and_seam(built):
    pr, models = built
    res, logs = _merge(pr, models)
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)
    li = lay["layout_input"]
    assert li["up_axis"] == "-y" and li["axes_applied"] and li["to_plan"]["applied"] and li["to_plan"]["n"] == 3
    for rid in ("r3", "r4", "r5"):
        e = lay["sections"][rid]
        assert e["source"] == "layout.json"
        err = synth.placement_error(np.asarray(e["matrix_4x4"]), rid, models)
        assert err["pos_median_m"] < 1.0 and err["rot_deg"] < 5.0          # 방 중심 기준 대충 (이음부 사진이 다듬음)
        assert "input_matrix_4x4" in e
    e6 = lay["sections"]["r6"]
    assert e6["source"] == "room_hint" and e6["room_hint"]["applied"]
    err6 = synth.placement_error(np.asarray(e6["matrix_4x4"]), "r6", models)
    assert err6["pos_median_m"] < 0.2 and err6["rot_deg"] < 2.0 and abs(err6["scale_ratio"] - 1) < 0.03
    assert "input_matrix_4x4" not in e6
    # 이음부 사진 맞춤 켬 (가짜 = 참값 S, 실제 판정 그대로): 복도에 붙음
    y = pr.config_path.read_text(encoding="utf-8").replace("seam_image_align: false", "seam_image_align: true")
    pr.config_path.write_text(y, encoding="utf-8")
    pr2 = Project(pr.root)
    res, _ = _merge(pr2, models)
    assert res.ok, res.message
    lay2 = schemas.read_json(pr2.layout_json)
    assert "layout_input" not in lay2                # 이번 입력은 IndoorGS 형식 (지난 결과) -> 다시 안 바꿈
    for rid in synth.ROOMS:
        e = lay2["sections"][rid]
        assert "+seamimg" in e["source"], (rid, e.get("seam_image_align"))
        err = synth.placement_error(np.asarray(e["matrix_4x4"]), rid, models)
        assert err["pos_median_m"] < 0.01 and err["rot_deg"] < 0.1


def test_rerun_reads_input_matrix_not_final(built):
    """손 위치를 곱한 최종 행렬을 다음 merge 가 시작 배치로 다시 읽어 두 번 곱하지 않음."""
    pr, models = built
    res, _ = _merge(pr, models)
    assert res.ok
    M1 = np.asarray(schemas.read_json(pr.layout_json)["sections"]["r3"]["matrix_4x4"])
    schemas.write_json(pr.section("r3").root / "manual_offset.json",
                       {"version": 1, "dx": 1.0, "dy": 0.0, "yaw_deg": 0.0, "pivot": [0, 0]})
    for _ in range(2):
        res, _ = _merge(Project(pr.root), models)
        assert res.ok
        M = np.asarray(schemas.read_json(pr.layout_json)["sections"]["r3"]["matrix_4x4"])
        assert np.allclose(M[:3, 3] - M1[:3, 3], [1.0, 0, 0], atol=1e-6)


def test_layout_axes_keep_without_plan(tmp_path):
    """도면 없는 프로젝트(예전 Unity 배치만): auto 면 y-down 그대로 (예전 결과와 같음)."""
    v4 = json.loads((REPO / "tools" / "layout_v4.json").read_text(encoding="utf-8"))
    out, rec = placement.convert_layout(v4, {"a": np.asarray(v4["3"]["matrix_4x4"])}, has_plan=False)
    assert rec["axes_applied"] is None and np.allclose(out["a"], v4["3"]["matrix_4x4"])
    out, rec = placement.convert_layout(v4, {"a": np.asarray(v4["3"]["matrix_4x4"])}, has_plan=False, axes_mode="z_up")
    assert np.allclose(out["a"], placement.AX_Y_DOWN @ np.asarray(v4["3"]["matrix_4x4"]))


def test_room_hint_with_clutter_and_door_tiebreak():
    synth.CLUTTER = 0.3
    try:
        rng = np.random.default_rng(3)
        C, R, X = synth.section_scene("r6", rng)
    finally:
        synth.CLUTTER = 0.0
    T = np.linalg.inv(synth.model_to_plan_true("r6"))
    Cm, Rm, Xm = synth.transform(C, R, X, T)
    plan = schemas.parse_plan(synth.plan_dict())
    M, rec = placement.room_hint(Cm, Rm, Xm, plan, ["r6"], h_cam=synth.H_CAM, track_len=np.full(len(Xm), 3))
    assert rec["applied"]
    P = Cm @ M[:3, :3].T + M[:3, 3]
    assert np.median(np.linalg.norm(P - C, axis=1)) < 0.2
    # 문 보너스 없이도 맞는지와 별개로, 180° 반대 후보가 기록됨
    yaws = [c["yaw_deg"] for c in rec["candidates"]]
    assert len(yaws) == 4
    M0, r0 = placement.room_hint(Cm, Rm, Xm, plan, ["nope"])
    assert M0 is None and not r0["applied"]


def test_room_hint_corridor_ends_break_180():
    """방 문이 도면에 없을 때 (12-07 final_v2): 영상 처음·끝이 복도에 들어가는 방향을 고름 (180° 반대와 벽 점수 같음)."""
    plan = schemas.parse_plan({"version": 1, "units": "m", "doors": [], "rooms": [
        {"id": "corrA", "name": "복도", "box": {"center": [5.0, 1.0], "size": [10.0, 2.0], "yaw_deg": 0}},
        {"id": "rm", "box": {"center": [5.0, 3.5], "size": [4.0, 3.0], "yaw_deg": 0}}]})
    rng = np.random.default_rng(0)
    # 방 벽 점 (높이 0.5~1.8), 카메라: 복도(5, 1.2) -> 방 안 돌기 -> 복도
    xs = np.r_[np.linspace(3, 7, 200), np.linspace(3, 7, 200), np.full(150, 3.0), np.full(150, 7.0)]
    ys = np.r_[np.full(200, 2.0), np.full(200, 5.0), np.linspace(2, 5, 150), np.linspace(2, 5, 150)]
    X = np.c_[xs, ys, rng.uniform(0.5, 1.8, len(xs))]
    X = np.r_[X, np.c_[rng.uniform(3, 7, 400), rng.uniform(2, 5, 400), np.zeros(400)]]   # 바닥
    t = np.linspace(0, 1, 120)
    path = np.c_[5 + 1.2 * np.sin(2 * np.pi * t), 1.2 + 2.6 * np.sin(np.pi * t), np.full(120, 1.4)]
    C = path
    R0 = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])      # 카메라 x=오른쪽, y=아래, z=앞 (+x 를 봄, 위 = +z)
    R = np.repeat(R0[None], len(C), 0)
    th = np.radians(37.0)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    Cm, Xm = (C - [4, 2, 0]) @ Rz.T * 0.5, (X - [4, 2, 0]) @ Rz.T * 0.5
    Rm = np.einsum("ij,njk->nik", Rz, R)
    M, rec = placement.room_hint(Cm, Rm, Xm, plan, ["rm"], h_cam=1.4, scale=2.0)
    assert rec["applied"], rec
    P = Cm @ M[:3, :3].T + M[:3, 3]
    assert np.median(np.linalg.norm(P[:, :2] - C[:, :2], axis=1)) < 0.3, rec["candidates"]
    best = rec["candidates"][0]
    assert best["corridor_ends"] == [True, True] and best["corridor_bonus"] > 0


def test_gui_project_reports_route_free(built):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    pr, _ = built
    c = TestClient(create_app(pr.root))
    secs = {s["name"]: s for s in c.get("/api/project").json()["sections"]}
    assert secs["r3"]["route_free"] == "import" and secs["r3"]["import_model"] and not secs["r3"]["placeholder"]
    assert secs["corr"]["route_free"] is None
