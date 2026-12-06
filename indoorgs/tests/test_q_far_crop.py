"""merge.far_crop: 촬영한 곳 바깥 멀리 뜬 스플랫 빼기 (12-01 실제 복도 1·2)."""
import numpy as np

from indoorgs import schemas
from indoorgs.stages.merge import far_mask


def _plan():
    r1 = schemas.Room(id="c1", name="c1", floor=[(0, 0), (20, 0), (20, 2.5), (0, 2.5)], floor_z=0.0, ceiling_z=2.8)
    r2 = schemas.Room(id="r1", name="r1", floor=[(5, 2.5), (10, 2.5), (10, 8), (5, 8)], floor_z=0.0, ceiling_z=2.8)
    return schemas.Plan(rooms=[r1, r2], doors=[])


def test_far_mask_plan_keeps_walls_drops_far():
    P = np.array([[10, 1, 1.4],     # 복도 안
                  [10, 2.9, 1.0],   # 벽 0.4 m 밖 (벽 색 만드는 것) -> 남김
                  [3, 6, 1.0],      # 복도 옆 방 아닌 곳 3.5 m 밖 -> 뺌
                  [10, 30, 1.0],    # 저 멀리 -> 뺌
                  [7, 5, 4.0],      # 천장 위 1.2 m -> 뺌
                  [7, 5, -0.3]])    # 바닥 아래 0.3 m -> 남김 (z_pad 0.5)
    keep, how = far_mask(P, _plan(), margin=1.0, z_pad=0.5)
    assert keep.tolist() == [True, True, False, False, False, True]
    assert "도면" in how


def test_far_mask_cameras_without_plan():
    cams = np.array([[0, 0, 1.4], [5, 0, 1.4]])
    P = np.array([[2, 3, 1.0], [2, 20, 1.0], [2, 0, 9.0]])
    keep, how = far_mask(P, None, cams, cam_m=8.0, cam_z=3.0)
    assert keep.tolist() == [True, False, False]
    keep2, why = far_mask(P, None, None)
    assert keep2 is None


def test_far_crop_uses_captured_rooms_and_camera_distance(monkeypatch):
    """안 찍은 방(r1) 자리에 뜬 것과 카메라에서 8 m 넘게 먼 것을 뺌, 찍은 복도 벽 바로 밖은 남김."""
    from types import SimpleNamespace
    from indoorgs.config import MergeCfg
    from indoorgs.stages import merge
    P = np.array([[10, 1, 1.4],    # 찍은 복도 안
                  [10, 2.9, 1.0],  # 복도 벽 0.4 m 밖 -> 남김
                  [7, 6, 1.0],     # 안 찍은 방 r1 안 -> 뺌
                  [19.5, 1, 1.0]]) # 복도 안이지만 카메라에서 9.5 m -> 뺌
    monkeypatch.setattr(merge.plyio, "read_xyz", lambda p: P.copy())
    monkeypatch.setattr(merge, "scope_rooms", lambda sec, paths, plan, log=None: (["c1"], "auto", {}))
    cams = (np.array([[2, 1, 1.4], [10, 1, 1.4]]), np.array([[1, 0, 0], [1, 0, 0]]))
    monkeypatch.setattr(merge.seams, "section_cameras", lambda paths: cams)
    layout = {"c": {"matrix": np.eye(4)}}
    masks, notes = {}, []
    merge.far_crop(["c"], {"c": "x.ply"}, layout, {"c": (SimpleNamespace(), SimpleNamespace())}, masks,
                   _plan(), ["c"], MergeCfg(far_plan=True, far_action="drop"), notes)
    assert masks["c"].tolist() == [True, True, False, False]
    assert layout["c"]["far_crop"]["dropped"] == 2 and "찍은 방" in layout["c"]["far_crop"]["basis"]
    # 기본 (far_plan 켬, 여유 3 m): 안 찍은 방 자리(7, 6)는 복도에서 3.5 m 라 뺌
    m0 = {}
    merge.far_crop(["c"], {"c": "x.ply"}, layout, {"c": (SimpleNamespace(), SimpleNamespace())}, m0,
                   _plan(), ["c"], MergeCfg(far_action="drop"), [])
    assert m0["c"].tolist() == [True, True, False, False]
    # 기본 keep (A, 12-06): 아무것도 안 뺌
    mk, lk = {}, {"c": {"matrix": np.eye(4)}}
    merge.far_crop(["c"], {"c": "x.ply"}, lk, {"c": (SimpleNamespace(), SimpleNamespace())}, mk,
                   _plan(), ["c"], MergeCfg(), [])
    assert "c" not in mk and lk["c"]["far_crop"]["far"] == 2 and lk["c"]["far_crop"]["action"] == "keep"
    # far_plan 끔: 도면 방 다각형으로는 안 자르고 카메라 거리만 -> (7, 6) 남음
    masks2, notes2 = {}, []
    merge.far_crop(["c"], {"c": "x.ply"}, layout, {"c": (SimpleNamespace(), SimpleNamespace())}, masks2,
                   _plan(), ["c"], MergeCfg(far_plan=False, far_action="drop"), notes2)
    assert masks2["c"].tolist() == [True, True, True, False]
    assert "카메라" in layout["c"]["far_crop"]["basis"]


def test_split_keeps_splats_other_section_lacks(monkeypatch):
    """남 몫으로 판정돼도 그 구간이 split_cover 안에 스플랫을 안 남긴 자리(벽 뒤 배경막)는 남김 (12-05)."""
    from types import SimpleNamespace
    from indoorgs.config import MergeCfg
    from indoorgs.stages import merge
    A = np.array([[1, 0, 1.0],      # A 카메라 쪽 -> A 것
                  [9, 0, 1.0],      # B 쪽, B 에도 같은 자리 스플랫 있음 -> 뺌
                  [9, 3, 1.0],      # B 쪽, B 에는 없는 자리 (벽 뒤) -> 남김
                  [9.5, 0.3, 1.0],  # B 쪽, B 에 없지만 걸어간 길 0.8 m 안 공중 -> 뺌
                  [9.5, 0.3, -0.2]]) # 같은 자리 바닥 밑 (카메라에서 1.6 m) -> 남김
    B = np.array([[9, 0.05, 1.0], [8, 0, 1.0]])
    plys = {"a": "a.ply", "b": "b.ply"}
    monkeypatch.setattr(merge.plyio, "read_xyz", lambda p: (A if p == "a.ply" else B).copy())
    cam = {"a": (np.array([[0, 0, 1.4]]), np.array([[1, 0, 0]])), "b": (np.array([[10, 0, 1.4]]), np.array([[-1, 0, 0]]))}
    monkeypatch.setattr(merge.seams, "section_cameras", lambda paths: cam[paths])
    secmap = {"a": (None, "a"), "b": (None, "b")}
    for cover, want in ((0.15, [True, False, True, False, True]), (0.0, [True, False, False, False, False])):
        layout = {"a": {"matrix": np.eye(4)}, "b": {"matrix": np.eye(4)}}
        masks, notes = {}, []
        merge.split_sections(["a", "b"], plys, layout, secmap, masks, MergeCfg(split_cover=cover), notes)
        assert masks["a"].tolist() == want
        assert masks["b"].tolist() == [True, True]


def test_far_mask_no_height_clip_by_default():
    """12-06 J2: 바닥 아래·천장 위 배경막은 남김 (높이 자르기 기본 끔)."""
    from indoorgs.config import MergeCfg
    mc = MergeCfg()
    assert mc.far_z is None and mc.far_cam_z is None
    P = np.array([[10, 1, -3.0], [10, 1, 6.0], [10, 30, 1.0]])
    keep, how = far_mask(P, _plan(), margin=mc.far_margin, z_pad=mc.far_z)
    assert keep.tolist() == [True, True, False] and "높이는 안 자름" in how
    cams = np.array([[10, 1, 1.4]])
    keep2, _ = far_mask(P, None, cams, cam_m=8.0, cam_z=None)
    assert keep2.tolist() == [True, True, False]


def test_pull_far_keeps_direction_and_angular_size(tmp_path):
    """B (far_action pull): 먼 스플랫을 가까운 카메라 쪽으로 같은 방향에서 도면 방 밖 0.5 m 까지, 크기도 같은 비율."""
    from indoorgs import plyio
    from indoorgs.config import MergeCfg
    from indoorgs.stages import merge
    dt = [(n, "<f4") for n in ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]]
    d = np.zeros(2, dt)
    d["x"], d["y"], d["z"] = [10.0, 10.0], [1.0, 25.0], [1.4, 1.4]     # 복도 안 / 복도 위쪽 24 m 밖
    d["scale_0"] = d["scale_1"] = d["scale_2"] = np.log(1.0)
    d["rot_0"] = 1
    src = tmp_path / "c.ply"
    plyio.write(src, plyio.GaussianPly(d))
    M = np.eye(4); M[:3, :3] *= 2.0                          # 구간 -> 건물 x2 (좌표 되돌림 확인)
    d2 = d.copy(); d2["x"] /= 2; d2["y"] /= 2; d2["z"] /= 2
    plyio.write(src, plyio.GaussianPly(d2))
    plys = {"c": src}
    layout = {"c": {"matrix": M}}
    cams = np.array([[10.0, 1.0, 1.4]])
    far = np.array([False, True])
    rec = merge.pull_far("c", plys, layout, far, _plan(), cams, MergeCfg(), tmp_path / "out")
    out = plyio.read(plys["c"]).data
    Pb = np.array([out["x"][1], out["y"][1], out["z"][1]]) * 2.0      # 건물 좌표
    # 같은 방향 (위쪽 +y), 복도 벽 y=2.5 밖 0.5 m 근처
    assert abs(Pb[0] - 10) < 1e-4 and abs(Pb[2] - 1.4) < 1e-4
    assert 2.5 < Pb[1] < 3.5
    f = (Pb[1] - 1.0) / 24.0
    assert abs(np.exp(out["scale_0"][1]) - f) < 1e-3                 # 구간 크기 1 x f (보이는 크기 같음)
    assert out["y"][0] == d2["y"][0] and rec["pulled"] == 1
    assert plyio.read(src).data["y"][1] == d2["y"][1]                # 원본 그대로
