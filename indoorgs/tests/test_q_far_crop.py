"""merge.far_crop: drop splats floating far outside the captured area (12-01 real corridors 1 and 2)."""
import numpy as np

from indoorgs import schemas
from indoorgs.stages.merge import far_mask


def _plan():
    r1 = schemas.Room(id="c1", name="c1", floor=[(0, 0), (20, 0), (20, 2.5), (0, 2.5)], floor_z=0.0, ceiling_z=2.8)
    r2 = schemas.Room(id="r1", name="r1", floor=[(5, 2.5), (10, 2.5), (10, 8), (5, 8)], floor_z=0.0, ceiling_z=2.8)
    return schemas.Plan(rooms=[r1, r2], doors=[])


def test_far_mask_plan_keeps_walls_drops_far():
    P = np.array([[10, 1, 1.4],     # inside corridor
                  [10, 2.9, 1.0],   # 0.4 m outside wall (gives wall color) -> keep
                  [3, 6, 1.0],      # 3.5 m outside, next to corridor, not a room -> drop
                  [10, 30, 1.0],    # far away -> drop
                  [7, 5, 4.0],      # 1.2 m above ceiling -> drop
                  [7, 5, -0.3]])    # 0.3 m below floor -> keep (z_pad 0.5)
    keep, how = far_mask(P, _plan(), margin=1.0, z_pad=0.5)
    assert keep.tolist() == [True, True, False, False, False, True]
    assert "plan" in how


def test_far_mask_cameras_without_plan():
    cams = np.array([[0, 0, 1.4], [5, 0, 1.4]])
    P = np.array([[2, 3, 1.0], [2, 20, 1.0], [2, 0, 9.0]])
    keep, how = far_mask(P, None, cams, cam_m=8.0, cam_z=3.0)
    assert keep.tolist() == [True, False, False]
    keep2, why = far_mask(P, None, None)
    assert keep2 is None


def test_far_crop_uses_captured_rooms_and_camera_distance(monkeypatch):
    """Drops floaters over an uncaptured room (r1) and points over 8 m from cameras;
    keeps just outside the captured corridor wall."""
    from types import SimpleNamespace
    from indoorgs.config import MergeCfg
    from indoorgs.stages import merge
    P = np.array([[10, 1, 1.4],    # inside captured corridor
                  [10, 2.9, 1.0],  # 0.4 m outside corridor wall -> keep
                  [7, 6, 1.0],     # inside uncaptured room r1 -> drop
                  [19.5, 1, 1.0]]) # inside corridor but 9.5 m from cameras -> drop
    monkeypatch.setattr(merge.plyio, "read_xyz", lambda p: P.copy())
    monkeypatch.setattr(merge, "scope_rooms", lambda sec, paths, plan, log=None: (["c1"], "auto", {}))
    cams = (np.array([[2, 1, 1.4], [10, 1, 1.4]]), np.array([[1, 0, 0], [1, 0, 0]]))
    monkeypatch.setattr(merge.seams, "section_cameras", lambda paths: cams)
    layout = {"c": {"matrix": np.eye(4)}}
    masks, notes = {}, []
    merge.far_crop(["c"], {"c": "x.ply"}, layout, {"c": (SimpleNamespace(), SimpleNamespace())}, masks,
                   _plan(), ["c"], MergeCfg(far_plan=True, far_action="drop"), notes)
    assert masks["c"].tolist() == [True, True, False, False]
    assert layout["c"]["far_crop"]["dropped"] == 2 and "captured rooms" in layout["c"]["far_crop"]["basis"]
    # default (far_plan on, margin 3 m): uncaptured room spot (7, 6) is 3.5 m from the corridor -> dropped
    m0 = {}
    merge.far_crop(["c"], {"c": "x.ply"}, layout, {"c": (SimpleNamespace(), SimpleNamespace())}, m0,
                   _plan(), ["c"], MergeCfg(far_action="drop"), [])
    assert m0["c"].tolist() == [True, True, False, False]
    # default keep (A, 12-06): nothing dropped
    mk, lk = {}, {"c": {"matrix": np.eye(4)}}
    merge.far_crop(["c"], {"c": "x.ply"}, lk, {"c": (SimpleNamespace(), SimpleNamespace())}, mk,
                   _plan(), ["c"], MergeCfg(), [])
    assert "c" not in mk and lk["c"]["far_crop"]["far"] == 2 and lk["c"]["far_crop"]["action"] == "keep"
    # far_plan off: no crop by plan room polygons, camera distance only -> (7, 6) kept
    masks2, notes2 = {}, []
    merge.far_crop(["c"], {"c": "x.ply"}, layout, {"c": (SimpleNamespace(), SimpleNamespace())}, masks2,
                   _plan(), ["c"], MergeCfg(far_plan=False, far_action="drop"), notes2)
    assert masks2["c"].tolist() == [True, True, True, False]
    assert "cameras" in layout["c"]["far_crop"]["basis"]


def test_split_keeps_splats_other_section_lacks(monkeypatch):
    """Kept even if assigned to another owner, when that section left no splat within split_cover there
    (backdrop behind walls) (12-05)."""
    from types import SimpleNamespace
    from indoorgs.config import MergeCfg
    from indoorgs.stages import merge
    A = np.array([[1, 0, 1.0],      # A camera side -> A's
                  [9, 0, 1.0],      # B side, B has a splat at the same spot -> drop
                  [9, 3, 1.0],      # B side, B has none there (behind wall) -> keep
                  [9.5, 0.3, 1.0],  # B side, none in B but open air within 0.8 m of the walked path -> drop
                  [9.5, 0.3, -0.2]]) # same spot below the floor (1.6 m from camera) -> keep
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
    """12-06 J2: backdrop below the floor and above the ceiling is kept (height crop off by default)."""
    from indoorgs.config import MergeCfg
    mc = MergeCfg()
    assert mc.far_z is None and mc.far_cam_z is None
    P = np.array([[10, 1, -3.0], [10, 1, 6.0], [10, 30, 1.0]])
    keep, how = far_mask(P, _plan(), margin=mc.far_margin, z_pad=mc.far_z)
    assert keep.tolist() == [True, True, False] and "no height crop" in how
    cams = np.array([[10, 1, 1.4]])
    keep2, _ = far_mask(P, None, cams, cam_m=8.0, cam_z=None)
    assert keep2.tolist() == [True, True, False]


def test_pull_far_keeps_direction_and_angular_size(tmp_path):
    """B (far_action pull): far splats pulled toward the nearest camera along the same direction to 0.5 m outside
    the plan room, size scaled by the same ratio."""
    from indoorgs import plyio
    from indoorgs.config import MergeCfg
    from indoorgs.stages import merge
    dt = [(n, "<f4") for n in ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]]
    d = np.zeros(2, dt)
    d["x"], d["y"], d["z"] = [10.0, 10.0], [1.0, 25.0], [1.4, 1.4]     # inside corridor / 24 m beyond the corridor (+y)
    d["scale_0"] = d["scale_1"] = d["scale_2"] = np.log(1.0)
    d["rot_0"] = 1
    src = tmp_path / "c.ply"
    plyio.write(src, plyio.GaussianPly(d))
    M = np.eye(4); M[:3, :3] *= 2.0                          # section -> building x2 (checks the inverse transform)
    d2 = d.copy(); d2["x"] /= 2; d2["y"] /= 2; d2["z"] /= 2
    plyio.write(src, plyio.GaussianPly(d2))
    plys = {"c": src}
    layout = {"c": {"matrix": M}}
    cams = np.array([[10.0, 1.0, 1.4]])
    far = np.array([False, True])
    rec = merge.pull_far("c", plys, layout, far, _plan(), cams, MergeCfg(), tmp_path / "out")
    out = plyio.read(plys["c"]).data
    Pb = np.array([out["x"][1], out["y"][1], out["z"][1]]) * 2.0      # building coordinates
    # same direction (+y), about 0.5 m outside the corridor wall y=2.5
    assert abs(Pb[0] - 10) < 1e-4 and abs(Pb[2] - 1.4) < 1e-4
    assert 2.5 < Pb[1] < 3.5
    f = (Pb[1] - 1.0) / 24.0
    assert abs(np.exp(out["scale_0"][1]) - f) < 1e-3                 # section size 1 x f (same apparent size)
    assert out["y"][0] == d2["y"][0] and rec["pulled"] == 1
    assert plyio.read(src).data["y"][1] == d2["y"][1]                # source unchanged
