"""stages/bounds_masks (cut / doorway pixel masks) and merge.bounds_finetune on tiny synthetic scenes: one 64x48
pinhole camera, hand-placed points and doorway rectangles, Brush replaced by a fake runner."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from indoorgs import plyio
from indoorgs.colmap import model as cm
from indoorgs.colmap import runner
from indoorgs.colmap.runner import ToolResult
from indoorgs.stages import bounds_masks as bm
from indoorgs.stages import merge

W, H, F = 64, 48, 50.0


def _quat(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    assert np.allclose(cm.qvec2rot(q), R)
    return q


def write_cams(sparse, centers, R=None):
    """COLMAP model: one PINHOLE camera, one image per center, all with world->camera rotation R."""
    R = np.eye(3) if R is None else R
    cams = {1: cm.Camera(1, 1, W, H, np.array([F, F, W / 2, H / 2]))}
    q = _quat(R)
    ims = {i + 1: cm.Image(i + 1, q, -R @ np.asarray(c, float), 1, f"img_{i:03d}.jpg")
           for i, c in enumerate(centers)}
    cm.write_model(cm.Model(cams, ims, {}), sparse)
    return sparse


def grid(z, x=(-4, 4), y=(-3, 3), step=0.05):
    xx, yy = np.meshgrid(np.arange(x[0], x[1], step), np.arange(y[0], y[1], step))
    return np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, float(z))]


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert m is not None and m.shape == (H, W) and m.dtype == np.uint8
    return m


# ---------------- cut_masks ----------------

def test_cut_masks_marks_cut_points_in_front_of_kept(tmp_path):
    sp = write_cams(tmp_path / "sparse", [(0, 0, 0)])        # camera at origin looking +z
    kept = grid(4.0)                                          # wall 4 m ahead, fills the view
    cut_front = grid(2.0, x=(-0.2, 0.2), y=(-0.2, 0.2), step=0.02)   # in front of the wall: center cells
    cut_behind = grid(6.0, x=(1.5, 2.5), y=(1.0, 2.0), step=0.05)    # hidden by the wall
    rec = bm.cut_masks(sp, kept, np.r_[cut_front, cut_behind], tmp_path / "masks", cell=8, dilate=0)
    m = read_mask(tmp_path / "masks" / "img_000.png")
    assert rec["images"] == 1 and 0 < rec["masked_mean"] < 0.2
    assert m[H // 2, W // 2] == 0                             # cut splats in front: left out of training
    assert m[2, 2] == 255 and m[H - 3, W - 3] == 255          # corners and the hidden cut patch stay
    assert set(np.unique(m)) == {0, 255}


def test_cut_masks_through_a_hole_in_kept(tmp_path):
    """No kept surface in front (doorway): cut points seen there are masked even far behind."""
    sp = write_cams(tmp_path / "sparse", [(0, 0, 0)])
    kept = grid(3.0, x=(-4, 0))                               # left half of the view only
    cut = grid(8.0, x=(-8, 8), y=(-6, 6), step=0.1)
    bm.cut_masks(sp, kept, cut, tmp_path / "m", cell=8, dilate=0)
    m = read_mask(tmp_path / "m" / "img_000.png")
    assert (m[:, -8:] == 0).all()                             # right edge: through the hole
    assert (m[:, :8] == 255).all()                            # left edge: wall in front of the cut points


def test_cut_masks_dilate_and_nothing_cut(tmp_path):
    sp = write_cams(tmp_path / "sparse", [(0, 0, 0), (0, 0, -1)])
    kept = grid(4.0)
    one = np.array([[0.0, 0.0, 2.0]])
    r0 = bm.cut_masks(sp, kept, one, tmp_path / "a", cell=8, dilate=0)
    r1 = bm.cut_masks(sp, kept, one, tmp_path / "b", cell=8, dilate=1)
    assert r0["images"] == 2 and r1["masked_max"] > r0["masked_max"] > 0
    r2 = bm.cut_masks(sp, kept, np.zeros((0, 3)), tmp_path / "c", cell=8)
    assert r2["masked_max"] == 0 and (read_mask(tmp_path / "c" / "img_001.png") == 255).all()


# ---------------- door_crossings / door_quads ----------------

BOUNDS = {"rects": {"A": (0.0, 4.0, 0.0, 3.0)}}


def walk(x0, x1, y, n=10):            # n = 10: no sample exactly on the side
    return np.c_[np.linspace(x0, x1, n), np.full(n, y), np.full(n, 1.4)]


def test_door_crossings_finds_and_merges():
    cams = {"v1": walk(3.1, 4.9, 1.5), "v2": walk(4.9, 3.1, 1.7),     # both directions, 20 cm apart: one door
            "v3": walk(3.1, 4.9, 10.0),                                 # beside the side, beyond door_half
            "short": walk(3.0, 5.0, 1.0, n=1), "none": None}
    d = bm.door_crossings(BOUNDS, cams)
    assert len(d) == 1
    assert d[0]["room"] == "A" and d[0]["side"] == "x1" and d[0]["ax"] == 0 and d[0]["b"] == 4.0
    assert d[0]["n"] == 2 and d[0]["s"] == pytest.approx(1.6)


def test_door_crossings_sides_and_jumps():
    up = np.c_[np.full(9, 2.0), np.linspace(-0.9, 0.9, 9), np.full(9, 1.4)]          # crosses y0 = 0 at x = 2
    jump = np.array([[3.5, 1.0, 1.4], [6.0, 1.0, 1.4]])                               # 2.5 m step: a teleport
    far = np.c_[np.full(2, 1.0), [-0.1, 0.1], np.full(2, 1.4)]
    d = bm.door_crossings(BOUNDS, {"a": up, "b": jump, "c": far}, door_half=0.5, step_max=1.0)
    assert sorted((x["side"], round(x["s"], 3)) for x in d) == [("y0", 1.0), ("y0", 2.0)]
    assert all(x["ax"] == 1 and x["b"] == 0.0 for x in d)


def test_door_quads():
    q = bm.door_quads([{"ax": 0, "b": 4.0, "s": 1.5}, {"ax": 1, "b": 0.0, "s": 2.0}], half=0.5, z0=0.0, z1=2.0)
    assert q.shape == (2, 4, 3)
    assert np.allclose(q[0], [[4, 1, 0], [4, 2, 0], [4, 2, 2], [4, 1, 2]])
    assert np.allclose(q[1], [[1.5, 0, 0], [2.5, 0, 0], [2.5, 0, 2], [1.5, 0, 2]])
    assert bm.door_quads([]).shape == (0, 4, 3)


# ---------------- door_masks ----------------

DOOR = np.array([[[-0.5, -0.5, 3.0], [0.5, -0.5, 3.0], [0.5, 0.5, 3.0], [-0.5, 0.5, 3.0]]])   # 3 m ahead


def test_door_masks_opening(tmp_path):
    sp = write_cams(tmp_path / "sparse", [(0, 0, 0)])
    rec = bm.door_masks(sp, DOOR, tmp_path / "m", cell=4, dilate=0)
    m = read_mask(tmp_path / "m" / "img_000.png")
    # door spans u, v = 32 +- 50 * 0.5 / 3 = 32 +- 8.3 px
    assert m[H // 2, W // 2] == 0 and m[H // 2, W // 2 + 6] == 0
    assert m[H // 2, W // 2 + 14] == 255 and m[2, 2] == 255
    assert rec["images"] == 1 and 0.05 < rec["masked_mean"] < 0.2


def test_door_masks_hidden_or_behind_camera(tmp_path):
    sp = write_cams(tmp_path / "sparse", [(0, 0, 0)])
    near = bm.door_masks(sp, DOOR, tmp_path / "a", kept=grid(2.0), cell=4, dilate=0)    # wall 1 m before the door
    far = bm.door_masks(sp, DOOR, tmp_path / "b", kept=grid(5.0), cell=4, dilate=0)     # wall behind the door
    assert near["masked_max"] == 0 and far["masked_max"] > 0.05
    back = DOOR * np.array([1, 1, -1])                                                     # behind the camera
    assert bm.door_masks(sp, back, tmp_path / "c", cell=4)["masked_max"] == 0
    half = DOOR.copy()
    half[0, :2, 2] = -1.0                                                                  # straddles the near plane
    r = bm.door_masks(sp, half, tmp_path / "d", cell=4, dilate=0)
    assert r["masked_max"] > 0 and (read_mask(tmp_path / "d" / "img_000.png") == 0).any()


def test_write_png_gray_roundtrip(tmp_path):
    img = (np.arange(12 * 7) % 256).astype(np.uint8).reshape(7, 12)
    bm.write_png_gray(tmp_path / "x.png", img)
    assert np.array_equal(cv2.imread(str(tmp_path / "x.png"), cv2.IMREAD_UNCHANGED), img)


# ---------------- merge.bounds_finetune ----------------

LOOK_X = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])     # camera z = world x, camera y = down (world -z)


def _section(tmp_path):
    root = tmp_path / "sections" / "a"
    data = root / "data"
    write_cams(data / "sparse" / "0", walk(3.1, 4.9, 1.5), R=LOOK_X)   # walks through the x = 4 side of room A
    (data / "images").mkdir()
    ply = plyio.make(50, plyio.brush_names(0))
    ply.data["x"] = np.linspace(10, 12, 50)                              # far beyond the door: does not hide it
    ply.data["z"] = 1.0
    plyio.write(root / "splat.ply", ply)
    paths = SimpleNamespace(root=root, data_clean=root / "data_clean")   # no data_clean: data/ is used
    return root, paths


def test_bounds_finetune_trains_cut_rows_with_door_masks(tmp_path, monkeypatch):
    root, paths = _section(tmp_path)
    calls = []

    def fake_run(cmd, log_file=None, **k):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        view = cmd[1]
        assert (root / "bounds_ft" / "a" / "data" / "init.ply").is_file() and view.endswith("data")
        out = cmd[cmd.index("--export-path") + 1]
        p = plyio.make(7, plyio.brush_names(0))
        plyio.write(f"{out}/export_{cmd[cmd.index('--total-steps') + 1]}.ply", p)
        return ToolResult(0, ["done"])
    monkeypatch.setattr(runner, "run", fake_run)
    keep = np.zeros(50, bool)
    keep[:30] = True
    plys, masks = {"a": root / "splat.ply"}, {"a": keep}
    cfg = SimpleNamespace(tools=SimpleNamespace(brush="brush_app"), finetune=SimpleNamespace(lr_mean=1e-6, lr_scale=1e-3))
    logs = []
    before = sorted(p.name for p in (root / "data").rglob("*"))
    rec = merge.bounds_finetune(["a"], plys, masks, {"a": (None, paths)}, cfg, root / "bounds_ft", 500,
                                log=logs.append, layout={"a": {"matrix": np.eye(4).tolist()}}, bounds=BOUNDS)
    assert len(calls) == 1 and calls[0][0] == "brush_app"
    assert rec["a"]["splats"] == 30 and rec["a"]["iters"] == 500 and rec["a"]["growth"] is False
    assert [(d["room"], d["side"]) for d in rec["_doors"]] == [("A", "x1")]
    dm = rec["a"]["door_masks"]
    assert dm["images"] == 10 and dm["masked_max"] > 0                     # cameras before the door see it
    assert len(list((root / "bounds_ft" / "a" / "data" / "masks").glob("*.png"))) == 10
    assert plys["a"].name.startswith("export_") and "a" not in masks       # result replaces the cut PLY
    assert not (root / "bounds_ft" / "a" / "init.ply").exists()
    assert sorted(p.name for p in (root / "data").rglob("*")) == before    # section data only linked
    assert any("doorway masks" in m for m in logs)
    # a second run moves the earlier result aside instead of deleting it
    plys, masks = {"a": root / "splat.ply"}, {"a": keep}
    merge.bounds_finetune(["a"], plys, masks, {"a": (None, paths)}, cfg, root / "bounds_ft", 500)
    assert len([p for p in (root / "bounds_ft").iterdir() if p.name.startswith("a_prev")]) == 1


def test_bounds_finetune_failure_raises(tmp_path, monkeypatch):
    root, paths = _section(tmp_path)
    monkeypatch.setattr(runner, "run", lambda cmd, **k: ToolResult(3, ["x", "out of memory"]))
    cfg = SimpleNamespace(tools=SimpleNamespace(brush="b"), finetune=SimpleNamespace(lr_mean=1e-6, lr_scale=1e-3))
    plys = {"a": root / "splat.ply"}
    with pytest.raises(RuntimeError, match="out of memory"):
        merge.bounds_finetune(["a"], plys, {}, {"a": (None, paths)}, cfg, root / "ft", 100)
    assert plys["a"] == root / "splat.ply"
