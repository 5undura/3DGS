"""merge.room_scale_splats (12-09): camera height on splats picks the strongest floor peak, not a weaker reflection
layer below it, and rescale_rooms scales a room_hint room about its floor to the corridor's camera height."""
import numpy as np


def _ply(path, P):
    from indoorgs import plyio
    g = plyio.make(len(P), plyio.lichtfeld_names(0))
    g.data["x"], g.data["y"], g.data["z"] = P[:, 0], P[:, 1], P[:, 2]
    g.data["opacity"] = 5.0
    plyio.write(path, g)


def _room(h_cam, ceil, rng, refl=True):
    X, Y = np.meshgrid(np.arange(0, 4, 0.05), np.arange(0, 3, 0.05))
    fl = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    ce = np.c_[X.ravel(), Y.ravel(), np.full(X.size, ceil)]
    parts = [fl, ce]
    if refl:                                   # reflection copy of the ceiling lights below the floor, weaker
        r = ce[rng.random(len(ce)) < 0.3].copy()
        r[:, 2] = -0.4 * h_cam
        parts.append(r)
    C = np.c_[np.linspace(0.5, 3.5, 40), np.full(40, 1.5), np.full(40, h_cam)]
    return np.concatenate(parts), C


def test_splat_cam_height_ignores_reflection(tmp_path):
    from indoorgs.stages import merge
    P, C = _room(1.0, 1.8, np.random.default_rng(0))
    _ply(tmp_path / "a.ply", P)
    r = merge.splat_cam_height(tmp_path / "a.ply", np.eye(4), C)
    assert r["ok"] and abs(r["cam_height"] - 1.0) < 0.03 and abs(r["floor_z"]) < 0.03, r


def test_rescale_rooms(tmp_path):
    from types import SimpleNamespace
    from indoorgs.colmap import model as cm
    from indoorgs import plyio
    from indoorgs.stages import merge
    rng = np.random.default_rng(1)
    secmap, plys, layout = {}, {}, {}
    for n, h in (("corridor12", 1.0), ("room3", 1.2)):
        P, C = _room(h, 1.8 * h, rng)
        _ply(tmp_path / f"{n}.ply", P)
        plys[n] = tmp_path / f"{n}.ply"
        d = tmp_path / n
        R = np.eye(3)
        imgs = {i + 1: cm.Image(i + 1, plyio.mat_to_quat(R[None])[0], -R @ c, 1, f"{i:04d}.jpg")
                for i, c in enumerate(C)}
        cm.write_model(cm.Model({1: cm.Camera(1, 1, 640, 360, np.array([300.0, 300, 320, 180]))}, imgs, {}),
                       d / "data_clean" / "sparse" / "0")
        secmap[n] = (None, SimpleNamespace(data_clean=d / "data_clean", data=d / "data"))
        layout[n] = {"matrix": np.eye(4), "source": "floorplan" if n == "corridor12" else "room_hint"}
    rec = merge.rescale_rooms(["corridor12", "room3"], ["corridor12"], layout, plys, secmap)
    assert abs(rec["h_ref"] - 1.0) < 0.03 and rec["room3"]["applied"], rec
    assert abs(rec["room3"]["k"] - 1 / 1.2) < 0.03, rec
    M = layout["room3"]["matrix"]
    assert abs(np.cbrt(np.linalg.det(M[:3, :3])) - 1 / 1.2) < 0.03
    assert abs(M[2, 3]) < 0.05                       # floor (z 0) stays at z 0
    again = merge.splat_cam_height(plys["room3"], M, np.array([[1, 1.5, 1.2]]) @ np.eye(3))
    assert again["ok"] and abs(again["cam_height"] - 1.0) < 0.05, again


def test_splat_cam_height_handheld_up_down(tmp_path):
    """Handheld camera going up and down 0.7~1.3 along the path: floor from absolute z, height = median camera z."""
    from indoorgs.stages import merge
    P, C = _room(1.0, 1.8, np.random.default_rng(2))
    C[:, 2] = 1.0 + 0.3 * np.sin(np.linspace(0, 6 * np.pi, len(C)))
    _ply(tmp_path / "a.ply", P)
    r = merge.splat_cam_height(tmp_path / "a.ply", np.eye(4), C)
    assert r["ok"] and abs(r["floor_z"]) < 0.03 and abs(r["cam_height"] - np.median(C[:, 2])) < 0.03, r
