"""colmap/joint.py: join section registrations into one building-coordinate model (PLAN_FIX_ALL J1)."""
import numpy as np

from indoorgs.colmap import joint, model as cm


def _rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def _section(root, n_img=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform([-2, -2, 3], [2, 2, 6], (20, 3))
    cams = {1: cm.Camera(1, 1, 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))}
    imgs, pts = {}, {}
    for i in range(1, n_img + 1):
        R = _rot(5 * i)
        t = np.array([0.1 * i, 0, 0])
        xy = []
        for X3 in X:
            c = R @ X3 + t
            xy.append([500 * c[0] / c[2] + 320, 500 * c[1] / c[2] + 240])
        from indoorgs.colmap.pair_verify import rot2qvec
        imgs[i] = cm.Image(i, rot2qvec(R), t, 1, f"f_{i:04d}.jpg", np.array(xy), np.arange(1, 21, dtype=np.int64))
        (root / "images").mkdir(parents=True, exist_ok=True)
        (root / "images" / f"f_{i:04d}.jpg").write_bytes(b"x")
    for k in range(20):
        pts[k + 1] = cm.Point3D(k + 1, X[k], np.array([1, 2, 3]), 0.5,
                                np.array([[i, k] for i in range(1, n_img + 1)], np.uint32))
    cm.write_model(cm.Model(cams, imgs, pts), root / "sparse" / "0")


def _reproj(m):
    err = []
    for im in m.images.values():
        R, cam = cm.qvec2rot(im.q), m.cameras[im.camera_id]
        f, cx, cy = cam.params[0], cam.params[2], cam.params[3]
        for (u, v), p in zip(im.xy, im.pid):
            if p < 0:
                continue
            c = R @ m.points[int(p)].xyz + im.t
            err.append(np.hypot(f * c[0] / c[2] + cx - u, f * c[1] / c[2] + cy - v))
    return np.array(err)


def test_join_keeps_reprojection_and_renumbers(tmp_path):
    _section(tmp_path / "a", seed=1)
    _section(tmp_path / "b", n_img=3, seed=2)
    Ma = np.eye(4)
    Mb = np.eye(4)
    Mb[:3, :3] = 0.919 * _rot(30)
    Mb[:3, 3] = [10, -3, 0.2]
    rec = joint.join_models([("c1", tmp_path / "a", Ma), ("c2", tmp_path / "b", Mb)], tmp_path / "out")
    m = cm.read_model(tmp_path / "out" / "sparse" / "0")
    assert rec["images"] == 7 and len(m.points) == 40 and len(m.cameras) == 2
    assert _reproj(m).max() < 1e-6
    names = sorted(im.name for im in m.images.values())
    assert names[0] == "c1_f_0001.jpg" and names[-1] == "c2_f_0003.jpg"
    assert all((tmp_path / "out" / "images" / n).is_file() for n in names)
    # b's points moved to building coordinates
    b = cm.read_model(tmp_path / "b" / "sparse" / "0")
    xb = b.points[1].xyz
    want = Mb[:3, :3] @ xb + Mb[:3, 3]
    got = [p.xyz for p in m.points.values() if np.allclose(p.xyz, want, atol=1e-9)]
    assert got
    # camera centers get the same transform
    im_b = [im for im in m.images.values() if im.name == "c2_f_0001.jpg"][0]
    ob = [im for im in b.images.values() if im.name == "f_0001.jpg"][0]
    C_old = -cm.qvec2rot(ob.q).T @ ob.t
    C_new = -cm.qvec2rot(im_b.q).T @ im_b.t
    assert np.allclose(C_new, Mb[:3, :3] @ C_old + Mb[:3, 3], atol=1e-9)


def test_join_refuses_existing_out(tmp_path):
    _section(tmp_path / "a")
    (tmp_path / "out").mkdir()
    import pytest
    with pytest.raises(FileExistsError):
        joint.join_models([("c1", tmp_path / "a", np.eye(4))], tmp_path / "out")


def test_import_of_joint_bundle_is_plan_coords(tmp_path):
    """Importing a build_joint set with import_model gives plan_coords (register.json aligned -> walls/fill in plan coordinates)."""
    from indoorgs.colmap import import_model as im
    _section(tmp_path / "a")
    joint.join_models([("c1", tmp_path / "a", np.eye(4))], tmp_path / "bundle")
    rec = im.import_model(str(tmp_path / "bundle"), tmp_path, "c12", tmp_path / "data")
    assert rec["plan_coords"] is True
    rec2 = im.import_model(str(tmp_path / "a"), tmp_path, "a", tmp_path / "data2")
    assert not rec2.get("plan_coords")
