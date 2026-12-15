"""plyio: Brush/LichtFeld attribute order round trip, SH degree fitting, transforms, stats."""
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

from indoorgs import plyio

REPO = Path(__file__).resolve().parents[2]
# tools/ of the parent research repo (layout_v4.json, ply_stats.py, fill/merge_ply.py); absent in the public export
needs_repo_tools = pytest.mark.skipif(not (REPO / "tools" / "layout_v4.json").is_file(),
                                      reason="needs the parent repo's tools/ folder")


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def random_ply(names, n=500, seed=0):
    rng = np.random.default_rng(seed)
    p = plyio.make(n, names)
    for k in names:
        p.data[k] = rng.normal(size=n)
    for i in range(3):
        p.data[f"scale_{i}"] = rng.uniform(-6, -1, n)
    return p


@pytest.mark.parametrize("names", [plyio.brush_names(2), plyio.lichtfeld_names(2), plyio.lichtfeld_names(3)])
def test_roundtrip_by_name(tmp_path, names):
    p = random_ply(names)
    f = plyio.write(tmp_path / "a.ply", p)
    q = plyio.read(f)
    assert q.names == names
    for k in names:
        np.testing.assert_array_equal(q.data[k], p.data[k])
    h = plyio.read_header(f)
    assert h.count == 500 and q.sh_degree == (3 if "f_rest_44" in names else 2)
    assert not (tmp_path / "a.ply.tmp").exists()


def test_brush_and_lichtfeld_same_content(tmp_path):
    """Same splats written in two orders read back equal by name (different if read by position)."""
    b = random_ply(plyio.brush_names(2))
    lf = plyio.make(b.n, plyio.lichtfeld_names(2))
    for k in b.names:
        lf.data[k] = b.data[k]
    rb, rl = plyio.read(plyio.write(tmp_path / "b.ply", b)), plyio.read(plyio.write(tmp_path / "l.ply", lf))
    np.testing.assert_array_equal(rb.xyz, rl.xyz)
    raw_b = np.fromfile(tmp_path / "b.ply", np.uint8)
    assert raw_b.size > 0
    assert rb.names[0] == "f_dc_0" and rl.names[0] == "x"


@needs_repo_tools
def test_merge_ply_tool_compat(tmp_path):
    """tools/fill/merge_ply.read reads the same values."""
    p = random_ply(plyio.lichtfeld_names(1), 50)
    plyio.write(tmp_path / "a.ply", p)
    import sys
    sys.path.insert(0, str(REPO / "tools" / "fill"))
    try:
        import merge_ply
        names, A, _ = merge_ply.read(str(tmp_path / "a.ply"))
    finally:
        sys.path.pop(0)
    assert names == p.names
    np.testing.assert_array_equal(A[:, names.index("x")], p.data["x"])


def test_vertex_not_first_element(tmp_path):
    p = random_ply(plyio.brush_names(0), 10)
    body = p.data.tobytes()
    head = ("ply\nformat binary_little_endian 1.0\nelement extra 2\nproperty uchar a\n"
            f"element vertex 10\n" + "".join(f"property float {k}\n" for k in p.names) + "end_header\n").encode()
    (tmp_path / "x.ply").write_bytes(head + b"\x01\x02" + body)
    q = plyio.read(tmp_path / "x.ply")
    np.testing.assert_array_equal(q.data["x"], p.data["x"])


def test_ascii_rejected(tmp_path):
    (tmp_path / "a.ply").write_text("ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nend_header\n")
    with pytest.raises(plyio.PlyError):
        plyio.read(tmp_path / "a.ply")


def test_concat_sh_degree_and_order():
    a = random_ply(plyio.brush_names(1), 4, 1)          # SH1: K=3 -> 9 f_rest
    b = random_ply(plyio.lichtfeld_names(2), 5, 2)      # SH2: K=8 -> 24, with normals
    m = plyio.concat([a, b])
    assert m.n == 9 and m.sh_degree == 2
    assert "nx" not in m.names                          # attributes on one side only are dropped
    assert m.names[:3] == ["f_dc_0", "f_dc_1", "f_dc_2"] and m.names[-3:] == ["x", "y", "z"]  # first PLY (Brush) order
    # coefficient k of channel c: SH1 is f_rest_{c*3+k}, SH2 is f_rest_{c*8+k}. Missing higher coefficients are 0
    for c in range(3):
        for k in range(8):
            want = a.data[f"f_rest_{c * 3 + k}"] if k < 3 else 0
            np.testing.assert_array_equal(m.data[f"f_rest_{c * 8 + k}"][:4], want)
            np.testing.assert_array_equal(m.data[f"f_rest_{c * 8 + k}"][4:], b.data[f"f_rest_{c * 8 + k}"])
    with pytest.raises(plyio.PlyError):
        plyio.common_dtype([["x", "y"], plyio.brush_names(0)])


def rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    t = np.radians(deg)
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def test_transform_similarity():
    p = random_ply(plyio.lichtfeld_names(2), 200)
    R = rot([0.3, 1, -0.2], 37)
    s = 1.7
    M = np.eye(4); M[:3, :3] = s * R; M[:3, 3] = [1, -2, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("error")               # SH is rotated too, so no warning
        q = plyio.transform(p, M)
    np.testing.assert_allclose(q.xyz, p.xyz @ (s * R).T + M[:3, 3], atol=1e-4)
    Rq0 = plyio.quat_to_mat(np.stack([p.data[f"rot_{i}"] for i in range(4)], 1).astype(float))
    Rq1 = plyio.quat_to_mat(np.stack([q.data[f"rot_{i}"] for i in range(4)], 1).astype(float))
    np.testing.assert_allclose(Rq1, R @ Rq0, atol=1e-5)
    np.testing.assert_allclose(q.data["scale_0"], p.data["scale_0"] + np.log(s), atol=1e-5)
    N0 = np.stack([p.data["nx"], p.data["ny"], p.data["nz"]], 1)
    np.testing.assert_allclose(np.stack([q.data["nx"], q.data["ny"], q.data["nz"]], 1), N0 @ R.T, atol=1e-5)
    np.testing.assert_array_equal(q.data["f_dc_0"], p.data["f_dc_0"])
    # translation only: no warning
    T = np.eye(4); T[:3, 3] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plyio.transform(p, T)


def sh_coef(ply):
    """PLY -> (N, 3, (d+1)^2) [channel, coef] (f_rest by name, channel-major)."""
    K = (ply.sh_degree + 1) ** 2 - 1
    d = ply.data
    out = np.zeros((ply.n, 3, K + 1))
    for c in range(3):
        out[:, c, 0] = d[f"f_dc_{c}"]
        for k in range(K):
            out[:, c, k + 1] = d[f"f_rest_{c * K + k}"]
    return out


def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize("deg", [1, 2, 3])
@pytest.mark.parametrize("order", ["brush", "lichtfeld"])
def test_sh_rotation_view_consistent(deg, order):
    """eval(rotated coefs, R d) == eval(original coefs, d). Both Brush and LichtFeld order."""
    names = plyio.brush_names(deg) if order == "brush" else plyio.lichtfeld_names(deg)
    p = random_ply(names, 300, seed=deg)
    rng = np.random.default_rng(10 + deg)
    d = unit(rng.normal(size=(p.n, 3)))
    for R in (rot([0.3, 1, -0.2], 37), rot([1, 0, 0], 90), rot([0.5, -0.4, 0.8], 171)):
        M = np.eye(4); M[:3, :3] = 2.5 * R; M[:3, 3] = [3, -1, 2]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            q = plyio.transform(p, M)
        assert q.names == names
        before = plyio.eval_sh(sh_coef(p), d)
        after = plyio.eval_sh(sh_coef(q), d @ R.T)
        np.testing.assert_allclose(after, before, atol=1e-5)
        # also check each degree separately (each degree's rotation is orthogonal)
        for l in range(1, deg + 1):
            D = plyio.sh_rotation(R, l)
            np.testing.assert_allclose(D @ D.T, np.eye(2 * l + 1), atol=1e-10)


def test_sh_rotation_identity_and_basis():
    p = random_ply(plyio.lichtfeld_names(3), 50)
    T = np.eye(4); T[:3, 3] = [1, 2, 3]
    q = plyio.transform(p, T)
    for k in p.names:
        if k.startswith("f_"):
            np.testing.assert_array_equal(q.data[k], p.data[k])
    for l in range(4):
        np.testing.assert_allclose(plyio.sh_rotation(np.eye(3), l), np.eye(2 * l + 1), atol=1e-10)
    # check the basis matches sh_utils at one point: with d = z axis, degree 1 is only C1*sh[2]
    c = np.zeros((1, 3, 4)); c[0, :, 2] = 1
    np.testing.assert_allclose(plyio.eval_sh(c, np.array([[0, 0, 1.0]])), [[plyio.SH_C1] * 3])
    c = np.zeros((1, 3, 4)); c[0, :, 1] = 1                        # -C1*y
    np.testing.assert_allclose(plyio.eval_sh(c, np.array([[0, 1.0, 0]])), [[-plyio.SH_C1] * 3])


def test_similarity_rejects_bad():
    M = np.diag([1, 2, 1, 1.0])
    with pytest.raises(ValueError):
        plyio.similarity_parts(M)
    with pytest.raises(ValueError):
        plyio.similarity_parts(np.diag([-1, 1, 1, 1.0]))


def test_mat_quat_roundtrip():
    rng = np.random.default_rng(3)
    q = rng.normal(size=(1000, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    q *= np.sign(q[:, :1])
    np.testing.assert_allclose(plyio.mat_to_quat(plyio.quat_to_mat(q)), q, atol=1e-9)


@needs_repo_tools
def test_stats_matches_ply_stats_tool(tmp_path):
    p = random_ply(plyio.brush_names(2), 2000)
    p.data["scale_0"][:300] += 4                         # a few needles
    f = plyio.write(tmp_path / "s.ply", p)
    tool = load_tool("ply_stats").stats(load_tool("ply_stats").load(str(f)))
    mine = plyio.stats(plyio.read(f))
    assert mine["count"] == tool["n"] == 2000
    assert mine["translucent_ratio"] == pytest.approx(tool["transl05"] / 100, abs=1e-4)
    assert mine["needle_ratio"] == pytest.approx(tool["needle10"] / 100, abs=1e-4)
    assert mine["needle_ratio"] > 0


def test_merge_files_streaming(tmp_path):
    a = random_ply(plyio.brush_names(2), 30, 1)
    b = random_ply(plyio.lichtfeld_names(2), 20, 2)
    fa, fb = plyio.write(tmp_path / "a.ply", a), plyio.write(tmp_path / "b.ply", b)
    T = np.eye(4); T[:3, 3] = [5, 0, 0]
    r = plyio.merge_files(tmp_path / "m.ply", [(fa, None), (fb, T)])
    m = plyio.read(tmp_path / "m.ply")
    assert r["count"] == m.n == 50 and r["parts"] == [30, 20]
    np.testing.assert_allclose(m.xyz[30:], b.xyz + [5, 0, 0], atol=1e-5)
    np.testing.assert_array_equal(m.data["f_rest_7"][:30], a.data["f_rest_7"])
