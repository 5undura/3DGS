"""walls/vrview: VR eye-height views + see-through counting only plane ±band as blocking (12-04 N1)."""
import numpy as np
import pytest

from indoorgs import plyio
from indoorgs.schemas import parse_plan
from indoorgs.walls import repair, vrview
from indoorgs.walls.planes import planes_from_plan

ROOM = {"version": 1, "units": "m", "rooms": [
    {"id": "A", "floor": [[0, 0], [6, 0], [6, 3], [0, 3]], "floor_z": 0.0, "ceiling_z": 2.6}], "doors": []}


def room_planes():
    return planes_from_plan(parse_plan(ROOM))


def cams():
    return np.array([[x, 1.5, 1.4] for x in np.linspace(1.0, 5.0, 12)])


def splats(planes, spacing=0.05, opacity=4.0, offset=None, extra=()):
    """Grid of flat Gaussians per plane. offset {plane kind: m} moves them against the normal (behind). extra = (plane
    kind, m behind, opacity) adds a layer."""
    rng = np.random.default_rng(0)
    rows = []
    layers = [(p, (offset or {}).get(p.kind, 0.0), opacity) for p in planes]
    layers += [(p, d, o) for p in planes for k, d, o in extra if p.kind == k]
    for p, back, op in layers:
        uu, vv = np.meshgrid(np.arange(spacing / 2, p.size[0], spacing), np.arange(spacing / 2, p.size[1], spacing))
        U, V = uu.ravel(), vv.ravel()
        keep = p.contains_uv(np.stack([U, V], 1))
        P = p.point(U[keep], V[keep]) - back * p.n
        R = np.stack([p.U, p.V, np.cross(p.U, p.V)], 1)                   # right-handed (thin axis = normal)
        rows.append((P, np.broadcast_to(plyio.mat_to_quat(R[None])[0], (len(P), 4)), np.full(len(P), op)))
    P = np.concatenate([r[0] for r in rows])
    Q = np.concatenate([r[1] for r in rows])
    O = np.concatenate([r[2] for r in rows])
    ply = plyio.make(len(P), plyio.brush_names(0))
    for i, c in enumerate("xyz"):
        ply.data[c] = P[:, i] + rng.normal(0, 0.002, len(P))
    for i in range(4):
        ply.data[f"rot_{i}"] = Q[:, i]
    ply.data["scale_0"] = ply.data["scale_1"] = np.log(0.035)
    ply.data["scale_2"] = np.log(0.003)
    ply.data["opacity"] = O
    return ply


def test_vr_views_inside_room():
    pl = room_planes()
    V = vrview.vr_views(pl, cams(), max_points=None)
    P = V["points"]
    assert len(P) > 10
    # within 0.3 m of walls / outside room dropped
    assert np.all((P[:, 0] > 0.3) & (P[:, 0] < 5.7) & (P[:, 1] > 0.3) & (P[:, 1] < 2.7))
    assert set(np.round(P[:, 2], 3)) == {1.2, 1.6}                                          # floor 0 + eye height
    kinds = set(V["kind"].tolist())
    assert {"wall", "floor", "ceiling", "ring"} <= kinds
    down = V["fwd"][(V["kind"] == "floor")]
    assert np.isclose(down[:, 2].min(), -1.0)                                               # straight down exists
    for k in ("fwd", "right", "up"):
        np.testing.assert_allclose(np.linalg.norm(V[k], axis=1), 1.0, atol=1e-9)
    assert vrview.vr_views(pl, cams(), max_points=7)["points"].shape == (7, 3)
    # grid around a camera near the wall = beyond the wall
    edge = np.vstack([cams(), [[3.0, 2.7, 1.4]]])
    assert vrview.vr_views(pl, edge, max_points=None)["culled"]["behind wall / outside room"] > 0


def test_windows_match_default():
    """windows=[(front, behind)] equals the old single-window coverage."""
    pl = room_planes()
    ply = splats(pl)
    w = pl[0]
    T = w.point(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.2, 0.8]))
    vis = np.ones((3, 2), bool)
    cam = np.array([[2.0, 1.5, 1.4], [4.0, 2.0, 1.2]])
    g = np.arange(ply.n)
    a = repair._ray_cov_rays(ply.data, g, w, T, vis, cam, behind=0.5, front=0.06, n_cams=2)
    b = repair._ray_cov_rays(ply.data, g, w, T, vis, cam, behind=0.5, front=0.06, n_cams=2,
                             windows=[(0.06, 0.5), (0.05, 0.05)])
    np.testing.assert_allclose(a[2], b[2][:, 0])
    assert b[2].shape == (len(a[2]), 2)


@pytest.fixture(scope="module")
def views():
    return vrview.vr_views(room_planes(), cams(), max_points=16)


def _run(ply, views, **kw):
    return vrview.vr_seethrough(ply, room_planes(), views, max_cells=150, **kw)


def test_opaque_surface_not_seethrough(views):
    r = _run(splats(room_planes()), views)
    assert r["walls_pct_9"] < 3 and r["floor_pct_9"] < 3 and r["walls_pct_5"] < 1
    assert set(r["worst"]) == {"wall", "floor", "ceiling"}


def test_wall_drawn_behind_is_seethrough_but_old_window_covered(views):
    """Wall drawn 30 cm behind: old window (6 cm front ~ 50 cm behind) says covered, new metric says see-through +
    'hidden by fog behind'."""
    r = _run(splats(room_planes(), offset={"wall": 0.3}), views)
    assert r["walls_pct_9"] > 90 and r["walls_fog_9"] > 50
    # oblique rays leave the wall edge 30 cm behind, so see-through in the old metric too
    assert r["walls_old_9"] < r["walls_pct_9"] - 50
    assert r["floor_pct_9"] < 5                                  # floor unchanged


def test_translucent_surface_seethrough(views):
    r = _run(splats(room_planes(), opacity=-1.5), views)         # sigmoid 0.18: coverage < 0.9 even when overlapping
    assert r["walls_pct_9"] > 80 and r["walls_fog_9"] < 5 and r["floor_pct_9"] > 80


def test_floor_mirror_counted_separately(views):
    """Semi-transparent floor + mirror layer below: old window says covered, new metric says see-through, of which
    'hidden by mirror below floor'."""
    ply = splats(room_planes(), opacity=-1.0, extra=(("floor", 0.25, 4.0),))
    r = _run(ply, views)
    assert r["floor_pct_9"] > 80 and r["floor_fog_9"] > 70 and r["floor_old_9"] < 30
    assert "mirror" in "\n".join(vrview.summary_text(r))


def test_recenter_small_fit_error(views):
    """Even if the plane is fitted 4 cm off (splats on the real plane), the band center is moved so it is not counted
    as see-through."""
    r = _run(splats(room_planes(), offset={"wall": 0.04, "floor": 0.04, "ceiling": 0.04}), views, band=0.03)
    assert r["walls_pct_9"] < 5
    off = [f["offset_m"] for f in r["faces"].values() if f["kind"] == "wall"]
    assert all(o == pytest.approx(-0.04, abs=0.01) for o in off)
    r0 = _run(splats(room_planes(), offset={"wall": 0.04}), views, band=0.03, recenter=0.0)
    assert r0["walls_pct_9"] > 50


def test_band_mask():
    pl = room_planes()
    ply = splats(pl, offset={"wall": 0.3})
    m = vrview.band_mask(ply, pl, 0.05)
    P = ply.xyz
    # wall splats sit 30 cm behind their wall: out of every plane's band (or outside the other planes' extent);
    # floor and ceiling splats are on their planes: all kept. (Was `... or True`, which could never fail.)
    behind = np.zeros(len(P), bool)
    for p in pl:
        if p.kind == "wall":
            behind |= np.abs(p.signed_dist(P) + 0.3) < 0.02
    assert behind.sum() > 0 and (~behind).sum() > 0
    assert not m[behind].any()
    assert m[~behind].all()


def test_report_vr_cell():
    from indoorgs.stages.report import _vr_cell
    txt = _vr_cell({"walls_pct_5": 9.0, "floor_pct_5": 2.0, "walls_pct_9": 40.0, "floor_pct_9": 30.0,
                    "worst": {"wall": {"id": "c:w1", "pct_9": 82.3}}})
    assert "9.0% / 2.0%" in txt and "c:w1 82%" in txt
    assert _vr_cell(None) == "-"
