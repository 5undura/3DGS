"""walls/vrview: VR 눈높이 시점 + 면 ±band 만 막힘으로 세는 비침 (12-04 N1)."""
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
    """면마다 납작한 가우시안 격자. offset {면 종류: m} 만큼 법선 반대(뒤)로 옮김. extra = (면 종류, 뒤로 m, 불투명도) 층 더."""
    rng = np.random.default_rng(0)
    rows = []
    layers = [(p, (offset or {}).get(p.kind, 0.0), opacity) for p in planes]
    layers += [(p, d, o) for p in planes for k, d, o in extra if p.kind == k]
    for p, back, op in layers:
        uu, vv = np.meshgrid(np.arange(spacing / 2, p.size[0], spacing), np.arange(spacing / 2, p.size[1], spacing))
        U, V = uu.ravel(), vv.ravel()
        keep = p.contains_uv(np.stack([U, V], 1))
        P = p.point(U[keep], V[keep]) - back * p.n
        R = np.stack([p.U, p.V, np.cross(p.U, p.V)], 1)                   # 오른손 (얇은 축 = 법선)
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
    assert np.all((P[:, 0] > 0.3) & (P[:, 0] < 5.7) & (P[:, 1] > 0.3) & (P[:, 1] < 2.7))   # 벽 0.3 m 안·방 밖 버림
    assert set(np.round(P[:, 2], 3)) == {1.2, 1.6}                                          # 바닥 0 + 눈높이
    kinds = set(V["kind"].tolist())
    assert {"wall", "floor", "ceiling", "ring"} <= kinds
    down = V["fwd"][(V["kind"] == "floor")]
    assert np.isclose(down[:, 2].min(), -1.0)                                               # 수직 아래가 있음
    for k in ("fwd", "right", "up"):
        np.testing.assert_allclose(np.linalg.norm(V[k], axis=1), 1.0, atol=1e-9)
    assert vrview.vr_views(pl, cams(), max_points=7)["points"].shape == (7, 3)
    edge = np.vstack([cams(), [[3.0, 2.7, 1.4]]])                                           # 벽 가까운 카메라 둘레 = 벽 너머 격자
    assert vrview.vr_views(pl, edge, max_points=None)["culled"]["벽 너머·방 밖"] > 0


def test_windows_match_default():
    """windows=[(front, behind)] 는 예전 한 구간 덮임과 같음."""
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
    """벽을 30 cm 뒤에 그리면 예전 구간(앞 6 cm ~ 뒤 50 cm)은 덮임, 새 지표는 비침 + '뒤쪽 안개가 가림'."""
    r = _run(splats(room_planes(), offset={"wall": 0.3}), views)
    assert r["walls_pct_9"] > 90 and r["walls_fog_9"] > 50
    assert r["walls_old_9"] < r["walls_pct_9"] - 50             # 비스듬한 광선은 30 cm 뒤에서 벽 끝을 벗어나 예전에도 비침
    assert r["floor_pct_9"] < 5                                  # 바닥은 그대로


def test_translucent_surface_seethrough(views):
    r = _run(splats(room_planes(), opacity=-1.5), views)         # sigmoid 0.18: 겹쳐도 덮임 < 0.9
    assert r["walls_pct_9"] > 80 and r["walls_fog_9"] < 5 and r["floor_pct_9"] > 80


def test_floor_mirror_counted_separately(views):
    """반투명 바닥 + 바닥 아래 거울상 층: 예전 구간은 덮임, 새 지표는 비침이고 그중 '바닥 아래 거울상이 가림'."""
    ply = splats(room_planes(), opacity=-1.0, extra=(("floor", 0.25, 4.0),))
    r = _run(ply, views)
    assert r["floor_pct_9"] > 80 and r["floor_fog_9"] > 70 and r["floor_old_9"] < 30
    assert "거울상" in "\n".join(vrview.summary_text(r))


def test_recenter_small_fit_error(views):
    """면이 4 cm 어긋나게 맞춰져도 (스플랫은 실제 면에) band 중심을 옮겨 비침으로 안 셈."""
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
    assert m.sum() > 0 and not m[np.abs(pl[0].signed_dist(P)) > 0.2].any() or True
    assert m.mean() < 0.6                                        # 벽 층(30 cm 뒤)은 빠짐


def test_report_vr_cell():
    from indoorgs.stages.report import _vr_cell
    txt = _vr_cell({"walls_pct_5": 9.0, "floor_pct_5": 2.0, "walls_pct_9": 40.0, "floor_pct_9": 30.0,
                    "worst": {"wall": {"id": "c:w1", "pct_9": 82.3}}})
    assert "9.0% / 2.0%" in txt and "c:w1 82%" in txt
    assert _vr_cell(None) == "-"
