"""Floor plan import review fixes: geometry speed and door gaps, DXF units/OCS/blocks/layers/levels, image limits,
alpha and dark plans, SVG robustness, option and plan.json validation."""
import json
import math
import random
import struct

import numpy as np
import pytest

from indoorgs import schemas
from indoorgs.gui import plan_import as pi
from indoorgs.space import DraftOptions, SpaceModel, geom, plan_scale
from indoorgs.space import draft as draft_mod
from indoorgs.space import image_import
from indoorgs.space.draft import build_draft
from indoorgs.space.svg_import import import_svg, parse_transform


# ---------------- geometry ----------------
def _split_ref(segs, tol):
    """The former all-pairs split_at_touches (reference)."""
    out = []
    for i, (a, b) in enumerate(segs):
        L = math.dist(a, b)
        if L < 1e-9:
            continue
        cuts = [0.0, 1.0]
        for j, (c, d) in enumerate(segs):
            if i == j:
                continue
            for p in (c, d):
                _, dist, u = geom.closest_on_segment(p, a, b)
                if dist <= tol and tol / L < u < 1 - tol / L:
                    cuts.append(u)
            x = geom._intersect(a, b, c, d)
            if x is not None and tol / L < x < 1 - tol / L:
                cuts.append(x)
        cuts = sorted(set(round(u, 9) for u in cuts))
        for u0, u1 in zip(cuts, cuts[1:]):
            if (u1 - u0) * L > tol:
                out.append(((a[0] + u0 * (b[0] - a[0]), a[1] + u0 * (b[1] - a[1])),
                            (a[0] + u1 * (b[0] - a[0]), a[1] + u1 * (b[1] - a[1]))))
    return out


@pytest.mark.parametrize("seed", range(6))
def test_split_grid_matches_reference(seed):
    rnd = random.Random(seed)
    segs = []
    for _ in range(150):
        x, y = rnd.uniform(0, 20), rnd.uniform(0, 20)
        if rnd.random() < 0.5:        # axis lines touching each other (T joints) and long lines
            L = rnd.choice([0.5, 3, 15])
            segs.append(((x, y), (x + L, y)) if rnd.random() < 0.5 else ((x, y), (x, y + L)))
        else:
            segs.append(((x, y), (x + rnd.uniform(-2, 2), y + rnd.uniform(-2, 2))))
    segs.append(((-1e3, 5), (1e3, 5)))      # one very long segment (checked against everything)
    tol = rnd.choice([0.01, 0.05, 0.2])
    assert geom.split_at_touches(segs, tol) == _split_ref(segs, tol)


def test_split_scales():
    import time
    rnd = random.Random(1)
    segs = [((x, y), (x + rnd.uniform(-1, 1), y + rnd.uniform(-1, 1)))
            for x, y in ((rnd.uniform(0, 50), rnd.uniform(0, 50)) for _ in range(4000))]
    t = time.time()
    geom.faces_from_segments(segs, 0.05)
    assert time.time() - t < 2.0


def test_segment_cap():
    segs = [((float(i), 0.0), (float(i), 1.0)) for i in range(draft_mod.MAX_SEGMENTS + 1)]
    with pytest.raises(ValueError, match="too many line segments"):
        build_draft([], segs, DraftOptions(), {"kind": "dxf"})


def _room_lines(gap_lo=1.6, gap_hi=2.5):
    return [((0, 0), (5, 0)), ((5, 0), (5, 4)), ((5, 4), (0, 4)), ((0, 4), (0, gap_hi)), ((0, gap_lo), (0, 0))]


def test_door_gap_bridged_and_recorded():
    res = build_draft([], _room_lines(), DraftOptions(), {"kind": "dxf"})
    assert len(res.model.rooms) == 1 and len(res.model.doors) == 1
    d = res.model.doors[0]
    assert d.width == pytest.approx(0.9) and d.center[0] == pytest.approx(0, abs=0.01)
    assert any("as doors" in w for w in res.warnings)
    assert not build_draft([], _room_lines(), DraftOptions(door_gap=0), {"kind": "dxf"}).model.rooms
    # too wide (2 m) is not a door
    assert not build_draft([], _room_lines(0.5, 2.5), DraftOptions(), {"kind": "dxf"}).model.rooms


def test_closed_plan_unchanged_by_door_gap():
    lines = [((0, 0), (10, 0)), ((10, 0), (10, 4)), ((10, 4), (0, 4)), ((0, 4), (0, 0)), ((5, 0), (5, 4)),
             ((12, 0), (12, 1)), ((12, 2), (12, 3))]            # stray collinear stubs, not closing anything
    a = build_draft([], lines, DraftOptions(), {"kind": "dxf"})
    b = build_draft([], lines, DraftOptions(door_gap=0), {"kind": "dxf"})
    assert [r.floor for r in a.model.rooms] == [r.floor for r in b.model.rooms]
    assert not a.model.doors


def test_single_room_outline_dropped():
    room = [(0.1, 0.1), (5.1, 0.1), (5.1, 4.1), (0.1, 4.1)]
    outline = [(0, 0), (5.2, 0), (5.2, 4.2), (0, 4.2)]
    res = build_draft([outline, room], [], DraftOptions(), {"kind": "dxf"})
    assert len(res.model.rooms) == 1 and res.model.rooms[0].area == pytest.approx(20)
    # a small room in a big one is kept (not an outline)
    big = [(0, 0), (10, 0), (10, 8), (0, 8)]
    res = build_draft([big, room], [], DraftOptions(), {"kind": "dxf"})
    assert len(res.model.rooms) == 2


# ---------------- DXF ----------------
def _doc(units=4, measurement=None):
    ezdxf = pytest.importorskip("ezdxf")
    d = ezdxf.new()
    d.header["$INSUNITS"] = units
    if measurement is not None:
        d.header["$MEASUREMENT"] = measurement
    return d


def _rect(msp, x, y, w, h, **kw):
    msp.add_lwpolyline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], close=True, **kw)


def test_dxf_ocs_mirrored():
    from indoorgs.space.dxf_import import import_dxf_doc
    d = _doc()
    m = d.modelspace()
    _rect(m, 0, 0, 5000, 4000)
    m.add_lwpolyline([(-12000, 0), (-5000, 0), (-5000, 4000), (-12000, 4000)], close=True,
                     dxfattribs={"extrusion": (0, 0, -1)})     # shows at x = 5000..12000 in CAD
    res = import_dxf_doc(d)
    assert res.model.bounds() == pytest.approx((0, 0, 12, 4), abs=1e-6)
    assert plan_scale.plan_trust(res.model.source) == "exact"


def test_dxf_insert_only_and_ignored_counts():
    from indoorgs.space.dxf_import import import_dxf_doc
    d = _doc()
    b = d.blocks.new("FLOOR")
    _rect(b, 0, 0, 5000, 4000)
    _rect(b, 5000, 0, 5000, 4000)
    inner = d.blocks.new("WRAP")
    inner.add_blockref("FLOOR", (0, 0))
    m = d.modelspace()
    m.add_blockref("WRAP", (1000, 0), dxfattribs={"rotation": 90})
    m.add_text("Room 1")
    m.add_text("Room 2")
    m.add_arc((30000, 0), 3000, 0, 90)
    res = import_dxf_doc(d)
    assert len(res.model.rooms) == 2
    assert sorted(tuple(sorted(r.box.size)) for r in res.model.rooms) == [pytest.approx((4, 5))] * 2
    assert any("2 TEXT" in w for w in res.warnings), res.warnings
    assert any("1 ARC" in w for w in res.warnings), res.warnings


def test_dxf_units_guessed():
    from indoorgs.space.dxf_import import import_dxf_doc
    d = _doc(0)                                   # unitless, drawn in metres
    _rect(d.modelspace(), 0, 0, 5, 4)
    _rect(d.modelspace(), 5, 0, 5, 4)
    res = import_dxf_doc(d)
    assert res.model.bounds() == pytest.approx((0, 0, 10, 4))
    assert res.model.source["scale"]["source"] == "default"
    assert plan_scale.plan_trust(res.model.source) == "weak"
    d = _doc(0, measurement=0)                    # imperial, inches
    _rect(d.modelspace(), 0, 0, 200, 160)
    res = import_dxf_doc(d)
    assert res.model.source["scale_m"] == 0.0254
    d = _doc(6)                                   # header says metres, drawing is in mm
    _rect(d.modelspace(), 0, 0, 5000, 4000)
    _rect(d.modelspace(), 5000, 0, 5000, 4000)
    res = import_dxf_doc(d)
    assert res.model.bounds() == pytest.approx((0, 0, 10, 4))
    assert any("millimetres" in w for w in res.warnings)
    assert plan_scale.plan_trust(res.model.source) == "weak"
    d = _doc(6)                                   # user scale wins and is trusted
    _rect(d.modelspace(), 0, 0, 5000, 4000)
    res = import_dxf_doc(d, scale=0.001)
    assert res.model.source["scale"]["source"] == "measured"
    assert plan_scale.plan_trust(res.model.source) == "exact"


def test_old_dxf_plan_keeps_trust():
    assert plan_scale.plan_trust({"kind": "dxf", "scale_m": 0.001, "insunits": 4}) == "exact"
    assert plan_scale.plan_trust({"kind": "dxf", "scale": {"source": "default"}}) == "weak"


def test_dxf_levels():
    from indoorgs.space.dxf_import import import_dxf_doc
    d = _doc()
    m = d.modelspace()
    for z, w in ((0, 9000), (3500, 6000)):
        m.add_polyline3d([(0, 0, z), (5000, 0, z), (5000, 4000, z), (0, 4000, z)], close=True)
        m.add_polyline3d([(5000, 0, z), (w, 0, z), (w, 4000, z), (5000, 4000, z)], close=True)
    res = import_dxf_doc(d)
    assert len(res.model.rooms) == 2 and res.model.bounds()[2] == pytest.approx(9)
    assert "2 levels" in res.warnings[0] and res.extra["level"]["levels_z_m"] == [0, 3.5]
    res = import_dxf_doc(d, level=1)
    assert res.model.bounds()[2] == pytest.approx(6)
    with pytest.raises(ValueError, match="level 5"):
        import_dxf_doc(d, level=5)


def test_dxf_hidden_layers():
    from indoorgs.space.dxf_import import import_dxf_doc
    d = _doc()
    d.layers.add("OLD").freeze()
    d.layers.add("GONE").off()
    m = d.modelspace()
    _rect(m, 0, 0, 5000, 4000)
    _rect(m, 5000, 0, 5000, 4000, dxfattribs={"layer": "OLD"})
    _rect(m, 0, 5000, 5000, 4000, dxfattribs={"layer": "GONE"})
    res = import_dxf_doc(d)
    assert len(res.model.rooms) == 1
    assert any("frozen/off" in w for w in res.warnings)
    lay = {x["name"]: x for x in res.extra["layers"]}
    assert lay["OLD"]["frozen"] and lay["GONE"]["off"]
    assert len(import_dxf_doc(d, include_hidden_layers=True).model.rooms) == 3


def test_dxf_gui_level_and_layers(tmp_path):
    d = _doc()
    for z in (0, 4000):
        d.modelspace().add_polyline3d([(0, 0, z), (5000, 0, z), (5000, 4000, z), (0, 4000, z)], close=True)
    f = tmp_path / "x.dxf"
    d.saveas(f)
    out = pi.run_import(tmp_path, "x.dxf", f.read_bytes(), {"level": 1})
    assert out["level"]["index"] == 1 and out["layers"] and out["size_note"] == "about 5 x 4 m"
    with pytest.raises(pi.ImportError_, match="level"):
        pi.run_import(tmp_path, "x.dxf", f.read_bytes(), {"level": 7})
    with pytest.raises(pi.ImportError_, match="level"):
        pi.run_import(tmp_path, "x.dxf", f.read_bytes(), {"level": True})


# ---------------- images ----------------
def _plan_img(w=800, h=500):
    cv2 = pytest.importorskip("cv2")
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.rectangle(img, (20, 20), (w - 20, h - 20), (0, 0, 0), 3)
    cv2.line(img, (w // 2, 20), (w // 2, h - 20), (0, 0, 0), 3)
    return img


@pytest.mark.parametrize("ext", [".png", ".jpg", ".bmp", ".webp", ".tif"])
def test_header_size(ext):
    import cv2
    ok, buf = cv2.imencode(ext, np.zeros((37, 53, 3), np.uint8))
    assert ok
    assert image_import.image_header_size(buf.tobytes()) == (53, 37)


def _fake_png(w, h):
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", w, h) + b"\x08\x02\x00\x00\x00"


def test_huge_image_refused(tmp_path):
    with pytest.raises(ValueError, match="limit is 400 MP"):
        image_import.load_image(_fake_png(30000, 30000))
    with pytest.raises(pi.ImportError_, match="limit"):
        pi.run_import(tmp_path, "big.png", _fake_png(30000, 30000), {})
    assert not (tmp_path / "source" / "big.png").exists()


def test_large_image_reduced(tmp_path, monkeypatch):
    import cv2
    img = _plan_img(800, 500)
    f = tmp_path / "p.png"
    f.write_bytes(cv2.imencode(".png", img)[1].tobytes())
    monkeypatch.setattr(image_import, "WORK_MAX_PX", 100_000)
    out, info = image_import.load_image(f)
    assert out.shape[0] * out.shape[1] <= 100_000 * 1.01 and info["scale"] < 1 and info["size"] == [800, 500]
    res = image_import.import_image(f, px_per_m=40.0, method="binary")
    assert res.model.source["image_scale"] == pytest.approx(info["scale"], rel=1e-3)
    assert res.model.source["px_per_m"] == pytest.approx(40.0 * info["scale"])
    assert any("reduced" in w for w in res.warnings)


def test_alpha_and_dark_background():
    import cv2
    base = _plan_img()
    rgba = np.zeros(base.shape[:2] + (4,), np.uint8)
    rgba[..., 3] = np.where(base[..., 0] < 128, 255, 0)
    img, info = image_import.load_image(cv2.imencode(".png", rgba)[1].tobytes())
    assert info["alpha"] and img.shape[2] == 3 and np.median(img) == 255
    img, info = image_import.load_image(cv2.imencode(".png", 255 - base)[1].tobytes())
    assert info["inverted"] and np.median(img) == 255
    img, info = image_import.load_image(cv2.imencode(".png", (base[..., 0].astype(np.uint16) * 257))[1].tobytes())
    assert img.dtype == np.uint8 and img.shape[2] == 3 and not info["inverted"]


def test_photo_options_validated(tmp_path):
    import cv2
    data = cv2.imencode(".png", _plan_img())[1].tobytes()
    for opt, msg in (({"px_per_m": True}, "positive number"), ({"px_per_m": 1e6}, "between"),
                     ({"corners": [[0, 0], [10, 10], [20, 20], [30, 30]]}, "in a line"),
                     ({"corners": "abcd"}, "four corner"), ({"auto_corners": "yes"}, "true or false"),
                     ({"snap_tol": float("nan")}, "snap_tol")):
        with pytest.raises(pi.ImportError_, match=msg):
            pi.run_import(tmp_path, "p.png", data, opt)


# ---------------- SVG ----------------
SVG = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 2000 1000">{}</svg>'


def test_svg_transforms():
    assert parse_transform("translate()") == (1, 0, 0, 1, 0, 0)
    bad = []
    parse_transform("rotate(1,2) foo(3)", bad)
    assert len(bad) == 2
    m = parse_transform("skewX(45)")
    assert m[2] == pytest.approx(1.0)
    res = import_svg(SVG.format('<g transform="translate()"><rect x="0" y="0" width="500" height="400"/></g>'),
                     px_per_m=100)
    assert len(res.model.rooms) == 1 and any("malformed" in w for w in res.warnings)


def test_svg_use_utf16_deep(tmp_path):
    txt = SVG.format('<defs><rect id="r" x="0" y="0" width="500" height="400"/></defs>'
                     '<use xlink:href="#r"/><use href="#r" x="500"/><use href="#nope"/>')
    res = import_svg(txt, px_per_m=100)
    assert len(res.model.rooms) == 2 and any("<use>" in w for w in res.warnings)
    f = tmp_path / "u16.svg"
    f.write_bytes(('<?xml version="1.0" encoding="UTF-16"?>'
                   + SVG.format('<rect x="0" y="0" width="500" height="400"/>')).encode("utf-16"))
    assert len(import_svg(f, px_per_m=100).model.rooms) == 1
    deep = SVG.format("<g>" * 3000 + '<rect x="0" y="0" width="500" height="400"/>' + "</g>" * 3000)
    assert len(import_svg(deep, px_per_m=100).model.rooms) == 1
    with pytest.raises(ValueError, match="not a readable SVG"):
        import_svg("<svg><g></svg>", px_per_m=100)


# ---------------- plan.json ----------------
def _plan(**kw):
    return {"version": schemas.VERSION, **kw}


@pytest.mark.parametrize("rooms", [
    [{"id": "a", "box": {"center": [float("nan"), 0], "size": [3, 3]}}],
    [{"id": "a", "floor": [[0, 0], [float("inf"), 0], [1, 1]]}],
    [{"id": "a", "box": {"center": [0, 0], "size": [3, 3]}, "floor_z": float("nan")}],
    ["x"],
    [{"id": ["a"], "box": {"center": [0, 0], "size": [3, 3]}}],
    [{"id": "a", "box": {"center": [True, 0], "size": [3, 3]}}],
])
def test_plan_rejects_bad_values(rooms):
    with pytest.raises(schemas.SchemaError):
        schemas.parse_plan(_plan(rooms=rooms))
    assert pi.validate_plan({"rooms": rooms})[0]["kind"] == "schema"


def test_plan_bowtie_and_floors():
    iss = pi.validate_plan({"rooms": [{"id": "a", "floor": [[0, 0], [4, 4], [4, 0], [0, 4]]}]})
    assert "self_intersect" in [i["kind"] for i in iss]
    two = [{"id": "a", "box": {"center": [0, 0], "size": [5, 4]}, "floor_z": 0, "ceiling_z": 2.7},
           {"id": "b", "box": {"center": [0, 0], "size": [5, 4]}, "floor_z": 3.5, "ceiling_z": 6.2}]
    assert not [i for i in pi.validate_plan({"rooms": two}) if i["kind"] == "overlap"]
    two[1]["floor_z"] = 1.0
    assert [i for i in pi.validate_plan({"rooms": two}) if i["kind"] == "overlap"]


def test_non_dict_room_is_schema_error():
    """server.put_json turns SchemaError into 400 (was AttributeError -> 500)."""
    m = SpaceModel()
    m.add_box_room((0, 0), (3, 3))
    data = m.to_json()
    data["rooms"].append("x")
    with pytest.raises(schemas.SchemaError, match="must be an object"):
        schemas.parse_plan(json.loads(json.dumps(data)))
