import pytest

ezdxf = pytest.importorskip("ezdxf")

from indoorgs.space import DraftOptions, import_dxf


def make_dxf(path):
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 4        # mm
    msp = doc.modelspace()
    # room A 6x4m, room B 5x4m: closed polylines (mm)
    msp.add_lwpolyline([(0, 0), (6000, 0), (6000, 4000), (0, 4000)], close=True)
    msp.add_lwpolyline([(7000, 0), (12000, 0), (12000, 4000), (7000, 4000)], close=True)
    # room C 4x3m: loose lines, endpoints off by ~10mm, one side in two pieces
    msp.add_line((0, 5000), (2000, 5000))
    msp.add_line((2010, 5005), (4000, 5000))
    msp.add_line((4000, 5000), (4005, 8000))
    msp.add_line((4000, 8010), (0, 8000))
    msp.add_line((0, 8000), (0, 5008))
    # small column (0.3x0.3) and building outline (contains all rooms)
    msp.add_lwpolyline([(3000, 1000), (3300, 1000), (3300, 1300), (3000, 1300)], close=True)
    msp.add_lwpolyline([(-500, -500), (12500, -500), (12500, 8500), (-500, 8500)], close=True)
    doc.saveas(path)


def test_dxf_rooms(tmp_path):
    f = tmp_path / "plan.dxf"
    make_dxf(f)
    res = import_dxf(f, DraftOptions(snap_tol=0.03))
    rooms = res.model.rooms
    assert len(rooms) == 3, res.warnings
    areas = sorted(r.area for r in rooms)
    assert areas == pytest.approx([12, 20, 24], abs=0.2)
    assert all(r.is_box for r in rooms)
    sizes = sorted(tuple(sorted(r.box.size)) for r in rooms)
    assert sizes[0] == pytest.approx((3, 4), abs=0.05)
    assert res.model.source["kind"] == "dxf" and res.model.source["scale_m"] == 0.001
    assert any("outer" in w for w in res.warnings)
    assert any(r == "small" for r, _ in res.dropped)
    res.model.save(tmp_path / "out.json")           # passes format validation


def test_dxf_tight_tolerance_fails_to_close(tmp_path):
    f = tmp_path / "plan.dxf"
    make_dxf(f)
    res = import_dxf(f, DraftOptions(snap_tol=0.001, drop_outer=False))
    assert len(res.model.rooms) == 3                 # A, B, outline (C not closed)
