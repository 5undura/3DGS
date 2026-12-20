"""E: floor plan import and check API."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from indoorgs.gui.server import create_app  # noqa: E402
from test_b_image import PPM, draw_plan  # noqa: E402
from test_b_svg import SVG  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


@pytest.fixture
def proj(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root)
    return root


@pytest.fixture
def client(proj):
    return TestClient(create_app(proj))


def up(client, name, data, **opt):
    return client.post("/api/plan/import", files={"file": (name, data)}, data={"options": json.dumps(opt)})


def test_import_svg(client, proj):
    before = (proj / "floorplan" / "plan.json").read_bytes()
    r = up(client, "도면.svg", SVG.encode(), px_per_m=100)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["kind"] == "svg" and j["n_rooms"] == 4
    assert len(j["plan"]["rooms"]) == 4 and j["plan"]["source"]["px_per_m"] == 100
    assert j["segments"] and len(j["segments"][0]) == 2 and len(j["segments"][0][0]) == 2
    assert j["bounds"][0] == pytest.approx(0) and j["bounds"][1] == pytest.approx(0)   # recenter by default
    assert (proj / "floorplan" / "source" / "도면.svg").read_text(encoding="utf-8") == SVG   # Korean file name on purpose
    assert (proj / "floorplan" / "plan.json").read_bytes() == before                # not saved
    # same content again -> same file, different content -> numbered
    up(client, "도면.svg", SVG.encode(), px_per_m=50)
    assert len(list((proj / "floorplan" / "source").iterdir())) == 1
    r2 = up(client, "도면.svg", SVG.replace("B120", "B121").encode(), px_per_m=100)
    assert r2.json()["source_file"] == "floorplan/source/도면_2.svg"


def test_import_svg_scale_optional(client, proj):
    # scale not required (11-29): rough guess with source.scale = default -> size fitted from video (merge)
    r = up(client, "a.svg", SVG.encode())
    assert r.status_code == 200
    sc = r.json()["plan"]["source"]["scale"]
    assert sc["source"] == "default" and "automatically" in r.json()["warnings"][0]
    r = up(client, "a.txt", b"x")
    assert r.status_code == 400
    assert not (proj / "floorplan" / "source" / "a.txt").exists()     # on failure the just-created source is removed
    assert up(client, "a.svg", b"<svg", px_per_m=10).status_code == 400


def test_import_dxf(client, proj, tmp_path):
    pytest.importorskip("ezdxf")
    from test_b_dxf import make_dxf
    f = tmp_path / "p.dxf"
    make_dxf(f)
    j = up(client, "p.dxf", f.read_bytes(), snap_tol=0.03).json()
    assert j["kind"] == "dxf" and j["n_rooms"] == 3, j
    assert j["plan"]["source"]["scale_m"] == 0.001
    # scale override (two-point measurement: 1000 units = 2 m -> x2)
    j2 = up(client, "p.dxf", f.read_bytes(), snap_tol=0.06, scale_points=[[0, 0], [1000, 0], 2.0]).json()
    a1 = sorted(r["box"]["size"][0] * r["box"]["size"][1] for r in j["plan"]["rooms"])
    a2 = sorted(r["box"]["size"][0] * r["box"]["size"][1] for r in j2["plan"]["rooms"])
    assert a2 == pytest.approx([4 * a for a in a1], rel=0.02)


def test_import_image(client, proj):
    ok, buf = cv2.imencode(".png", draw_plan())
    # top-down image: without four points
    j = up(client, "plan.png", buf.tobytes(), px_per_m=PPM).json()
    assert j["kind"] == "image" and j["n_rooms"] == 3, j.get("warnings")
    assert j["rectified_png"].startswith("data:image/png;base64,")
    al = j["plan"]["source"]["image_align"]
    assert al["px_per_m"] == PPM and al["flip_y"] is True and al["origin_px"][1] == j["image_size"][1]
    assert not (proj / "floorplan" / "plan.png").exists()
    # four points + save plan.png -> existing plan.png moved aside
    (proj / "floorplan" / "plan.png").write_bytes(b"old")
    h, w = draw_plan().shape[:2]
    o = 40
    corners = [[o, o], [o + 12 * PPM, o], [o + 12 * PPM, h - o], [o, h - o]]
    j = up(client, "photo.jpg", buf.tobytes(), corners=corners, size_m=[12, 8], px_per_m=50, save_png=True).json()
    assert j["plan_png"] == "floorplan/plan.png" and j["moved_png"].startswith("floorplan/plan_")
    assert (proj / j["moved_png"]).read_bytes() == b"old"
    img = cv2.imdecode(np.fromfile(str(proj / "floorplan" / "plan.png"), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (400, 600)
    assert j["plan"]["source"]["size_m"] == [12, 8]
    assert (proj / "floorplan" / "source" / "photo.jpg").exists()


def test_validate(client, proj):
    assert client.get("/api/plan/validate").json()["issues"] == []
    plan = client.get("/api/plan").json()
    plan["rooms"].append({"id": "x", "box": {"center": [2, 5], "size": [2, 2], "yaw_deg": 0}, "floor_z": 0, "ceiling_z": 2.6})
    plan["doors"].append({"id": "dx", "rooms": ["x"], "center": [5, 5], "width": 0.9, "height": 2.1})
    iss = client.post("/api/plan/validate", json=plan).json()["issues"]
    kinds = {i["kind"] for i in iss}
    assert {"overlap", "door_off_wall"} <= kinds
    ov = next(i for i in iss if i["kind"] == "overlap")
    assert ov["level"] == "error" and "x" in ov["ids"]
    # saving is not blocked; issues are returned
    r = client.put("/api/plan", json=plan)
    assert r.status_code == 200 and any(i["kind"] == "overlap" for i in r.json()["issues"])
    assert any(i["kind"] == "overlap" for i in client.get("/api/plan/validate").json()["issues"])
    assert client.post("/api/plan/validate", json={"rooms": []}).json()["issues"] == []


def test_image_align_roundtrip(client, proj):
    plan = client.get("/api/plan").json()
    plan["source"] = {"kind": "boxes", "image_align": {"px_per_m": 40, "origin_px": [12, 300], "flip_y": True}}
    assert client.put("/api/plan", json=plan).status_code == 200
    assert client.get("/api/plan").json()["source"]["image_align"]["origin_px"] == [12, 300]


def test_auto_corners_finds_tilted_sign():
    """Floor plan in an obliquely photographed frame -> four corners.
    A notice posted next to it is ignored (opposite edges not parallel)."""
    import cv2
    from indoorgs.gui.plan_import import auto_corners
    img = np.full((900, 1600, 3), 200, np.uint8)
    quad = np.array([[400, 200], [1150, 230], [1170, 760], [380, 800]], np.int32)
    cv2.fillConvexPoly(img, quad, (245, 245, 245))
    cv2.polylines(img, [quad], True, (30, 30, 30), 4)
    cv2.rectangle(img, (600, 400), (900, 600), (30, 30, 30), 3)          # room inside the plan
    cv2.rectangle(img, (1200, 250), (1450, 600), (240, 240, 255), -1)    # notice next to it
    c = auto_corners(img)
    assert c is not None
    got = sorted(map(tuple, np.round(c).astype(int).tolist()))
    want = sorted(map(tuple, quad.tolist()))
    assert all(abs(a[0] - b[0]) <= 8 and abs(a[1] - b[1]) <= 8 for a, b in zip(got, want)), got
    assert auto_corners(np.full((300, 300, 3), 128, np.uint8)) is None


@pytest.mark.slow    # 5-10 s (plan photo detection / fill backdrop on a synthetic room); CI runs it on the full entry
def test_import_auto_corners_option(client, proj):
    """Floor plan image pasted obliquely like a wall photo -> auto_corners rectifies it and finds the room."""
    plan = draw_plan()
    h, w = plan.shape[:2]
    img = np.full((900, 1400, 3), 170, np.uint8)
    dst = np.float32([[300, 150], [1150, 180], [1170, 760], [280, 790]])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
    warped = cv2.warpPerspective(plan, M, (1400, 900), borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (1400, 900))
    img[mask > 0] = warped[mask > 0]
    ok, buf = cv2.imencode(".jpg", img)
    j = up(client, "wall.jpg", buf.tobytes(), auto_corners=True).json()
    assert len(j["auto_corners"]) == 4 and j["n_rooms"] >= 2, j.get("warnings")
    assert j["plan"]["source"]["corners"] and j["plan"]["source"]["size_m"]
    j0 = up(client, "wall.jpg", buf.tobytes()).json()            # default as before (whole image, no four points)
    assert "auto_corners" not in j0
