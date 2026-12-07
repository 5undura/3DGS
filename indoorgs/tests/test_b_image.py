import math
import cv2
import numpy as np
import pytest

from indoorgs.space import import_image
from indoorgs.space.image_import import order_corners

PPM = 40  # plan image scale px/m


def draw_plan():
    """12x8m plan: corridor (bottom 12x2.5), two rooms (top 6x5.5, 6x5.5), door gaps, text. Wall thickness 0.2m."""
    W, H = 12 * PPM + 80, 8 * PPM + 80
    img = np.full((H, W, 3), 255, np.uint8)
    o = 40
    t = int(0.2 * PPM)

    def P(x, y):  # plan m -> pixels (y up)
        return int(o + x * PPM), int(H - o - y * PPM)

    def wall(a, b):
        cv2.line(img, P(*a), P(*b), (0, 0, 0), t)

    wall((0, 0), (12, 0)); wall((12, 0), (12, 8)); wall((12, 8), (0, 8)); wall((0, 8), (0, 0))
    # corridor top wall y=2.5, two door gaps (x 2-3, 8-9)
    wall((0, 2.5), (2, 2.5)); wall((3, 2.5), (8, 2.5)); wall((9, 2.5), (12, 2.5))
    wall((6, 2.5), (6, 8))
    cv2.putText(img, "B117", P(1.5, 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return img


def test_image_topdown():
    res = import_image(draw_plan(), px_per_m=PPM)
    rooms = sorted(res.model.rooms, key=lambda r: r.area)
    assert len(rooms) == 3, [r.area for r in rooms]
    # inner wall dimensions: room (6-0.2)x(5.5-0.2) ≈ 30.7, corridor (12-0.2)x(2.5-0.2) ≈ 27.1
    assert sorted(round(r.area) for r in rooms) == pytest.approx([27, 31, 31], abs=2)
    assert len(res.segments) >= 5
    hv = [s for s in res.segments if s[0][0] == s[1][0] or s[0][1] == s[1][1]]
    assert len(hv) == len(res.segments)                      # all axis-aligned


def test_image_perspective():
    plan = draw_plan()
    h, w = plan.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[60, 40], [w + 20, 90], [w - 10, h + 60], [30, h + 10]])
    photo = cv2.warpPerspective(plan, cv2.getPerspectiveTransform(src, dst), (w + 80, h + 120),
                                borderValue=(200, 200, 200))
    # assume the outer wall corners in the photo (= plan 0,8 / 12,8 / 12,0 / 0,0) were clicked
    o = 40
    corners_plan = np.float32([[o, o], [o + 12 * PPM, o], [o + 12 * PPM, o + 8 * PPM], [o, o + 8 * PPM]])
    corners_photo = cv2.perspectiveTransform(corners_plan[None], cv2.getPerspectiveTransform(src, dst))[0]
    shuffled = corners_photo[[2, 0, 3, 1]]
    assert np.allclose(order_corners(shuffled), corners_photo)
    # rectifying the 12x8m outer wall centerline rectangle with a 0.5m margin needs four points grown by the margin
    # -> here wall centers as is
    res = import_image(photo, corners=shuffled, size_m=(12, 8), px_per_m=50)
    # the outer wall touches the rectified image border, so rooms must be inside it: blobs touching the border are dropped
    areas = sorted(round(r.area) for r in res.model.rooms)
    assert res.model.source["kind"] == "image" and len(res.model.source["corners"]) == 4
    assert len(areas) == 3, areas
    assert areas == pytest.approx([27, 31, 31], abs=2.5)
    assert res.extra["rectified"].shape[:2] == (400, 600)


# ---- found by experiments/accuracy/plan_eval.py ----
def _box_plan(ppm=50, arrow=False, hatch=False):
    """One 10x4m outer wall (thickness 0.2), outer face = image border = same as clicking the four outer corners."""
    W, H = int(10.2 * ppm), int(4.2 * ppm)
    img = np.full((H, W, 3), 250, np.uint8)
    t = int(0.2 * ppm)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (30, 30, 30), -1)
    cv2.rectangle(img, (t, t), (W - 1 - t, H - 1 - t), (205, 245, 205), -1)   # pale green room
    if arrow:   # green exit arrow (GRAY brightness 110): room center, within 1m of the wall
        cv2.arrowedLine(img, (int(8 * ppm), H // 2), (int(2 * ppm), H // 2), (40, 160, 40), 9, tipLength=0.2)
    if hatch:   # stair hatching: 8 thin lines 0.2m apart below the top wall
        for k in range(1, 9):
            y = t + int(k * 0.2 * ppm)
            cv2.line(img, (int(7 * ppm), y), (int(9.5 * ppm), y), (60, 60, 60), 2)
    return img


def test_image_colored_arrow_is_not_wall():
    res = import_image(_box_plan(arrow=True), px_per_m=50)
    areas = [r.area for r in res.model.rooms]
    assert len(areas) == 1 and areas[0] == pytest.approx(9.8 * 3.8, rel=0.03), areas


def test_image_outer_wall_on_border_is_centered():
    # outer wall centerline = 0.1m inside. Previously only the inner face (0.2m) was found, 0.1m off
    res = import_image(_box_plan(), px_per_m=50)
    ver = sorted(s[0][0] for s in res.segments if s[0][0] == s[1][0])
    hor = sorted(s[0][1] for s in res.segments if s[0][1] == s[1][1])
    assert ver[0] == pytest.approx(0.1, abs=0.03) and ver[-1] == pytest.approx(10.1, abs=0.03), ver
    assert hor[0] == pytest.approx(0.1, abs=0.03) and hor[-1] == pytest.approx(4.1, abs=0.03), hor


def test_image_hatching_does_not_drag_wall():
    # dense parallel lines chained together and dragged the top wall (y=4.1) toward the hatching
    res = import_image(_box_plan(hatch=True), px_per_m=50)
    top = [s for s in res.segments if s[0][1] == s[1][1] and math.dist(*s) > 8]
    assert any(abs(s[0][1] - 4.1) < 0.03 for s in top), top
