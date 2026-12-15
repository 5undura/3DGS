"""Floor plan image (evacuation plan etc.) -> draft wall segments + room candidates (semi-automatic, OpenCV 4.x).

1. Four-point perspective correction: the plan's four corners in the image (TL, TR, BR, BL) and real size (m) ->
   top-down image
2. Wall segments: threshold -> Canny -> HoughLinesP -> axis snap -> merge collinear -> drop short lines
3. Room candidates: remove text/symbols (small blobs) from the wall mask, close by door width to split rooms, then
   empty-space blobs not connected to the outside -> polygons (inner wall dimensions)

Default (method="segment") is plan_segment region segmentation (corridor/room boxes, doors, confidence); 2-3 above are
method="binary" (legacy). Not meant to be fully automatic. The result is a draft to be corrected in the box editor.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from . import geom
from .draft import DraftOptions, DraftResult, build_draft
from .geom import Pt, Seg


def read_image(path: str | Path) -> np.ndarray:
    """imdecode so non-ASCII paths work."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return img


def order_corners(pts) -> np.ndarray:
    """Four points in any order -> TL, TR, BR, BL (image coords)."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], dtype=np.float32)


def rectify(img: np.ndarray, corners, size_m: tuple[float, float], px_per_m: float = 50.0,
            reorder: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Four-point perspective correction. corners = the plan's four corners in the image (px), size_m = real (width,
    height) m.
    Returns: (rectified image, 3x3 homography image->rectified)."""
    src = order_corners(corners) if reorder else np.asarray(corners, dtype=np.float32).reshape(4, 2)
    w, h = int(round(size_m[0] * px_per_m)), int(round(size_m[1] * px_per_m))
    if w < 2 or h < 2:
        raise ValueError("rectified size too small (check size_m, px_per_m)")
    # Four points = outer border of the rectified image (pixel edges: -0.5 and w-0.5 in OpenCV pixel-center coords),
    # so pixel i's center is (i + 0.5) / px_per_m m, matching _to_m. The old (0, w-1) was off by 1px (0.02m) in y
    dst = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    return out, H


def rect_size_px(corners, img_shape=None) -> tuple[float, float, str]:
    """(width px, height px, method) of the four-point quad in the image. Rectified size when the real size is
    unknown. Width = mean of top/bottom edge lengths. Height/width ratio from the focal length computed from two
    vanishing points with a pinhole camera (principal point = image center, square pixels) (Zhang & He 2007,
    whiteboard aspect). Falls back to edge-length ratio."""
    tl, tr, br, bl = order_corners(corners).astype(float)
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    how = "sides"
    if img_shape is not None:
        u0, v0 = img_shape[1] / 2.0, img_shape[0] / 2.0
        m1, m2, m3, m4 = (np.array([p[0], p[1], 1.0]) for p in (tl, tr, bl, br))   # (0,0) (w,0) (0,h) (w,h)
        try:
            k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
            k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
            n2, n3 = k2 * m2 - m1, k3 * m3 - m1
            den = n2[2] * n3[2]
            diag = math.hypot(img_shape[0], img_shape[1])
            if abs(den) > 1e-9:
                f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0)
                       + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0)) / den
                if f2 > 0 and 0.3 * diag < math.sqrt(f2) < 5 * diag:
                    Ai = np.linalg.inv(np.array([[math.sqrt(f2), 0, u0], [0, math.sqrt(f2), v0], [0, 0, 1.0]]))
                    r = math.sqrt(float(n2 @ Ai.T @ Ai @ n2) / float(n3 @ Ai.T @ Ai @ n3))   # width/height
                    # not trusted if >30% off the edge-length ratio (the four points may not be an exact rectangle)
                    if 0.7 < r / (w / h) < 1.3:
                        h, how = w / r, "focal"
        except (ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError):
            pass
    return float(w), float(h), how


def wall_mask(img: np.ndarray, block_m: float | None = None, px_per_m: float = 50.0) -> np.ndarray:
    """Dark lines = 255. With block_m, adaptive threshold (uneven lighting); otherwise Otsu."""
    # Max of the three channels (HSV V) instead of GRAY: green exit arrows and red symbols are dark in GRAY (110, 87)
    # and Otsu took them as walls, blocking corridors. In V they are 160/220, on the bright side
    # (experiments/accuracy/plan_eval.py)
    gray = img if img.ndim == 2 else img.max(axis=2)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    if block_m:
        b = max(3, int(block_m * px_per_m) | 1)
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, b, 10)
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return m


def _drop_small_blobs(mask: np.ndarray, min_px: float) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= min_px
    return np.where(keep[lab], 255, 0).astype(np.uint8)


def _to_m(p, h_px: int, ppm: float) -> Pt:
    return float(p[0]) / ppm, float(h_px - p[1]) / ppm


def merge_axis_segments(segs: list[Seg], line_tol: float, gap: float) -> list[Seg]:
    """Group horizontal/vertical segments on the same line (within line_tol) and join those within gap."""
    hor, ver, other = [], [], []
    for a, b in segs:
        if abs(a[1] - b[1]) < 1e-9:
            hor.append((a[1], min(a[0], b[0]), max(a[0], b[0])))
        elif abs(a[0] - b[0]) < 1e-9:
            ver.append((a[0], min(a[1], b[1]), max(a[1], b[1])))
        else:
            other.append((a, b))

    def merge(items):
        # Longest first; remaining lines within line_tol of it form one group. Previously lines were chained to the
        # preceding line by coordinate order, so dense parallel lines (stair hatching) chained up to the outer wall
        # and merged, off by meters
        groups: list[list] = []
        left = sorted(items, key=lambda it: -(it[2] - it[1]))
        while left:
            c0 = left[0][0]
            groups.append([it for it in left if abs(it[0] - c0) <= line_tol])
            left = [it for it in left if abs(it[0] - c0) > line_tol]
        out = []
        for g in groups:
            ivs = sorted((lo, hi, c) for c, lo, hi in g)
            cur = None
            for lo, hi, c in ivs:
                if cur and lo <= cur[1] + gap:
                    w0, w1 = cur[1] - cur[0], hi - lo
                    cur = [cur[0], max(cur[1], hi), (cur[2] * w0 + c * w1) / max(w0 + w1, 1e-9)]
                else:
                    if cur:
                        out.append(cur)
                    cur = [lo, hi, c]
            if cur:
                out.append(cur)
        return out

    res = [((lo, c), (hi, c)) for lo, hi, c in merge(hor)]
    res += [((c, lo), (c, hi)) for lo, hi, c in merge(ver)]
    return res + other


def detect_segments(img: np.ndarray, px_per_m: float, *, min_len_m: float = 0.5, axis_snap_deg: float = 5.0,
                    merge_tol_m: float = 0.25, merge_gap_m: float = 0.2, hough_threshold: int = 30,
                    canny: tuple[int, int] = (50, 150), mask: np.ndarray | None = None) -> list[Seg]:
    """Wall segment candidates (m, plan coords, y up). Lines on both sides of a wall merge into one within
    merge_tol_m."""
    if mask is None:
        mask = _drop_small_blobs(wall_mask(img, px_per_m=px_per_m), min_len_m * px_per_m)
    # Pad the border by 2px of 0 before Canny: with corners on the outer wall, the wall touched the image border, its
    # outer face line was lost and only the inner face remained, shifting it inward by half a wall thickness (0.1m)
    pad = 2
    edges = cv2.Canny(cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0), *canny)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, hough_threshold,
                            minLineLength=max(5, int(min_len_m * px_per_m * 0.5)),
                            maxLineGap=max(2, int(merge_gap_m * px_per_m)))
    h = mask.shape[0]
    segs: list[Seg] = []
    for x1, y1, x2, y2 in (lines.reshape(-1, 4) - pad if lines is not None else []):
        a, b = _to_m((x1 + 0.5, y1 + 0.5), h, px_per_m), _to_m((x2 + 0.5, y2 + 0.5), h, px_per_m)
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180
        if min(ang, 180 - ang) <= axis_snap_deg:
            y = (a[1] + b[1]) / 2
            a, b = (a[0], y), (b[0], y)
        elif abs(ang - 90) <= axis_snap_deg:
            x = (a[0] + b[0]) / 2
            a, b = (x, a[1]), (x, b[1])
        segs.append((a, b))
    segs = merge_axis_segments(segs, merge_tol_m, merge_gap_m)
    return [s for s in segs if math.dist(*s) >= min_len_m]


def detect_rooms(img: np.ndarray, px_per_m: float, *, door_close_m: float = 1.1, min_blob_m: float = 0.5,
                 min_area: float = 1.0, simplify_m: float = 0.1, mask: np.ndarray | None = None) -> list[list[Pt]]:
    """Empty-space blobs -> room polygons (m, inner wall dimensions). Outside (space touching the image border)
    excluded."""
    if mask is None:
        mask = _drop_small_blobs(wall_mask(img, px_per_m=px_per_m), min_blob_m * px_per_m)
    k = max(3, int(door_close_m * px_per_m))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    free = cv2.bitwise_not(closed)
    n, lab, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    H, W = free.shape
    polys = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        if a / px_per_m ** 2 < min_area:
            continue
        comp = np.where(lab == i, 255, 0).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, max(1.0, simplify_m * px_per_m), True).reshape(-1, 2)
        if len(c) < 3:
            continue
        # Contours are at pixel centers so they come out one pixel smaller: the 0.5px outward correction is ignored
        # (error 1/ppm m)
        polys.append([_to_m((px + 0.5, py + 0.5), H, px_per_m) for px, py in c])
    return polys


def import_image(image, opts: DraftOptions | None = None, *, corners=None, size_m: tuple[float, float] | None = None,
                 px_per_m: float | None = None, door_close_m: float = 1.1, min_len_m: float = 0.5,
                 adaptive_block_m: float | None = None, method: str = "segment", seg_opts=None) -> DraftResult:
    """Floor plan image (path or BGR array) -> DraftResult.

    With corners and size_m: perspective-correct and redraw at px_per_m (default 50) = measured scale.
    With corners only (real size unknown): correct using the quad ratio (rect_size_px); scale is auto-estimated
    (plan_scale).
    px_per_m without corners: already top-down at that scale = measured. Neither: auto-estimated.
    Records {"source": "measured"|"estimated"|"default", ...} in source.scale (see plan_scale header).
    extra: rectified (corrected image), homography, wall_mask, scale (record).
    method="segment" (default): plan_segment regions -> corridors (L/T shapes as several boxes), room boxes + doors
    + confidence (extra["items"]).
    method="binary": legacy (thresholded empty-space blobs -> polygons).
    """
    from . import plan_scale
    if method not in ("segment", "binary"):
        raise ValueError(f"unknown method: {method}")
    opts = opts or DraftOptions(boxes=True)
    img = read_image(image) if isinstance(image, (str, Path)) else image
    warnings: list[str] = []
    Hm = None
    so = seg_opts
    if method == "segment" and so is None:
        from . import plan_segment as ps
        so = ps.SegOptions(min_room_m2=max(opts.min_area, 0.5) * 2)
    if corners is not None and size_m is not None:
        px_per_m = float(px_per_m or 50.0)
        img, Hm = rectify(img, corners, size_m, px_per_m)
        scale = {"source": "measured", "basis": "size_m"}
    elif corners is not None:
        # Real size unknown: correct at native resolution with the image's quad ratio -> estimate scale -> re-correct
        # at that scale
        wpx, hpx, how = rect_size_px(corners, img.shape)
        native, _ = rectify(img, corners, (wpx, hpx), 1.0)
        est, scale = plan_scale.estimate_ppm(native, so if method == "segment" else None)
        size_m = (wpx / est, hpx / est)
        px_per_m = max(est, plan_scale.MIN_SEG_PPM)
        if size_m[0] * size_m[1] * px_per_m ** 2 > 40e6:
            px_per_m = math.sqrt(40e6 / (size_m[0] * size_m[1]))
        img, Hm = rectify(img, corners, size_m, px_per_m)
        scale.update({"aspect": how, "px_per_m": px_per_m})
    elif px_per_m is not None:
        scale = {"source": "measured", "basis": "px_per_m"}
    else:
        px_per_m, scale = plan_scale.estimate_ppm(img, so if method == "segment" else None)
    px_per_m = float(px_per_m)
    scale = plan_scale.round_rec(scale)
    if scale["source"] != "measured":
        warnings.append(plan_scale.human_message(scale))
    if method == "segment":
        res = _import_segment(img, Hm, opts, corners, size_m, px_per_m, so, min_len_m)
        res.model.source["scale"] = scale
        res.warnings[:0] = warnings
        res.extra["scale"] = scale
        return res
    if method != "binary":
        raise ValueError(f"unknown method: {method}")
    mask = wall_mask(img, adaptive_block_m, px_per_m)
    mask = _drop_small_blobs(mask, min_len_m * px_per_m)
    segs = detect_segments(img, px_per_m, min_len_m=min_len_m, mask=mask)
    rooms = detect_rooms(img, px_per_m, door_close_m=door_close_m, min_area=opts.min_area, mask=mask)
    if not segs:
        warnings.append("no wall segments found (check threshold/scale)")
    warnings.append("image draft: room sizes are inner wall dimensions; text/symbols may be detected as walls, check")
    source = {"kind": "image", "px_per_m": px_per_m, "scale": scale}
    if corners is not None:
        source["corners"] = [[float(x), float(y)] for x, y in order_corners(corners)]
        source["size_m"] = [float(size_m[0]), float(size_m[1])]
    # Rooms come out as closed polygons from empty-space blobs. Segments are returned only for the underlay/editing
    draft_opts = DraftOptions(**{**opts.__dict__, "drop_outer": False, "recenter": False})
    res = build_draft(rooms, [], draft_opts, source, warnings)
    res.segments = segs
    res.extra.update({"rectified": img, "homography": Hm, "wall_mask": mask, "scale": scale})
    return res


def _source(px_per_m, corners, size_m, method):
    source = {"kind": "image", "px_per_m": px_per_m, "method": method}
    if corners is not None:
        source["corners"] = [[float(x), float(y)] for x, y in order_corners(corners)]
        source["size_m"] = [float(size_m[0]), float(size_m[1])]
    return source


def items_to_model(items, doors, h_px: int, ppm: float, source: dict, ceiling_z: float):
    """plan_segment Items -> SpaceModel (box rooms) + item list [{id, kind, conf, rooms, info}]."""
    from .model import SpaceModel
    from .plan_segment import px_box_to_m
    order = sorted(range(len(items)), key=lambda k: (items[k].kind != "corridor",
                                                    -round(geom.centroid(_box_poly(items[k].boxes[0], h_px, ppm))[1] / 2),
                                                    geom.centroid(_box_poly(items[k].boxes[0], h_px, ppm))[0]))
    m = SpaceModel(source)
    meta, ids_of = [], {}
    nc = nr = 0
    for k in order:
        it = items[k]
        if it.kind == "corridor":
            nc += 1; base, name = f"corr{nc}", "Corridor"  # placement.py matches "corridor" or "복도"
        else:
            nr += 1; base, name = f"room{nr}", ""
        rids = []
        for j, b in enumerate(it.boxes):
            x0, y0, x1, y1 = px_box_to_m(b, h_px, ppm)
            rid = base if len(it.boxes) == 1 else f"{base}_{j + 1}"
            m.add_box_room(((x0 + x1) / 2, (y0 + y1) / 2), (x1 - x0, y1 - y0), id=rid, name=name, ceiling_z=ceiling_z)
            rids.append(rid)
        for a in range(len(rids)):            # boxes of one region = passage without a wall
            for b in range(a + 1, len(rids)):
                try:
                    m.connect(rids[a], rids[b], width=100.0, tol=0.05)
                except ValueError:
                    pass
        ids_of[k] = rids
        meta.append({"id": base, "kind": it.kind, "conf": it.conf, "rooms": rids, "info": it.info})
    for cx, cy, w, a, b in doors:
        p = ((cx + 0.5) / ppm, (h_px - cy - 0.5) / ppm)
        pick = []
        for k in (a, b):
            best = min(ids_of[k], key=lambda rid: geom.dist_to_boundary(p, m.room(rid).floor))
            pick.append(best)
        try:
            m.add_door(p, width=round(min(max(w / ppm, 0.7), 2.0), 2), rooms=pick, snap=True)
        except ValueError:
            pass
    return m, meta


def _box_poly(b, h_px, ppm):
    from .plan_segment import px_box_to_m
    x0, y0, x1, y1 = px_box_to_m(b, h_px, ppm)
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _import_segment(img, Hm, opts, corners, size_m, px_per_m, seg_opts, min_len_m) -> DraftResult:
    from . import plan_segment as ps
    so = seg_opts or ps.SegOptions(min_room_m2=max(opts.min_area, 0.5) * 2)
    seg = ps.segment(img, px_per_m, so)
    prep = seg["prep"]
    h = img.shape[0]
    m, meta = items_to_model(seg["items"], seg["doors"], h, px_per_m, _source(px_per_m, corners, size_m, "segment"),
                             opts.ceiling_z)
    warnings = []
    nc = sum(1 for x in meta if x["kind"] == "corridor")
    warnings.append(f"regions: {nc} corridors, {len(meta) - nc} rooms, {len(m.doors)} doors"
                    + (" (corridors by colour)" if seg["colour_mode"] else " (no corridor colour: by shape)"))
    d = seg["dropped"]
    if d["hatch"]:
        warnings.append(f"dropped {d['hatch']} hatched/stair cells (use 'click to add region' if needed)")
    low = [x["id"] for x in meta if x["conf"] < 0.6]
    if low:
        warnings.append(f"low confidence (check): {', '.join(low)}")
    if not meta:
        warnings.append("no regions found: check the four points and scale (px/m), or use 'click to add region'")
    # Underlay segments from the closed ink (same line detection as the legacy method)
    segs = detect_segments(img, px_per_m, min_len_m=min_len_m, mask=(prep.ink * 255).astype(np.uint8))
    res = DraftResult(m, warnings, segs, [])
    res.extra.update({"rectified": img, "homography": Hm, "wall_mask": (prep.closed * 255).astype(np.uint8),
                      "items": meta, "seg": seg})
    return res
