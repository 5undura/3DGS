"""도면 사진(피난 안내도 등) -> 벽 선분 + 방 후보 초안 (반자동, OpenCV 4.x).

1. 네 점 원근 보정: 사진 속 도면 네 모서리(왼위, 오른위, 오른아래, 왼아래)와 실제 크기(m) -> 위에서 본 이미지
2. 벽 선분: 이진화 -> Canny -> HoughLinesP -> 축 정렬 스냅 -> 같은 줄 합치기 -> 짧은 선 버림
3. 방 후보: 벽 마스크에서 글자·기호(작은 덩어리)를 지우고, 문 폭만큼 닫아 방을 나눈 뒤
   바깥과 이어지지 않은 빈 공간 덩어리 -> 다각형 (벽 안쪽 치수)

기본(method="segment")은 plan_segment 영역 분할(복도·방 박스, 문, 믿음)이고 위 2·3 은 method="binary"(예전 방식).
완전 자동이 목표가 아니다. 결과는 사람이 박스 편집기에서 고칠 초안이다.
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
    """한글 경로에서도 읽히게 imdecode."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"이미지를 못 읽음: {path}")
    return img


def order_corners(pts) -> np.ndarray:
    """아무 순서 네 점 -> 왼위, 오른위, 오른아래, 왼아래 (이미지 좌표)."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], dtype=np.float32)


def rectify(img: np.ndarray, corners, size_m: tuple[float, float], px_per_m: float = 50.0,
            reorder: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """네 점 원근 보정. corners = 사진 속 도면 네 모서리(px), size_m = 그 사각형의 실제 (가로, 세로) m.
    돌려줌: (보정 이미지, 3x3 호모그래피 사진->보정)."""
    src = order_corners(corners) if reorder else np.asarray(corners, dtype=np.float32).reshape(4, 2)
    w, h = int(round(size_m[0] * px_per_m)), int(round(size_m[1] * px_per_m))
    if w < 2 or h < 2:
        raise ValueError("보정 크기가 너무 작음 (size_m·px_per_m 확인)")
    # 네 점 = 보정 이미지의 바깥 테두리(픽셀 가장자리, OpenCV 픽셀 중심 좌표로 -0.5 와 w-0.5): 픽셀 i 의 중심이
    # (i + 0.5) / px_per_m m 가 되어 _to_m 과 맞음. 예전 (0, w-1) 은 y 로 1px(0.02m) 어긋났음
    dst = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    return out, H


def rect_size_px(corners, img_shape=None) -> tuple[float, float, str]:
    """사진 속 네 점 사각형의 (가로 px, 세로 px, 방법). 실제 크기를 모를 때 보정 그림 크기.
    가로 = 위·아래 변 길이 평균. 세로/가로 비는 핀홀 카메라(주점 = 사진 가운데, 정사각 화소)로 두 소실점에서
    초점 거리를 구해 계산 (Zhang & He 2007, 화이트보드 비율). 초점이 안 나오면(거의 정면, 이상한 값) 변 길이 평균 비."""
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
                    r = math.sqrt(float(n2 @ Ai.T @ Ai @ n2) / float(n3 @ Ai.T @ Ai @ n3))   # 가로/세로
                    # 변 길이 비와 30% 넘게 다르면 믿지 않음 (네 점이 정확한 직사각형이 아닐 수 있음)
                    if 0.7 < r / (w / h) < 1.3:
                        h, how = w / r, "focal"
        except (ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError):
            pass
    return float(w), float(h), how


def wall_mask(img: np.ndarray, block_m: float | None = None, px_per_m: float = 50.0) -> np.ndarray:
    """어두운 선 = 255. block_m 을 주면 적응형 이진화(조명 고르지 않은 사진), 아니면 Otsu."""
    # 밝기(GRAY) 대신 세 채널 중 최댓값(HSV 의 V): 초록 대피 화살표·빨간 기호는 GRAY 로는 어두워(110, 87)
    # Otsu 에서 벽으로 잡혀 복도를 막았음. V 로는 160·220 이라 밝은 쪽 (experiments/accuracy/plan_eval.py)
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
    """가로·세로 선분을 같은 줄(line_tol 안)끼리 묶고, gap 안으로 이어지면 하나로."""
    hor, ver, other = [], [], []
    for a, b in segs:
        if abs(a[1] - b[1]) < 1e-9:
            hor.append((a[1], min(a[0], b[0]), max(a[0], b[0])))
        elif abs(a[0] - b[0]) < 1e-9:
            ver.append((a[0], min(a[1], b[1]), max(a[1], b[1])))
        else:
            other.append((a, b))

    def merge(items):
        # 긴 선부터, 그 선에서 line_tol 안의 남은 선을 한 묶음으로. 예전엔 좌표순으로 바로 앞 선과 line_tol 안이면
        # 이어 붙여서, 계단 빗금처럼 촘촘한 평행선이 사슬로 이어져 바깥벽까지 한 줄로 합쳐져 수 m 어긋났음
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
    """벽 선분 후보 (m, 도면 좌표 y 위). 벽 두께 양쪽 선은 merge_tol_m 안이면 한 줄로 합쳐짐."""
    if mask is None:
        mask = _drop_small_blobs(wall_mask(img, px_per_m=px_per_m), min_len_m * px_per_m)
    # 테두리를 0 으로 2px 넓혀 Canny: 네 모서리를 바깥벽에 찍으면 바깥벽이 이미지 테두리에 붙어 바깥 면 선이
    # 안 나오고 안쪽 면만 남아 벽 반 두께(0.1m)만큼 안으로 들어왔음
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
    """빈 공간 덩어리 -> 방 다각형 (m, 벽 안쪽 치수). 바깥(이미지 테두리에 닿은 공간)은 뺌."""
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
        # 윤곽은 픽셀 중심이라 한 픽셀 작게 나옴: 바깥 경계 쪽으로 0.5px 보정은 무시 (오차 1/ppm m)
        polys.append([_to_m((px + 0.5, py + 0.5), H, px_per_m) for px, py in c])
    return polys


def import_image(image, opts: DraftOptions | None = None, *, corners=None, size_m: tuple[float, float] | None = None,
                 px_per_m: float | None = None, door_close_m: float = 1.1, min_len_m: float = 0.5,
                 adaptive_block_m: float | None = None, method: str = "segment", seg_opts=None) -> DraftResult:
    """도면 사진(경로 또는 BGR 배열) -> DraftResult.

    corners·size_m 을 주면 원근 보정 후 px_per_m(없으면 50) 로 다시 그림 = 실측 축척.
    corners 만 주면(실제 크기 모름) 네 점 사각형 비율(rect_size_px)로 보정하고 축척은 자동 추정(plan_scale).
    corners 없이 px_per_m 을 주면 이미 위에서 본 그림이고 그 축척 = 실측. 둘 다 없으면 자동 추정.
    source.scale 에 {"source": "measured"|"estimated"|"default", ...} 기록 (plan_scale 머리말).
    extra: rectified(보정 이미지), homography, wall_mask, scale(기록).
    method="segment"(기본): plan_segment 영역 분할 -> 복도(ㄱ·T 는 여러 박스)·방 박스 + 문 + 믿음(extra["items"]).
    method="binary": 예전 방식 (이진화 빈 공간 덩어리 -> 다각형).
    """
    from . import plan_scale
    if method not in ("segment", "binary"):
        raise ValueError(f"모르는 method: {method}")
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
        # 실제 크기 모름: 사진 속 비율로 원래 해상도 그대로 보정 -> 축척 추정 -> 그 축척으로 다시 보정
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
        raise ValueError(f"모르는 method: {method}")
    mask = wall_mask(img, adaptive_block_m, px_per_m)
    mask = _drop_small_blobs(mask, min_len_m * px_per_m)
    segs = detect_segments(img, px_per_m, min_len_m=min_len_m, mask=mask)
    rooms = detect_rooms(img, px_per_m, door_close_m=door_close_m, min_area=opts.min_area, mask=mask)
    if not segs:
        warnings.append("벽 선분을 못 찾음 (이진화·축척 확인)")
    warnings.append("사진 초안: 방 크기는 벽 안쪽 치수, 글자·기호가 벽으로 잡힐 수 있으니 확인할 것")
    source = {"kind": "image", "px_per_m": px_per_m, "scale": scale}
    if corners is not None:
        source["corners"] = [[float(x), float(y)] for x, y in order_corners(corners)]
        source["size_m"] = [float(size_m[0]), float(size_m[1])]
    # 방은 빈 공간 덩어리에서 이미 닫힌 다각형으로 나옴. 선분은 밑그림·수정용으로만 돌려줌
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
    """plan_segment Item 들 -> SpaceModel (박스 방) + 항목 목록 [{id, kind, conf, rooms, info}]."""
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
            nc += 1; base, name = f"corr{nc}", "복도"
        else:
            nr += 1; base, name = f"room{nr}", ""
        rids = []
        for j, b in enumerate(it.boxes):
            x0, y0, x1, y1 = px_box_to_m(b, h_px, ppm)
            rid = base if len(it.boxes) == 1 else f"{base}_{j + 1}"
            m.add_box_room(((x0 + x1) / 2, (y0 + y1) / 2), (x1 - x0, y1 - y0), id=rid, name=name, ceiling_z=ceiling_z)
            rids.append(rid)
        for a in range(len(rids)):            # 한 영역 박스끼리 = 벽 없는 통로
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
    warnings.append(f"영역 분할: 복도 {nc}개 · 방 {len(meta) - nc}개 · 문 {len(m.doors)}개"
                    + (" (복도 색으로 구분)" if seg["colour_mode"] else " (복도 색 없음: 모양으로 구분)"))
    d = seg["dropped"]
    if d["hatch"]:
        warnings.append(f"빗금·계단 칸 {d['hatch']}개 뺌 (필요하면 '클릭해서 영역 추가')")
    low = [x["id"] for x in meta if x["conf"] < 0.6]
    if low:
        warnings.append(f"믿음 낮음 (확인할 것): {', '.join(low)}")
    if not meta:
        warnings.append("영역을 못 찾음: 네 점·축척(px/m)을 확인하거나 '클릭해서 영역 추가'로 하나씩")
    # 밑그림 선분은 닫힌 잉크에서 (예전 방식과 같은 선 검출)
    segs = detect_segments(img, px_per_m, min_len_m=min_len_m, mask=(prep.ink * 255).astype(np.uint8))
    res = DraftResult(m, warnings, segs, [])
    res.extra.update({"rectified": img, "homography": Hm, "wall_mask": (prep.closed * 255).astype(np.uint8),
                      "items": meta, "seg": seg})
    return res
