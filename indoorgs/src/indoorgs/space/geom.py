"""2D geometry helpers (no shapely). Units m, plan coords (x right, y up).

Point = (x, y), polygon = list of points (closing point not repeated), segment = ((x1, y1), (x2, y2)).
"""
from __future__ import annotations

import math
from collections import defaultdict

Pt = tuple[float, float]
Seg = tuple[Pt, Pt]


def signed_area(poly: list[Pt]) -> float:
    """Positive if counter-clockwise."""
    n = len(poly)
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))


def area(poly: list[Pt]) -> float:
    return abs(signed_area(poly))


def perimeter(poly: list[Pt]) -> float:
    n = len(poly)
    return sum(math.dist(poly[i], poly[(i + 1) % n]) for i in range(n))


def ccw(poly: list[Pt]) -> list[Pt]:
    return list(poly) if signed_area(poly) >= 0 else list(poly)[::-1]


def centroid(poly: list[Pt]) -> Pt:
    a = signed_area(poly)
    n = len(poly)
    if abs(a) < 1e-12:
        return sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n
    cx = cy = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        c = x1 * y2 - x2 * y1
        cx += (x1 + x2) * c
        cy += (y1 + y2) * c
    return cx / (6 * a), cy / (6 * a)


def bbox(poly: list[Pt]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def point_in_poly(p: Pt, poly: list[Pt]) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
    return inside


def self_intersects(poly: list[Pt]) -> bool:
    """Whether two non-adjacent edges of the polygon cross or touch (bow-tie outlines)."""
    n = len(poly)
    if n < 4:
        return False
    E = edges(poly)
    for i in range(n):
        a, b = E[i]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue                      # adjacent through the closing vertex
            c, d = E[j]
            if _intersect(a, b, c, d) is not None:
                return True
    return False


def closest_on_segment(p: Pt, a: Pt, b: Pt) -> tuple[Pt, float, float]:
    """(nearest point, distance, fraction u along the segment)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    u = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
    q = (a[0] + u * dx, a[1] + u * dy)
    return q, math.dist(p, q), u


def edges(poly: list[Pt]) -> list[Seg]:
    return [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]


def nearest_edge(p: Pt, poly: list[Pt]) -> tuple[int, Pt, float]:
    """(edge index, nearest point on the edge, distance)."""
    best = (-1, p, math.inf)
    for i, (a, b) in enumerate(edges(poly)):
        q, d, _ = closest_on_segment(p, a, b)
        if d < best[2]:
            best = (i, q, d)
    return best


def dist_to_boundary(p: Pt, poly: list[Pt]) -> float:
    return nearest_edge(p, poly)[2]


def is_convex(poly: list[Pt]) -> bool:
    n = len(poly)
    sign = 0
    for i in range(n):
        (x1, y1), (x2, y2), (x3, y3) = poly[i], poly[(i + 1) % n], poly[(i + 2) % n]
        c = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
        if abs(c) > 1e-12:
            s = 1 if c > 0 else -1
            if sign and s != sign:
                return False
            sign = s
    return True


def clip_convex(subject: list[Pt], clip: list[Pt]) -> list[Pt]:
    """Sutherland-Hodgman. clip must be convex."""
    out = list(subject)
    clip = ccw(clip)
    n = len(clip)
    for i in range(n):
        a, b = clip[i], clip[(i + 1) % n]
        inp, out = out, []
        if not inp:
            break

        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

        def cross(p, q):
            x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
            x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return x1 + t * (x2 - x1), y1 + t * (y2 - y1)

        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            if inside(q):
                if not inside(p):
                    out.append(cross(p, q))
                out.append(q)
            elif inside(p):
                out.append(cross(p, q))
    return out


def overlap_area(a: list[Pt], b: list[Pt], grid: float = 0.1) -> float:
    """Overlap area of two polygons. Exact if one is convex, else approximated by grid sampling (grid m)."""
    ax0, ay0, ax1, ay1 = bbox(a)
    bx0, by0, bx1, by1 = bbox(b)
    x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    if is_convex(b):
        r = clip_convex(a, b)
        return area(r) if len(r) >= 3 else 0.0
    if is_convex(a):
        r = clip_convex(b, a)
        return area(r) if len(r) >= 3 else 0.0
    cnt = 0
    nx, ny = max(1, int((x1 - x0) / grid)), max(1, int((y1 - y0) / grid))
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    for i in range(nx):
        for j in range(ny):
            p = (x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy)
            if point_in_poly(p, a) and point_in_poly(p, b):
                cnt += 1
    return cnt * dx * dy


def shared_walls(a: list[Pt], b: list[Pt], tol: float = 0.3, min_len: float = 0.3) -> list[Seg]:
    """Spans where edges of two polygons touch (parallel, distance <= tol, overlap >= min_len). Returned in a's edge coords."""
    out = []
    for p1, p2 in edges(a):
        L = math.dist(p1, p2)
        if L < 1e-9:
            continue
        ux, uy = (p2[0] - p1[0]) / L, (p2[1] - p1[1]) / L
        for q1, q2 in edges(b):
            M = math.dist(q1, q2)
            if M < 1e-9:
                continue
            vx, vy = (q2[0] - q1[0]) / M, (q2[1] - q1[1]) / M
            if abs(ux * vy - uy * vx) > 0.05:      # tilted more than ~3 degrees: not parallel
                continue
            # distance of q's endpoints along a's edge direction and perpendicular to it
            off = [((q[0] - p1[0]) * ux + (q[1] - p1[1]) * uy, (q[0] - p1[0]) * -uy + (q[1] - p1[1]) * ux) for q in (q1, q2)]
            if max(abs(off[0][1]), abs(off[1][1])) > tol:
                continue
            lo, hi = max(0.0, min(off[0][0], off[1][0])), min(L, max(off[0][0], off[1][0]))
            if hi - lo >= min_len:
                out.append(((p1[0] + ux * lo, p1[1] + uy * lo), (p1[0] + ux * hi, p1[1] + uy * hi)))
    return out


# ---------------- segment cleanup / closed polygon search ----------------
def _snap_points(segs: list[Seg], tol: float) -> tuple[list[Pt], list[tuple[int, int]]]:
    """Merge endpoints within tol. (point list, segments = point index pairs)."""
    pts: list[Pt] = []
    cnt: list[int] = []
    cell: dict[tuple[int, int], list[int]] = defaultdict(list)
    size = max(tol, 1e-9)

    def find(p: Pt) -> int:
        gx, gy = int(math.floor(p[0] / size)), int(math.floor(p[1] / size))
        best, bd = -1, tol
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for k in cell[(ix, iy)]:
                    d = math.dist(pts[k], p)
                    if d <= bd:
                        best, bd = k, d
        if best >= 0:
            # move to mean position (grid cell keeps the first position; fine within tol)
            n = cnt[best]
            pts[best] = ((pts[best][0] * n + p[0]) / (n + 1), (pts[best][1] * n + p[1]) / (n + 1))
            cnt[best] += 1
            return best
        pts.append(p)
        cnt.append(1)
        cell[(gx, gy)].append(len(pts) - 1)
        return len(pts) - 1

    idx = []
    for a, b in segs:
        i, j = find(a), find(b)
        if i != j:
            idx.append((min(i, j), max(i, j)))
    return pts, sorted(set(idx))


def _split_one(a: Pt, b: Pt, others, tol: float, out: list[Seg]) -> None:
    L = math.dist(a, b)
    if L < 1e-9:
        return
    cuts = [0.0, 1.0]
    for c, d in others:
        for p in (c, d):
            _, dist, u = closest_on_segment(p, a, b)
            if dist <= tol and tol / L < u < 1 - tol / L:
                cuts.append(u)
        x = _intersect(a, b, c, d)
        if x is not None and tol / L < x < 1 - tol / L:
            cuts.append(x)
    cuts = sorted(set(round(u, 9) for u in cuts))
    for u0, u1 in zip(cuts, cuts[1:]):
        if (u1 - u0) * L > tol:
            out.append(((a[0] + u0 * (b[0] - a[0]), a[1] + u0 * (b[1] - a[1])),
                        (a[0] + u1 * (b[0] - a[0]), a[1] + u1 * (b[1] - a[1]))))


MAX_CELLS_PER_SEG = 4096     # longer segments (relative to the grid) are checked against every segment


def split_at_touches(segs: list[Seg], tol: float) -> list[Seg]:
    """Split a segment where another segment's endpoint touches its middle (T). Crossings (X) are split too.
    Candidates come from a uniform grid over segment bounding boxes (grown by tol): a segment that touches or crosses
    another always shares a cell with it, so the result equals the all-pairs check (kept as the reference in tests)."""
    n = len(segs)
    out: list[Seg] = []
    if n == 0:
        return out
    boxes = [(min(a[0], b[0]) - tol, min(a[1], b[1]) - tol, max(a[0], b[0]) + tol, max(a[1], b[1]) + tol)
             for a, b in segs]
    x0, y0 = min(bx[0] for bx in boxes), min(bx[1] for bx in boxes)
    x1, y1 = max(bx[2] for bx in boxes), max(bx[3] for bx in boxes)
    lens = sorted(math.dist(a, b) for a, b in segs)
    span = max(x1 - x0, y1 - y0, 1e-9)
    size = max(lens[len(lens) // 2], 2 * tol, span / 2048, 1e-9)
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    big: list[int] = []
    cells: list[tuple[int, int, int, int] | None] = []
    for i, (bx0, by0, bx1, by1) in enumerate(boxes):
        c = (int((bx0 - x0) // size), int((by0 - y0) // size), int((bx1 - x0) // size), int((by1 - y0) // size))
        if (c[2] - c[0] + 1) * (c[3] - c[1] + 1) > MAX_CELLS_PER_SEG:
            big.append(i)
            cells.append(None)
            continue
        cells.append(c)
        for gx in range(c[0], c[2] + 1):
            for gy in range(c[1], c[3] + 1):
                grid[(gx, gy)].append(i)
    for i, (a, b) in enumerate(segs):
        c = cells[i]
        if c is None:
            cand = set(range(n))
        else:
            cand = set(big)
            for gx in range(c[0], c[2] + 1):
                for gy in range(c[1], c[3] + 1):
                    cand.update(grid.get((gx, gy), ()))
        cand.discard(i)
        _split_one(a, b, (segs[j] for j in sorted(cand)), tol, out)
    return out


def bridge_gaps(segs: list[Seg], tol: float, min_gap: float, max_gap: float, angle_deg: float = 5.0) -> list[Seg]:
    """Door openings drawn as a gap in a wall line: pairs of dead ends (one connection after snapping by tol) whose
    segments are collinear (within angle_deg) and face each other across min_gap..max_gap. Returns the bridging
    segments (closest pairs first, each end used once)."""
    if not segs or max_gap <= 0 or max_gap < min_gap:
        return []
    pts, idx = _snap_points(split_at_touches(segs, tol), tol)
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j in idx:
        adj[i].append(j)
        adj[j].append(i)
    ends = []
    for k, nb in adj.items():
        if len(nb) == 1:
            p, q = pts[k], pts[nb[0]]
            L = math.dist(p, q)
            if L > 1e-9:
                ends.append((k, ((p[0] - q[0]) / L, (p[1] - q[1]) / L)))
    cos_t = math.cos(math.radians(angle_deg))
    cell: dict[tuple[int, int], list[int]] = defaultdict(list)
    for e, (k, _) in enumerate(ends):
        cell[(int(math.floor(pts[k][0] / max_gap)), int(math.floor(pts[k][1] / max_gap)))].append(e)
    pairs = []
    for e, (k, d) in enumerate(ends):
        gx, gy = int(math.floor(pts[k][0] / max_gap)), int(math.floor(pts[k][1] / max_gap))
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for f in cell.get((ix, iy), ()):
                    if f <= e:
                        continue
                    k2, d2 = ends[f]
                    v = (pts[k2][0] - pts[k][0], pts[k2][1] - pts[k][1])
                    g = math.hypot(*v)
                    if not (min_gap <= g <= max_gap):
                        continue
                    u = (v[0] / g, v[1] / g)
                    if d[0] * u[0] + d[1] * u[1] >= cos_t and -(d2[0] * u[0] + d2[1] * u[1]) >= cos_t:
                        pairs.append((g, k, k2))
    used: set[int] = set()
    out: list[Seg] = []
    for g, k, k2 in sorted(pairs):
        if k in used or k2 in used:
            continue
        used.update((k, k2))
        out.append((pts[k], pts[k2]))
    return out


def _intersect(a: Pt, b: Pt, c: Pt, d: Pt) -> float | None:
    """Fraction u along ab if segments ab and cd strictly intersect."""
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    den = rx * sy - ry * sx
    if abs(den) < 1e-12:
        return None
    u = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / den
    v = ((c[0] - a[0]) * ry - (c[1] - a[1]) * rx) / den
    if 0 < u < 1 and 0 < v < 1:
        return u
    return None


def faces_from_segments(segs: list[Seg], tol: float = 0.02) -> list[list[Pt]]:
    """Closed faces (smallest cycles) of a segment network as counter-clockwise polygons. Outer face excluded.

    Endpoints within tol are merged and T-junctions are split. Dead ends (one end connected) are dropped.
    """
    segs = split_at_touches(segs, tol)
    pts, idx = _snap_points(segs, tol)
    adj: dict[int, set[int]] = defaultdict(set)
    for i, j in idx:
        adj[i].add(j)
        adj[j].add(i)
    # repeatedly remove dead-end branches
    stack = [k for k in adj if len(adj[k]) < 2]
    while stack:
        k = stack.pop()
        for m in list(adj[k]):
            adj[m].discard(k)
            if len(adj[m]) < 2:
                stack.append(m)
        adj[k].clear()
    order = {k: sorted(adj[k], key=lambda m: math.atan2(pts[m][1] - pts[k][1], pts[m][0] - pts[k][0]))
             for k in adj if adj[k]}
    used = set()
    faces = []
    for u in order:
        for v in order[u]:
            if (u, v) in used:
                continue
            face, a, b = [], u, v
            for _ in range(len(idx) * 2 + 2):
                if (a, b) in used:
                    break
                used.add((a, b))
                face.append(a)
                nb = order[b]
                k = nb.index(a)
                a, b = b, nb[(k - 1) % len(nb)]   # next neighbor clockwise around b = follow the left face
            poly = [pts[k] for k in face]
            if len(poly) >= 3 and signed_area(poly) > 1e-9:
                faces.append(simplify_collinear(poly))
    return faces


def simplify_collinear(poly: list[Pt], tol: float = 1e-3) -> list[Pt]:
    """Remove collinear middle points."""
    pts = list(poly)
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            if closest_on_segment(b, a, c)[1] < tol:
                pts.pop(i)
                changed = True
                break
    return pts


def rect_fit(poly: list[Pt], ratio: float = 0.9) -> tuple[Pt, Pt, float] | None:
    """If the polygon is nearly rectangular (area ratio >= ratio): (center, (width, height), rotation deg)."""
    pts = ccw(poly)
    if len(pts) < 4:
        return None
    best = None
    for a, b in edges(pts):
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        c, s = math.cos(-ang), math.sin(-ang)
        rx = [c * p[0] - s * p[1] for p in pts]
        ry = [s * p[0] + c * p[1] for p in pts]
        w, h = max(rx) - min(rx), max(ry) - min(ry)
        if best is None or w * h < best[0]:
            lx, ly = (max(rx) + min(rx)) / 2, (max(ry) + min(ry)) / 2
            cx, cy = math.cos(ang) * lx - math.sin(ang) * ly, math.sin(ang) * lx + math.cos(ang) * ly
            best = (w * h, (cx, cy), (w, h), math.degrees(ang))
    if best is None or best[0] <= 0 or area(pts) / best[0] < ratio:
        return None
    _, center, (w, h), yaw = best
    # normalize rotation to -45..45 degrees (swapping width/height)
    while yaw > 45:
        yaw -= 90
        w, h = h, w
    while yaw <= -45:
        yaw += 90
        w, h = h, w
    return center, (w, h), yaw
