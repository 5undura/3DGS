"""Floor plan image -> corridor/room regions -> boxes (on the rectified image).
Used by image_import.import_image(method="segment").

Steps (all in rectified image px, ppm = px/m):
1. Flatten lighting: heavy dilate + blur of the channel max (V) = paper brightness -> divide (reduces gradients and
   shadows)
2. Line (ink) mask: darker than paper. Saturated bright colours (red/green arrows, extinguishers) are not walls.
   Small blobs (text/symbols, max side < small_ink_m) removed. Same for thick walls and thin double-line walls.
3. Close door gaps: closing with horizontal/vertical line kernels (door_m) -> empty-space blobs (4-connected)
4. Drop outside the building: keep only inside the outer contour of the most-ink blob (all walls). Border, legend and
   instruction boxes are outside
5. Blob filter: area < min_room_m2, width (2*max distance transform) < min_width_m (gap between double lines),
   hatching (X) / stair diagonals (share of slanted edges on the contour > hatch_frac) -> dropped
6. Corridor/room: slenderness thin = area / (4 * max_dist²) >= corridor_thin -> corridor candidate.
   If corridor candidates differ in colour from rooms (coloured corridors), corridors are chosen by the share of that
   colour (Lab distance within colour_tol), and corridor-colour/other-colour parts joined without a wall are split.
   Same colour (cream background): shape only.
7. Boxes: repeatedly take the largest axis-aligned rectangle from the region (small bumps opened, text holes filled)
   (L/T corridors -> several boxes)
8. Doors: for two boxes of different regions facing each other across a wall (within 1m), scan the band along the
   wall for ink-free rows running 0.5-2.5m (arcs/text were removed in step 2 and don't block doors)
9. Confidence (conf, 0-1): how enclosed by walls and how well the boxes fill the region (+ colour match for coloured
   corridors)
Magic wand (magic_wand): one point -> fill within colour tolerance without crossing walls (gap-closed) -> same steps
7 and 9.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class SegOptions:
    door_m: float = 1.2           # narrower gaps are treated as doors and closed
    min_room_m2: float = 2.0
    min_width_m: float = 0.8      # narrower regions are gaps inside walls (between double lines)
    small_ink_m: float = 0.8      # smaller ink blobs = text/symbols
    ink_rel: float = 0.88         # ink if darker than this x paper (upper bound; faint thin lines break at 0.8)
    corridor_thin: float = 2.6
    colour_tol: float = 14.0      # Lab distance
    hatch_frac: float = 0.25
    open_m: float = 0.3           # remove region bumps
    min_box_m: float = 0.6        # minimum box side
    cover: float = 0.96           # stop adding boxes once this much of the region is covered


@dataclass
class Item:
    kind: str                       # corridor | room
    mask: np.ndarray                # bool, rectified image size
    boxes: list[tuple[int, int, int, int]]   # px (c0, r0, c1, r1), end exclusive
    conf: float
    thin: float = 0.0
    info: dict = field(default_factory=dict)


@dataclass
class Prepared:
    norm: np.ndarray                # float32 BGR, paper = 1
    lab: np.ndarray                 # float32 Lab (0..100, -128..127)
    ink: np.ndarray                 # uint8 0/1, ink without small blobs
    closed: np.ndarray              # uint8 0/1, ink with door gaps closed
    building: np.ndarray            # bool
    ppm: float


def normalise(img: np.ndarray, ppm: float) -> np.ndarray:
    f = img.astype(np.float32)
    v = f.max(axis=2)
    k = max(5, int(1.5 * ppm) | 1)
    bg = cv2.dilate(v, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 2)
    return np.clip(f / np.maximum(bg, 20)[..., None], 0, 1.2)


def ink_mask(norm: np.ndarray, rel: float = 0.88, long_px: int = 0) -> np.ndarray:
    """Darker than paper = ink. Except clearly red/green areas (exit arrows, extinguishers, you-are-here) are not
    walls: removed if the channel ratio (rgb/sum) of R or G exceeds the paper's by more than 0.1. Cream paper and
    olive walls have similar ratios and stay."""
    v = norm.max(axis=2)
    c = norm / np.maximum(norm.sum(axis=2, keepdims=True), 1e-3)
    bright = v > np.percentile(v, 60)
    p0 = np.median(c[bright], axis=0) if bright.any() else np.full(3, 1 / 3, np.float32)
    colourful = ((c[..., 2] - p0[2] > 0.1) | (c[..., 1] - p0[1] > 0.1)) & (v > 0.3)
    # Dark edges (blur/JPEG) of long colour lines (arrows, max side >= long_px) are not walls either: dilate 2px and
    # remove. Small symbols (extinguishers) are not dilated: they sit next to doors, and dilating widens the gap so
    # rooms join the corridor
    if long_px:
        n, lab, st, _ = cv2.connectedComponentsWithStats(colourful.astype(np.uint8), connectivity=8)
        big = np.zeros(n, bool)
        big[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= long_px
        grow = cv2.dilate(big[lab].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (v > 0.3)
        colourful = colourful | grow
    return ((v < rel) & ~colourful).astype(np.uint8)


def drop_small(mask: np.ndarray, min_px: float, ppm: float | None = None) -> np.ndarray:
    """Remove small blobs (max side < min_px). With ppm, also remove dense blobs like text lines:
    max side < 5m, min side > 0.5m, bbox fill > 0.22 (wall lines are thin, or have low fill if a mesh)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    w, h, a = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(w, h) >= min_px
    if ppm:
        text = (np.maximum(w, h) < 5 * ppm) & (np.minimum(w, h) > 0.5 * ppm) & (a / np.maximum(w * h, 1) > 0.22)
        keep[1:] &= ~text
    return keep[lab].astype(np.uint8)


def long_lines(ink: np.ndarray, run_px: int) -> np.ndarray:
    """Ink running >= run_px horizontally/vertically (wall lines)."""
    r = max(3, run_px)
    h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (r, 1)))
    v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, r)))
    return h | v


def strip_text(ink: np.ndarray, ppm: float, run_m: float = 1.2) -> np.ndarray:
    """Remove text/arcs attached to walls: keep ink near long horizontal/vertical lines (run_m; dashed lines joined by
    a 3px close); of the remaining pieces keep only thin lines (short side <= 0.3m, long side >= 0.3m: short walls
    beside doors) and long diagonals (>= 1.5m, fill < 0.15: X hatching). Text has a thick short side and is dense;
    door arcs are short, so both are dropped."""
    inks = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    L = cv2.dilate(long_lines(inks, int(run_m * ppm)), np.ones((3, 3), np.uint8))
    resid = (ink & (1 - L)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(resid, connectivity=8)
    w, h, a = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    line = (np.minimum(w, h) <= 0.3 * ppm) & (np.maximum(w, h) >= 0.3 * ppm)
    diag = (np.maximum(w, h) >= 1.5 * ppm) & (a / np.maximum(w * h, 1) < 0.15)   # long diagonals (X hatching, stairs): for hatch cells
    keep[1:] = line | diag
    return (ink & L) | keep[lab].astype(np.uint8)


def close_gaps(ink: np.ndarray, gap_px: int) -> np.ndarray:
    g = max(3, gap_px)
    h = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (g, 1)))
    v = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, g)))
    return h | v


def building_mask(ink: np.ndarray) -> np.ndarray:
    """Inside the outer contour of the most-ink blob (all walls). Blobs framing almost the whole image (poster border)
    are excluded."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    H, W = ink.shape
    x, y, w, h, a = (st[1:, k] for k in range(5))
    inner = ~((w > 0.9 * W) & (h > 0.9 * H))          # poster border line (frames almost the whole image)
    if n <= 1 or not inner.any():
        return np.ones(ink.shape, bool)
    i = 1 + int(np.argmax(np.where(inner, a, -1)))
    comp = (lab == i).astype(np.uint8)
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(ink.shape, np.uint8)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool)


def prepare(img: np.ndarray, ppm: float, opts: SegOptions | None = None) -> Prepared:
    o = opts or SegOptions()
    norm = normalise(img, ppm)
    lab = cv2.cvtColor(np.clip(norm, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
    # Threshold: smaller of Otsu + 0.11 (thick-wall drawings with coloured corridors/door gaps slightly darker than
    # paper) and ink_rel (faint thin lines)
    v8 = (np.clip(norm.max(axis=2), 0, 1) * 255).astype(np.uint8)
    otsu = cv2.threshold(v8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0] / 255
    rel = min(o.ink_rel, otsu + 0.11)
    ink = strip_text(drop_small(ink_mask(norm, rel, int(1.5 * ppm)), o.small_ink_m * ppm, ppm), ppm)
    closed = close_gaps(ink, int(round(o.door_m * ppm)))
    k = max(3, int(0.3 * ppm) | 1)      # building from ink with only dashed gaps joined (door closing may join side boxes)
    bld = building_mask(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)))
    return Prepared(norm, lab, ink, closed, bld, ppm)


# ---------------- boxes ----------------
def _max_rect(grid: np.ndarray) -> tuple[int, int, int, int, int]:
    """Largest rectangle in a bool grid (area, r0, c0, r1, c1), end exclusive."""
    R, C = grid.shape
    h = np.zeros(C + 1, np.int32)
    best = (0, 0, 0, 0, 0)
    for r in range(R):
        h[:C] = np.where(grid[r], h[:C] + 1, 0)
        st: list[int] = []
        for c in range(C + 1):
            while st and h[st[-1]] >= h[c]:
                top = st.pop()
                hh = h[top]
                if hh == 0:
                    continue
                left = st[-1] + 1 if st else 0
                a = hh * (c - left)
                if a > best[0]:
                    best = (int(a), r - hh + 1, left, r + 1, c)
            st.append(c)
    return best


def _grow(rect, region: np.ndarray, taken: np.ndarray, frac: float = 0.6):
    """Grow a rectangle one row at a time while the outer row is >= frac inside region and doesn't overlap taken
    boxes."""
    c0, r0, c1, r1 = rect

    def ok(rs, cs):
        return region[rs, cs].mean() >= frac and not taken[rs, cs].any()

    H, W = region.shape
    changed = True
    while changed:
        changed = False
        if r0 > 0 and ok(r0 - 1, slice(c0, c1)):
            r0 -= 1; changed = True
        if r1 < H and ok(r1, slice(c0, c1)):
            r1 += 1; changed = True
        if c0 > 0 and ok(slice(r0, r1), c0 - 1):
            c0 -= 1; changed = True
        if c1 < W and ok(slice(r0, r1), c1):
            c1 += 1; changed = True
    return c0, r0, c1, r1


def boxes_from_mask(mask: np.ndarray, ppm: float, opts: SegOptions | None = None) -> list[tuple[int, int, int, int]]:
    """bool region -> non-overlapping axis-aligned boxes (c0, r0, c1, r1 px, end exclusive). Largest first."""
    o = opts or SegOptions()
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    reg = mask[y0:y1, x0:x1].copy()
    total = reg.sum()
    cell = max(1, int(math.ceil(max(reg.shape) / 160)))
    min_side = max(2, int(o.min_box_m * ppm))
    out = []
    left = reg.copy()
    taken = np.zeros(reg.shape, bool)
    for _ in range(12):
        Hc, Wc = left.shape[0] // cell, left.shape[1] // cell
        if Hc == 0 or Wc == 0:
            break
        g = (left[:Hc * cell, :Wc * cell].reshape(Hc, cell, Wc, cell).mean(axis=(1, 3)) > 0.5) & \
            ~taken[:Hc * cell, :Wc * cell].reshape(Hc, cell, Wc, cell).any(axis=(1, 3))
        a, r0, c0, r1, c1 = _max_rect(g)
        if a == 0:
            break
        rect = (c0 * cell, r0 * cell, c1 * cell, r1 * cell)
        rect = _grow(rect, reg, taken)
        c0, r0, c1, r1 = rect
        if min(c1 - c0, r1 - r0) < min_side or (c1 - c0) * (r1 - r0) < max(ppm * ppm * 1.0, 0.03 * total):
            break
        out.append((c0 + x0, r0 + y0, c1 + x0, r1 + y0))
        left[r0:r1, c0:c1] = False
        taken[r0:r1, c0:c1] = True
        if 1 - left.sum() / total >= o.cover:
            break
    return out


def _fill_holes(m: np.ndarray) -> np.ndarray:
    u = m.astype(np.uint8)
    cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(u)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool)


def clean_region(m: np.ndarray, ppm: float, opts: SegOptions) -> np.ndarray:
    m = _fill_holes(m)
    k = max(3, int(opts.open_m * ppm) | 1)
    op = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))).astype(bool)
    if op.sum() == 0:
        return m
    # Drop small pieces split off by the opening; keep only the largest blob
    n, lab, st, _ = cv2.connectedComponentsWithStats(op.astype(np.uint8), connectivity=4)
    if n > 2:
        op = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return op


def thinness(m: np.ndarray) -> tuple[float, float]:
    """(thin = area/(4 r²), width 2r px). r = max distance transform."""
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)
    r = float(d.max())
    return float(m.sum()) / max(4 * r * r, 1.0), 2 * r


def diagonal_fraction(m: np.ndarray, ppm: float) -> float:
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0.0
    c = max(cs, key=cv2.contourArea)
    p = cv2.approxPolyDP(c, max(1.0, 0.25 * ppm), True).reshape(-1, 2).astype(float)
    tot = diag = 0.0
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        L = math.dist(a, b)
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 90
        tot += L
        if 6 < ang < 84:          # also catches flat X hatching (7.8 degrees for a 22x3m cell)
            diag += L
    return diag / max(tot, 1e-9)


def enclosure(m: np.ndarray, wall: np.ndarray) -> float:
    """Share of walls (closed ink) just outside (2px) the region perimeter."""
    u = m.astype(np.uint8)
    ring = cv2.dilate(u, np.ones((5, 5), np.uint8)) & (1 - u)
    n = ring.sum()
    return float((ring & wall).sum() / n) if n else 0.0


def box_fill(m: np.ndarray, boxes) -> float:
    cov = np.zeros(m.shape, bool)
    for c0, r0, c1, r1 in boxes:
        cov[r0:r1, c0:c1] = True
    inter = (cov & m).sum()
    union = (cov | m).sum()
    return float(inter / union) if union else 0.0


def _median_lab(lab: np.ndarray, m: np.ndarray, norm: np.ndarray, rel: float) -> np.ndarray:
    sel = m & (norm.max(axis=2) >= rel)
    if sel.sum() < 10:
        sel = m
    return np.median(lab[sel], axis=0)


def make_item(m: np.ndarray, prep: Prepared, opts: SegOptions, kind: str | None = None,
              corr_lab: np.ndarray | None = None) -> Item | None:
    ppm = prep.ppm
    m = clean_region(m, ppm, opts)
    if m.sum() < opts.min_room_m2 * ppm * ppm:
        return None
    th, _ = thinness(m)
    boxes = boxes_from_mask(m, ppm, opts)
    if not boxes:
        return None
    enc = enclosure(m, prep.closed)
    fill = box_fill(m, boxes)
    if kind is None:
        kind = "corridor" if th >= opts.corridor_thin else "room"
    conf = 0.5 * enc + 0.5 * fill
    info = {"enclosure": round(enc, 3), "fill": round(fill, 3), "thin": round(th, 2)}
    if corr_lab is not None and kind == "corridor":
        d = np.linalg.norm(prep.lab[m] - corr_lab, axis=1)
        cf = float((d < opts.colour_tol).mean())
        info["colour"] = round(cf, 3)
        conf = (conf * 2 + cf) / 3
    return Item(kind, m, boxes, round(float(np.clip(conf, 0, 1)), 3), th, info)


# ---------------- full segmentation ----------------
def segment(img: np.ndarray, ppm: float, opts: SegOptions | None = None, prep: Prepared | None = None) -> dict:
    """Returns: {items, doors[(cx_px, cy_px, width_px, a_idx, b_idx)], dropped{reason: n}, prep, colour_mode}"""
    o = opts or SegOptions()
    prep = prep or prepare(img, ppm, o)
    H, W = prep.ink.shape
    free = (1 - prep.closed).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    dropped = {"border": 0, "outside": 0, "small": 0, "narrow": 0, "hatch": 0}
    min_a = o.min_room_m2 * ppm * ppm
    cand = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 0.5 * ppm * ppm:
            continue
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            dropped["border"] += 1
            continue
        m = lab == i
        if prep.building[m].mean() < 0.5:
            dropped["outside"] += 1
            continue
        if a >= min_a and diagonal_fraction(m, ppm) > o.hatch_frac:
            dropped["hatch"] += 1
            continue
        cand.append((i, m))
    comps = []
    for _, m in cand:
        if m.sum() < min_a:
            dropped["small"] += 1
            continue
        th, width = thinness(m)
        if width < o.min_width_m * ppm:
            dropped["narrow"] += 1
            continue
        comps.append((m, th, _median_lab(prep.lab, m, prep.norm, o.ink_rel)))
    # coloured corridors?
    thin_c = [c for c in comps if c[1] >= o.corridor_thin]
    rest = [c for c in comps if c[1] < o.corridor_thin]
    corr_lab = None
    if thin_c:
        wts = np.array([c[0].sum() for c in thin_c], float)
        ref = np.average(np.array([c[2] for c in thin_c]), axis=0, weights=wts)
        room_ref = np.median(np.array([c[2] for c in rest]), axis=0) if rest else None
        chroma = math.hypot(ref[1], ref[2])
        if chroma > 8 and (room_ref is None or np.linalg.norm(ref - room_ref) > o.colour_tol):
            corr_lab = ref
    pieces: list[tuple[np.ndarray, str | None]] = []
    if corr_lab is not None:
        cm = (np.linalg.norm(prep.lab - corr_lab, axis=2) < o.colour_tol).astype(np.uint8)
        k = max(3, int(0.6 * ppm) | 1)
        cm = cv2.morphologyEx(cm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))).astype(bool)
        for m, th, _ in comps:
            frac = cm[m].mean()
            cpart = m & cm
            rpart = m & ~cm
            if 0.15 < frac < 0.85 and cpart.sum() > min_a and rpart.sum() > min_a:   # corridor + room joined without a wall
                pieces += [(cpart, "corridor"), (rpart, "room")]
            else:
                pieces.append((m, "corridor" if frac >= 0.5 else "room"))
    else:
        pieces = [(m, None) for m, _, _ in comps]
    items: list[Item] = []
    for m, kind in pieces:
        it = make_item(m, prep, o, kind, corr_lab)
        if it is not None:
            items.append(it)
    soft: list[float] = []
    doors = find_doors(prep, items, o, soft=soft)
    return {"items": items, "doors": doors, "door_widths_soft": soft, "dropped": dropped, "prep": prep,
            "colour_mode": corr_lab is not None}


def long_lines(ink: np.ndarray, run_px: int) -> np.ndarray:
    r = max(3, run_px)
    h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (r, 1)))
    v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, r)))
    return (h | v).astype(bool)


def find_doors(prep: Prepared, items: list[Item], o: SegOptions,
               max_wall_m: float = 1.0, min_w_m: float = 0.5, max_w_m: float = 2.5,
               soft: list | None = None) -> list[tuple[float, float, float, int, int]]:
    """If two boxes of different regions face each other across one wall (within max_wall_m), scan the band between
    them along the wall; ink-free rows running min_w_m-max_w_m = door. Returns (cx, cy, width px, region a, region b).
    With soft, adds a 'half-brightness width' (px) per door: the ink threshold (0.88 of paper) counts wall-edge bleed
    in blurry images as ink, so gaps come out narrow -> widen to where each band column's darkest value is brighter
    than (paper + wall)/2 (for scale estimation, plan_scale)."""
    ppm = prep.ppm
    vmax = prep.norm.max(axis=2) if soft is not None else None
    gap = int(max_wall_m * ppm)
    out = []
    boxes = [(k, b) for k, it in enumerate(items) for b in it.boxes]
    for i, (ka, A) in enumerate(boxes):
        for kb, B in boxes[i + 1:]:
            if ka == kb:
                continue
            for horiz in (True, False):
                # horiz: B above/below A (horizontal wall). Swap coordinates to share one code path
                if horiz:
                    (a0, a1, ar0, ar1), (b0, b1, br0, br1) = (A[0], A[2], A[1], A[3]), (B[0], B[2], B[1], B[3])
                else:
                    (a0, a1, ar0, ar1), (b0, b1, br0, br1) = (A[1], A[3], A[0], A[2]), (B[1], B[3], B[0], B[2])
                lo, hi = max(a0, b0), min(a1, b1)
                if hi - lo < min_w_m * ppm:
                    continue
                if 0 <= br0 - ar1 <= gap:
                    s0, s1 = ar1, br0
                elif 0 <= ar0 - br1 <= gap:
                    s0, s1 = br1, ar0
                else:
                    continue
                s0, s1 = max(0, s0 - 2), s1 + 2
                strip = prep.ink[s0:s1, lo:hi] if horiz else prep.ink[lo:hi, s0:s1].T
                free = strip.sum(axis=0) == 0
                # runs of empty rows
                run = 0
                for t in range(len(free) + 1):
                    if t < len(free) and free[t]:
                        run += 1
                        continue
                    if min_w_m * ppm <= run <= max_w_m * ppm:
                        c = lo + t - run / 2
                        m = (s0 + s1) / 2
                        cx, cy = (c, m) if horiz else (m, c)
                        if not any(math.dist((cx, cy), d[:2]) < 0.8 * ppm for d in out):
                            out.append((float(cx), float(cy), float(run), ka, kb))
                            if soft is not None:
                                soft.append(_soft_width(vmax, horiz, s0, s1, lo + t - run, lo + t, run))
                    run = 0
    return out


def _soft_width(vmax: np.ndarray, horiz: bool, s0: int, s1: int, a: int, b: int, run: int) -> float:
    """Door gap [a, b) (wall-direction coords) widened by the half-brightness rule, in px. Band = s0..s1 across the
    wall."""
    n = vmax.shape[1] if horiz else vmax.shape[0]
    lo, hi = max(0, a - run), min(n, b + run)
    strip = vmax[s0:s1, lo:hi] if horiz else vmax[lo:hi, s0:s1].T
    if strip.size == 0:
        return float(run)
    col = strip.min(axis=0)                          # darkest value per column
    paper = float(np.median(col[a - lo:b - lo])) if b > a else 1.0
    wall = float(np.percentile(col, 5))
    if paper - wall < 0.15:
        return float(run)
    mid = (paper + wall) / 2
    L, R = a - lo, b - lo
    while L > 0 and col[L - 1] > mid:
        L -= 1
    while R < len(col) and col[R] > mid:
        R += 1
    return float(max(run, R - L))


# ---------------- magic wand ----------------
def magic_wand(prep: Prepared, point_px: tuple[float, float], tol: float = 18.0, opts: SegOptions | None = None) -> Item:
    """Point (rectified image px) -> region Item. Does not cross walls (gap-closed ink) or bright large blobs (>=
    1.5m: other-colour rooms/corridors) whose Lab distance from the clicked background exceeds tol. Passes dark
    text/small symbols (holes filled)."""
    o = opts or SegOptions()
    ppm = prep.ppm
    H, W = prep.ink.shape
    x, y = int(round(point_px[0])), int(round(point_px[1]))
    if not (0 <= x < W and 0 <= y < H):
        raise ValueError("point outside the plan")
    barrier = prep.closed.astype(bool)
    if barrier[y, x]:
        # if a wall/text was clicked, use the nearest empty spot within 0.6m
        r = max(2, int(0.6 * ppm))
        y0, x0 = max(0, y - r), max(0, x - r)
        ys, xs = np.nonzero(~barrier[y0:y + r + 1, x0:x + r + 1])
        if len(xs) == 0:
            raise ValueError("clicked on a wall (click inside a room)")
        k = int(np.argmin((ys + y0 - y) ** 2 + (xs + x0 - x) ** 2))
        y, x = int(ys[k] + y0), int(xs[k] + x0)
    rr = max(1, int(0.5 * ppm))            # background = brightest 30% within 0.5m (background even if text was clicked)
    win = (slice(max(0, y - rr), y + rr + 1), slice(max(0, x - rr), x + rr + 1))
    bright = prep.norm[win].max(axis=2) >= np.percentile(prep.norm[win].max(axis=2), 70)
    seed = np.median(prep.lab[win][bright], axis=0)
    # only colour differences of bright surfaces count as boundaries (dark text/lines pass)
    differ = (np.linalg.norm(prep.lab - seed, axis=2) >= tol) & (prep.norm.max(axis=2) > 0.75) & ~barrier
    big = drop_small(differ.astype(np.uint8), 1.5 * ppm).astype(bool)
    free = (~barrier & ~big).astype(np.uint8)
    n, lab = cv2.connectedComponents(free, connectivity=4)
    if lab[y, x] == 0:
        raise ValueError("clicked spot differs too much from the background (increase tolerance)")
    reg = lab == lab[y, x]
    if reg.sum() > 0.6 * H * W or reg[0].any() or reg[-1].any() or reg[:, 0].any() or reg[:, -1].any():
        raise ValueError("region not closed (wall gap wider than a door, or outside the plan); "
                         "lower tolerance or draw it manually")
    if prep.building[reg].mean() < 0.5:
        raise ValueError("outside the building (click inside the building walls)")
    it = make_item(reg, prep, o)
    if it is None:
        raise ValueError(f"region too small (< {o.min_room_m2} m²)")
    it.info["seed_px"] = [x, y]
    return it


def px_box_to_m(b, h_px: int, ppm: float) -> tuple[float, float, float, float]:
    c0, r0, c1, r1 = b
    return c0 / ppm, (h_px - r1) / ppm, c1 / ppm, (h_px - r0) / ppm
