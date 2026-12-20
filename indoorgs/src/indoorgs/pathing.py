"""Camera path (path.json) -> approximate per-frame position (priors.json). CONTRACT.md section 4.

Position is set by distance s walked along the stroke; anchors (time t, distance s) are joined
at constant speed to build s(t). Before the first anchor and after the last, the camera is assumed stopped.
"""
from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .schemas import CameraPath, SchemaError, VERSION

FORWARD_TOL = 0.5      # m. When snapping an anchor to the line, prefer a forward candidate up to this much farther
FRAME_RE = re.compile(r"^f_(\d+)_(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)


@dataclass
class Polyline:
    pts: list[tuple[float, float]]

    def __post_init__(self):
        self.cum = [0.0]
        for (x1, y1), (x2, y2) in zip(self.pts, self.pts[1:]):
            self.cum.append(self.cum[-1] + math.hypot(x2 - x1, y2 - y1))
        if self.length <= 0:
            raise SchemaError("path length is 0")

    @property
    def length(self) -> float:
        return self.cum[-1]

    def at(self, s: float) -> tuple[float, float]:
        s = min(max(s, 0.0), self.length)
        i = max(1, bisect.bisect_left(self.cum, s))
        i = min(i, len(self.pts) - 1)
        seg = self.cum[i] - self.cum[i - 1]
        u = 0.0 if seg == 0 else (s - self.cum[i - 1]) / seg
        (x1, y1), (x2, y2) = self.pts[i - 1], self.pts[i]
        return x1 + u * (x2 - x1), y1 + u * (y2 - y1)

    def project(self, p: tuple[float, float], s_min: float | None = None) -> tuple[float, float]:
        """(distance s, offset) of the nearest point on the line. With s_min, only the part with s >= s_min."""
        best = (0.0, math.inf)
        px, py = p
        for i in range(len(self.pts) - 1):
            if s_min is not None and self.cum[i + 1] < s_min:
                continue
            (x1, y1), (x2, y2) = self.pts[i], self.pts[i + 1]
            dx, dy = x2 - x1, y2 - y1
            L2 = dx * dx + dy * dy
            lo = 0.0
            if s_min is not None and L2 > 0 and s_min > self.cum[i]:
                lo = min(1.0, (s_min - self.cum[i]) / math.sqrt(L2))
            u = lo if L2 == 0 else max(lo, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
            qx, qy = x1 + u * dx, y1 + u * dy
            dist = math.hypot(px - qx, py - qy)
            if dist < best[1]:
                best = (self.cum[i] + u * math.sqrt(L2), dist)
        return best


class PathModel:
    """Time t (s) -> floor plan coords (x, y, z)."""

    def __init__(self, path: CameraPath, snap_warn_m: float = 1.0):
        self.path = path
        pts = path.stroke if path.stroke is not None else [a.point for a in path.anchors]
        self.line = Polyline(list(pts))
        self.warnings: list[str] = []
        knots = []
        for a in sorted(path.anchors, key=lambda a: a.t):
            if a.s is not None:
                s = a.s
                if not 0 <= s <= self.line.length + 1e-6:
                    raise SchemaError(f"anchor t={a.t}: s={s} outside line length {self.line.length:.2f}")
            else:
                s, dist = self.line.project(a.point)
                if knots and s < knots[-1][1]:
                    # If the line passes near itself (loop a room and exit by the door, round trips), the nearest
                    # point may be an earlier part -> prefer a candidate past the previous anchor within FORWARD_TOL
                    s2, d2 = self.line.project(a.point, s_min=knots[-1][1])
                    if d2 <= dist + FORWARD_TOL:
                        s, dist = s2, d2
                if dist > snap_warn_m:
                    self.warnings.append(f"anchor t={a.t}: {dist:.2f}m off the line (snapped to nearest)")
            knots.append((a.t, s))
        for (t1, s1), (t2, s2) in zip(knots, knots[1:]):
            if t2 == t1 and s2 != s1:
                raise SchemaError(f"two positions at the same time t={t1}")
            if s2 < s1 - 1e-6:
                self.warnings.append(f"t={t1}->{t2}: line goes backward ({s1:.2f}->{s2:.2f}m); draw in walking order")
        self.ts = [k[0] for k in knots]
        self.ss = [k[1] for k in knots]

    def s_at(self, t: float) -> float:
        ts, ss = self.ts, self.ss
        if t <= ts[0]:
            return ss[0]
        if t >= ts[-1]:
            return ss[-1]
        i = bisect.bisect_right(ts, t)
        t1, t2, s1, s2 = ts[i - 1], ts[i], ss[i - 1], ss[i]
        return s1 if t2 == t1 else s1 + (t - t1) / (t2 - t1) * (s2 - s1)

    def position(self, t: float) -> tuple[float, float, float]:
        x, y = self.line.at(self.s_at(t))
        return x, y, self.path.camera_height


def frame_time(filename: str, fps: float, times: dict | None = None) -> float:
    """f_<index>_<source frame number>.jpg -> seconds. times: frames/done.json "times_s" (video timestamps, variable
    frame rate safe; extractions before it have none and keep source frame number / fps)."""
    m = FRAME_RE.match(Path(filename).name)
    if not m:
        raise ValueError(f"bad frame name: {filename} (expected f_00001_000123.jpg)")
    if times:
        t = times.get(Path(filename).name)
        if t is not None:
            return float(t)
    if not fps > 0:
        raise ValueError(f"fps {fps!r} is not > 0")
    return int(m.group(2)) / fps


def done_times(done: dict | None) -> dict | None:
    """frames/done.json "times_s" when present and well formed, else None (old extractions: index / fps)."""
    ts = (done or {}).get("times_s")
    if not isinstance(ts, dict) or not ts:
        return None
    try:
        return {str(k): float(v) for k, v in ts.items()}
    except (TypeError, ValueError):
        return None


def build_priors(path: CameraPath, frame_names: list[str], fps: float,
                 times: dict | None = None) -> tuple[dict, list[str]]:
    """priors.json content and warning list. times: see frame_time."""
    model = PathModel(path)
    t_end = model.ts[-1]
    frames, late = [], 0
    for name in sorted(frame_names):
        t = frame_time(name, fps, times)
        if t > t_end + 1.0:
            late += 1
        x, y, z = model.position(t)
        frames.append({"image": Path(name).name, "t": round(t, 3),
                       "xyz": [round(x, 4), round(y, 4), round(z, 4)],
                       "sigma": [path.sigma_xy, path.sigma_xy, path.sigma_z]})
    warnings = list(model.warnings)
    if late:
        warnings.append(f"{late} frames after last anchor (t={t_end}): held at end position. Add an end anchor")
    return {"version": VERSION, "coordinate_system": "CARTESIAN", "frames": frames}, warnings


# ---------------- brush stroke cleanup (GUI) ----------------
def simplify_rdp(pts: list[tuple[float, float]], eps: float = 0.05) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker. Removes points deviating less than eps (m). Keeps both ends."""
    pts = [(float(x), float(y)) for x, y in pts]
    if len(pts) < 3:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        (x1, y1), (x2, y2) = pts[i], pts[j]
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        best, k = -1.0, -1
        for m in range(i + 1, j):
            px, py = pts[m]
            d = math.hypot(px - x1, py - y1) if L == 0 else abs(dy * px - dx * py + x2 * y1 - y2 * x1) / L
            if d > best:
                best, k = d, m
        if k >= 0 and best > eps:
            keep[k] = True
            stack += [(i, k), (k, j)]
    return [p for p, f in zip(pts, keep) if f]


def resample(pts: list[tuple[float, float]], step: float = 0.25) -> list[tuple[float, float]]:
    """Resample along the line every step (m). Corner points (original vertices) are not kept; end points are."""
    if step <= 0:
        raise ValueError("step must be positive")
    line = Polyline(dedupe(pts))
    n = max(1, int(math.ceil(line.length / step - 1e-9)))
    return [line.at(line.length * i / n) for i in range(n + 1)]


def dedupe(pts: list[tuple[float, float]], tol: float = 1e-6) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for x, y in pts:
        p = (float(x), float(y))
        if not out or math.dist(out[-1], p) > tol:
            out.append(p)
    return out


def clean_stroke(pts: list[tuple[float, float]], eps: float = 0.05, step: float | None = None,
                 min_gap: float = 0.02) -> list[tuple[float, float]]:
    """Raw brush points -> stored line. Drop near-duplicate points -> RDP simplify -> resample (if step)."""
    p = dedupe(pts, min_gap)
    if len(p) < 2:
        raise SchemaError("path needs at least 2 distinct points")
    p = simplify_rdp(p, eps)
    return resample(p, step) if step else p


# ---------------- anchor editing (GUI). Returns a new CameraPath ----------------
def _copy(path: CameraPath, anchors) -> CameraPath:
    return CameraPath(sorted(anchors, key=lambda a: a.t), None if path.stroke is None else list(path.stroke),
                      path.camera_height, path.sigma_xy, path.sigma_z)


def add_anchor(path: CameraPath, t: float, point: tuple[float, float] | None = None, s: float | None = None,
               snap: bool = True) -> CameraPath:
    """Add an anchor (sorted by t). With snap and a line, point is moved to the nearest point on the line."""
    from .schemas import Anchor
    if (point is None) == (s is None):
        raise SchemaError("give only one of point and s")
    if point is not None and snap and path.stroke is not None:
        line = Polyline(list(path.stroke))
        point = line.at(line.project(point)[0])
    a = Anchor(float(t), None if point is None else (float(point[0]), float(point[1])), None if s is None else float(s))
    return _copy(path, list(path.anchors) + [a])


def move_anchor(path: CameraPath, index: int, t: float | None = None, point: tuple[float, float] | None = None,
                s: float | None = None, snap: bool = True) -> CameraPath:
    """Change time/position of the index-th anchor (by t)."""
    from .schemas import Anchor
    anchors = sorted(path.anchors, key=lambda a: a.t)
    old = anchors[index]
    if point is not None and s is not None:
        raise SchemaError("give only one of point and s")
    new_point, new_s = old.point, old.s
    if point is not None:
        if snap and path.stroke is not None:
            line = Polyline(list(path.stroke))
            point = line.at(line.project(point)[0])
        new_point, new_s = (float(point[0]), float(point[1])), None
    elif s is not None:
        new_point, new_s = None, float(s)
    # Manual move clears the auto flag (user-set value)
    anchors[index] = Anchor(old.t if t is None else float(t), new_point, new_s)
    return _copy(path, anchors)


def remove_anchor(path: CameraPath, index: int) -> CameraPath:
    anchors = sorted(path.anchors, key=lambda a: a.t)
    anchors.pop(index)
    return _copy(path, anchors)


def path_to_json(path: CameraPath) -> dict:
    """CameraPath -> path.json content (read back by schemas.parse_path)."""
    d = {"version": VERSION, "camera_height": path.camera_height, "sigma_xy": path.sigma_xy, "sigma_z": path.sigma_z}
    if path.stroke is not None:
        d["stroke"] = [[round(x, 4), round(y, 4)] for x, y in path.stroke]
    anchors = []
    for a in sorted(path.anchors, key=lambda a: a.t):
        e = {"t": a.t}
        if a.point is not None:
            e["point"] = [round(a.point[0], 4), round(a.point[1], 4)]
        else:
            e["s"] = round(a.s, 4)
        if a.auto:
            e["auto"] = True
        anchors.append(e)
    d["anchors"] = anchors
    return d


def save_path(path: CameraPath, file) -> Path:
    from .schemas import parse_path, write_json
    data = path_to_json(path)
    parse_path(data)
    write_json(file, data)
    return Path(file)


# ---------------- checks ----------------
def _inside_plan(plan, x: float, y: float, tol: float) -> bool:
    from .space import geom
    for r in plan.rooms:
        if r.contains(x, y) or geom.dist_to_boundary((x, y), r.floor) <= tol:
            return True
    return False


def outside_segments(path: CameraPath, plan, step: float = 0.1, tol: float = 0.05,
                     min_len: float = 0.0) -> list[dict]:
    """Path segments outside every room. [{"s0", "s1", "start": [x,y], "end": [x,y], "length"}].
    Within tol (m) of a room boundary counts as inside (door crossings)."""
    pts = path.stroke if path.stroke is not None else [a.point for a in path.anchors]
    line = Polyline(list(pts))
    n = max(1, int(math.ceil(line.length / step)))
    out, cur = [], None
    for i in range(n + 1):
        s = line.length * i / n
        x, y = line.at(s)
        bad = not _inside_plan(plan, x, y, tol)
        if bad and cur is None:
            cur = [s, s]
        elif bad:
            cur[1] = s
        if (not bad or i == n) and cur is not None:
            out.append(cur)
            cur = None
    res = []
    for s0, s1 in out:
        if s1 - s0 + 1e-9 >= min_len:
            a, b = line.at(s0), line.at(s1)
            res.append({"s0": round(s0, 3), "s1": round(s1, 3), "start": [round(a[0], 3), round(a[1], 3)],
                        "end": [round(b[0], 3), round(b[1], 3)], "length": round(s1 - s0, 3)})
    return res


BEND_ANGLE = 45.0      # degrees. Bends at least this sharp require a checkpoint time
BEND_EPS = 0.5         # m. Simplify (RDP) by this much to remove hand jitter before counting bends
BEND_TOL = 1.0         # m. A checkpoint within this distance (along the line) of the bend is enough


def required_bends(path: CameraPath, angle_deg: float = BEND_ANGLE, eps: float = BEND_EPS,
                   merge: float = BEND_TOL) -> list[dict]:
    """Bends that require a checkpoint time. [{"s", "point": [x,y], "angle"}] (sorted by s).
    Vertices of the eps-simplified line where direction turns >= angle_deg.
    Bends within merge (m) count as one (U-turns etc.)."""
    if path.stroke is None:
        return []
    raw = dedupe(path.stroke)
    if len(raw) < 3:
        return []
    line = Polyline(raw)
    simp = simplify_rdp(raw, eps)
    # simplify_rdp returns a subset of the original points -> find their s on the original line in order
    idx, j = [], 0
    for p in simp:
        while raw[j] != p:
            j += 1
        idx.append(j)
    bends = []
    for k in range(1, len(simp) - 1):
        (x0, y0), (x1, y1), (x2, y2) = simp[k - 1], simp[k], simp[k + 1]
        a1, a2 = math.atan2(y1 - y0, x1 - x0), math.atan2(y2 - y1, x2 - x1)
        turn = abs(math.degrees((a2 - a1 + math.pi) % (2 * math.pi) - math.pi))
        if turn >= angle_deg:
            bends.append({"s": line.cum[idx[k]], "point": [x1, y1], "angle": turn})
    merged: list[dict] = []
    for b in bends:
        if merged and b["s"] - merged[-1]["s_last"] <= merge:
            m = merged[-1]
            m["s_last"] = b["s"]
            m["angle"] += b["angle"]
        else:
            merged.append(dict(b, s_first=b["s"], s_last=b["s"]))
    out = []
    for m in merged:
        s = (m["s_first"] + m["s_last"]) / 2
        x, y = line.at(s)
        out.append({"s": round(s, 3), "point": [round(x, 3), round(y, 3)], "angle": round(min(m["angle"], 180.0), 1),
                    "s0": round(m["s_first"], 3), "s1": round(m["s_last"], 3)})
    return out


def missing_bend_checkpoints(path: CameraPath, tol: float = BEND_TOL, **kw) -> list[dict]:
    """Bends without a time (required_bends with no checkpoint within tol (m))."""
    bends = required_bends(path, **kw)
    if not bends:
        return []
    ss = PathModel(path).ss
    return [b for b in bends if not any(b["s0"] - tol <= s <= b["s1"] + tol for s in ss)]


def fit_end_to_video(path: CameraPath, video_duration: float) -> tuple[CameraPath, list[str]]:
    """Fit the auto end checkpoint time to the actual video length. (new CameraPath, notices)"""
    from .schemas import Anchor
    anchors = sorted(path.anchors, key=lambda a: a.t)
    last = anchors[-1]
    if not last.auto or abs(last.t - video_duration) < 1e-3:
        return path, []
    if len(anchors) >= 2 and video_duration <= anchors[-2].t:
        return path, [f"auto end checkpoint not moved to video length {video_duration:.2f}s "
                      f"(earlier than previous checkpoint t={anchors[-2].t})"]
    anchors[-1] = Anchor(round(video_duration, 3), last.point, last.s, True)
    new = _copy(path, anchors)
    new.notes = list(path.notes)
    return new, [f"auto end checkpoint t={last.t} -> video length {video_duration:.2f}s"]


def check_duration(path: CameraPath, video_duration: float, tol: float = 2.0) -> list[str]:
    """Warnings comparing video length (s) with anchor times."""
    ts = sorted(a.t for a in path.anchors)
    w = []
    if ts[0] > tol:
        w.append(f"first anchor at t={ts[0]}s: add an anchor at video start (within {tol}s); "
                 "frames before it are held at the first position")
    if ts[-1] < video_duration - tol:
        w.append(f"last anchor t={ts[-1]}s < video length {video_duration:.1f}s: add an end anchor")
    if ts[-1] > video_duration + tol:
        w.append(f"last anchor t={ts[-1]}s > video length {video_duration:.1f}s: check times")
    return w


def path_warnings(path: CameraPath, plan=None, video_duration: float | None = None,
                  outside_min_len: float = 0.3) -> list[str]:
    """Shared GUI/prior warnings: anchors (PathModel), segments outside rooms, video length."""
    w = list(PathModel(path).warnings)
    if plan is not None:
        for seg in outside_segments(path, plan, min_len=outside_min_len):
            w.append(f"path leaves rooms: s={seg['s0']}~{seg['s1']}m ({seg['start']} -> {seg['end']}, {seg['length']}m)")
    if video_duration is not None:
        w += check_duration(path, video_duration)
    return w


def has_checkpoints(path_json) -> bool:
    """Whether the path is complete enough for priors (12-05, decides path-less runs): path.json exists
    and parses (>= 2 anchors), and every bend over 45° has a checkpoint time.
    If False, priors are skipped and the run proceeds without a path."""
    from pathlib import Path as _P
    from . import schemas
    if not _P(path_json).exists():
        return False
    try:
        cam = schemas.load_path(path_json)
    except Exception:  # noqa: BLE001
        return False
    return not missing_bend_checkpoints(cam)
