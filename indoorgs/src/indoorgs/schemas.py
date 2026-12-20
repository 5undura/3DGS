"""plan.json, path.json, priors.json, diagnose.json formats (CONTRACT.md section 4).

Validated on read; room boxes are converted to floor polygons.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from .fsutil import replace_retry

VERSION = 1


class SchemaError(ValueError):
    pass


class PlanError(SchemaError):
    """plan.json holds a value this version refuses (e.g. one 0.2.0 accepted): something the user fixes, not a bug."""


PLAN_FIX_HINT = "Fix it in the GUI editor (Floor plan) or by hand"


def plan_invalid_message(reason) -> str:
    """The one message for an unreadable floor plan (check, run, stages)."""
    return f"plan.json is invalid: {str(reason).rstrip('.')}. {PLAN_FIX_HINT}"


def plan_problem(path) -> str | None:
    """Why plan.json at path cannot be used (None: missing or fine). Read once by check and run before work starts."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        load_plan(path)
    except (SchemaError, OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        if isinstance(e, json.JSONDecodeError):
            return f"not valid JSON ({e})"
        return str(e)
    except (KeyError, TypeError, AttributeError) as e:   # a field of the wrong kind the checks above miss
        return f"unexpected content ({type(e).__name__}: {e})"
    return None


def _xy(v, where) -> tuple[float, float]:
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        raise SchemaError(f"{where}: must be two numbers [x, y]")
    return _num(v[0], where), _num(v[1], where)


def _num(v, where) -> float:
    """Finite number (bools and NaN/Inf refused)."""
    if isinstance(v, bool):
        raise SchemaError(f"{where}: must be a number")
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise SchemaError(f"{where}: must be a number") from None
    if not math.isfinite(x):
        raise SchemaError(f"{where}: must be a finite number (got {v!r})")
    return x


def _check_version(d: dict, name: str):
    if d.get("version") != VERSION:
        raise SchemaError(f"{name}: version {d.get('version')!r} (supported: {VERSION})")


# ---------------- plan.json ----------------
@dataclass
class Room:
    id: str
    floor: list[tuple[float, float]]   # floor polygon, counter-clockwise
    floor_z: float = 0.0
    ceiling_z: float | None = None
    name: str = ""
    box: dict | None = None             # for box rooms, keeps {"center", "size", "yaw_deg"} (floor is computed from it)

    def contains(self, x: float, y: float) -> bool:
        """Whether a point is inside the floor polygon (boundary excluded, even-odd rule)."""
        inside = False
        pts = self.floor
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            if (y1 > y) != (y2 > y):
                xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < xc:
                    inside = not inside
        return inside


@dataclass
class Door:
    id: str
    rooms: list[str]
    center: tuple[float, float]
    width: float
    height: float = 2.1


@dataclass
class Plan:
    rooms: list[Room]
    doors: list[Door] = field(default_factory=list)
    source: dict[str, Any] = field(default_factory=lambda: {"kind": "boxes"})

    def room_at(self, x: float, y: float) -> Room | None:
        for r in self.rooms:
            if r.contains(x, y):
                return r
        return None

    def to_json(self) -> dict:
        return {"version": VERSION, "units": "m",
                "rooms": [_room_json(r) for r in self.rooms],
                "doors": [asdict(d) | {"center": list(d.center)} for d in self.doors],
                "source": self.source}


def _room_json(r: Room) -> dict:
    d = {"id": r.id, "name": r.name}
    if r.box is not None:
        b = r.box
        d["box"] = {"center": list(b["center"]), "size": list(b["size"]), "yaw_deg": float(b.get("yaw_deg", 0.0))}
    else:
        d["floor"] = [list(p) for p in r.floor]
    return d | {"floor_z": r.floor_z, "ceiling_z": r.ceiling_z}


def box_to_floor(center, size, yaw_deg=0.0) -> list[tuple[float, float]]:
    cx, cy = center
    w, d = size
    if w <= 0 or d <= 0:
        raise SchemaError(f"box size {size}: must be positive")
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    pts = []
    for lx, ly in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)):  # counter-clockwise
        pts.append((cx + c * lx - s * ly, cy + s * lx + c * ly))
    return pts


def _collinear(pts, eps: float = 1e-6) -> bool:
    """True when every point lies on one line (within eps m): a floor outline without area. A crossing outline
    (bow tie) has a signed area of 0 too but is not this; validate reports it as self-intersecting."""
    p0 = pts[0]
    far = max(pts, key=lambda p: (p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2)
    L = ((far[0] - p0[0]) ** 2 + (far[1] - p0[1]) ** 2) ** 0.5
    if L <= eps:
        return True
    return all(abs((far[0] - p0[0]) * (p[1] - p0[1]) - (far[1] - p0[1]) * (p[0] - p0[0])) / L <= eps for p in pts)


def parse_plan(d: dict) -> Plan:
    _check_version(d, "plan.json")
    if d.get("units", "m") != "m":
        raise SchemaError("plan.json: only units m is supported")
    rooms, ids = [], set()
    if not isinstance(d.get("rooms") or [], list):
        raise SchemaError("plan.json: rooms must be a list")
    for i, r in enumerate(d.get("rooms") or []):
        where = f"plan.json rooms[{i}]"
        if not isinstance(r, dict):
            raise SchemaError(f"{where}: must be an object")
        rid = r.get("id")
        if not isinstance(rid, str):
            raise SchemaError(f"{where}: id must be a string")
        if not rid or rid in ids:
            raise SchemaError(f"{where}: missing or duplicate id")
        ids.add(rid)
        if ("box" in r) == ("floor" in r):
            raise SchemaError(f"{where}: give only one of box and floor")
        box = None
        if "box" in r:
            b = r["box"]
            if not isinstance(b, dict):
                raise SchemaError(f"{where}.box: must be an object")
            box = {"center": _xy(b.get("center"), where + ".box.center"),
                   "size": _xy(b.get("size"), where + ".box.size"),
                   "yaw_deg": _num(b.get("yaw_deg", 0), where + ".box.yaw_deg")}
            if not (box["size"][0] > 0 and box["size"][1] > 0):
                raise SchemaError(f"{where}.box.size: width and depth must be positive")
            floor = box_to_floor(box["center"], box["size"], box["yaw_deg"])
        else:
            if not isinstance(r["floor"], list):
                raise SchemaError(f"{where}.floor: must be a list of [x, y]")
            floor = [_xy(p, f"{where}.floor") for p in r["floor"]]
            if len(floor) < 3:
                raise SchemaError(f"{where}: floor needs at least 3 points")
            area2 = sum(floor[k][0] * floor[(k + 1) % len(floor)][1] - floor[(k + 1) % len(floor)][0] * floor[k][1]
                        for k in range(len(floor)))
            if _collinear(floor):        # all points on one line (or the same point): no floor to stand on
                raise SchemaError(f"{where}: floor outline has no area (all points on one line)")
            if area2 < 0:
                floor = floor[::-1]  # clockwise -> counter-clockwise
        fz = _num(r.get("floor_z", 0.0), where + ".floor_z")
        cz = r.get("ceiling_z")
        if cz is not None:
            cz = _num(cz, where + ".ceiling_z")
        if cz is not None and float(cz) <= fz:
            raise SchemaError(f"{where}: ceiling_z must be greater than floor_z")
        rooms.append(Room(rid, floor, fz, None if cz is None else float(cz), r.get("name", ""), box))
    if not rooms:
        raise SchemaError("plan.json: rooms is empty")
    doors, door_ids = [], set()
    if not isinstance(d.get("doors") or [], list):
        raise SchemaError("plan.json: doors must be a list")
    for i, dr in enumerate(d.get("doors") or []):
        where = f"plan.json doors[{i}]"
        if not isinstance(dr, dict):
            raise SchemaError(f"{where}: must be an object")
        did = dr.get("id")
        if not isinstance(did, str) or not did:
            raise SchemaError(f"{where}: id must be a non-empty string")
        if did in door_ids:
            raise SchemaError(f"{where}: duplicate door id {did!r}")
        door_ids.add(did)
        if not isinstance(dr.get("rooms", []), list):
            raise SchemaError(f"{where}: rooms must be a list of room ids")
        for rid in dr.get("rooms", []):
            if rid not in ids:
                raise SchemaError(f"{where}: unknown room {rid}")
        w, h = _num(dr["width"], where + ".width"), _num(dr.get("height", 2.1), where + ".height")
        if w <= 0 or h <= 0:
            raise SchemaError(f"{where}: width and height must be positive")
        doors.append(Door(did, list(dr.get("rooms", [])), _xy(dr.get("center"), where + ".center"), w, h))
    return Plan(rooms, doors, d.get("source") or {"kind": "boxes"})


# ---------------- path.json ----------------
@dataclass
class Anchor:
    t: float
    point: tuple[float, float] | None = None
    s: float | None = None
    auto: bool = False     # start/end checkpoint added by the GUI (prior fits the end to the video length)


@dataclass
class CameraPath:
    anchors: list[Anchor]
    stroke: list[tuple[float, float]] | None = None
    camera_height: float = 1.4
    sigma_xy: float = 0.5
    sigma_z: float = 0.3
    notes: list[str] = field(default_factory=list)   # fixes made while reading (prior shows them as warnings)


def parse_path(d: dict) -> CameraPath:
    _check_version(d, "path.json")
    anchors, notes = [], []
    for i, a in enumerate(d.get("anchors") or []):
        where = f"path.json anchors[{i}]"
        has_p, has_s = a.get("point") is not None, a.get("s") is not None
        if not has_p and not has_s:
            raise SchemaError(f"{where}: needs point or s")
        if has_p and has_s:      # both: use point (position on the floor plan). Notice only, not an error
            notes.append(f"{where}: both point and s given, using point (s={a['s']} ignored)")
            has_s = False
        anchors.append(Anchor(float(a["t"]),
                              _xy(a["point"], where + ".point") if has_p else None,
                              float(a["s"]) if has_s else None, bool(a.get("auto", False))))
    if len(anchors) < 2:
        raise SchemaError("path.json: at least 2 anchors required (start, end)")
    stroke = d.get("stroke")
    if stroke is not None:
        stroke = [_xy(p, "path.json stroke") for p in stroke]
        if len(stroke) < 2:
            raise SchemaError("path.json: stroke needs at least 2 points")
    elif any(a.point is None for a in anchors):
        raise SchemaError("path.json: without stroke, every anchor needs point")
    return CameraPath(anchors, stroke, float(d.get("camera_height", 1.4)),
                      float(d.get("sigma_xy", 0.5)), float(d.get("sigma_z", 0.3)), notes)


# ---------------- shared read / write ----------------
def read_json(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    # Windows: a reader (GUI poll, editor, virus scanner) holding the file open blocks the replace briefly
    replace_retry(tmp, path, REPLACE_TRIES, REPLACE_WAIT_S)


REPLACE_TRIES = 6
REPLACE_WAIT_S = 0.05


def load_plan(path) -> Plan:
    d = read_json(path)
    try:
        return parse_plan(d)
    except PlanError:
        raise
    except SchemaError as e:                 # stages show it as "plan.json is invalid: …" (stages/base.py)
        raise PlanError(str(e)) from e


def load_path(path) -> CameraPath:
    return parse_path(read_json(path))
