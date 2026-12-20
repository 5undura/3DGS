"""Box-editing data model (owner B). Space model shared by the GUI and floor plan import.

- Room: box (center, size, rotation) or polygon. Box rooms are saved as box in plan.json and stay boxes when reloaded.
- Door: a clicked point snaps to the nearest wall and auto-links the rooms (1-2) touching that wall.
- Checks: room overlap, door not on a wall, door wider than the wall, etc. -> list of Issue.

All edit functions return the changed room/door ids; unknown ids raise KeyError.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import schemas
from . import geom
from .geom import Pt

DEFAULT_CEILING = 2.7
DEFAULT_DOOR_W = 0.9
DEFAULT_DOOR_H = 2.1


@dataclass
class Box:
    center: Pt
    size: Pt                 # (width x, depth y) before rotation
    yaw_deg: float = 0.0

    def floor(self) -> list[Pt]:
        return schemas.box_to_floor(self.center, self.size, self.yaw_deg)

    def to_json(self) -> dict:
        return {"center": list(self.center), "size": list(self.size), "yaw_deg": self.yaw_deg}


@dataclass
class SpaceRoom:
    id: str
    name: str = ""
    box: Box | None = None
    polygon: list[Pt] | None = None      # only without box (counter-clockwise)
    floor_z: float = 0.0
    ceiling_z: float | None = DEFAULT_CEILING

    @property
    def floor(self) -> list[Pt]:
        return self.box.floor() if self.box is not None else list(self.polygon or [])

    @property
    def is_box(self) -> bool:
        return self.box is not None

    @property
    def area(self) -> float:
        return geom.area(self.floor)

    @property
    def center(self) -> Pt:
        return self.box.center if self.box else geom.centroid(self.floor)


@dataclass
class SpaceDoor:
    id: str
    rooms: list[str]
    center: Pt
    width: float = DEFAULT_DOOR_W
    height: float = DEFAULT_DOOR_H


@dataclass
class Issue:
    level: str             # "error" | "warn"
    kind: str              # overlap | door_off_wall | door_rooms | door_too_wide | small_room | no_ceiling |
                           # self_intersect
    message: str
    ids: list[str] = field(default_factory=list)


def _z_overlap(a, b) -> bool:
    """Whether two rooms' height ranges overlap. A missing ceiling counts as DEFAULT_CEILING above the floor."""
    ta = a.ceiling_z if a.ceiling_z is not None else a.floor_z + DEFAULT_CEILING
    tb = b.ceiling_z if b.ceiling_z is not None else b.floor_z + DEFAULT_CEILING
    return max(a.floor_z, b.floor_z) < min(ta, tb) - 1e-6


class SpaceModel:
    def __init__(self, source: dict[str, Any] | None = None):
        self.rooms: list[SpaceRoom] = []
        self.doors: list[SpaceDoor] = []
        self.source: dict[str, Any] = dict(source or {"kind": "boxes"})

    # ---------- lookup ----------
    def room(self, rid: str) -> SpaceRoom:
        for r in self.rooms:
            if r.id == rid:
                return r
        raise KeyError(f"no room: {rid}")

    def door(self, did: str) -> SpaceDoor:
        for d in self.doors:
            if d.id == did:
                return d
        raise KeyError(f"no door: {did}")

    def room_at(self, x: float, y: float) -> SpaceRoom | None:
        for r in self.rooms:
            if geom.point_in_poly((x, y), r.floor):
                return r
        return None

    def _new_id(self, prefix: str, taken: set[str]) -> str:
        n = 1
        while f"{prefix}{n}" in taken:
            n += 1
        return f"{prefix}{n}"

    def _check_id(self, rid: str, taken: set[str]):
        if not rid or rid in taken:
            raise ValueError(f"empty or duplicate id: {rid!r}")
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", rid):
            raise ValueError(f"id must be letters, digits, _ or - only: {rid!r}")

    # ---------- room editing ----------
    def add_box_room(self, center: Pt, size: Pt, yaw_deg: float = 0.0, *, id: str | None = None, name: str = "",
                     floor_z: float = 0.0, ceiling_z: float | None = DEFAULT_CEILING) -> str:
        if size[0] <= 0 or size[1] <= 0:
            raise ValueError(f"size must be positive: {size}")
        taken = {r.id for r in self.rooms}
        rid = id or self._new_id("room", taken)
        self._check_id(rid, taken)
        self._check_z(floor_z, ceiling_z)
        self.rooms.append(SpaceRoom(rid, name, Box((float(center[0]), float(center[1])),
                                                   (float(size[0]), float(size[1])), float(yaw_deg)),
                                    None, float(floor_z), ceiling_z))
        return rid

    def add_polygon_room(self, points: list[Pt], *, id: str | None = None, name: str = "",
                         floor_z: float = 0.0, ceiling_z: float | None = DEFAULT_CEILING) -> str:
        pts = [(float(x), float(y)) for x, y in points]
        if len(pts) >= 2 and pts[0] == pts[-1]:
            pts = pts[:-1]
        if len(pts) < 3 or geom.area(pts) <= 1e-9:
            raise ValueError("polygon needs >= 3 points and area > 0")
        taken = {r.id for r in self.rooms}
        rid = id or self._new_id("room", taken)
        self._check_id(rid, taken)
        self._check_z(floor_z, ceiling_z)
        self.rooms.append(SpaceRoom(rid, name, None, geom.ccw(pts), float(floor_z), ceiling_z))
        return rid

    @staticmethod
    def _check_z(floor_z, ceiling_z):
        if ceiling_z is not None and ceiling_z <= floor_z:
            raise ValueError("ceiling_z must be greater than floor_z")

    def move_room(self, rid: str, dx: float, dy: float, move_doors: bool = True) -> str:
        """Move a room by (dx, dy). With move_doors, doors attached only to this room move too."""
        r = self.room(rid)
        if r.box:
            r.box.center = (r.box.center[0] + dx, r.box.center[1] + dy)
        else:
            r.polygon = [(x + dx, y + dy) for x, y in r.polygon]
        if move_doors:
            for d in self.doors:
                if d.rooms == [rid]:
                    d.center = (d.center[0] + dx, d.center[1] + dy)
        return rid

    def set_box(self, rid: str, center: Pt | None = None, size: Pt | None = None, yaw_deg: float | None = None) -> str:
        """Change a box room's center/size/rotation (None = unchanged)."""
        r = self.room(rid)
        if r.box is None:
            raise ValueError(f"{rid}: not a box room (polygon)")
        if center is not None:
            r.box.center = (float(center[0]), float(center[1]))
        if size is not None:
            if size[0] <= 0 or size[1] <= 0:
                raise ValueError(f"size must be positive: {size}")
            r.box.size = (float(size[0]), float(size[1]))
        if yaw_deg is not None:
            r.box.yaw_deg = float(yaw_deg)
        return rid

    def resize_room(self, rid: str, size: Pt) -> str:
        return self.set_box(rid, size=size)

    def rotate_room(self, rid: str, yaw_deg: float) -> str:
        """Box: set rotation. Polygon: rotate by yaw_deg around its center."""
        r = self.room(rid)
        if r.box:
            return self.set_box(rid, yaw_deg=yaw_deg)
        cx, cy = geom.centroid(r.polygon)
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        r.polygon = [(cx + c * (x - cx) - s * (y - cy), cy + s * (x - cx) + c * (y - cy)) for x, y in r.polygon]
        return rid

    def set_polygon(self, rid: str, points: list[Pt]) -> str:
        """Convert a room to a polygon (box info is lost)."""
        r = self.room(rid)
        pts = [(float(x), float(y)) for x, y in points]
        if len(pts) < 3 or geom.area(pts) <= 1e-9:
            raise ValueError("polygon needs >= 3 points and area > 0")
        r.box, r.polygon = None, geom.ccw(pts)
        return rid

    def box_from_polygon(self, rid: str, ratio: float = 0.9) -> bool:
        """Convert a nearly rectangular polygon room to a box. True if converted."""
        r = self.room(rid)
        if r.box:
            return True
        fit = geom.rect_fit(r.polygon, ratio)
        if fit is None:
            return False
        center, size, yaw = fit
        r.box, r.polygon = Box(center, size, round(yaw, 6)), None
        return True

    def set_heights(self, rid: str, ceiling_z: float | None = None, floor_z: float | None = None) -> str:
        r = self.room(rid)
        fz = r.floor_z if floor_z is None else float(floor_z)
        cz = r.ceiling_z if ceiling_z is None else float(ceiling_z)
        self._check_z(fz, cz)
        r.floor_z, r.ceiling_z = fz, cz
        return rid

    def set_ceiling_all(self, ceiling_z: float) -> None:
        for r in self.rooms:
            self.set_heights(r.id, ceiling_z=ceiling_z)

    def rename_room(self, rid: str, name: str) -> str:
        self.room(rid).name = name
        return rid

    def delete_room(self, rid: str) -> list[str]:
        """Delete a room. Doors used only by it are deleted; doors joining two rooms keep the other room.
        Returns deleted door ids."""
        self.rooms.remove(self.room(rid))
        removed = []
        for d in list(self.doors):
            if rid in d.rooms:
                d.rooms = [x for x in d.rooms if x != rid]
                if not d.rooms:
                    self.doors.remove(d)
                    removed.append(d.id)
        return removed

    # ---------- doors ----------
    def walls_near(self, p: Pt, tol: float = 0.3) -> list[tuple[str, int, Pt, float]]:
        """Walls within tol of a point: (room id, edge index, point on wall, distance), nearest first."""
        out = []
        for r in self.rooms:
            i, q, d = geom.nearest_edge(p, r.floor)
            if d <= tol:
                out.append((r.id, i, q, d))
        return sorted(out, key=lambda t: t[3])

    def snap_to_wall(self, p: Pt) -> tuple[str, int, Pt, float]:
        """Nearest wall (room id, edge index, point on wall, distance)."""
        best = None
        for r in self.rooms:
            i, q, d = geom.nearest_edge(p, r.floor)
            if best is None or d < best[3]:
                best = (r.id, i, q, d)
        if best is None:
            raise ValueError("no rooms")
        return best

    def add_door(self, point: Pt, width: float = DEFAULT_DOOR_W, height: float = DEFAULT_DOOR_H, *,
                 id: str | None = None, rooms: list[str] | None = None, snap: bool = True,
                 wall_tol: float = 0.3) -> str:
        """Add a door. With snap, move it onto the nearest wall; without rooms, link the rooms (max 2) touching that wall."""
        if width <= 0 or height <= 0:
            raise ValueError("door width and height must be positive")
        p = (float(point[0]), float(point[1]))
        if snap:
            rid, _, p, _ = self.snap_to_wall(p)
        if rooms is None:
            rooms = [w[0] for w in self.walls_near(p, wall_tol)][:2]
        for x in rooms:
            self.room(x)
        taken = {d.id for d in self.doors}
        did = id or self._new_id("door", taken)
        self._check_id(did, taken)
        self.doors.append(SpaceDoor(did, list(rooms), p, float(width), float(height)))
        return did

    def move_door(self, did: str, point: Pt, snap: bool = True, relink: bool = True, wall_tol: float = 0.3) -> str:
        d = self.door(did)
        p = (float(point[0]), float(point[1]))
        if snap:
            p = self.snap_to_wall(p)[2]
        d.center = p
        if relink:
            d.rooms = [w[0] for w in self.walls_near(p, wall_tol)][:2]
        return did

    def set_door(self, did: str, width: float | None = None, height: float | None = None,
                 rooms: list[str] | None = None) -> str:
        d = self.door(did)
        w = d.width if width is None else float(width)
        h = d.height if height is None else float(height)
        if not (w > 0 and h > 0):
            raise ValueError("door width and height must be positive")
        if rooms is not None:
            for x in rooms:
                self.room(x)                     # check every room before changing anything
        d.width, d.height = w, h
        if rooms is not None:
            d.rooms = list(rooms)
        return did

    def delete_door(self, did: str) -> None:
        self.doors.remove(self.door(did))

    def shared_walls(self, a: str, b: str, tol: float = 0.3, min_len: float = 0.5) -> list[tuple[Pt, Pt]]:
        """Spans where two rooms' walls touch (coords on room a's wall)."""
        return geom.shared_walls(self.room(a).floor, self.room(b).floor, tol, min_len)

    def adjacent_pairs(self, tol: float = 0.3, min_len: float = 0.5) -> list[tuple[str, str, float]]:
        """Room pairs with touching walls and the touching length."""
        out = []
        for i, a in enumerate(self.rooms):
            for b in self.rooms[i + 1:]:
                segs = geom.shared_walls(a.floor, b.floor, tol, min_len)
                if segs:
                    out.append((a.id, b.id, sum(math.dist(*s) for s in segs)))
        return out

    def connect(self, a: str, b: str, width: float = DEFAULT_DOOR_W, height: float = DEFAULT_DOOR_H,
                tol: float = 0.3, id: str | None = None) -> str:
        """Create a door at the middle of the longest wall shared by two rooms."""
        segs = self.shared_walls(a, b, tol, min_len=min(width, 0.5))
        if not segs:
            raise ValueError(f"{a} and {b} share no wall (tolerance {tol}m)")
        p, q = max(segs, key=lambda s: math.dist(*s))
        if math.dist(p, q) < width:
            width = math.dist(p, q)
        mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        return self.add_door(mid, width, height, id=id or self._new_id(f"{a}_{b}_", {d.id for d in self.doors}),
                             rooms=[a, b], snap=False)

    def connect_all(self, width: float = DEFAULT_DOOR_W, tol: float = 0.3, skip_linked: bool = True) -> list[str]:
        """Create doors for every touching room pair (pairs already joined by a door are skipped). Returns new door ids."""
        linked = {frozenset(d.rooms) for d in self.doors if len(d.rooms) == 2}
        made = []
        for a, b, _ in self.adjacent_pairs(tol, min_len=min(width, 0.5)):
            if skip_linked and frozenset((a, b)) in linked:
                continue
            made.append(self.connect(a, b, width, tol=tol))
        return made

    # ---------- checks ----------
    def validate(self, overlap_tol_m2: float = 0.05, wall_tol: float = 0.15, min_room_m2: float = 0.5) -> list[Issue]:
        issues: list[Issue] = []
        for r in self.rooms:
            if r.area < min_room_m2:
                issues.append(Issue("warn", "small_room", f"{r.id}: area {r.area:.2f}m² too small", [r.id]))
            if r.ceiling_z is None:
                issues.append(Issue("warn", "no_ceiling", f"{r.id}: no ceiling height", [r.id]))
            if geom.self_intersects(r.floor):
                issues.append(Issue("error", "self_intersect", f"{r.id}: floor outline crosses itself", [r.id]))
        for i, a in enumerate(self.rooms):
            for b in self.rooms[i + 1:]:
                if not _z_overlap(a, b):          # different floors (floor_z/ceiling_z ranges apart)
                    continue
                ov = geom.overlap_area(a.floor, b.floor)
                if ov > overlap_tol_m2:
                    issues.append(Issue("error", "overlap", f"{a.id} and {b.id} overlap by {ov:.2f}m²", [a.id, b.id]))
        for d in self.doors:
            if not d.rooms:
                issues.append(Issue("warn", "door_rooms", f"{d.id}: no linked rooms", [d.id]))
            for rid in d.rooms:
                try:
                    r = self.room(rid)
                except KeyError:
                    issues.append(Issue("error", "door_rooms", f"{d.id}: unknown room {rid}", [d.id]))
                    continue
                i, _, dist = geom.nearest_edge(d.center, r.floor)
                if dist > wall_tol:
                    issues.append(Issue("error", "door_off_wall",
                                        f"{d.id}: {dist:.2f}m off {rid} wall", [d.id, rid]))
                else:
                    a, b = geom.edges(r.floor)[i]
                    if d.width > math.dist(a, b) + 1e-6:
                        issues.append(Issue("warn", "door_too_wide",
                                            f"{d.id}: width {d.width}m > wall length {math.dist(a, b):.2f}m", [d.id, rid]))
            if len(d.rooms) == 1:              # review 12-20: a door against two rooms' walls that joins only one
                other = [w[0] for w in self.walls_near(d.center, 0.3) if w[0] != d.rooms[0]]
                if other:
                    issues.append(Issue("warn", "door_one_sided",
                                        f"{d.id}: joins only {d.rooms[0]}, but {other[0]}'s wall is there too",
                                        [d.id, other[0]]))
        return issues

    # ---------- conversion / save ----------
    def to_plan(self) -> schemas.Plan:
        rooms = [schemas.Room(r.id, r.floor, r.floor_z, r.ceiling_z, r.name,
                              {"center": r.box.center, "size": r.box.size, "yaw_deg": r.box.yaw_deg} if r.box else None)
                 for r in self.rooms]
        doors = [schemas.Door(d.id, list(d.rooms), d.center, d.width, d.height) for d in self.doors]
        return schemas.Plan(rooms, doors, dict(self.source))

    @classmethod
    def from_plan(cls, plan: schemas.Plan) -> "SpaceModel":
        m = cls(plan.source)
        for r in plan.rooms:
            box = None
            if getattr(r, "box", None):
                b = r.box
                box = Box(tuple(map(float, b["center"])), tuple(map(float, b["size"])), float(b.get("yaw_deg", 0)))
            m.rooms.append(SpaceRoom(r.id, r.name, box, None if box else geom.ccw(list(r.floor)),
                                     r.floor_z, r.ceiling_z))
        for d in plan.doors:
            m.doors.append(SpaceDoor(d.id, list(d.rooms), tuple(d.center), d.width, d.height))
        return m

    def to_json(self) -> dict:
        return self.to_plan().to_json()

    @classmethod
    def from_json(cls, d: dict) -> "SpaceModel":
        return cls.from_plan(schemas.parse_plan(d))

    def save(self, path: str | Path) -> Path:
        """Save to plan.json (ValueError if there are no rooms, since schemas validation would reject it)."""
        if not self.rooms:
            raise ValueError("no rooms")
        data = self.to_json()
        schemas.parse_plan(data)          # validate format before saving
        schemas.write_json(path, data)
        return Path(path)

    @classmethod
    def load(cls, path: str | Path) -> "SpaceModel":
        return cls.from_plan(schemas.load_plan(path))

    def bounds(self) -> tuple[float, float, float, float]:
        pts = [p for r in self.rooms for p in r.floor]
        return geom.bbox(pts) if pts else (0.0, 0.0, 0.0, 0.0)

    def translate(self, dx: float, dy: float) -> None:
        """Move all rooms and doors (align plan origin)."""
        for r in self.rooms:
            self.move_room(r.id, dx, dy, move_doors=False)
        for d in self.doors:
            d.center = (d.center[0] + dx, d.center[1] + dy)
