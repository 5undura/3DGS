"""plan.json -> list of indoor surface planes (walls, floor, ceiling). Shared data types for wall flattening (walls/).

Coordinates are plan coords (CONTRACT section 3): x right, y up, z up, meters.

Plane
- Infinite plane: n·x = d (n is the unit normal, pointing **into the room**). Signed distance of a point = n·x - d (+
  inside the room).
- Plane extent: 2D coords on the plane (u, v) = ((x - origin)·U, (x - origin)·V), rectangle [0, size_u] x [0, size_v].
  Wall: origin = floor point at the wall's start corner, U = wall direction (horizontal), V = +z. Floor/ceiling use a
  rectangle bounding the whole room polygon; the actual extent is filtered again by polygon (plan xy).
- holes: door holes in the wall [(u0, u1, v0, v1)] (plane 2D coords). Points inside a door hole do not belong to the
  wall.

Public API
  planes_from_plan(plan, rooms=None)       -> list[Plane]
  rooms_for_cameras(plan, centers)         room ids containing camera positions (rooms a section captured, auto scope
    scope.py)
  cameras_in_rooms(plan, centers, rooms)   fraction of cameras inside rooms
  in_polygon(x, y, poly, margin)           inside polygon (+ margin from edges)
  Plane.signed_dist(P) / .uv(P) / .contains_uv(uv, margin) / .point(u, v)
  plane_to_json / plane_from_json          for saving walls/planes.json
  better_face(...)                         point assignment rule (nearest plane; back-to-back shared walls by side)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..schemas import Plan, Room

WALL, FLOOR, CEILING = "wall", "floor", "ceiling"


@dataclass
class Plane:
    id: str                      # "<room>:w<edge index>" / "<room>:floor" / "<room>:ceiling"
    kind: str                    # wall | floor | ceiling
    room: str
    n: np.ndarray                # (3,) unit normal, pointing into the room
    d: float                     # n·x = d
    origin: np.ndarray           # (3,) origin of plane 2D coords (on the plane)
    U: np.ndarray                # (3,) plane horizontal axis (unit)
    V: np.ndarray                # (3,) plane vertical axis (unit)
    size: tuple[float, float]    # (size_u, size_v) m
    holes: list[tuple[float, float, float, float]] = field(default_factory=list)  # (u0, u1, v0, v1)
    polygon: list[tuple[float, float]] | None = None  # floor/ceiling: room polygon (plan xy)

    def signed_dist(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(P, float) @ self.n - self.d

    def uv(self, P: np.ndarray) -> np.ndarray:
        Q = np.asarray(P, float) - self.origin
        return np.stack([Q @ self.U, Q @ self.V], axis=-1)

    def point(self, u, v) -> np.ndarray:
        u = np.asarray(u, float)[..., None]
        v = np.asarray(v, float)[..., None]
        return self.origin + u * self.U + v * self.V

    def contains_uv(self, uv: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Whether inside the plane extent (excluding door holes). margin > 0 allows up to margin outside the edges."""
        uv = np.atleast_2d(np.asarray(uv, float))
        u, v = uv[:, 0], uv[:, 1]
        ok = (u >= -margin) & (u <= self.size[0] + margin) & (v >= -margin) & (v <= self.size[1] + margin)
        for (u0, u1, v0, v1) in self.holes:
            ok &= ~((u > u0) & (u < u1) & (v > v0) & (v < v1))
        if self.polygon is not None:
            P = self.point(u, v)
            ok &= _in_polygon(P[:, 0], P[:, 1], self.polygon, margin)
        return ok

    def area(self) -> float:
        if self.polygon is not None:
            return abs(_poly_area(self.polygon))
        a = self.size[0] * self.size[1]
        return a - sum((u1 - u0) * (v1 - v0) for u0, u1, v0, v1 in self.holes)

    def shifted(self, delta: float, n: np.ndarray | None = None) -> "Plane":
        """Copy moved by delta along the normal (and with the normal replaced by n). Plane 2D coords are reprojected
        onto the new plane."""
        nn = self.n if n is None else np.asarray(n, float) / np.linalg.norm(n)
        o = self.origin + delta * self.n
        d = float(nn @ o)
        U = self.U - (self.U @ nn) * nn
        U /= np.linalg.norm(U)
        V = np.cross(nn, U) if self.kind == WALL else self.V - (self.V @ nn) * nn - (self.V @ U) * U
        V /= np.linalg.norm(V)
        if V @ self.V < 0:
            V = -V
        return Plane(self.id, self.kind, self.room, nn, d, o, U, V, self.size, list(self.holes), self.polygon)


def _poly_area(poly) -> float:
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                     for i in range(len(poly)))


def _in_polygon(x: np.ndarray, y: np.ndarray, poly, margin: float = 0.0) -> np.ndarray:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    inside = np.zeros(x.shape, bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (x < xc)
    if margin > 0:
        for i in range(n):
            a = np.array(poly[i], float)
            b = np.array(poly[(i + 1) % n], float)
            ab = b - a
            t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / max(ab @ ab, 1e-12), 0, 1)
            dx = x - (a[0] + t * ab[0])
            dy = y - (a[1] + t * ab[1])
            inside |= dx * dx + dy * dy <= margin * margin
    return inside


# a door whose center is within this distance (m) of a wall line belongs to that wall (when door rooms is empty)
DOOR_TOL = 0.15
# if the door's rooms include this room, allow plans drawn with wall thickness (door center mid-wall)
DOOR_TOL_ROOM = 0.30


def _room_wall_holes(room: Room, poly, doors) -> list[list[tuple[float, float, float, float]]]:
    """Door holes [(u0, u1, 0, height)] per room polygon edge.

    - Interval overlap: if door [s - w/2, s + w/2] overlaps edge [0, L] (s + w/2 > 0 and s - w/2 < L), clip it into
      that edge. So a door spanning two edges split at a vertex on one straight line is cut into both edges.
    - Perpendicular tolerance: distance from door center to wall line < DOOR_TOL (DOOR_TOL_ROOM if door rooms include
      this room: thick-wall plans).
    - If several edges of the same room are candidates, only those with the smallest perpendicular distance (+2 cm,
      pieces on one line). Keeps a door next to a corner from cutting a hole in the adjacent (perpendicular) wall."""
    n = len(poly)
    out: list[list] = [[] for _ in range(n)]
    for dr in doors:
        if dr.rooms and room.id not in dr.rooms:
            continue
        tol = DOOR_TOL_ROOM if (dr.rooms and room.id in dr.rooms) else DOOR_TOL
        c0 = np.asarray(dr.center, float)
        hw = dr.width / 2
        cands = []
        for i in range(n):
            a = np.array(poly[i], float)
            b = np.array(poly[(i + 1) % n], float)
            ab = b - a
            L = float(np.linalg.norm(ab))
            if L < 1e-6:
                continue
            U2 = ab / L
            c = c0 - a
            perp = abs(float(c @ np.array([-U2[1], U2[0]])))
            s = float(c @ U2)
            if perp < tol and s + hw > 0 and s - hw < L:
                cands.append((perp, i, max(s - hw, 0.0), min(s + hw, L)))
        if not cands:
            continue
        pmin = min(c[0] for c in cands)
        for perp, i, u0, u1 in cands:
            if perp <= pmin + 0.02 and u1 - u0 > 1e-6:
                out[i].append((u0, u1, 0.0, dr.height))
    return out


def planes_from_plan(plan: Plan, rooms: list[str] | None = None, default_ceiling: float | None = None) -> list[Plane]:
    """Each room polygon edge = one wall, plus floor and ceiling (when ceiling_z is given). If rooms is given, only
    those rooms.

    Room polygons are counter-clockwise (parse_plan ensures this), so the left normal (-dy, dx) of edge a->b points
    into the room."""
    out: list[Plane] = []
    for r in plan.rooms:
        if rooms is not None and r.id not in rooms:
            continue
        fz = r.floor_z
        cz = r.ceiling_z if r.ceiling_z is not None else default_ceiling
        poly = [tuple(map(float, p)) for p in r.floor]
        if _poly_area(poly) < 0:
            poly = poly[::-1]
        height = (cz - fz) if cz is not None else 3.0
        holes = _room_wall_holes(r, poly, plan.doors)
        for i in range(len(poly)):
            a = np.array(poly[i], float)
            b = np.array(poly[(i + 1) % len(poly)], float)
            ab = b - a
            L = float(np.linalg.norm(ab))
            if L < 1e-6:
                continue
            U2 = ab / L
            n = np.array([-U2[1], U2[0], 0.0])
            origin = np.array([a[0], a[1], fz])
            U = np.array([U2[0], U2[1], 0.0])
            V = np.array([0.0, 0.0, 1.0])
            out.append(Plane(f"{r.id}:w{i}", WALL, r.id, n, float(n @ origin), origin, U, V, (L, height),
                             holes[i]))
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        o = np.array([x0, y0, fz])
        out.append(Plane(f"{r.id}:floor", FLOOR, r.id, np.array([0.0, 0.0, 1.0]), float(fz), o,
                         np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), (x1 - x0, y1 - y0), [], poly))
        if cz is not None:
            o = np.array([x0, y0, cz])
            out.append(Plane(f"{r.id}:ceiling", CEILING, r.id, np.array([0.0, 0.0, -1.0]), float(-cz), o,
                             np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), (x1 - x0, y1 - y0), [], poly))
    return out


def rooms_for_cameras(plan: Plan, centers: np.ndarray, min_frac: float = 0.02) -> list[str]:
    """Room ids containing at least min_frac of camera positions (plan coords). Empty list if none."""
    centers = np.asarray(centers, float).reshape(-1, 3)
    if len(centers) == 0:
        return []
    out = []
    for r in plan.rooms:
        inside = _in_polygon(centers[:, 0], centers[:, 1], r.floor)
        if inside.mean() >= min_frac:
            out.append(r.id)
    return out


def cameras_in_rooms(plan: Plan, centers: np.ndarray, rooms) -> float:
    """Fraction of camera positions inside the given rooms (0..1, 0 if no cameras)."""
    centers = np.asarray(centers, float).reshape(-1, 3)
    if len(centers) == 0:
        return 0.0
    m = np.zeros(len(centers), bool)
    for r in plan.rooms:
        if r.id in rooms:
            m |= _in_polygon(centers[:, 0], centers[:, 1], r.floor)
    return float(m.mean())


def in_polygon(x, y, poly, margin: float = 0.0) -> np.ndarray:
    """Whether a plan-xy point is inside the polygon (within margin of edges if margin > 0) (merge cropping)."""
    return _in_polygon(x, y, poly, margin)


def plane_to_json(p: Plane) -> dict:
    d = {"id": p.id, "kind": p.kind, "room": p.room, "n": [float(v) for v in p.n], "d": float(p.d),
         "origin": [float(v) for v in p.origin], "U": [float(v) for v in p.U], "V": [float(v) for v in p.V],
         "size": [float(p.size[0]), float(p.size[1])], "holes": [list(map(float, h)) for h in p.holes]}
    if p.polygon is not None:
        d["polygon"] = [list(map(float, q)) for q in p.polygon]
    return d


def plane_from_json(d: dict) -> Plane:
    return Plane(d["id"], d["kind"], d["room"], np.asarray(d["n"], float), float(d["d"]),
                 np.asarray(d["origin"], float), np.asarray(d["U"], float), np.asarray(d["V"], float),
                 (float(d["size"][0]), float(d["size"][1])), [tuple(h) for h in d.get("holes", [])],
                 [tuple(q) for q in d["polygon"]] if d.get("polygon") else None)


BACK_TO_BACK_COS = -0.9    # normals nearly opposite (more than ~154 deg)
# if the sum of both signed distances <= this, planes are back-to-back (shared wall, incl. zero plan wall thickness)
BACK_TO_BACK_GAP = 0.02


def better_face(sd_new: np.ndarray, n_new: np.ndarray, sd_cur: np.ndarray, n_cur: np.ndarray,
                has_cur: np.ndarray) -> np.ndarray:
    """Whether the new plane beats the current one for point assignment (shared by refine.assign_points, snap.assign).

    Default: smaller |signed distance|. But if the two planes are **back-to-back** (normals nearly opposite and sd_new
    + sd_cur <= small: a wall shared by two rooms; with zero plan wall thickness the planes overlap), split by **which
    side** instead of distance: the plane with larger signed distance (= that plane's room side of the mid-plane). So
    a point 3.5 cm toward B at x = 4.0 goes to plane B (-3.5 cm from plane A). Opposing walls of the same room (sum =
    +width) still use the nearer one."""
    sd_new = np.asarray(sd_new, float)
    sd_cur = np.asarray(sd_cur, float)
    has_cur = np.asarray(has_cur, bool)
    cosn = np.asarray(n_cur, float).reshape(-1, 3) @ np.asarray(n_new, float)
    b2b = has_cur & (cosn < BACK_TO_BACK_COS) & (sd_new + np.where(has_cur, sd_cur, 0.0) <= BACK_TO_BACK_GAP)
    near = np.abs(sd_new) < np.where(has_cur, np.abs(sd_cur), np.inf)
    return np.where(b2b, sd_new > sd_cur, near)


def angle_deg(n1: np.ndarray, n2: np.ndarray) -> float:
    c = float(np.clip(np.dot(n1, n2) / (np.linalg.norm(n1) * np.linalg.norm(n2)), -1, 1))
    return math.degrees(math.acos(c))
