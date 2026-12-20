"""Common floor plan import: closed polygons + loose segments -> draft SpaceModel + warnings.

Used by DXF, SVG and image import. The result is a draft to be corrected in the box editor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from . import geom
from .geom import Pt, Seg
from .model import DEFAULT_CEILING, SpaceModel


@dataclass
class DraftOptions:
    snap_tol: float = 0.05          # endpoint snapping tolerance (m)
    min_area: float = 1.0           # drop smaller polygons (m²): columns, text, symbols
    max_area: float | None = None   # drop larger polygons (m²)
    min_thickness: float = 0.4      # drop if area/(perimeter/2) is below this (wall thickness) (m)
    drop_outer: bool = True         # drop polygons containing 2+ other candidates (building outline), or one room
                                    # that fills it up to a wall thickness (OUTER_FILL, OUTER_WALL_M)
    door_gap: float = 1.2           # bridge collinear wall gaps up to this (m) and record a door there (0 = off)
    door_gap_min: float = 0.5       # smaller gaps are not doors (left to snap_tol)
    boxes: bool = True              # near-rectangles become box rooms
    box_ratio: float = 0.92
    ceiling_z: float = DEFAULT_CEILING
    recenter: bool = False          # move overall lower-left to (0, 0)
    id_prefix: str = "room"


MAX_SEGMENTS = 50000      # loose line segments: above this the file is refused (hatching, text exploded to lines)
OUTER_FILL = 0.6          # one room filling at least this share of the outline...
OUTER_WALL_M = 0.6        # ...with every outline corner within this of the room = building outline


@dataclass
class DraftResult:
    model: SpaceModel
    warnings: list[str] = field(default_factory=list)
    segments: list[Seg] = field(default_factory=list)   # segments read (m, plan coords). For GUI underlay
    dropped: list[tuple[str, list[Pt]]] = field(default_factory=list)  # (reason, polygon)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def plan(self):
        return self.model.to_plan()


def _same_poly(a: list[Pt], b: list[Pt], tol: float) -> bool:
    if abs(geom.area(a) - geom.area(b)) > max(tol, 0.02 * geom.area(a)):
        return False
    return math.dist(geom.centroid(a), geom.centroid(b)) < max(tol * 4, 0.05)


def build_draft(polygons: list[list[Pt]], segments: list[Seg], opts: DraftOptions,
                source: dict[str, Any], warnings: list[str] | None = None) -> DraftResult:
    warnings = list(warnings or [])
    cands: list[list[Pt]] = []
    for p in polygons:
        p = geom.simplify_collinear(geom.ccw(p))
        if len(p) >= 3 and geom.area(p) > 1e-9:
            cands.append(p)
    if len(segments) > MAX_SEGMENTS:
        raise ValueError(f"too many line segments ({len(segments)} > {MAX_SEGMENTS}): hide hatching, text and "
                         "furniture layers in CAD, or import only the wall layers")
    bridges: list[Seg] = []
    if segments and opts.door_gap > 0:
        bridges = geom.bridge_gaps(segments, opts.snap_tol, opts.door_gap_min, opts.door_gap)
    if segments:
        faces = geom.faces_from_segments(segments + bridges, opts.snap_tol)
        for f in faces:
            if not any(_same_poly(f, c, opts.snap_tol) for c in cands):
                cands.append(f)
        if not faces:
            warnings.append(f"no closed rooms from {len(segments)} loose segments (try snap_tol > {opts.snap_tol}m)")
    dropped: list[tuple[str, list[Pt]]] = []
    keep = []
    for p in cands:
        a = geom.area(p)
        if a < opts.min_area:
            dropped.append(("small", p))
        elif opts.max_area is not None and a > opts.max_area:
            dropped.append(("large", p))
        elif a / (geom.perimeter(p) / 2) < opts.min_thickness:
            dropped.append(("thin", p))
        else:
            keep.append(p)
    if opts.drop_outer and len(keep) > 2:
        cents = [geom.centroid(p) for p in keep]
        outer = [i for i, p in enumerate(keep)
                 if sum(1 for j, c in enumerate(cents) if j != i and geom.point_in_poly(c, p)) >= 2]
        for i in outer:
            dropped.append(("outer", keep[i]))
        keep = [p for i, p in enumerate(keep) if i not in outer]
    if opts.drop_outer and len(keep) >= 2:
        # one room inside an outline that hugs it (single-room building drawn with an outer wall line)
        outer = []
        for i, p in enumerate(keep):
            inside = [q for j, q in enumerate(keep)
                      if j != i and geom.area(q) < geom.area(p) and geom.point_in_poly(geom.centroid(q), p)]
            if len(inside) != 1:
                continue
            q = inside[0]
            if geom.area(q) >= OUTER_FILL * geom.area(p) and \
                    all(geom.dist_to_boundary(v, q) <= OUTER_WALL_M for v in p):
                outer.append(i)
        for i in outer:
            dropped.append(("outer", keep[i]))
        keep = [p for i, p in enumerate(keep) if i not in outer]
    # If remaining candidates contain each other (inner columns etc.), warn on the larger one
    for i, p in enumerate(keep):
        for j, q in enumerate(keep):
            if i != j and geom.point_in_poly(geom.centroid(q), p) and geom.area(q) < geom.area(p):
                warnings.append(f"room candidate inside another ({geom.area(q):.1f}m² inside {geom.area(p):.1f}m²); check")
    keep.sort(key=lambda p: (-round(geom.centroid(p)[1] * 2), geom.centroid(p)[0]))   # top to bottom, left to right
    m = SpaceModel(source)
    for k, p in enumerate(keep, 1):
        rid = m.add_polygon_room(p, id=f"{opts.id_prefix}{k}", ceiling_z=opts.ceiling_z)
        if opts.boxes:
            m.box_from_polygon(rid, opts.box_ratio)
    n_doors = 0
    for a, b in bridges:                 # a bridged gap between two rooms (or a room and outside) = door
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if not m.rooms or not m.walls_near(mid, 0.3):
            continue
        try:
            m.add_door(mid, width=round(math.dist(a, b), 3), snap=True)
            n_doors += 1
        except ValueError:
            pass
    if n_doors:
        warnings.append(f"closed {n_doors} wall gaps up to {opts.door_gap}m as doors")
    if not keep:
        warnings.append("no room candidates; check units, scale, min area")
    n_small = sum(1 for r, _ in dropped if r == "small")
    if n_small:
        warnings.append(f"dropped {n_small} polygons smaller than min area {opts.min_area}m²")
    if any(r == "outer" for r, _ in dropped):
        warnings.append("dropped outer polygon containing other rooms (treated as building outline)")
    segs = list(segments) + [e for p in polygons for e in geom.edges(list(p))]   # all lines for the underlay
    if opts.recenter and m.rooms:
        x0, y0, _, _ = m.bounds()
        m.translate(-x0, -y0)
        segs = [((a[0] - x0, a[1] - y0), (b[0] - x0, b[1] - y0)) for a, b in segs]
        m.source["offset"] = [-x0, -y0]
    return DraftResult(m, warnings, segs, dropped)
