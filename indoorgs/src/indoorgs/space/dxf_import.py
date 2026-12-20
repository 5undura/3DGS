"""DXF floor plan -> draft space (verified with ezdxf 1.4.5). `pip install indoorgs[space]`.

Reads LINE, LWPOLYLINE, POLYLINE, ARC, CIRCLE, ELLIPSE and SPLINE (curves approximated by short lines), and the
contents of blocks (INSERT, exploded recursively up to MAX_INSERT_DEPTH). Coordinates are converted from each entity's
OCS to WCS, so mirrored entities (extrusion 0,0,-1) land where CAD shows them. Closed polylines are room candidates;
loose lines are snapped into closed polygons. Polyline arcs (bulge) are straightened with a warning.
Frozen or switched-off layers are skipped unless include_hidden_layers (the layer list is in extra["layers"]).
Units: $INSUNITS converted to m and checked for plausibility (building 2-2000 m wide). If the header is missing,
unitless or implausible, the unit is guessed ($MEASUREMENT picks inch for imperial drawings) and the scale record says
source "default" (rough, fitted from the video later), so the plan is not trusted as exact.
Several floors in one file (entities at elevations more than LEVEL_GAP_M apart) are imported one level at a time
(level=0: the lowest).
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from .draft import DraftOptions, DraftResult, build_draft
from .geom import Pt, Seg

# $INSUNITS code -> m (same values as ezdxf.units)
INSUNITS_M = {1: 0.0254, 2: 0.3048, 3: 1609.344, 4: 0.001, 5: 0.01, 6: 1.0, 7: 1000.0,
              8: 2.54e-8, 9: 2.54e-5, 10: 0.9144, 14: 0.1, 15: 10.0}
UNIT_NAME = {0.001: "millimetres", 0.01: "centimetres", 1.0: "metres", 0.0254: "inches", 0.3048: "feet"}
EXTENT_M = (2.0, 2000.0)        # plausible building extent (long side)
ROOM_M2 = (2.0, 200.0)          # plausible typical (median closed polygon) room area
LEVEL_GAP_M = 1.5               # entity elevations further apart than this are separate floors
MAX_INSERT_DEPTH = 8
CURVES = ("ARC", "CIRCLE", "ELLIPSE", "SPLINE")


def import_dxf(path: str | Path, opts: DraftOptions | None = None, *, layers: list[str] | None = None,
               unitless_scale: float | None = None, scale: float | None = None, level: int | None = None,
               include_hidden_layers: bool = False) -> DraftResult:
    """DXF file -> DraftResult. layers: only those layers. scale: ignore units and use this factor (m/drawing unit).
    level: which floor (0 = lowest) when the file holds several elevations."""
    try:
        import ezdxf
    except ImportError as e:
        raise ImportError("ezdxf required to read DXF: pip install indoorgs[space]") from e
    doc = ezdxf.readfile(str(path))
    return import_dxf_doc(doc, opts, layers=layers, unitless_scale=unitless_scale, scale=scale, name=str(path),
                          level=level, include_hidden_layers=include_hidden_layers)


def _layer_state(doc) -> dict[str, dict]:
    out = {}
    for lay in doc.layers:
        name = lay.dxf.name
        out[name.lower()] = {"name": name, "frozen": bool(lay.is_frozen()), "off": bool(lay.is_off()), "n": 0}
    return out


def _flat(e, t):
    """Curve entity -> (WCS points, closed)."""
    if t == "CIRCLE":
        r = float(e.dxf.radius)
        return list(e.flattening(max(r * 0.01, 1e-9))), True
    if t == "ARC":
        r = float(e.dxf.radius)
        return list(e.flattening(max(r * 0.01, 1e-9))), False
    if t == "ELLIPSE":
        r = float(e.dxf.major_axis.magnitude)
        pts = list(e.flattening(max(r * 0.01, 1e-9)))
        closed = abs(abs(float(e.dxf.end_param) - float(e.dxf.start_param)) - 2 * math.pi) < 1e-6
        return pts, closed
    pts = list(e.control_points) or list(e.fit_points)          # SPLINE
    if len(pts) < 2:
        return [], False
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    pts = list(e.flattening(max(diag * 0.005, 1e-9)))
    return pts, bool(e.closed)


def _collect(doc, layer_set, include_hidden, layers_info, ignored: Counter):
    """-> list of (points [(x, y, z) WCS drawing units], closed, n_bulges, kind)."""
    out = []

    def visible(layer: str) -> bool:
        info = layers_info.get(layer.lower())
        if info is not None:
            info["n"] += 1
            if not include_hidden and (info["frozen"] or info["off"]):
                return False
        return layer_set is None or layer.lower() in layer_set

    def walk(entities, depth, parent_layer):
        for e in entities:
            t = e.dxftype()
            layer = e.dxf.get("layer", "0")
            if layer == "0" and parent_layer:            # block content on layer 0 takes the INSERT's layer
                layer = parent_layer
            if t == "INSERT":
                info = layers_info.get(layer.lower())
                if info is not None and not include_hidden and (info["frozen"] or info["off"]):
                    ignored["hidden layer"] += 1
                    continue
                if depth >= MAX_INSERT_DEPTH:
                    ignored["INSERT (nested too deep)"] += 1
                    continue
                try:
                    subs = list(e.virtual_entities())
                except Exception:                          # broken block reference
                    ignored["INSERT (unreadable)"] += 1
                    continue
                walk(subs, depth + 1, layer)
                continue
            if t not in ("LINE", "LWPOLYLINE", "POLYLINE") + CURVES:
                ignored[t] += 1
                continue
            if not visible(layer):
                ignored["hidden layer"] += 1
                continue
            try:
                if t == "LINE":
                    out.append(([tuple(e.dxf.start), tuple(e.dxf.end)], False, 0, t))
                elif t == "LWPOLYLINE":
                    bul = sum(1 for p in e.get_points("xyb") if abs(p[2]) > 1e-9)
                    out.append(([tuple(v) for v in e.vertices_in_wcs()], bool(e.closed), bul, t))
                elif t == "POLYLINE":
                    if e.is_poly_face_mesh or e.is_polygon_mesh:
                        ignored["POLYLINE (mesh)"] += 1
                        continue
                    bul = sum(1 for v in e.vertices if abs(v.dxf.get("bulge", 0)) > 1e-9)
                    out.append(([tuple(v) for v in e.points_in_wcs()], bool(e.is_closed), bul, t))
                else:
                    pts, closed = _flat(e, t)
                    if len(pts) >= 2:
                        out.append(([tuple(v) for v in pts], closed, 0, t))
            except Exception:                              # malformed entity: skip, keep the rest
                ignored[f"{t} (unreadable)"] += 1

    walk(doc.modelspace(), 0, "")
    return out


def _poly_area(pts) -> float:
    n = len(pts)
    return abs(0.5 * sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)))


def _plausible(scale: float, extent: float, med_area: float | None) -> tuple[bool, bool]:
    """(extent plausible, room area plausible or unknown)."""
    ok_ext = EXTENT_M[0] <= extent * scale <= EXTENT_M[1]
    ok_area = med_area is None or ROOM_M2[0] <= med_area * scale * scale <= ROOM_M2[1]
    return ok_ext, ok_area


def _guess_unit(extent, med_area, imperial: bool) -> float | None:
    order = [0.0254, 0.3048, 0.001, 0.01, 1.0] if imperial else [0.001, 0.01, 1.0, 0.0254, 0.3048]
    both = [s for s in order if all(_plausible(s, extent, med_area))]
    if both:
        return both[0]
    ext = [s for s in order if _plausible(s, extent, med_area)[0]]
    return ext[0] if ext else None


def _levels(zs: list[float], gap: float) -> list[list[float]]:
    """Sorted elevation clusters (split where neighbours are more than gap apart)."""
    s = sorted(zs)
    if not s:
        return []
    out = [[s[0]]]
    for z in s[1:]:
        if z - out[-1][-1] > gap:
            out.append([z])
        else:
            out[-1].append(z)
    return out


def import_dxf_doc(doc, opts: DraftOptions | None = None, *, layers: list[str] | None = None,
                   unitless_scale: float | None = None, scale: float | None = None, name: str = "",
                   level: int | None = None, include_hidden_layers: bool = False) -> DraftResult:
    opts = opts or DraftOptions()
    warnings: list[str] = []
    code = int(doc.header.get("$INSUNITS", 0) or 0)
    imperial = int(doc.header.get("$MEASUREMENT", 1) or 0) == 0
    layer_set = {l.lower() for l in layers} if layers else None
    layers_info = _layer_state(doc)
    ignored: Counter = Counter()
    items = _collect(doc, layer_set, include_hidden_layers, layers_info, ignored)

    # ---- units ----
    xy = [p for pts, *_ in items for p in pts]
    extent = 0.0
    if xy:
        extent = max(max(p[0] for p in xy) - min(p[0] for p in xy), max(p[1] for p in xy) - min(p[1] for p in xy))
    areas = sorted(_poly_area(pts) for pts, closed, *_ in items if closed and len(pts) >= 3)
    areas = [a for a in areas if a > 0]
    med_area = areas[len(areas) // 2] if areas else None
    scale_rec = None                    # None = measured (explicit, plausible header units)
    if scale is not None:
        scale_rec = {"source": "measured", "basis": "user"}
    elif code in INSUNITS_M:
        scale = INSUNITS_M[code]
        if xy and not _plausible(scale, extent, med_area)[0]:
            g = _guess_unit(extent, med_area, imperial)
            w = (f"$INSUNITS={code} gives a drawing {extent * scale:.4g} m wide, which is unlikely for a building")
            if g is not None and g != scale:
                warnings.append(f"{w}; it looks like {UNIT_NAME[g]} ({extent * g:.4g} m), used that. "
                                "Set 'metres per unit' if this is wrong")
                scale = g
            else:
                warnings.append(w + "; set 'metres per unit' if sizes look wrong")
            scale_rec = {"source": "default", "basis": "dxf_unit_guess"}
    else:
        default = unitless_scale if unitless_scale is not None else (0.0254 if imperial else 0.001)
        scale = default
        if unitless_scale is None and xy and not _plausible(default, extent, med_area)[0]:
            g = _guess_unit(extent, med_area, imperial)
            if g is not None:
                scale = g
        unit = UNIT_NAME.get(scale, f"{scale} m")
        warnings.append(f"$INSUNITS={code} (no unit in the file): assumed {unit}"
                        + (f" (drawing about {extent * scale:.3g} m wide)" if xy else "")
                        + "; set 'metres per unit' if sizes look wrong")
        scale_rec = {"source": "default", "basis": "dxf_unit_guess"}

    # ---- levels (floors at different elevations) ----
    zmin = [min(p[2] if len(p) > 2 else 0.0 for p in pts) * scale for pts, *_ in items]
    lv = _levels(sorted(set(round(z, 3) for z in zmin)), LEVEL_GAP_M)
    level_info = None
    if len(lv) > 1:
        zs = [round(c[0], 2) for c in lv]
        k = 0 if level is None else int(level)
        if not 0 <= k < len(lv):
            raise ValueError(f"level {k} does not exist: {len(lv)} levels found at z={', '.join(map(str, zs))} m")
        lo, hi = lv[k][0], lv[k][-1]
        items = [it for it, z in zip(items, zmin) if lo - 1e-3 <= round(z, 3) <= hi + 1e-3]
        warnings.insert(0, f"{len(lv)} levels found at z={', '.join(f'{z:g}' for z in zs)} m; imported level {k} "
                           f"(z={zs[k]:g} m). Pick another with the 'level' option (0 = lowest)")
        level_info = {"index": k, "z_m": zs[k], "levels_z_m": zs}
    elif level not in (None, 0):
        raise ValueError(f"level {level} does not exist: the drawing has one level")

    # ---- geometry in m ----
    def m(p) -> Pt:
        return float(p[0]) * scale, float(p[1]) * scale

    polygons: list[list[Pt]] = []
    segments: list[Seg] = []
    bulges = 0
    curves: Counter = Counter()
    for pts3, closed, bul, t in items:
        pts = [m(p) for p in pts3]
        bulges += bul
        if t in CURVES:
            curves[t] += 1
        if len(pts) >= 2 and pts[0] == pts[-1]:
            pts, closed = pts[:-1], True
        if closed and len(pts) >= 3:
            polygons.append(pts)
        else:
            segments += list(zip(pts, pts[1:]))
    if bulges:
        warnings.append(f"straightened {bulges} arcs (bulge)")
    if curves:
        warnings.append("approximated curves with short lines: "
                        + ", ".join(f"{n} {t}" for t, n in sorted(curves.items())))
    hidden = ignored.pop("hidden layer", 0)
    if hidden:
        names = sorted(i["name"] for i in layers_info.values() if (i["frozen"] or i["off"]) and i["n"])
        warnings.append(f"skipped {hidden} entities on frozen/off layers ({', '.join(names[:8])})")
    if ignored:
        warnings.append("ignored " + ", ".join(f"{n} {t}" for t, n in ignored.most_common()))
    source = {"kind": "dxf", "file": Path(name).name if name else "", "insunits": code, "scale_m": scale}
    if scale_rec is not None:
        source["scale"] = scale_rec if scale_rec["source"] == "measured" else {**scale_rec, "rel_sigma": 0.5}
    if level_info:
        source["level"] = level_info
    res = build_draft(polygons, segments, opts, source, warnings)
    res.extra["n_polylines_closed"] = len(polygons)
    res.extra["n_segments"] = len(segments)
    res.extra["layers"] = [{"name": i["name"], "entities": i["n"], "frozen": i["frozen"], "off": i["off"]}
                           for i in layers_info.values() if i["n"]]
    res.extra["ignored"] = dict(ignored)
    if level_info:
        res.extra["level"] = level_info
    return res
