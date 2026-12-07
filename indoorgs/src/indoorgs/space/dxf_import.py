"""DXF floor plan -> draft space (verified with ezdxf 1.4.5). `pip install indoorgs[space]`.

Reads LINE, LWPOLYLINE, POLYLINE only. Closed polylines are room candidates; loose lines are snapped into closed polygons.
Units: $INSUNITS converted to m (0 = unitless uses unitless_scale, default assumes mm).
Arcs (bulge) and curves are straightened with a warning. Lines inside blocks (INSERT) are not read.
"""
from __future__ import annotations

from pathlib import Path

from .draft import DraftOptions, DraftResult, build_draft
from .geom import Pt, Seg

# $INSUNITS code -> m (same values as ezdxf.units)
INSUNITS_M = {1: 0.0254, 2: 0.3048, 3: 1609.344, 4: 0.001, 5: 0.01, 6: 1.0, 7: 1000.0,
              8: 2.54e-8, 9: 2.54e-5, 10: 0.9144, 14: 0.1, 15: 10.0}


def import_dxf(path: str | Path, opts: DraftOptions | None = None, *, layers: list[str] | None = None,
               unitless_scale: float = 0.001, scale: float | None = None) -> DraftResult:
    """DXF file -> DraftResult. layers: only those layers. scale: ignore units and use this factor (m/drawing unit)."""
    try:
        import ezdxf
    except ImportError as e:
        raise ImportError("ezdxf required to read DXF: pip install indoorgs[space]") from e
    doc = ezdxf.readfile(str(path))
    return import_dxf_doc(doc, opts, layers=layers, unitless_scale=unitless_scale, scale=scale, name=str(path))


def import_dxf_doc(doc, opts: DraftOptions | None = None, *, layers: list[str] | None = None,
                   unitless_scale: float = 0.001, scale: float | None = None, name: str = "") -> DraftResult:
    opts = opts or DraftOptions()
    warnings: list[str] = []
    code = int(doc.header.get("$INSUNITS", 0) or 0)
    if scale is None:
        if code in INSUNITS_M:
            scale = INSUNITS_M[code]
        else:
            scale = unitless_scale
            warnings.append(f"$INSUNITS={code} (unitless/unknown): 1 unit = {unitless_scale}m assumed; "
                            "pass scale if sizes look wrong")
    layer_set = {l.lower() for l in layers} if layers else None

    def m(p) -> Pt:
        return float(p[0]) * scale, float(p[1]) * scale

    polygons: list[list[Pt]] = []
    segments: list[Seg] = []
    bulges = skipped = 0
    for e in doc.modelspace():
        t = e.dxftype()
        if layer_set is not None and e.dxf.get("layer", "0").lower() not in layer_set:
            continue
        if t == "LINE":
            segments.append((m(e.dxf.start), m(e.dxf.end)))
        elif t in ("LWPOLYLINE", "POLYLINE"):
            if t == "LWPOLYLINE":
                raw = list(e.get_points("xyb"))
                pts = [m(p) for p in raw]
                bulges += sum(1 for p in raw if abs(p[2]) > 1e-9)
                closed = e.closed
            else:
                if e.is_poly_face_mesh or e.is_polygon_mesh:
                    skipped += 1
                    continue
                pts = [m(v.dxf.location) for v in e.vertices]
                bulges += sum(1 for v in e.vertices if abs(v.dxf.get("bulge", 0)) > 1e-9)
                closed = e.is_closed
            if len(pts) >= 2 and pts[0] == pts[-1]:
                pts, closed = pts[:-1], True
            if closed and len(pts) >= 3:
                polygons.append(pts)
            else:
                segments += list(zip(pts, pts[1:]))
        else:
            skipped += 1
    if bulges:
        warnings.append(f"straightened {bulges} arcs (bulge)")
    if skipped:
        warnings.append(f"ignored {skipped} entities other than LINE/LWPOLYLINE/POLYLINE (blocks, arcs, text, etc.)")
    source = {"kind": "dxf", "file": Path(name).name if name else "", "insunits": code, "scale_m": scale}
    res = build_draft(polygons, segments, opts, source, warnings)
    res.extra["n_polylines_closed"] = len(polygons)
    res.extra["n_segments"] = len(segments)
    return res
