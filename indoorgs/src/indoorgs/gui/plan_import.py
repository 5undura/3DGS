"""Floor plan import (for the GUI): keep the uploaded file -> space.import_* -> draft JSON. Does not write plan.json (preview).

- The original is kept in floorplan/source/<original name>. If that name exists with the same content, that file is reused;
  if different, a number is added like name_2.ext (never overwrites).
- For a photo, the perspective-corrected result can be saved as floorplan/plan.png (the old plan.png is moved to plan_<time>.png).
"""
from __future__ import annotations

import base64
import datetime as dt
import math
import re
from pathlib import Path
from typing import Any

from .. import schemas
from ..space import DraftOptions, SpaceModel

DXF_EXT = {".dxf"}
SVG_EXT = {".svg"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
MAX_SEGMENTS = 20000
SVG_GUESS_PPM = 100.0     # when the SVG scale is unknown (common CAD export value, rough)


class ImportError_(ValueError):
    """Import error shown to the user (400)."""


def kind_of(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext in DXF_EXT:
        return "dxf"
    if ext in SVG_EXT:
        return "svg"
    if ext in IMG_EXT:
        return "image"
    raise ImportError_(f"unknown file type {ext or '(no extension)'}: only .dxf, .svg or photos (.png .jpg)")


def safe_name(name: str) -> str:
    n = Path(str(name).replace("\\", "/")).name
    n = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", n).strip(" .")
    return n or "plan"


def keep_source(src_dir: Path, name: str, data: bytes) -> tuple[Path, bool]:
    """Keep the original. (path, whether newly created). Reuses a file with the same content."""
    src_dir.mkdir(parents=True, exist_ok=True)
    base = safe_name(name)
    stem, ext = Path(base).stem, Path(base).suffix
    n = 1
    while True:
        f = src_dir / (base if n == 1 else f"{stem}_{n}{ext}")
        if not f.exists():
            f.write_bytes(data)
            return f, True
        if f.read_bytes() == data:
            return f, False
        n += 1


def move_aside(png: Path) -> Path | None:
    """Existing plan.png -> plan_<time>.png (numbered on collision)."""
    if not png.exists():
        return None
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = png.with_name(f"{png.stem}_{ts}{png.suffix}")
    n = 2
    while dst.exists():
        dst = png.with_name(f"{png.stem}_{ts}_{n}{png.suffix}")
        n += 1
    png.rename(dst)
    return dst


def _seg_json(segs) -> list:
    return [[[round(a[0], 4), round(a[1], 4)], [round(b[0], 4), round(b[1], 4)]] for a, b in segs[:MAX_SEGMENTS]]


PPM_RANGE = (2.0, 2000.0)     # px_per_m accepted from the user (photo / SVG)


def _pos(v: float | None, name: str, lo: float | None = None, hi: float | None = None) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
        raise ImportError_(f"{name} must be a positive number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ImportError_(f"{name} must be between {lo:g} and {hi:g} (got {v:g})")
    return float(v)


def _flag(opt: dict, key: str, default: bool) -> bool:
    v = opt.get(key)
    if v is None:
        return default
    if not isinstance(v, bool):
        raise ImportError_(f"{key} must be true or false")
    return v


def _num(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ImportError_(f"{name} must be a finite number")
    return float(v)


def _points(v, n: int, name: str) -> list[list[float]]:
    if not (isinstance(v, (list, tuple)) and len(v) == n
            and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in v)):
        raise ImportError_(f"{name} must be {n} points [x, y]")
    return [[_num(p[0], name), _num(p[1], name)] for p in v]


def _scale_points(sp):
    """[[x1, y1], [x2, y2], metres] -> ((x1, y1), (x2, y2), m)."""
    if not (isinstance(sp, (list, tuple)) and len(sp) == 3):
        raise ImportError_("scale_points must be [[x1, y1], [x2, y2], distance in m]")
    a, b = _points(sp[:2], 2, "scale_points")
    m = _pos(sp[2], "scale_points distance")
    if math.dist(a, b) <= 0:
        raise ImportError_("two-point measurement: the points are identical or the distance is 0")
    return (a[0], a[1]), (b[0], b[1]), m


def _size_note(bounds) -> str | None:
    if not bounds:
        return None
    w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    return f"about {w:.3g} x {h:.3g} m"


def run_import(floorplan: Path, filename: str, data: bytes, opt: dict[str, Any]) -> dict:
    """opt: px_per_m, scale_m(DXF m/unit), scale_points [[x1,y1],[x2,y2],m], corners [[x,y]x4], size_m [w,h],
    save_png, recenter, min_area, snap_tol, door_gap (m, 0 = off), auto_corners(photo: without four points, find and use the floor plan border, out["auto_corners"]),
    DXF: level (0 = lowest floor), layers [names], include_hidden_layers. Booleans must be true/false; px_per_m 2-2000.
    For photos without size_m/px_per_m the scale is estimated automatically (out["scale"]).
    Returns: plan, warnings, segments, kind, source_file, n_rooms, bounds, size_m [w, h], size_note, DXF: layers, level, ignored, ..."""
    kind = kind_of(filename)
    if not data:
        raise ImportError_("empty file")
    if kind == "image":
        from ..space import image_import
        try:
            image_import.check_image_size(data)
        except ValueError as e:
            raise ImportError_(str(e)) from e
    dopt = DraftOptions(recenter=_flag(opt, "recenter", kind != "image"))
    if opt.get("min_area") is not None:
        dopt.min_area = _pos(opt["min_area"], "min_area", 0.01, 1000.0)
    if opt.get("snap_tol") is not None:
        dopt.snap_tol = _pos(opt["snap_tol"], "snap_tol", 1e-4, 1.0)
    if opt.get("door_gap") is not None:
        dopt.door_gap = 0.0 if opt["door_gap"] == 0 else _pos(opt["door_gap"], "door_gap", 0.5, 3.0)
    src, created = keep_source(floorplan / "source", filename, data)
    out: dict[str, Any] = {"kind": kind, "source_file": f"floorplan/source/{src.name}"}
    try:
        res = _import(kind, src, dopt, opt, out)
    except ImportError_:
        if created:
            src.unlink(missing_ok=True)       # remove only what was just created
        raise
    except Exception as e:                   # parser error -> user message
        if created:
            src.unlink(missing_ok=True)
        raise ImportError_(f"could not read {kind.upper()}: {type(e).__name__}: {e}") from e
    res.model.source["file"] = src.name
    plan = res.model.to_json()
    if "image_align" in out:
        plan["source"]["image_align"] = out["image_align"]
    bounds = list(res.model.bounds()) if res.model.rooms else None
    out.update({"plan": plan, "warnings": list(res.warnings), "segments": _seg_json(res.segments),
                "n_rooms": len(res.model.rooms), "bounds": bounds,
                "size_m": [round(bounds[2] - bounds[0], 3), round(bounds[3] - bounds[1], 3)] if bounds else None,
                "size_note": _size_note(bounds)})
    for k in ("layers", "level", "ignored"):
        if k in res.extra:
            out[k] = res.extra[k]
    if len(res.segments) > MAX_SEGMENTS:
        out["warnings"].append(f"sent only {MAX_SEGMENTS} of {len(res.segments)} line segments (underlay)")
    return out


def _import(kind: str, src: Path, dopt: DraftOptions, opt: dict, out: dict):
    from .. import space
    sp = opt.get("scale_points")
    if kind == "svg":
        ppm = _pos(opt.get("px_per_m"), "px_per_m", *PPM_RANGE)
        pts = _scale_points(sp) if sp is not None else None
        guess = ppm is None and pts is None
        if guess:
            ppm = SVG_GUESS_PPM            # unknown: rough guess, re-fit from video later (source.scale = default)
        try:
            res = space.import_svg(src, dopt, px_per_m=ppm, scale_points=pts)
        except ValueError as e:
            raise ImportError_(str(e)) from e
        if guess:
            from ..space import plan_scale
            res.model.source["scale"] = {"source": "default", "basis": "svg_guess", "rel_sigma": plan_scale.DEFAULT_SIGMA}
            res.warnings.insert(0, "Size will be fitted automatically from the video.")
        return res
    if kind == "dxf":
        scale = _pos(opt.get("scale_m"), "scale_m", 1e-6, 1e3)
        if sp is not None:
            a, b, m = _scale_points(sp)
            scale = m / math.dist(a, b)
        level = opt.get("level")
        if level is not None and (isinstance(level, bool) or not isinstance(level, int) or level < 0):
            raise ImportError_("level must be a whole number (0 = lowest)")
        layers = opt.get("layers")
        if layers is not None and not (isinstance(layers, list) and all(isinstance(x, str) for x in layers)):
            raise ImportError_("layers must be a list of layer names")
        try:
            return space.import_dxf(src, dopt, scale=scale, level=level, layers=layers or None,
                                    include_hidden_layers=_flag(opt, "include_hidden_layers", False))
        except ValueError as e:
            if type(e) is not ValueError:          # parser errors (ezdxf) keep the generic wording
                raise
            raise ImportError_(str(e)) from e
    # photo. Real size (size_m) and px_per_m are optional: scale estimated automatically if absent (space/plan_scale.py)
    import cv2
    ppm = _pos(opt.get("px_per_m"), "px_per_m", *PPM_RANGE)
    corners, size_m = opt.get("corners"), opt.get("size_m")
    if corners is not None:
        try:
            corners = _points(corners, 4, "corners")
        except ImportError_:
            raise ImportError_("photo: the four corner points of the floor plan are required") from None
        from ..space import geom, image_import
        if geom.area([tuple(map(float, p)) for p in image_import.order_corners(corners)]) < 100.0:
            raise ImportError_("photo: the four corner points are too close together or in a line")
    if size_m is not None and corners is None:
        size_m = None                         # size without four points = useless (old GUI default [10, 10])
    if size_m is not None:
        if not (isinstance(size_m, (list, tuple)) and len(size_m) == 2):
            raise ImportError_("real size takes two values (width, height in m)")
        size_m = (_pos(size_m[0], "width", 0.1, 5000.0), _pos(size_m[1], "height", 0.1, 5000.0))
        if size_m[0] * (ppm or 50.0) * size_m[1] * (ppm or 50.0) > 40e6:
            raise ImportError_("corrected image is too large (reduce px_per_m)")
    auto = None
    if corners is None and _flag(opt, "auto_corners", False):
        img0, f0 = image_import_read(src)
        auto = auto_corners(img0)
        if auto is not None:
            auto = [[round(x / f0, 1), round(y / f0, 1)] for x, y in auto]     # file pixels (the GUI's photo)
            corners = auto
            out["auto_corners"] = auto
    method = opt.get("method", "segment")
    if method not in ("segment", "binary"):
        raise ImportError_("method must be segment or binary")
    try:
        res = space.import_image(src, dopt, corners=corners, size_m=size_m, px_per_m=ppm, method=method)
        if auto is not None and not res.model.rooms:       # if the auto four points were wrong, use the whole photo
            corners = None
            out.pop("auto_corners", None)
            res = space.import_image(src, dopt, corners=None, size_m=None, px_per_m=ppm, method=method)
    except ValueError as e:
        raise ImportError_(str(e)) from e
    ppm = float(res.model.source["px_per_m"])
    size_m = res.model.source.get("size_m", size_m)
    out["scale"] = res.extra.get("scale")
    if "items" in res.extra:
        out["items"] = res.extra["items"]
        _remember(src, corners, size_m, ppm, res.extra["rectified"], res.extra["seg"]["prep"])
    img = res.extra["rectified"]
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ImportError_("could not make the corrected image PNG")
    h = int(img.shape[0])
    # corrected image pixel -> floor plan: x = (px - ox)/ppm, y = (oy - py)/ppm. image_import has (0, 0) at bottom left
    out["image_align"] = {"px_per_m": ppm, "origin_px": [0.0, float(h)], "flip_y": True}
    out["image_size"] = [int(img.shape[1]), h]
    if _flag(opt, "save_png", False):
        png = src.parent.parent / "plan.png"
        moved = move_aside(png)
        png.write_bytes(buf.tobytes())
        out["plan_png"] = "floorplan/plan.png"
        out["moved_png"] = f"floorplan/{moved.name}" if moved else None
    else:
        out["rectified_png"] = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
    return res


# ---------- auto-detect the four floor plan corners in a photo ----------
def image_import_read(src: Path):
    """-> (working image, working px / file px)."""
    from ..space import image_import
    img, info = image_import.load_image(src)
    return img, info["scale"]


def _ang(p, q) -> float:
    d = q - p
    return math.degrees(math.atan2(d[1], d[0])) % 180


def _adiff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def auto_corners(img, min_frac: float = 0.10, max_par_deg: float = 10.0):
    """Photo of a wall-mounted evacuation map taken at an angle -> four floor plan corners [[x, y]x4] (source pixels) or None.
    The largest contour whose convex hull reduces to a quadrilateral with nearly parallel opposite sides (max_par_deg).
    Large contours merged with neighboring postings are dropped since their sides are not parallel. Finds the inner plan border on real test-building evacuation map photos."""
    import cv2
    import numpy as np
    h, w = img.shape[:2]
    k = min(1.0, 1000 / max(h, w))
    sm = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
    g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY) if sm.ndim == 3 else sm
    g = cv2.GaussianBlur(g, (5, 5), 0)
    H, W = g.shape
    best = None
    for lo, hi in ((20, 60), (30, 90), (50, 150), (80, 200)):
        e = cv2.morphologyEx(cv2.Canny(g, lo, hi), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            hull = cv2.convexHull(c)
            a = cv2.contourArea(hull)
            if a < min_frac * H * W or a > 0.97 * H * W or (best is not None and a <= best[0]):
                continue
            peri = cv2.arcLength(hull, True)
            q = None
            for eps in (0.015, 0.02, 0.03, 0.05):
                t = cv2.approxPolyDP(hull, eps * peri, True)
                if len(t) == 4:
                    q = t.reshape(4, 2).astype(float)
                    break
            if q is None:
                continue
            par = max(_adiff(_ang(q[0], q[1]), _ang(q[3], q[2])), _adiff(_ang(q[1], q[2]), _ang(q[0], q[3])))
            if par <= max_par_deg:
                best = (a, q)
    if best is None:
        return None
    return [[round(float(x) / k, 1), round(float(y) / k, 1)] for x, y in best[1]]


# ---------- magic wand: cache of corrected images and prep data (last 4) ----------
_CACHE: dict[tuple, tuple] = {}


def _key(src: Path, corners, size_m, ppm) -> tuple:
    c = tuple(tuple(round(float(v), 2) for v in p) for p in corners) if corners is not None else None
    s = tuple(round(float(v), 4) for v in size_m) if (corners is not None and size_m is not None) else None
    return (str(src.resolve()), src.stat().st_mtime_ns, c, s, round(float(ppm), 4))


def _remember(src, corners, size_m, ppm, img, prep):
    k = _key(Path(src), corners, size_m, ppm)
    _CACHE[k] = (img, prep)
    while len(_CACHE) > 4:
        _CACHE.pop(next(iter(_CACHE)))


def run_wand(floorplan: Path, opt: dict[str, Any]) -> dict:
    """opt: source_file(floorplan/source/name), corners, size_m, px_per_m, point [x, y] m (corrected plan coordinates), tol.
    Returns: {kind, conf, info, rooms:[{no id, box}], polygon(m)}. The GUI assigns room ids."""
    import cv2
    import numpy as np
    from ..space import image_import, plan_segment as ps
    name = safe_name(str(opt.get("source_file") or "").split("/")[-1])
    src = floorplan / "source" / name
    if not src.exists() or kind_of(name) != "image":
        raise ImportError_(f"source photo not found: {name} (create a draft first)")
    ppm = _pos(opt.get("px_per_m"), "px_per_m") or 50.0
    corners, size_m = opt.get("corners"), opt.get("size_m")
    if corners is not None and (len(corners) != 4 or size_m is None or len(size_m) != 2):
        raise ImportError_("photo: four corner points and real size (width, height in m) are required")
    pt = opt.get("point")
    if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
        raise ImportError_("point [x, y] (m) is required")
    tol = float(opt.get("tol", 18.0))
    k = _key(src, corners, size_m, ppm)
    if k in _CACHE:
        img, prep = _CACHE[k]
    else:
        img, f0 = image_import_read(src)
        if corners is not None:
            c = [[float(x) * f0, float(y) * f0] for x, y in corners]       # file px -> working px
            img, _ = image_import.rectify(img, c, (float(size_m[0]), float(size_m[1])), ppm)
        prep = ps.prepare(img, ppm)
        _remember(src, corners, size_m, ppm, img, prep)
    h = img.shape[0]
    px = (float(pt[0]) * ppm - 0.5, h - float(pt[1]) * ppm - 0.5)
    try:
        it = ps.magic_wand(prep, px, tol)
    except ValueError as e:
        raise ImportError_(str(e)) from e
    rooms = []
    for b in it.boxes:
        x0, y0, x1, y1 = ps.px_box_to_m(b, h, ppm)
        rooms.append({"box": {"center": [round((x0 + x1) / 2, 4), round((y0 + y1) / 2, 4)],
                              "size": [round(x1 - x0, 4), round(y1 - y0, 4)], "yaw_deg": 0.0}})
    cs, _ = cv2.findContours(it.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), max(1.0, 0.1 * ppm), True).reshape(-1, 2)
    poly = [[round((x + 0.5) / ppm, 3), round((h - y - 0.5) / ppm, 3)] for x, y in c]
    return {"kind": it.kind, "conf": it.conf, "info": it.info, "rooms": rooms, "polygon": poly}


def validate_plan(data: dict) -> list[dict]:
    """plan JSON -> SpaceModel.validate() result. Only that one if it is a format error."""
    if not data.get("rooms"):
        return []
    try:
        m = SpaceModel.from_json({"version": schemas.VERSION, **data})
    except (schemas.SchemaError, KeyError, TypeError, ValueError) as e:
        return [{"level": "error", "kind": "schema", "message": str(e), "ids": []}]
    return [{"level": i.level, "kind": i.kind, "message": i.message, "ids": list(i.ids)} for i in m.validate()]
