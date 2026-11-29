"""도면 불러오기 (GUI 용): 업로드 파일 보관 -> space.import_* -> 초안 JSON. plan.json 은 안 씀 (미리보기).

- 원본은 floorplan/source/<원래 이름> 에 보관. 같은 이름이 있으면 내용이 같으면 그 파일을 다시 쓰고,
  다르면 이름_2.확장자 처럼 번호를 붙임 (덮어쓰기 없음).
- 사진이면 원근 보정 결과를 floorplan/plan.png 로 저장할 수 있음 (기존 plan.png 는 plan_<시각>.png 로 옮김).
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
SVG_GUESS_PPM = 100.0     # SVG 축척을 모를 때 (CAD 내보내기 흔한 값, 대충)


class ImportError_(ValueError):
    """사용자에게 보일 불러오기 오류 (400)."""


def kind_of(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext in DXF_EXT:
        return "dxf"
    if ext in SVG_EXT:
        return "svg"
    if ext in IMG_EXT:
        return "image"
    raise ImportError_(f"모르는 파일 형식 {ext or '(확장자 없음)'}: .dxf .svg 또는 사진(.png .jpg) 만")


def safe_name(name: str) -> str:
    n = Path(str(name).replace("\\", "/")).name
    n = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", n).strip(" .")
    return n or "plan"


def keep_source(src_dir: Path, name: str, data: bytes) -> tuple[Path, bool]:
    """원본 보관. (경로, 새로 만들었는지). 같은 내용 파일이 있으면 그걸 씀."""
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
    """기존 plan.png -> plan_<시각>.png (겹치면 번호)."""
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


def _pos(v: float | None, name: str) -> float | None:
    if v is None:
        return None
    if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
        raise ImportError_(f"{name} 는 양수여야 함")
    return float(v)


def run_import(floorplan: Path, filename: str, data: bytes, opt: dict[str, Any]) -> dict:
    """opt: px_per_m, scale_m(DXF m/단위), scale_points [[x1,y1],[x2,y2],m], corners [[x,y]x4], size_m [w,h],
    save_png, recenter, min_area, snap_tol, auto_corners(사진: 네 점이 없으면 도면 테두리를 찾아 씀, out["auto_corners"]). 사진은 size_m·px_per_m 이 없으면 축척 자동 추정 (out["scale"]). 돌려줌: plan, warnings, segments, kind, source_file, ..."""
    kind = kind_of(filename)
    if not data:
        raise ImportError_("빈 파일")
    dopt = DraftOptions(recenter=bool(opt.get("recenter", kind != "image")))
    if opt.get("min_area") is not None:
        dopt.min_area = float(opt["min_area"])
    if opt.get("snap_tol") is not None:
        dopt.snap_tol = float(opt["snap_tol"])
    src, created = keep_source(floorplan / "source", filename, data)
    out: dict[str, Any] = {"kind": kind, "source_file": f"floorplan/source/{src.name}"}
    try:
        res = _import(kind, src, dopt, opt, out)
    except ImportError_:
        if created:
            src.unlink(missing_ok=True)       # 방금 만든 것만 치움
        raise
    except Exception as e:                   # 파서 오류 -> 사용자 메시지
        if created:
            src.unlink(missing_ok=True)
        raise ImportError_(f"{kind.upper()} 를 못 읽음: {type(e).__name__}: {e}") from e
    res.model.source["file"] = src.name
    plan = res.model.to_json()
    if "image_align" in out:
        plan["source"]["image_align"] = out["image_align"]
    out.update({"plan": plan, "warnings": list(res.warnings), "segments": _seg_json(res.segments),
                "n_rooms": len(res.model.rooms), "bounds": list(res.model.bounds()) if res.model.rooms else None})
    if len(res.segments) > MAX_SEGMENTS:
        out["warnings"].append(f"선분 {len(res.segments)}개 중 {MAX_SEGMENTS}개만 보냄 (밑그림)")
    return out


def _import(kind: str, src: Path, dopt: DraftOptions, opt: dict, out: dict):
    from .. import space
    sp = opt.get("scale_points")
    if kind == "svg":
        ppm = _pos(opt.get("px_per_m"), "px_per_m")
        pts = None
        if sp:
            (x1, y1), (x2, y2), m = sp
            pts = ((float(x1), float(y1)), (float(x2), float(y2)), float(m))
        guess = ppm is None and pts is None
        if guess:
            ppm = SVG_GUESS_PPM            # 모름: 대충 잡고 영상으로 다시 맞춤 (source.scale = default)
        try:
            res = space.import_svg(src, dopt, px_per_m=ppm, scale_points=pts)
        except ValueError as e:
            raise ImportError_(str(e)) from e
        if guess:
            from ..space import plan_scale
            res.model.source["scale"] = {"source": "default", "basis": "svg_guess", "rel_sigma": plan_scale.DEFAULT_SIGMA}
            res.warnings.insert(0, "크기는 영상으로 자동으로 맞춥니다.")
        return res
    if kind == "dxf":
        scale = _pos(opt.get("scale_m"), "scale_m")
        if sp:
            (x1, y1), (x2, y2), m = sp
            d = math.dist((float(x1), float(y1)), (float(x2), float(y2)))
            if d <= 0 or float(m) <= 0:
                raise ImportError_("두 점 실측: 두 점이 같거나 거리가 0")
            scale = float(m) / d
        return space.import_dxf(src, dopt, scale=scale)
    # 사진. 실제 크기(size_m)·px_per_m 은 선택: 없으면 축척 자동 추정 (space/plan_scale.py)
    import cv2
    ppm = _pos(opt.get("px_per_m"), "px_per_m")
    corners, size_m = opt.get("corners"), opt.get("size_m")
    if corners is not None and len(corners) != 4:
        raise ImportError_("사진: 도면 네 모서리 점이 필요")
    if size_m is not None and corners is None:
        size_m = None                         # 네 점 없이 크기만 = 쓸 데 없음 (예전 GUI 기본값 [10, 10])
    if size_m is not None:
        if len(size_m) != 2:
            raise ImportError_("실제 크기는 (가로, 세로 m) 두 값")
        size_m = (_pos(float(size_m[0]), "가로"), _pos(float(size_m[1]), "세로"))
        if size_m[0] * (ppm or 50.0) * size_m[1] * (ppm or 50.0) > 40e6:
            raise ImportError_("보정 이미지가 너무 큼 (px_per_m 를 줄일 것)")
    auto = None
    if corners is None and opt.get("auto_corners"):
        auto = auto_corners(image_import_read(src))
        if auto is not None:
            corners = auto
            out["auto_corners"] = auto
    method = opt.get("method", "segment")
    if method not in ("segment", "binary"):
        raise ImportError_("method 는 segment 또는 binary")
    try:
        res = space.import_image(src, dopt, corners=corners, size_m=size_m, px_per_m=ppm, method=method)
        if auto is not None and not res.model.rooms:       # 자동 네 점이 틀렸으면 사진 전체로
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
        raise ImportError_("보정 이미지를 PNG 로 못 만듦")
    h = int(img.shape[0])
    # 보정 이미지 픽셀 -> 도면: x = (px - ox)/ppm, y = (oy - py)/ppm. image_import 는 왼쪽 아래가 (0, 0)
    out["image_align"] = {"px_per_m": ppm, "origin_px": [0.0, float(h)], "flip_y": True}
    out["image_size"] = [int(img.shape[1]), h]
    if opt.get("save_png"):
        png = src.parent.parent / "plan.png"
        moved = move_aside(png)
        png.write_bytes(buf.tobytes())
        out["plan_png"] = "floorplan/plan.png"
        out["moved_png"] = f"floorplan/{moved.name}" if moved else None
    else:
        out["rectified_png"] = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
    return res


# ---------- 사진 속 도면 네 모서리 자동 찾기 ----------
def image_import_read(src: Path):
    from ..space import image_import
    return image_import.read_image(src)


def _ang(p, q) -> float:
    d = q - p
    return math.degrees(math.atan2(d[1], d[0])) % 180


def _adiff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def auto_corners(img, min_frac: float = 0.10, max_par_deg: float = 10.0):
    """벽에 붙은 대피도를 비스듬히 찍은 사진 -> 도면 네 모서리 [[x, y]x4] (원본 픽셀) 또는 None.
    윤곽선 중 볼록 껍질이 사각형으로 줄어들고, 마주 보는 변이 거의 나란한(max_par_deg) 것 가운데 가장 큰 것.
    옆 게시물과 붙은 큰 윤곽은 변이 안 나란해서 빠짐. 실제 학생회관 대피도 사진에서 안쪽 도면 테두리를 찾음."""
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


# ---------- 마법봉: 보정 이미지·준비물 기억 (최근 4개) ----------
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
    """opt: source_file(floorplan/source/이름), corners, size_m, px_per_m, point [x, y] m(보정 도면 좌표), tol.
    돌려줌: {kind, conf, info, rooms:[{id 없음, box}], polygon(m)}. 방 id 는 GUI 가 붙임."""
    import cv2
    import numpy as np
    from ..space import image_import, plan_segment as ps
    name = safe_name(str(opt.get("source_file") or "").split("/")[-1])
    src = floorplan / "source" / name
    if not src.exists() or kind_of(name) != "image":
        raise ImportError_(f"사진 원본 없음: {name} (먼저 초안을 만들 것)")
    ppm = _pos(opt.get("px_per_m"), "px_per_m") or 50.0
    corners, size_m = opt.get("corners"), opt.get("size_m")
    if corners is not None and (len(corners) != 4 or size_m is None or len(size_m) != 2):
        raise ImportError_("사진: 네 모서리 점과 실제 크기(가로, 세로 m)가 필요")
    pt = opt.get("point")
    if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
        raise ImportError_("point [x, y] (m) 가 필요")
    tol = float(opt.get("tol", 18.0))
    k = _key(src, corners, size_m, ppm)
    if k in _CACHE:
        img, prep = _CACHE[k]
    else:
        img = image_import.read_image(src)
        if corners is not None:
            img, _ = image_import.rectify(img, corners, (float(size_m[0]), float(size_m[1])), ppm)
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
    """plan JSON -> SpaceModel.validate() 결과. 형식 오류면 그 하나만."""
    if not data.get("rooms"):
        return []
    try:
        m = SpaceModel.from_json({"version": schemas.VERSION, **data})
    except (schemas.SchemaError, KeyError, TypeError, ValueError) as e:
        return [{"level": "error", "kind": "schema", "message": str(e), "ids": []}]
    return [{"level": i.level, "kind": i.kind, "message": i.message, "ids": list(i.ids)} for i in m.validate()]
