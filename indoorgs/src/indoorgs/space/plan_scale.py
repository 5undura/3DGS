"""Automatic floor plan scale estimation (when real lengths are unknown) + reading the plan.json source.scale record.

Assumes the user does not know real dimensions. Door and corridor widths found in the plan image are fit to common
sizes for a rough px/m; the precise scale is fixed later from video (camera height, colmap/scale_cue.py) in merge.
Measured scale (two points, real size) is optional.

Estimation (rectified image px, on the plan sheet):
  Doors: plan_segment.find_doors 'half-brightness width' (door_widths_soft: less wall bleed in blurry images).
      Widths over 1.5x the median are treated as double doors and halved. Reference DOOR_M = 0.7 m (Korean interior
      doors are 900-1000 mm, but the door arc/leaf lines eat into the found gap, so a synthetic 1.0 m door measures
      0.6-0.8 m = value fit to the synthetic drawings. Real evacuation plans draw doors larger or smaller -> model
      uncertainty DOOR_SIGMA 30%)
  Corridors: short side of corridor boxes with long/short >= 3. Reference CORRIDOR_M = 2.2 m, uncertainty 60%
      (wrong for wide hall corridors: +40-100% on synthetic hall)
  Both combined by inverse-variance weighting in log space. If ppm differs from the initial guess, re-segment at that
  value (door-gap closing and min area depend on ppm), up to MAX_ITERS times.
  Initial guess: image width = GUESS_SPAN_M.

plan.json source.scale (CONTRACT section 4):
  {"source": "estimated" | "measured" | "default", "basis": "doors" | "corridors+doors" | ... , "px_per_m": estimate,
   "rel_sigma": 0.25, "range": [lo, hi] (real/estimated ratio ±2σ), "n_doors": k, "n_corridors": k}
  If missing (older plans, box/DXF/SVG), treated as measured = as before (no video scale correction).
  DXF: missing when $INSUNITS is explicit and plausible; {"source": "default", "basis": "dxf_unit_guess"} when the
  unit was guessed; {"source": "measured", "basis": "user"} when the user gave the scale.
"""
from __future__ import annotations

import math

import numpy as np

DOOR_M = 0.7                 # reference for the found 'door gap' (half-brightness width). Arc/leaf lines eat the
                             # gap ends: synthetic 1.0 m door -> 0.6-0.8 m
DOOR_SIGMA = 0.30
CORRIDOR_M = 2.2             # reference corridor inner width
CORRIDOR_SIGMA = 0.60          # weak, since wide hall corridors (5 m) are common: matters only with few doors
DEFAULT_SIGMA = 0.5          # when nothing is found (image-width guess)
MIN_SIGMA = 0.4              # lower bound on estimate uncertainty: the real test-building evacuation plan draws
                             # doors large, so the estimate comes out ~1.7-2.1x smaller than the distance labels
                             # (20m/25m arrows) (far worse than ±10-30% on synthetic) -> video cues mostly decide
GUESS_SPAN_M = 60.0          # initial guess: image width is this much (one floor of an evacuation plan)
MAX_ITERS = 4
CONVERGE = 0.06              # stop when ppm changes by less than this ratio
MIN_SEG_PPM = 18.0           # coarser images are upscaled before segmenting (thin lines break)
EST_MAX_PX = 1400            # estimation downsizes the long side to this (speed)


def door_widths_px(doors) -> np.ndarray:
    return np.array([float(d[2]) for d in doors], float)


def from_doors(widths_px) -> dict | None:
    w = np.asarray(widths_px, float)
    w = w[w > 0]
    if len(w) == 0:
        return None
    base = float(np.median(w))
    single = np.where(w > 1.5 * base, w / 2.0, w)       # double doors
    med = float(np.median(single))
    spread = 1.4826 * float(np.median(np.abs(single - med))) / med if len(single) > 2 else 0.25
    rs = math.sqrt(DOOR_SIGMA ** 2 + (spread ** 2) / max(len(single), 1))
    return {"ppm": med / DOOR_M, "rel_sigma": rs, "n": int(len(w))}


def corridor_widths_px(items) -> np.ndarray:
    out = []
    for it in items:
        if getattr(it, "kind", None) != "corridor":
            continue
        for c0, r0, c1, r1 in it.boxes:
            a, b = c1 - c0, r1 - r0
            if max(a, b) >= 3 * min(a, b):
                out.append(float(min(a, b)))
    return np.array(out, float)


def from_corridors(widths_px) -> dict | None:
    w = np.asarray(widths_px, float)
    if len(w) == 0:
        return None
    return {"ppm": float(np.median(w)) / CORRIDOR_M, "rel_sigma": CORRIDOR_SIGMA, "n": int(len(w))}


def combine(cues: dict[str, dict | None]) -> dict | None:
    """Inverse-variance weighting in log space. Returns {ppm, rel_sigma, basis, range, n_doors, n_corridors}."""
    ok = {k: v for k, v in cues.items() if v}
    if not ok:
        return None
    wsum = sum(1 / v["rel_sigma"] ** 2 for v in ok.values())
    lg = sum(math.log(v["ppm"]) / v["rel_sigma"] ** 2 for v in ok.values()) / wsum
    rs = 1 / math.sqrt(wsum)
    ppm = math.exp(lg)
    return {"ppm": ppm, "rel_sigma": rs, "basis": "+".join(sorted(ok)),
            "range": [ppm * math.exp(-2 * rs), ppm * math.exp(2 * rs)],
            "n_doors": (ok.get("doors") or {}).get("n", 0), "n_corridors": (ok.get("corridors") or {}).get("n", 0)}


def estimate_from_segment(seg: dict) -> dict | None:
    w = seg.get("door_widths_soft")
    w = np.asarray(w, float) if w is not None and len(w) == len(seg["doors"]) else door_widths_px(seg["doors"])
    return combine({"doors": from_doors(w),
                    "corridors": from_corridors(corridor_widths_px(seg["items"]))})


def estimate_ppm(img: np.ndarray, seg_opts=None, ppm0: float | None = None) -> tuple[float, dict]:
    """Image (top-down) -> (ppm, record). Record = combine result + iters. Source "default" if nothing found.
    The image is downsized to EST_MAX_PX on the long side (speed) or upscaled up to 2x; the returned ppm is for the
    original image."""
    import cv2
    from . import plan_segment as ps
    f = min(2.0, EST_MAX_PX / max(img.shape[:2]))        # small images upscaled up to 2x (1px thin lines break)
    small = img if abs(f - 1) < 0.05 else cv2.resize(img, None, fx=f, fy=f,
                                                      interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    W = img.shape[1]
    ppm = float(ppm0 or W / GUESS_SPAN_M) * f
    hist, outs = [], []
    est = None
    for _ in range(MAX_ITERS):
        seg = ps.segment(small, ppm, seg_opts)
        e = estimate_from_segment(seg)
        hist.append({"ppm_in": round(ppm / f, 3), "ppm_out": round(e["ppm"] / f, 3) if e else None,
                     "n_doors": len(seg["doors"]), "n_items": len(seg["items"])})
        if e is None:
            break
        est = e
        outs.append(e["ppm"])
        if abs(math.log(e["ppm"] / ppm)) < CONVERGE:
            ppm = e["ppm"]
            break
        # from the second pass on, use the geometric mean of the last two results (prevents oscillation)
        ppm = e["ppm"] if len(outs) < 2 else math.sqrt(outs[-1] * outs[-2])
    ppm /= f
    if est is None:
        ppm = float(ppm0 or W / GUESS_SPAN_M)
        rec = {"source": "default", "basis": "image_width", "px_per_m": ppm, "rel_sigma": DEFAULT_SIGMA,
               "range": [math.exp(-2 * DEFAULT_SIGMA), math.exp(2 * DEFAULT_SIGMA)],
               "n_doors": 0, "n_corridors": 0}
    else:
        rs = max(est["rel_sigma"], MIN_SIGMA)
        rec = {"source": "estimated", "basis": est["basis"], "px_per_m": ppm, "rel_sigma": rs,
               "range": [math.exp(-2 * rs), math.exp(2 * rs)],
               "n_doors": est["n_doors"], "n_corridors": est["n_corridors"]}
    rec["iters"] = hist
    return ppm, rec


def round_rec(rec: dict) -> dict:
    out = {}
    for k, v in rec.items():
        if isinstance(v, float):
            out[k] = round(v, 4)
        elif isinstance(v, list) and v and isinstance(v[0], float):
            out[k] = [round(x, 4) for x in v]
        else:
            out[k] = v
    return out


# ---------------- reading the plan.json record ----------------
def plan_scale_info(source: dict | None) -> dict:
    """plan.source -> {"source": "measured"|"estimated"|"default", "rel_sigma"}. Measured if no record (as before)."""
    sc = (source or {}).get("scale") or {}
    s = sc.get("source", "measured")
    if s not in ("measured", "estimated", "default"):
        s = "measured"
    rs = sc.get("rel_sigma")
    if not isinstance(rs, (int, float)) or rs <= 0:
        rs = {"measured": 0.02, "estimated": DOOR_SIGMA, "default": DEFAULT_SIGMA}[s]
    return {"source": s, "rel_sigma": float(rs), "basis": sc.get("basis")}


# wall search (m) around plan walls by plan trust (walls.search None)
SEARCH_EXACT = 0.30
SEARCH_WEAK = 1.0


def plan_trust(source: dict | None) -> str:
    """'exact' only for a 1:1 CAD drawing (dxf import) with a known unit (explicit plausible $INSUNITS or a scale the
    user gave). A DXF whose unit was guessed (source.scale.source "default") is 'weak' like everything else (plan
    photo, clicked boxes, svg: drawn by hand or not to scale): rough position and room adjacency only; walls and sizes
    come from the data. Older dxf plan.json files have no scale record and stay 'exact'."""
    src = source or {}
    if src.get("kind") != "dxf":
        return "weak"
    return "exact" if plan_scale_info(src)["source"] == "measured" else "weak"


def is_estimated(source: dict | None) -> bool:
    return plan_scale_info(source)["source"] != "measured"


def human_message(rec: dict) -> str:
    """Plain wording for the GUI default view (no terms like scale or px)."""
    if rec.get("source") == "measured":
        return "Size matched to the length you entered."
    if rec.get("source") == "default":
        return "Size will be matched automatically from the video. (No doors found in the image; rough size for now)"
    return "Size is matched automatically. (Rough size from door sizes in the image, refined from the video)"
