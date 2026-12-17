"""Final scale from tape-measured lengths + cross-section scale consistency check (12-04 N5,
docs/REVIEW_LINGBOT_FABLE.md 2-3).

scale.known_length (project.yaml, optional. Without it, merge works as before = camera-height cue / floor-plan
estimate):
  - {kind: corridor_width, value_m: 2.41, section: corridor1 (optional), where: [x, y] (optional, floor-plan coords)}
      corridor width = distance between the two facing fitted walls around where (without where: median camera-center
      spot of that section).
  - {kind: ceiling_height, value_m: 2.65, section?, where?}
      ceiling height = distance between the fitted floor and ceiling planes (those covering where, else covering the
      camera median spot).
  - {kind: door_height, value_m: 2.05, model_m: 1.93, building_factor: 1.0}
      No way to measure from the reconstruction automatically; requires model_m (length measured in building.ply with a
      viewer).
  - {kind: points, value_m: 5.0, where: [[x1, y1, z1], [x2, y2, z2]], building_factor: 1.0}
      distance between two points picked in building.ply (2 or 3 components).
  model_m and points are in building.ply coords = with that run's scale.factor applied -> divided by building_factor
  (that run's merged/layout.json scale.factor, 1 if no scale correction) to get the 'pre-correction' length. If missing,
  current layout.json value is used and logged (warning). Any kind given model_m uses that value instead of auto
  measurement.

Scale: per entry k_i = pre-correction reconstructed length / measured (floor-plan coords / real). k = exp(mean log k_i),
factor = 1/k. Tape measurements take priority over the camera-height cue and floor-plan estimate (applied regardless of
scale.auto or floor-plan source). Residual per entry is logged.

Consistency check (always, independent of tape): in the final layout, measure ceiling height (floor-ceiling planes) per
section and corridor width (only sections whose facing walls are 2.5+ times as long as they are apart); warn if max / min
- 1 > tol (2%) (sections differ in scale = seam / cue problem). Planes are walls/planes.json fitted planes (source fit,
  fit_scaled; infer taken from floor-plan dimensions is floor-plan size, not used) times the section layout matrix.
"""
from __future__ import annotations

import math

import numpy as np

KINDS = ("corridor_width", "ceiling_height", "door_height", "points")
MEASURE_SOURCES = ("fit", "fit_scaled")
PARALLEL_COS = math.cos(math.radians(8.0))
MIN_GAP, MAX_GAP = 0.5, 12.0
CONSISTENCY_TOL = 0.02


def validate(entries, section_names) -> list[str]:
    """Validate config -> list of error strings (empty = OK)."""
    errs = []
    if entries is None:
        return errs
    if not isinstance(entries, list):
        return [f"scale.known_length = {entries!r}: must be a list"]
    for i, e in enumerate(entries):
        w = f"scale.known_length[{i}]"
        if not isinstance(e, dict):
            errs.append(f"{w}: must be a {{kind, value_m, ...}} table")
            continue
        unknown = set(e) - {"kind", "value_m", "section", "where", "model_m", "building_factor", "note"}
        if unknown:
            errs.append(f"{w}: unknown keys {sorted(unknown)}")
        if e.get("kind") not in KINDS:
            errs.append(f"{w}.kind = {e.get('kind')!r}: must be one of {list(KINDS)}")
        v = e.get("value_m")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            errs.append(f"{w}.value_m = {v!r}: must be > 0 (m)")
        for k in ("model_m", "building_factor"):
            x = e.get(k)
            if x is not None and (isinstance(x, bool) or not isinstance(x, (int, float)) or not x > 0):
                errs.append(f"{w}.{k} = {x!r}: must be > 0")
        s = e.get("section")
        if s is not None and s not in section_names:
            errs.append(f"{w}.section = {s!r}: unknown section")
        wh = e.get("where")
        if e.get("kind") == "points":
            if not (isinstance(wh, list) and len(wh) == 2 and all(_pt_ok(p) for p in wh)) and e.get("model_m") is None:
                errs.append(f"{w}: points needs where: [[x1, y1(, z1)], [x2, y2(, z2)]] or model_m")
        elif wh is not None and not (_pt_ok(wh) and len(wh) == 2):
            errs.append(f"{w}.where = {wh!r}: floor-plan coords [x, y]")
        if e.get("kind") == "door_height" and e.get("model_m") is None:
            errs.append(f"{w}: door_height not auto-measurable; model_m required (length measured in building.ply)")
    return errs


def _pt_ok(p) -> bool:
    return (isinstance(p, (list, tuple)) and len(p) in (2, 3)
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p))


# ---------------- measuring from planes ----------------
def corridor_width(planes, xy, z: float | None = None) -> dict | None:
    """Narrowest pair of facing walls around xy (normals opposite within 8°, xy on the room side of both, horizontal
    extent covers xy). Returns {"value", "ids"} or None."""
    walls = [p for p in planes if p.kind == "wall"]
    if len(walls) < 2:
        return None
    zz = float(np.median([p.origin[2] + 0.5 * p.size[1] * p.V[2] for p in walls])) if z is None else float(z)
    P = np.array([xy[0], xy[1], zz], float)
    best = None
    for i, a in enumerate(walls):
        sa = float(a.signed_dist(P[None])[0])
        if sa <= 0 or not _covers_u(a, P):
            continue
        for b in walls[i + 1:]:
            if float(a.n @ b.n) > -PARALLEL_COS:
                continue
            sb = float(b.signed_dist(P[None])[0])
            if sb <= 0 or not _covers_u(b, P):
                continue
            gap = sa + sb
            if MIN_GAP <= gap <= MAX_GAP and (best is None or gap < best["value"]):
                best = {"value": gap, "ids": [a.id, b.id]}
    return best


def _covers_u(p, P, margin: float = 0.3) -> bool:
    u = float(p.uv((P - p.signed_dist(P[None])[0] * p.n)[None])[0, 0])
    return -margin <= u <= p.size[0] + margin


def ceiling_height(planes, xy) -> dict | None:
    """Distance between floor and ceiling planes covering xy (normals opposite within 8°). If none covers it, the
    nearest pair. {"value", "ids"} or None."""
    fl = [p for p in planes if p.kind == "floor"]
    ce = [p for p in planes if p.kind == "ceiling"]
    if not fl or not ce:
        return None

    def pick(cands):
        best = None
        for p in cands:
            Q = np.array([xy[0], xy[1], float(p.origin[2])])
            Q = Q - p.signed_dist(Q[None])[0] * p.n
            inside = bool(p.contains_uv(p.uv(Q[None]), 0.0)[0])
            uv = p.uv(Q[None])[0]
            d = 0.0 if inside else float(np.hypot(max(0, -uv[0], uv[0] - p.size[0]), max(0, -uv[1], uv[1] - p.size[1])))
            if best is None or d < best[0]:
                best = (d, p)
        return best[1]
    f, c = pick(fl), pick(ce)
    if float(f.n @ c.n) > -PARALLEL_COS:
        return None
    Q = np.array([xy[0], xy[1], float(f.origin[2])])
    gap = float(f.signed_dist(Q[None])[0] + c.signed_dist(Q[None])[0])
    if not (MIN_GAP <= gap <= MAX_GAP):
        return None
    return {"value": gap, "ids": [f.id, c.id]}


def measure(entry: dict, sec_planes: dict, sec_ref: dict, current_factor: float) -> dict:
    """Measure one entry in 'pre-correction' reconstruction coords. sec_planes {section: [planes (pre-correction
    building coords)]}, sec_ref {section: (x, y) camera median}. Returns a copy of entry + {"model_m", "how", "k"} or
    {"error"}."""
    out = {k: v for k, v in entry.items()}
    kind = entry["kind"]
    if entry.get("model_m") is not None or kind == "points":
        bf = entry.get("building_factor")
        if bf is None:
            bf = current_factor
            out["building_factor_used"] = round(float(bf), 6)
            out["warn"] = ("no building_factor; using current layout.json scale.factor "
                           "(valid only if building.ply was measured with it)")
        if entry.get("model_m") is not None:
            L = float(entry["model_m"])
            out["how"] = "model_m (viewer)"
        else:
            a, b = (np.asarray(p, float) for p in entry["where"])
            n = min(len(a), len(b))
            L = float(np.linalg.norm(a[:n] - b[:n]))
            out["how"] = "two points"
        out["model_m"] = round(L / float(bf), 5)
    else:
        secs = [entry["section"]] if entry.get("section") else list(sec_planes)
        vals = []
        for s in secs:
            pl = sec_planes.get(s) or []
            xy = entry.get("where") or sec_ref.get(s)
            if not pl or xy is None:
                continue
            r = corridor_width(pl, xy) if kind == "corridor_width" else ceiling_height(pl, xy)
            if r:
                vals.append((s, r))
        if not vals:
            out["error"] = ("not measurable from fitted planes (no wall pair / floor-ceiling pair around that spot; "
                            "check walls/planes.json or use model_m)")
            return out
        if entry.get("where") is not None:
            s, r = min(vals, key=lambda x: x[1]["value"]) if kind == "corridor_width" else vals[0]
            out.update(model_m=round(r["value"], 5), how=f"{s}: {' / '.join(r['ids'])}")
        else:
            v = float(np.median([r["value"] for _, r in vals]))
            out.update(model_m=round(v, 5), how="; ".join(f"{s}: {r['value']:.3f} ({' / '.join(r['ids'])})"
                                                          for s, r in vals))
    out["k"] = round(out["model_m"] / float(entry["value_m"]), 6)
    return out


def combine(items: list[dict]) -> dict | None:
    """Measured entries -> {"k", "factor", "residuals", "max_resid_pct", "message"}. None if no usable entries."""
    ok = [it for it in items if it.get("k")]
    if not ok:
        return None
    k = math.exp(float(np.mean([math.log(it["k"]) for it in ok])))
    f = 1.0 / k
    worst = 0.0
    for it in ok:
        pred = it["model_m"] * f
        it["after_m"] = round(pred, 4)
        it["resid_m"] = round(pred - it["value_m"], 4)
        it["resid_pct"] = round(100.0 * (pred / it["value_m"] - 1), 2)
        worst = max(worst, abs(it["resid_pct"]))
    msg = (f"scale from {len(ok)} tape measurement(s): x{f:.4f}"
           + (f" (max residual between entries {worst:.1f}%)" if len(ok) > 1 else ""))
    return {"k": round(k, 6), "factor": round(f, 6), "used": len(ok), "max_resid_pct": round(worst, 2), "message": msg}


# ---------------- cross-section consistency check ----------------
CORRIDOR_ASPECT = 2.5     # a pair of facing walls at least this many widths long = corridor


def is_corridor(name: str, planes=None, xy=None) -> bool:
    """Corridor by shape (P14-8: other people's section names say nothing): the facing wall pair around xy is at least
    CORRIDOR_ASPECT times as long as it is apart. Without planes, by name ("corr", "hall", "복도")."""
    if planes is not None and xy is not None:
        r = corridor_width(planes, xy)
        if r is None:
            return False
        by_id = {p.id: p for p in planes}
        return min(float(by_id[i].size[0]) for i in r["ids"]) >= CORRIDOR_ASPECT * r["value"]
    n = name.lower()
    return "corr" in n or "복도" in name or n.startswith("hall")  # "복도" = Korean "corridor" in section names (data, keep)


def consistency(sec_planes: dict, sec_ref: dict, tol: float = CONSISTENCY_TOL) -> dict:
    """Ceiling height and corridor width per section from final-layout planes -> {"ceiling_height": {section: m},
    "corridor_width": {section: m}, "spread_pct": {..}, "warn": text or None}. Compares only values measured in
    2+ sections."""
    ch, cw = {}, {}
    for s, pl in sec_planes.items():
        xy = sec_ref.get(s)
        if not pl or xy is None:
            continue
        r = ceiling_height(pl, xy)
        if r:
            ch[s] = round(r["value"], 4)
        if is_corridor(s, pl, xy):
            r = corridor_width(pl, xy)
            if r:
                cw[s] = round(r["value"], 4)
    out = {"ceiling_height": ch, "corridor_width": cw, "spread_pct": {}, "tol_pct": round(100 * tol, 2), "warn": None}
    warns = []
    for name, label, d in (("ceiling_height", "ceiling height", ch), ("corridor_width", "corridor width", cw)):
        if len(d) < 2:
            continue
        sp = max(d.values()) / min(d.values()) - 1
        out["spread_pct"][name] = round(100 * sp, 2)
        if sp > tol:
            warns.append(f"{label} differs {100 * sp:.1f}% across sections ("
                         + ", ".join(f"{s} {v:.2f} m" for s, v in d.items())
                         + f"; tol {100 * tol:.0f}%): section scales may differ (check seam alignment / scale cues)")
    if warns:
        out["warn"] = " / ".join(warns)
    elif out["spread_pct"]:
        out["message"] = "across sections: " + ", ".join(
            f"{'ceiling height' if k == 'ceiling_height' else 'corridor width'} diff {v:.1f}%"
            for k, v in out["spread_pct"].items())
    return out
