"""link (project scope, after merge): SfM-level link of all sections + whole-building bundle adjustment.

Start placement = merged/layout.json (merge's result: plan, room hint, seams, manual offsets...). The link refines
it from image matches where sections meet (colmap/sfm_link.py) and writes:
  link/link.json             per section matrix_4x4 (section -> building), vs_start, fit, contacts with track counts
  link/building/sparse/0     one COLMAP model with every image named <section>__<image>, building coordinates
The work folder link/ keeps every step (resumable). If merge's placement changes, the old folder is moved to
link_prev_<time> and the link starts over.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import schemas
from ..colmap import sfm_link
from ..colmap.runner import move_aside
from .base import Stage, StageContext, StageResult

START = "start.json"


def section_data(paths) -> Path:
    """Training input of a section (same coordinates as its splats): data_clean, else data."""
    return paths.data_clean if (paths.data_clean / "sparse" / "0").exists() else paths.data


def merge_layout(pr) -> dict:
    return schemas.read_json(pr.layout_json)


def plan_doors(pr, layout: dict) -> list[tuple[float, float]]:
    """plan.json door centres in building coordinates (merge's real-scale factor applied)."""
    if not pr.has_space:
        return []
    try:
        plan = schemas.load_plan(pr.plan_json)
    except Exception:  # noqa: BLE001  (plan errors are reported by other stages)
        return []
    sc = layout.get("scale") or {}
    f = float(sc["factor"]) if sc.get("applied") else 1.0
    return [(f * float(d.center[0]), f * float(d.center[1])) for d in plan.doors]


def opts_from(cfg) -> sfm_link.LinkOpts:
    lc = cfg.link
    return sfm_link.LinkOpts(ref=lc.ref, contact_m=lc.contact_m, door_radius=lc.door_radius, room_radius=lc.room_radius,
                             max_cross_a=lc.max_cross_a, max_cross_b=lc.max_cross_b, covis_k=lc.covis_k,
                             fixed_radius=lc.fixed_radius, max_image_size=lc.max_image_size, min_reg=lc.min_reg,
                             broad_fallback=lc.broad_fallback, ba_gpu=lc.ba_gpu)


def warnings_for(rep: dict, lc) -> list[str]:
    out = []
    for n, r in rep.get("sections", {}).items():
        v = r.get("vs_start") or {}
        shift = float(np.hypot(*v.get("dxy", [0, 0])))
        if r.get("weak_init"):
            out.append(f"{n}: link could not attach it (kept the start placement, check it)")
        if shift > lc.warn_shift_m or abs(v.get("yaw_deg", 0)) > lc.warn_yaw_deg or abs(v.get("scale", 1) - 1) > lc.warn_scale:
            out.append(f"{n}: link moved it {shift:.2f} m, yaw {v.get('yaw_deg', 0):+.1f} deg, scale x{v.get('scale', 1):.3f} "
                       "from the start placement (start was off, or a wrong attachment: check doors)")
    for c in rep.get("contacts", []):
        if c.get("tracks", 0) < 50:
            out.append(f"{c['a']}-{c['b']} at {c['xy']}: only {c.get('tracks', 0)} shared 3D points (weak tie)")
    return out


class Link(Stage):
    name = "link"
    scope = "project"
    uses_gpu = True          # features and matching on the GPU

    def applies(self, ctx: StageContext) -> bool:
        cfg = ctx.project.cfg
        return bool(cfg.link.enabled) and len(cfg.sections) > 1

    def outputs(self, ctx: StageContext) -> list[Path]:
        pr = ctx.project
        return [pr.link_json, pr.link_model / "images.bin"]

    def is_done(self, ctx: StageContext) -> bool:
        pr = ctx.project
        if not super().is_done(ctx) or not pr.layout_json.exists():
            return False
        return pr.link_json.stat().st_mtime >= pr.layout_json.stat().st_mtime

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.link]

    def run(self, ctx: StageContext) -> StageResult:
        pr, cfg = ctx.project, ctx.project.cfg
        if not cfg.tools.colmap:
            return StageResult(False, "COLMAP not found (project.yaml tools.colmap)")
        if not pr.layout_json.exists():
            return StageResult(False, "no merged/layout.json (run merge first: it gives the start placement)")
        lay = merge_layout(pr)
        secs = []
        for s, p in pr.sections():
            e = lay.get("sections", {}).get(s.name)
            if e is None:
                return StageResult(False, f"{s.name}: not in merged/layout.json")
            d = section_data(p)
            if not (d / "sparse" / "0").exists():
                return StageResult(False, f"{s.name}: no registration ({d}/sparse/0)")
            secs.append(sfm_link.SectionInput(s.name, d, np.array(e["matrix_4x4"], float)))
        start = {s.name: s.start.round(8).tolist() for s in secs}
        sp = pr.link / START
        if pr.link.exists():
            old = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
            if old != start or pr.link_json.exists():       # placement changed, or a finished (stale) result
                moved = move_aside(pr.link, "prev")
                ctx.log(f"link: start placement changed -> previous work {moved.name if moved else '-'}")
        pr.link.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(start), encoding="utf-8")
        doors = plan_doors(pr, lay) if cfg.link.plan_doors else []
        try:
            rep = sfm_link.link(secs, pr.link, cfg.tools.colmap, opts_from(cfg), doors=doors, log=ctx.log)
        except (RuntimeError, ValueError, OSError) as e:
            return StageResult(False, f"link failed: {e} (work kept in {pr.link}, rerun continues)")
        warn = warnings_for(rep, cfg.link)
        rep["warnings"] = warn
        pr.link_json.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        for w in warn:
            ctx.log("warning: " + w)
        moves = ", ".join(f"{n} {r['vs_start']['yaw_deg']:+.2f} deg x{r['vs_start']['scale']:.3f}"
                          for n, r in rep["sections"].items() if not r["is_ref"])
        return StageResult(True, f"ref {rep['ref']}; vs start: {moves}; {len(warn)} warnings",
                           [pr.link_json, pr.link_model])
