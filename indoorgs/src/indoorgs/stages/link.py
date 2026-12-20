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
from .base import Stage, StageContext, StageResult, settings_diff, settings_record

START = "start.json"


def section_data(paths) -> Path:
    """Training input of a section (same coordinates as its splats): data_clean, else data."""
    return paths.data_clean if (paths.data_clean / "sparse" / "0").exists() else paths.data


def merge_layout(pr) -> dict:
    return schemas.read_json(pr.layout_json)


def plan_doors(pr, layout: dict) -> list[tuple[float, float]]:
    """plan.json door centres in building coordinates (merge's real-scale factor applied)."""
    return [d["xy"] for d in plan_door_records(pr, layout)]


def plan_door_records(pr, layout: dict) -> list[dict]:
    """[{id, xy (building), rooms}] from plan.json (empty without a plan)."""
    if not pr.has_space:
        return []
    try:
        plan = schemas.load_plan(pr.plan_json)
    except Exception:  # noqa: BLE001  (plan errors are reported by other stages)
        return []
    sc = layout.get("scale") or {}
    f = float(sc["factor"]) if sc.get("applied") else 1.0
    return [{"id": d.id, "xy": (f * float(d.center[0]), f * float(d.center[1])), "rooms": list(d.rooms)}
            for d in plan.doors]


def door_sides(pr, layout: dict, secs, min_frac: float = 0.2, log=lambda m: None) -> list[dict]:
    """Plan doors usable as link contacts: a door joins the sections whose cameras (start placement) are mostly in
    one of its rooms with those in the other. Doors whose rooms hold no section's cameras are dropped (final_v3: the
    plan rooms were not where the sections were, so every pair got the same corridor doors)."""
    recs = plan_door_records(pr, layout)
    if not recs:
        return []
    plan = schemas.load_plan(pr.plan_json)
    sc = layout.get("scale") or {}
    f = float(sc["factor"]) if sc.get("applied") else 1.0
    rooms = {r.id: r for r in plan.rooms}
    inside: dict[str, set[str]] = {}
    for s in secs:
        P = np.array([c for _, c in sfm_link.poses(s.load().model, s.start).values()]) / f
        for rid, r in rooms.items():
            k = sum(1 for x, y in P[:, :2] if r.contains(float(x), float(y)))
            if len(P) and k >= min_frac * len(P):
                inside.setdefault(rid, set()).add(s.name)
    out = []
    for d in recs:
        sides = [sorted(inside.get(r, ())) for r in d["rooms"]]
        sides = [x for x in sides if x]
        if len(sides) >= 2 and set(sides[0]) != set(sides[1]):
            out.append({"xy": d["xy"], "sides": sides[:2], "id": d["id"]})
    log(f"link: plan doors usable as contacts {len(out)}/{len(recs)} (sections in plan rooms: "
        f"{ {k: sorted(v) for k, v in inside.items()} })")
    return out


def opts_from(cfg) -> sfm_link.LinkOpts:
    lc = cfg.link
    return sfm_link.LinkOpts(ref=lc.ref, contact_m=lc.contact_m, door_radius=lc.door_radius, room_radius=lc.room_radius,
                             max_cross_a=lc.max_cross_a, max_cross_b=lc.max_cross_b, covis_k=lc.covis_k,
                             fixed_radius=lc.fixed_radius, max_image_size=lc.max_image_size, min_reg=lc.min_reg,
                             broad_fallback=lc.broad_fallback, ba_gpu=lc.ba_gpu, ba_backend=lc.ba_backend,
                             keep_work=lc.keep_work)


def warnings_for(rep: dict, lc) -> tuple[list[str], list[str]]:
    """(warnings, notes). Warnings fail the qa link gate; notes are only reported.
    A weak contact (few shared points; often cameras close through a wall) is a note while the section has another
    contact with >= min_tracks; a section without any is a warning."""
    out, notes = [], []
    for n, r in rep.get("sections", {}).items():
        v = r.get("vs_start") or {}
        shift = float(np.hypot(*v.get("dxy", [0, 0])))
        if r.get("weak_init"):
            out.append(f"{n}: link could not attach it (kept the start placement, check it)")
        if shift > lc.warn_shift_m or abs(v.get("yaw_deg", 0)) > lc.warn_yaw_deg or abs(v.get("scale", 1) - 1) > lc.warn_scale:
            out.append(f"{n}: link moved it {shift:.2f} m, yaw {v.get('yaw_deg', 0):+.1f} deg, scale x{v.get('scale', 1):.3f} "
                       "from the start placement (start was off, or a wrong attachment: check doors)")
    strong: dict[str, int] = {}
    for c in rep.get("contacts", []):
        t = c.get("tracks", 0)
        for s in (c["a"], c["b"]):
            strong[s] = max(strong.get(s, 0), t)
        if t < lc.min_tracks:
            notes.append(f"{c['a']}-{c['b']} at {c['xy']}: only {t} shared 3D points (weak contact)")
    for n, r in rep.get("sections", {}).items():
        if len(rep.get("sections", {})) <= 1 or strong.get(n, 0) >= lc.min_tracks:
            continue
        if n not in strong:     # review 12-20: no contact at all (placed apart, or by hand): nothing to measure
            notes.append(f"{n}: no contact with another section (its tie to the building is not measured)")
        else:
            out.append(f"{n}: no contact with >= {lc.min_tracks} shared 3D points (weak tie to the building)")
    return out, notes


def start_record(secs) -> dict:
    """start.json: what the link work in link/ was made from. Review 12-20: matrices alone missed a section registered
    again (same placement, other images) -> resumed on the old model's matches."""
    from .walls import model_identity
    return {"version": 2, "start": {s.name: np.asarray(s.start).round(8).tolist() for s in secs},
            "models": {s.name: model_identity(Path(s.data) / "sparse" / "0") for s in secs},
            "pinned": sorted(s.name for s in secs if getattr(s, "pinned", False))}


def same_start(old, new: dict) -> bool:
    """old start.json vs new record. An older start.json (only {section: matrix}) is compared on the matrices."""
    if not isinstance(old, dict):
        return False
    if old.get("version") != 2:
        return old == new["start"]
    return old == new


LINK_SKIP = ("enabled", "keep_work", "warn_shift_m", "warn_yaw_deg", "warn_scale", "ba_backend")   # not part of the result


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

    def stale_settings(self, ctx: StageContext) -> str | None:
        try:
            old = json.loads(ctx.project.link_json.read_text(encoding="utf-8")).get("settings")
        except (OSError, ValueError, AttributeError):
            return None
        return settings_diff(old, settings_record(ctx.project.cfg.link, "link", skip=LINK_SKIP))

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
            secs.append(sfm_link.SectionInput(s.name, d, np.array(e["matrix_4x4"], float),
                                              pinned=bool(e.get("pinned"))))
        start = start_record(secs)
        sp = pr.link / START
        if pr.link.exists():
            old = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
            if not same_start(old, start) or pr.link_json.exists():   # placement/models changed, or a finished result
                moved = move_aside(pr.link, "prev")
                ctx.log(f"link: start placement changed -> previous work {moved.name if moved else '-'}")
        pr.link.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(start), encoding="utf-8")
        doors = door_sides(pr, lay, secs, log=ctx.log) if cfg.link.plan_doors else []
        try:
            rep = sfm_link.link(secs, pr.link, cfg.tools.colmap, opts_from(cfg), doors=doors, log=ctx.log)
        except (RuntimeError, ValueError, OSError) as e:
            return StageResult(False, f"link failed: {e} (work kept in {pr.link}, rerun continues)")
        warn, notes = warnings_for(rep, cfg.link)
        rep["warnings"], rep["notes"] = warn, notes
        rep["settings"] = settings_record(cfg.link, "link", skip=LINK_SKIP)
        pr.link_json.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        for w in warn:
            ctx.log("warning: " + w)
        moves = ", ".join(f"{n} {r['vs_start']['yaw_deg']:+.2f} deg x{r['vs_start']['scale']:.3f}"
                          for n, r in rep["sections"].items() if not r["is_ref"])
        return StageResult(True, f"ref {rep['ref']}; vs start: {moves}; {len(warn)} warnings",
                           [pr.link_json, pr.link_model])
