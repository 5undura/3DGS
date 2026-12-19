"""4½. Snap to walls (after train, before fill). train/<run>/splat.ply + walls/planes.json ->
train/<run>/splat_walls.ply, walls.json

- remove floaters behind walls (outside door holes), below the floor and above the ceiling
- move splats within band of a plane onto it and flatten them along the normal (walls/snap.py)
- original splat.ply untouched. fill/merge use splat_walls.ply if present (stages/fill.py train_ply)
- only fitted planes (planes.json fit source "fit"). Floor/ceiling are rechecked against the splat density peak
  (walls/snap.py). If over half the opaque splats are outside the plan rooms, the PLY is treated as not in plan coords
  and skipped (walls.json skipped).
- never pick stale results: best_ply checks settings (walls.snap/repair, config.cleanup_on) and mtimes
  (repaired >= its input, clean >= its input, walls >= splat.ply; input names are also checked against
  clean.json/repair.json "input")

Cleanup ("cleanup"): after snap, before repair. splat_walls.ply (if valid) or splat.ply -> splat_clean.ply, clean.json,
removed_clean.ply (removed splats only, for manual inspection). Runs on non-plan-coords sections too (walls/cleanup.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import schemas
from ..walls import planes as wp
from .base import Stage, StageContext, StageResult
from .walls import STALE_MSG, walls_apply

SNAP_PLY = "splat_walls.ply"
SNAP_JSON = "walls.json"
REPAIR_PLY = "splat_repaired.ply"
REPAIR_JSON = "repair.json"
CLEAN_PLY = "splat_clean.ply"
CLEAN_JSON = "clean.json"
REMOVED_PLY = "removed_clean.ply"


def latest_run(ctx: StageContext) -> Path:
    t = ctx.project.cfg.train
    return ctx.paths.latest_train_run(t.trainer, t.preset)


def walls_ply_flags(project, paths) -> tuple[bool, bool]:
    """(may use splat_walls.ply, may use splat_repaired.ply) - by current settings/coords.
    If a setting is turned off or the section is no longer in plan coords, previously built files are not used."""
    from .diagnose import paths_in_plan_coords
    wc = project.cfg.walls
    snap_on = bool(wc.enabled and wc.snap and project.has_space and paths_in_plan_coords(paths))
    return snap_on, snap_on and bool(wc.repair)


def chain_flags(project, paths) -> tuple[bool, bool, bool]:
    """Whether (snap, repair, cleanup) results may be used - by current settings/coords. Used as best_ply(run,
    *chain_flags(..))."""
    snap_on, rep_on = walls_ply_flags(project, paths)
    from ..config import cleanup_on
    return snap_on, rep_on, cleanup_on(project.cfg)


def train_ply(ctx: StageContext) -> Path:
    """Training result for fill/merge: repaired > cleaned > wall-snapped > splat.ply (only if enabled and newer than
    its input)."""
    return best_ply(latest_run(ctx), *chain_flags(ctx.project, ctx.paths))


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else -1.0


def _made_from(out: Path, js: Path, src: Path) -> bool:
    """out exists, is newer than src, and if js records an input name ("input") it matches src (input changes after
    settings change)."""
    if not out.exists() or _mtime(out) < _mtime(src):
        return False
    if js.exists():
        try:
            name = schemas.read_json(js).get("input")
        except Exception:  # noqa: BLE001
            name = None
        if name and name != src.name:
            return False
    return True


def best_ply(run: Path, use_snap: bool = True, use_repair: bool = True, use_clean: bool = True) -> Path:
    """splat_repaired.ply > splat_clean.ply > splat_walls.ply > splat.ply. Each only if enabled and newer than its
    direct input (reversed mtimes - an earlier stage rerun without the later one - mean a stale result, not used).
    Inputs: walls <- splat.ply, clean <- (valid walls, else splat.ply), repaired <- (valid clean, else walls; needs
    snap)."""
    cur = run / "splat.ply"
    walls = run / SNAP_PLY
    walls_ok = use_snap and walls.exists() and _mtime(walls) >= _mtime(cur)
    if walls_ok:
        cur = walls
    if use_clean and _made_from(run / CLEAN_PLY, run / CLEAN_JSON, cur):
        cur = run / CLEAN_PLY
    if walls_ok and use_repair and _made_from(run / REPAIR_PLY, run / REPAIR_JSON, cur):
        cur = run / REPAIR_PLY
    return cur


def cleanup_input(ctx: StageContext) -> Path:
    """cleanup input: valid splat_walls.ply, else splat.ply."""
    return best_ply(latest_run(ctx), walls_ply_flags(ctx.project, ctx.paths)[0], False, False)


def repair_input(ctx: StageContext) -> Path:
    """repair input: valid splat_clean.ply (built from walls), else splat_walls.ply."""
    run = latest_run(ctx)
    snap_on, _, clean_on = chain_flags(ctx.project, ctx.paths)
    cur = best_ply(run, snap_on, False, clean_on)
    return cur if cur.name == CLEAN_PLY and _made_from(cur, run / CLEAN_JSON, run / SNAP_PLY) else run / SNAP_PLY


def load_planes(paths) -> tuple[list, dict, dict]:
    """walls/planes.json -> (plane list, fit info {id: fit entry}, raw dict)."""
    d = schemas.read_json(paths.planes_json)
    planes = [wp.plane_from_json(q) for q in d["planes"]]
    fit = {f["id"]: f for f in d.get("fit", [])}
    return planes, fit, d


# "infer" = plane moved from a fitted parallel plane via walls.trust_plan_dims (only when the user trusts plan
# dimensions)
TRUSTED_SOURCES = ("fit", "infer")


def fitted_planes(planes: list, fit: dict) -> list:
    """Only planes fitted to registration points (fit source == "fit", or "infer" from walls.trust_plan_dims).
    Plan-only planes (source "plan", too few points, etc.) have unknown real positions, so they are not used for
    behind-wall removal, snapping, repair or seeding (11-28 review: plan ceiling 2.6 m / real 2.8 m -> real ceiling
    100% deleted, a second wall in front of a real wall tilted 1.5 deg). Planes without fit info are not used either."""
    return [p for p in planes if fit.get(p.id, {}).get("source") in TRUSTED_SOURCES]


class Snap(Stage):
    name = "snap"
    invalidate_when_skipped = True

    def applies(self, ctx: StageContext) -> bool:
        return walls_apply(ctx) and ctx.project.cfg.walls.snap

    def outputs(self, ctx: StageContext) -> list[Path]:
        run = latest_run(ctx)
        return [run / SNAP_PLY, run / SNAP_JSON]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        run = latest_run(ctx)
        return [run / SNAP_PLY, run / SNAP_JSON, run / CLEAN_PLY, run / CLEAN_JSON, run / REMOVED_PLY,
                run / REPAIR_PLY, run / REPAIR_JSON]

    def is_done(self, ctx: StageContext) -> bool:
        """Output exists and is newer than the inputs (splat.ply, planes.json). A skip record (walls.json skipped)
        newer than the inputs also counts as done."""
        run = latest_run(ctx)
        inputs = max(_mtime(run / "splat.ply"), _mtime(ctx.paths.planes_json))
        js = run / SNAP_JSON
        if js.exists() and not (run / SNAP_PLY).exists():
            try:
                skipped = bool(schemas.read_json(js).get("skipped"))
            except Exception:  # noqa: BLE001
                skipped = False
            return skipped and _mtime(js) >= inputs
        return super().is_done(ctx) and _mtime(run / SNAP_PLY) >= inputs

    def run(self, ctx: StageContext) -> StageResult:
        from ..walls import snap

        p, wc = ctx.paths, ctx.project.cfg.walls
        run = latest_run(ctx)
        src = run / "splat.ply"
        if not src.exists():
            return StageResult(False, f"{src} missing (run train first)")
        if not p.planes_json.exists():
            return StageResult(False, "walls/planes.json missing (run walls first)")
        planes, fit, raw = load_planes(p)
        if _planes_stale(ctx, raw):
            return StageResult(False, STALE_MSG)
        used = fitted_planes(planes, fit)
        unfit = [q.id for q in planes if q not in used]
        if unfit:
            ctx.log(f"skipping {len(unfit)} unfitted planes (plan only, real position unknown): {', '.join(unfit)}")
        from ..colmap.scale_cue import plan_for_section
        plan, k = plan_for_section(schemas.load_plan(ctx.project.plan_json), p.colmap)
        u = float(k) if k else 1.0             # plan units per metre (scale cue applied): metre thresholds x u
        if k:
            ctx.log(f"plan coords = {k:.3f} x metres: snap band / behind-wall margin scaled")
        out = run / SNAP_PLY
        # don't leave stale results (fill would pick them)
        for old in (out, run / CLEAN_PLY, run / REMOVED_PLY, run / REPAIR_PLY):
            if old.exists():
                from ..colmap.runner import move_aside
                ctx.log(f"stale {old.name} moved to {move_aside(old, 'prev').name}")
        extra = {"margin": 0.15 * u} if k else {}
        info = snap.snap_file(src, out, used, plan, band=wc.band * u, color_tol=wc.color_tol,
                              remove_behind=wc.remove_behind, flatten=wc.flatten, **extra)
        info["unfitted_planes"] = unfit
        for w in info.get("warnings", []):
            ctx.log(w)
        schemas.write_json(run / SNAP_JSON, {"version": schemas.VERSION, **_jsonable(info)})
        if info.get("skipped"):
            return StageResult(True, f"skipped: {info['skipped']}", [run / SNAP_JSON], skipped=True)
        fb, fa = info.get("flatness_before", {}), info.get("flatness_after", {})
        # thick_m = distance to plane + thickness along normal (rms_m is trivially 0 after snapping, so thickness is
        # checked too)
        msg = (f"wall flatness (RMS incl. thickness) {fb.get('thick_m', float('nan')) * 100:.1f} -> "
               f"{fa.get('thick_m', float('nan')) * 100:.1f}cm, "
               f"snapped {info.get('n_moved', 0):,}, removed {info.get('n_removed', 0):,}, "
               f"planes {len(used)}/{len(planes)}")
        return StageResult(True, msg, self.outputs(ctx))


class Repair(Stage):
    """4¾. Plane repair (after snap/cleanup). splat_clean.ply (if valid) or splat_walls.ply -> splat_repaired.ply,
    repair.json

    Splits planes into cells, measures opaque coverage, and fills under-covered cells (see-through or empty) by
    copying intact nearby splats whole (splat-repair Fast Fill rim method adapted to plan planes, indoorgs/NOTICE).
    Only cells the training cameras could see are filled."""
    name = "repair"
    invalidate_when_skipped = True

    def applies(self, ctx: StageContext) -> bool:
        wc = ctx.project.cfg.walls
        return walls_apply(ctx) and wc.snap and wc.repair

    def outputs(self, ctx: StageContext) -> list[Path]:
        run = latest_run(ctx)
        return [run / REPAIR_PLY, run / REPAIR_JSON]

    def is_done(self, ctx: StageContext) -> bool:
        run = latest_run(ctx)
        if _snap_skipped(run):
            return True                               # snap skipped -> nothing to repair
        return super().is_done(ctx) and _made_from(run / REPAIR_PLY, run / REPAIR_JSON, repair_input(ctx))

    def run(self, ctx: StageContext) -> StageResult:
        import numpy as np
        from ..colmap import model as cmodel
        from ..walls import repair
        from .walls import source_dir

        p, wc = ctx.paths, ctx.project.cfg.walls
        run = latest_run(ctx)
        src = repair_input(ctx)
        if _snap_skipped(run):
            return StageResult(True, "skipped: snap was skipped (walls.json skipped)", [], skipped=True)
        if not src.exists():
            return StageResult(False, f"{src} missing (run snap first)")
        if not p.planes_json.exists():
            return StageResult(False, "walls/planes.json missing (run walls first)")
        all_planes, fit, raw = load_planes(p)
        if _planes_stale(ctx, raw):
            return StageResult(False, STALE_MSG)
        planes = fitted_planes(all_planes, fit)
        # planes snap actually used (passed the floor/ceiling density check)
        try:
            used = schemas.read_json(run / SNAP_JSON).get("planes_used")
        except Exception:  # noqa: BLE001
            used = None
        if used is not None:
            planes = [q for q in planes if q.id in set(used)]
        ctx.log(f"input {src.name}")
        if len(planes) < len(all_planes):
            ctx.log(f"repair planes {len(planes)}/{len(all_planes)} (fitted/verified only)")
        cams, m = None, None
        mdir = source_dir(ctx) / "sparse" / "0"
        if mdir.exists():
            m = cmodel.read_model(mdir)
            cams = np.array([im.center for im in m.images.values()]) if m.images else None
        texture = None
        if wc.texture:
            texture = self._textures(ctx, planes, m)
        info = repair.repair_file(src, run / REPAIR_PLY, planes, cameras=cams, texture=texture,
                                  min_cover=wc.repair_min_cover, max_hole_m2=wc.repair_max_hole_m2)
        schemas.write_json(run / REPAIR_JSON, {"version": schemas.VERSION, "input": src.name, **_jsonable(info)})
        return StageResult(True, f"filled splats {info.get('n_added', 0):,}"
                           + (f" (plane textures {len(texture)})" if texture else ""), self.outputs(ctx))

    def _textures(self, ctx: StageContext, planes, model):
        """Read plane textures from walls/tex/ if present (incl. user-edited PNGs), else build from photos and save.
        None on failure (repair then fills with neighbour donor colors + color field correction)."""
        from ..walls import facetex
        from .walls import source_dir
        p = ctx.paths
        try:
            if p.textures.is_dir() and any(p.textures.glob("*.json")):
                tex = facetex.load_textures(p.textures, planes)
                ctx.log(f"read {len(tex)} plane textures ({p.textures})")
                return tex or None
            if model is None:
                return None
            tex = facetex.build_face_textures(planes, model, source_dir(ctx) / "images")
            facetex.save_textures(tex, p.textures, planes)
            ctx.log(f"built {len(tex)} plane textures in {p.textures} (edited PNGs apply on next repair)")
            return tex or None
        except Exception as e:  # noqa: BLE001
            ctx.log(f"warning: plane texture failed: {e}; filling with neighbour colors")
            return None


class Cleanup(Stage):
    """4⅝. Automatic post-training cleanup (after snap, before repair). All sections (also non-plan coords:
    floaters/needles/huge/SH look only at splats). Input cleanup_input (splat_walls.ply if valid, else splat.ply) ->
    splat_clean.ply, clean.json, removed_clean.ply.
    - In plan coords, pass planes.json planes + plan: protect near planes, keep outside-room splats, use the "air"
      criterion. Pass both fitted planes (fit) and unfitted planes at plan position: cleanup only 'protects' planes
      from removal, so wider is safer (fitted only could let an unfittable point-less white ceiling be wiped out by
      the air criterion).
    - COLMAP model (data_clean/sparse/0, else data) and camera centers -> "through" and "camera" criteria.
    - Needle splitting increases the splat count (recorded only: clean.json quality_before/after count, report)."""
    name = "cleanup"
    invalidate_when_skipped = True

    def applies(self, ctx: StageContext) -> bool:
        from ..config import cleanup_on
        return cleanup_on(ctx.project.cfg)      # auto: Brush only (LichtFeld smears walls, config.CleanupCfg)

    def outputs(self, ctx: StageContext) -> list[Path]:
        run = latest_run(ctx)
        return [run / CLEAN_PLY, run / CLEAN_JSON]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        run = latest_run(ctx)
        return [run / CLEAN_PLY, run / CLEAN_JSON, run / REMOVED_PLY, run / REPAIR_PLY, run / REPAIR_JSON]

    def is_done(self, ctx: StageContext) -> bool:
        run = latest_run(ctx)
        src = cleanup_input(ctx)
        if not (super().is_done(ctx) and src.exists() and _made_from(run / CLEAN_PLY, run / CLEAN_JSON, src)):
            return False
        try:                       # review 12-17: a changed cleanup.steps kept the old result
            steps = schemas.read_json(run / CLEAN_JSON).get("steps")
        except Exception:  # noqa: BLE001
            return False
        return steps is None or list(steps) == list(ctx.project.cfg.cleanup.steps)

    def run(self, ctx: StageContext) -> StageResult:
        from ..colmap import model as cmodel
        from ..colmap.runner import move_aside
        from ..walls import cleanup
        from .diagnose import model_in_plan_coords
        from .walls import source_dir

        p, cc = ctx.paths, ctx.project.cfg.cleanup
        run = latest_run(ctx)
        src = cleanup_input(ctx)
        if not src.exists():
            return StageResult(False, f"{src} missing (run train first)")
        for old in (run / CLEAN_PLY, run / REMOVED_PLY, run / REPAIR_PLY):   # move stale results aside, don't overwrite
            if old.exists():
                ctx.log(f"stale {old.name} moved to {move_aside(old, 'prev').name}")
        in_plan = bool(ctx.project.has_space and model_in_plan_coords(ctx))
        plan, planes, protect, k = None, None, None, None
        fopts: dict = {}
        if in_plan:
            from ..colmap.scale_cue import plan_for_section
            plan, k = plan_for_section(schemas.load_plan(ctx.project.plan_json), p.colmap)
            if walls_apply(ctx) and p.planes_json.exists():
                planes, fit, raw = load_planes(p)
                if _planes_stale(ctx, raw):
                    return StageResult(False, STALE_MSG)
                fitted = fitted_planes(planes, fit)
                nf = len(fitted)
                ctx.log(f"protected planes {len(planes)} ({nf} fitted, rest at plan position)")
                weak = [q.id for q in planes if q not in fitted]
                if weak:            # air protects these within the refit search distance (real wall may be that far)
                    from ..space import plan_scale
                    fopts = {"weak_planes": weak, "weak_band": float(raw.get("search_m") or plan_scale.SEARCH_WEAK)}
            else:
                ctx.log("walls/planes.json missing; plane protection/air use plan planes")
        else:
            protect = _detected_protection(ctx)
        model, cams = None, None
        mdir = source_dir(ctx) / "sparse" / "0"
        if mdir.exists():
            model = cmodel.read_model(mdir)
            cams = np.array([im.center for im in model.images.values()]) if model.images else None
        unit = float(k) if k else 1.0          # plan units per metre when the scale cue moved the plan heights
        if k:
            ctx.log(f"plan coords = {k:.3f} x metres: cleanup metre thresholds scaled")
        if protect:
            ctx.log(f"protected planes {len(protect)} (detected, fitted)")
            fopts["protect"] = protect
        if not in_plan:
            unit, how = model_unit(ctx, model)
            if unit is None:
                ctx.log(f"not plan coords: generic cleanup only; model unit unknown ({how}) -> floaters/huge skipped")
            else:
                ctx.log(f"not plan coords: generic cleanup only, metre thresholds x {unit:.4g} units/m ({how})")
        steps = tuple(cc.steps)
        ctx.log(f"input {src.name}, steps {', '.join(steps)}")
        opts = {"floaters": fopts} if fopts and "floaters" in steps else {}
        info = cleanup.cleanup_file(src, run / CLEAN_PLY, planes=planes, plan=plan, cameras=cams, model=model,
                                    removed_ply=run / REMOVED_PLY, steps=steps, unit=unit, **opts)
        for w in (info.get("floaters") or {}).get("warnings", []):
            ctx.log("warning: " + w)
        info.update(input=src.name, plan_coords=in_plan, n_planes=len(planes) if planes else 0,
                    model=str(mdir) if model is not None else None)
        schemas.write_json(run / CLEAN_JSON, {"version": schemas.VERSION, **_jsonable(info)})
        if info["quality_before"].get("count", 0) and not info["quality_after"].get("count", 0):
            for f in (run / CLEAN_PLY, run / CLEAN_JSON):  # not left as a finished result
                move_aside(f, "empty")
            return StageResult(False, "cleanup removed every splat (" + clean_summary(info) + "); the model unit or "
                               "cleanup settings are probably wrong. Set cleanup.enabled: false to skip it")
        return StageResult(True, clean_summary(info), self.outputs(ctx))


def model_unit(ctx: StageContext, model) -> tuple[float | None, str]:
    """Model units per metre for a section not in plan coords: planes.json frame of walls.detect, else the camera-height
    scale of auto_place.section_frame; None if no floor was found (scale would be a frame-spacing guess)."""
    p = ctx.paths
    if p.planes_json.exists():
        d = schemas.read_json(p.planes_json) or {}
        fr = d.get("frame") or {}
        if fr.get("m_per_unit") and fr.get("unit_known", True):
            if _planes_stale(ctx, d):        # review 12-19: frame of an older model is not this model's unit
                ctx.log("planes.json frame is from another model (walls out of date): not used for the unit")
            else:
                return 1.0 / float(fr["m_per_unit"]), "walls.detect frame"
    if model is None or not model.images:
        return None, "no model"
    from ..colmap.auto_place import section_frame
    M, rec = section_frame(model, ctx.project.cfg.register.route_free_camera_height)
    if rec.get("scale_from") != "camera height":
        return None, rec.get("scale_from", "no floor")
    return 1.0 / float(np.cbrt(np.linalg.det(M[:3, :3]))), "camera height above the floor"


def _planes_stale(ctx: StageContext, d: dict) -> bool:
    from .walls import planes_stale
    return planes_stale(ctx, d)


def _detected_protection(ctx: StageContext) -> list | None:
    """Plan-free section with current detected planes (walls.detect): their fitted planes (model coords), used by
    cleanup only to protect splats near them (review 12-19: plan-free sections had no protection)."""
    from .walls import DETECTED, planes_source
    p = ctx.paths
    if not p.planes_json.exists():
        return None
    try:
        planes, fit, d = load_planes(p)
    except Exception as e:  # noqa: BLE001
        ctx.log(f"warning: planes.json unreadable ({e}); no plane protection")
        return None
    if planes_source(d) != DETECTED:
        return None
    if _planes_stale(ctx, d):
        ctx.log("detected planes are from another model (walls out of date): not used for protection")
        return None
    return [q for q in planes if fit.get(q.id, {}).get("source") == "fit"] or None


def clean_summary(info: dict) -> str:
    """clean.json -> one line (stage log, report)."""
    fl = info.get("floaters") or {}
    hg = info.get("huge") or {}
    nd = info.get("needles") or {}
    sh = info.get("sh") or {}
    rb = {k: v for k, v in (fl.get("removed_by") or {}).items() if v}
    if hg.get("n_removed"):
        rb["huge"] = hg["n_removed"]
    n0 = (info.get("quality_before") or {}).get("count")
    n1 = (info.get("quality_after") or {}).get("count")
    if info.get("nonfinite_dropped"):
        rb = {"NaN/inf": info["nonfinite_dropped"], **rb}
    parts = ["removed " + (", ".join(f"{k} {v:,}" for k, v in rb.items()) if rb else "removed 0")]
    if nd:
        parts.append(f"needles {nd.get('n_needles', 0):,} split into {nd.get('n_pieces', 0):,} pieces")
    if hg.get("n_split"):
        parts.append(f"huge split {hg['n_split']:,}")
    if sh:
        parts.append(f"SH damped {sh.get('n_damped', 0):,}")
    if info.get("skipped"):
        parts.append(f"{'/'.join(info['skipped'])} skipped (model unit unknown)")
    if n0 is not None and n1 is not None:
        parts.append(f"splats {n0:,} -> {n1:,} ({(n1 / n0 - 1) if n0 else 0:+.1%})")
    return ", ".join(parts)


def _snap_skipped(run: Path) -> bool:
    js = run / SNAP_JSON
    if not js.exists() or (run / SNAP_PLY).exists():
        return False
    try:
        return bool(schemas.read_json(js).get("skipped"))
    except Exception:  # noqa: BLE001
        return False


def _jsonable(v):
    import numpy as np
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v
