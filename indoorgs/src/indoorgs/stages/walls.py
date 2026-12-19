"""3½. Fit wall planes and seed initial points (after diagnose, before train). data_clean/ + plan.json ->
walls/planes.json, data_seed/

Second half of why the floor plan is set before registration: if registration is in plan coords (pose_prior_mapper),
1) build wall/floor/ceiling planes from plan.json for the section's capture-scope rooms (scope.json / project.yaml
  rooms,
   else rooms containing cameras, scope.py) (walls/planes.py). planes.json rooms_source = "manual" | "auto"
2) refit actual plane positions from COLMAP points near them (walls/refine.py; absorbs tape-plan and scale error)
3) seed initial points colored from photos on point-poor planes like white walls, producing data_seed/ (walls/seed.py).
   Seeded only on fitted planes (fit source "fit"/"infer"): plan-only planes have unknown real positions and would
   create fake planes in front of/behind real walls. "fit_scaled" (far end walls fitted with a scale-shifted wider
   search, walls.scale_search) only with walls.seed_scaled (seed_sources). planes.json scale_check: fitted width /
   plan width of opposing fitted plane pairs (warns above 2%, path scale error). planes.json plan_align: fitted ->
   plan plane similarity transform (tape plan as scale/level reference, walls/plan_align.py). Training/snap stay in
   model coords; merge applies it to section PLYs when walls.plan_align is on (originals untouched). planes.json
   source_identity (image count + images.bin sha1) lets train check that data_seed came from the current model.
   Trainers read data_seed/ if present (stages/train.py). Original data/, data_clean/ untouched.
4) walls.depth_seed (12-05, default off): from colmap/depth_points.npz made by register.lingbot_depth, only points
  within depth_seed_plane_tol
   of fitted planes (fit/infer/fit_scaled) or depth floor/ceiling (colmap/depth_planes.json), one per cell where
   SfM/plane seeds are sparse (depth_cues.seed_from_depth), added to data_seed. Count and reason in planes.json
   depth_seed.
5) walls.detect: auto (12-16, default off): sections with no plan or not in plan coords get planes from the model
   itself (walls/detect.py: level + camera-height metric frame, Manhattan walls, floor, ceiling). Refit and seeding
   run in that metric frame and are moved back; planes.json keeps planes in model coords with "planes_source":
   "detected" and "frame" (model -> metric frame, m_per_unit). data_seed, seed_usable and seethrough_stats work as
   for plan sections; snap/repair/fill walls/cleanup plane protection stay plan-only (walls_apply).
Snapping to walls after training: stages/snap.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import schemas
from ..colmap import model as cmodel
from ..colmap.runner import move_aside
from ..walls import planes as wp
from .base import Stage, StageContext, StageResult
from .diagnose import check_image_link, link_images, model_in_plan_coords


def source_dir(ctx: StageContext) -> Path:
    p = ctx.paths
    return p.data_clean if (p.data_clean / "sparse" / "0").exists() else p.data


def walls_apply(ctx: StageContext) -> bool:
    """Plan-coords wall features (snap, repair, fill walls, cleanup protection). Detected planes: walls_mode."""
    return ctx.project.cfg.walls.enabled and ctx.project.has_space and model_in_plan_coords(ctx)


DETECTED = "detected"
DETECT_SEARCH = 0.10      # m, refit band around detected planes (they already sit on the points)


def walls_mode(ctx: StageContext) -> str | None:
    """"plan" (plan coords, as before), "detect" (walls.detect: auto and no plan/plan coords) or None."""
    wc = ctx.project.cfg.walls
    if not wc.enabled:
        return None
    if walls_apply(ctx):
        return "plan"
    return "detect" if getattr(wc, "detect", "off") == "auto" else None


def planes_source(d: dict) -> str:
    return d.get("planes_source", "plan")


def _source_matches(ctx: StageContext, d: dict) -> bool:
    mode = walls_mode(ctx)
    return mode is not None and (planes_source(d) == DETECTED) == (mode == "detect")


def seed_units(ctx: StageContext) -> float:
    """Model units per metre of the seeds in data_seed (1 for plan coords; detected: 1 / frame m_per_unit), so metric
    seed sizes (train.flat_seed) can be converted."""
    try:
        d = schemas.read_json(ctx.paths.planes_json)
    except Exception:  # noqa: BLE001
        return 1.0
    if planes_source(d) != DETECTED:
        return 1.0
    mpu = float((d.get("frame") or {}).get("m_per_unit") or 1.0)
    return 1.0 / mpu if mpu > 0 else 1.0


_IDENTITY_CACHE: dict[tuple, dict] = {}
_IDENTITY_CACHE_MAX = 64


def model_identity(model_dir: Path) -> dict | None:
    """Identity of a COLMAP model folder: image count + images.bin sha1 (to check data_seed was built from the current
    data_clean). The sha1 is cached by (resolved path, size, mtime_ns, inode): is_done calls this on every GUI status
    poll, and hashing a large images.bin each time was most of the poll's cost."""
    import hashlib
    ib = Path(model_dir) / "images.bin"
    try:
        stt = ib.stat()
    except OSError:
        return None
    try:
        key = (str(ib.resolve()), stt.st_size, stt.st_mtime_ns, stt.st_ino)
    except OSError:
        key = None
    if key is not None and key in _IDENTITY_CACHE:
        return dict(_IDENTITY_CACHE[key])
    h = hashlib.sha1()
    with open(ib, "rb") as f:
        n_images = int.from_bytes(f.read(8), "little")
        f.seek(0)
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    out = {"n_images": n_images, "images_bin_sha1": h.hexdigest()}
    if key is not None:
        if len(_IDENTITY_CACHE) >= _IDENTITY_CACHE_MAX:
            _IDENTITY_CACHE.pop(next(iter(_IDENTITY_CACHE)))
        _IDENTITY_CACHE[key] = dict(out)
    return out


STALE_MSG = "walls is out of date: rerun walls (walls/planes.json is from another model than the current data_clean)"


def planes_stale(ctx: StageContext, d: dict) -> bool:
    """planes.json (dict d) was built from another COLMAP model than the current data_clean (else data): its
    source_identity differs. Used by Walls.is_done and by snap/repair/cleanup before they trust the planes."""
    return d.get("source_identity") != model_identity(source_dir(ctx) / "sparse" / "0")


def seed_sources(wc) -> tuple[str, ...]:
    """fit sources of planes to seed. "fit_scaled" (far planes fitted with a scale-shifted wider search) only with
    walls.seed_scaled: same point criteria (inliers, coverage, tilt), but the search spans up to 1.5 m, so it may have
    caught glass doors, furniture fronts or walls beyond doors, and a wrongly seeded plane hardens into a fake wall in
    training (not seeding = same as now, no loss). snap/repair skip these planes too."""
    return ("fit", "infer", "fit_scaled") if getattr(wc, "seed_scaled", False) else ("fit", "infer")


THIN_PAIR_GAP = 0.30     # m: opposite-facing detected walls closer than this = the two faces of one partition
THIN_PAIR_BAND = 0.06    # m: SfM support band around a face


def thin_pair_drops(planes, xyz, centers, min_points: int) -> list[dict]:
    """Detected walls facing opposite ways less than THIN_PAIR_GAP apart, overlapping (P16 guard). Each face keeps its
    seeds only if it has >= min_points SfM points within ±THIN_PAIR_BAND inside its extent and at least one camera on
    its own side (normal side) over its extent; else it is listed with drop=True (kept for display, no seeds).
    Metric frame (planes, xyz, centers in metres)."""
    walls = [q for q in planes if q.kind == "wall"]
    out = []
    for i, a in enumerate(walls):
        for b in walls[i + 1:]:
            if float(a.n @ b.n) > -0.9:
                continue
            gap = abs(a.d + b.d)
            if gap >= THIN_PAIR_GAP:
                continue
            ca, cb = a.point(a.size[0] / 2, a.size[1] / 2), b.point(b.size[0] / 2, b.size[1] / 2)
            # overlap either way (12-17 review: one direction only missed a short face behind a long wall when the
            # short one came first)
            if not (a.contains_uv(a.uv(cb[None]), margin=0.5)[0] or b.contains_uv(b.uv(ca[None]), margin=0.5)[0]):
                continue
            for f in (a, b):
                inside = f.contains_uv(f.uv(xyz)) if len(xyz) else np.zeros(0, bool)
                support = int(np.sum(inside & (np.abs(f.signed_dist(xyz)) < THIN_PAIR_BAND))) if len(xyz) else 0
                cams = int(np.sum((f.signed_dist(centers) > THIN_PAIR_BAND)
                                  & f.contains_uv(f.uv(centers), margin=1.0))) if len(centers) else 0
                out.append({"id": f.id, "pair": (b if f is a else a).id, "gap_m": round(gap, 3), "support": support,
                            "cameras": cams, "drop": support < min_points or cams == 0})
    return out


def seed_settings_changed(ctx: StageContext, d: dict) -> str:
    """Detected-plane seed settings that differ from those data_seed was made with ('' = none). 12-17 review: changing
    walls.seed_spacing / seed_skip_near reused the old data_seed silently."""
    s = d.get("seed") or {}
    if walls_mode(ctx) != "detect" or not s or "spacing" not in s:
        return ""
    wc = ctx.project.cfg.walls
    out = []
    if abs(float(s["spacing"]) - wc.seed_spacing) > 1e-9:
        out.append(f"seed_spacing {s['spacing']} -> {wc.seed_spacing}")
    if abs(float(s.get("skip_near", 0.0)) - wc.seed_skip_near) > 1e-9:
        out.append(f"seed_skip_near {s.get('skip_near', 0.0)} -> {wc.seed_skip_near}")
    return ", ".join(out)


def detect_settings(ctx: StageContext) -> dict:
    return {"camera_height": float(ctx.project.cfg.register.route_free_camera_height),
            "detect_opts": dict(ctx.project.cfg.walls.detect_opts or {})}


def detect_settings_changed(ctx: StageContext, d: dict) -> str:
    """walls.detect settings that differ from those planes.json was made with ('' = none or not recorded). Review
    12-17: changing the camera height or walls.detect_opts kept the old planes and metric frame."""
    old = d.get("detect_settings")
    if walls_mode(ctx) != "detect" or not isinstance(old, dict):
        return ""
    now = detect_settings(ctx)
    return ", ".join(f"{k} {old.get(k)} -> {v}" for k, v in now.items() if old.get(k) != v)


def seed_usable(ctx: StageContext) -> tuple[bool, str]:
    """Whether train may use data_seed, and why. Conditions: wall feature applies to this section (plan coords,
    walls.enabled), walls.seed is on, and the source model identity in planes.json matches the current data_clean
    (else data) model."""
    p = ctx.paths
    if not (p.data_seed / "sparse" / "0").exists():
        return False, "no data_seed"
    if walls_mode(ctx) is None:
        return False, ("wall feature not applied to this section (walls.enabled off, or not plan coords and "
                       "walls.detect off)")
    if not (ctx.project.cfg.walls.seed or ctx.project.cfg.walls.depth_seed):
        return False, "walls.seed and depth_seed off"
    if not p.planes_json.exists():
        return False, "walls/planes.json missing"
    try:
        d = schemas.read_json(p.planes_json)
        rec = d.get("source_identity")
    except Exception as e:  # noqa: BLE001
        return False, f"failed to read planes.json: {e}"
    if not _source_matches(ctx, d):
        return False, f"planes.json is from {planes_source(d)} planes but this section is now {walls_mode(ctx)}"
    if walls_mode(ctx) == "detect" and not (d.get("seed") or {}).get("n_added"):
        # 12-17 P16 guard: detection gave no seed points -> train exactly as without walls (else flat_seed would
        # still rewrite every point into init.ply)
        return False, "no wall seed points (nothing detected or no fitted planes)"
    if walls_mode(ctx) == "plan" and _recorded_zero(d.get("seed")) and _recorded_zero(d.get("depth_seed"), True):
        # review 12-19: same guard in plan mode. Only when walls recorded 0 (an older planes.json without counts is
        # left as it was)
        return False, "no wall seed points (no fitted planes, or no photo saw them)"
    changed = seed_settings_changed(ctx, d)
    if changed:
        return False, f"data_seed made with other seed settings ({changed}): rerun walls"
    now = model_identity(source_dir(ctx) / "sparse" / "0")
    if not rec or rec != now:
        return False, "data_seed source model differs from current data_clean (diagnose/register rerun?)"
    return True, "ok"


def _recorded_zero(rec, absent_is_zero: bool = False) -> bool:
    """A seed record says it added 0 points (a missing record or count counts as zero only if absent_is_zero)."""
    if not isinstance(rec, dict) or "n_added" not in rec:
        return absent_is_zero and not isinstance(rec, dict)
    return not rec.get("n_added")


def _check_seed_images(ctx: StageContext, sinfo: dict, image_dir: Path) -> None:
    """Review 12-19: unreadable photos only went into seed info["missing_images"]. Warn when some are missing; raise
    when none could be read (the seeds would silently be 0 and training would run as if walls had nothing)."""
    miss = sinfo.get("missing_images") or []
    used = sinfo.get("n_cameras_used")
    if used == 0 and (sinfo.get("n_cameras") or miss):
        raise RuntimeError(f"none of the {len(miss)} photos in {image_dir} could be read for seed colours "
                           f"(e.g. {', '.join(miss[:3])}); rerun diagnose to relink the images")
    if miss:
        ctx.log(f"warning: {len(miss)} photos missing or unreadable in {image_dir} (e.g. {', '.join(miss[:3])}); "
                f"seed colours from the other {used}")


def seethrough_stats(ctx: StageContext, ply_path: Path) -> dict | None:
    """'Wall see-through %' of the training PLY (walls/repair.wall_seethrough, fitted planes only, training camera
    rays = 'training views') + "novel": 'novel-view see-through %' (repair.novel_seethrough: training cameras moved
    ±0.5 m sideways, ±0.3 m up/down, turned ±30 deg and down; per plane kind. 12-04: training views alone gave 0.0%
    for corridors 1/2 while walls/floor were see-through in the viewer) + "vr" (walls.vr_seethrough,
    walls/vrview.vr_seethrough): of rays looking at walls head-on/floor down from eye heights 1.6/1.2 m around the
    path, fraction with coverage < 0.5 / < 0.9 within plane ±walls.vr_band, fraction hidden by fog behind/mirror below
    floor, worst plane. Only for plan-coords sections whose walls/planes.json came from the current model (else None).
    Detected planes (walls.detect): PLY, planes and cameras are moved into the metric detection frame first
    ("frame": "detected"). Failures never stop training."""
    p = ctx.paths
    mode = walls_mode(ctx)
    if mode is None or not p.planes_json.exists():
        return None
    from ..walls import repair
    from .snap import fitted_planes, load_planes
    try:
        all_planes, fit, d = load_planes(p)
        src = source_dir(ctx)
        if d.get("source_identity") != model_identity(src / "sparse" / "0"):
            ctx.log("wall see-through % skipped: planes.json model differs from current data_clean")
            return None
        if not _source_matches(ctx, d):
            return None
        planes = fitted_planes(all_planes, fit)
        if not planes:
            return None
        m = cmodel.read_model(src / "sparse" / "0")
        from .. import plyio
        ply = plyio.read(ply_path)
        if mode == "detect":           # metric frame: thresholds (cells, eye heights) are in metres, z up
            from ..walls import detect
            F = np.asarray(d["frame"]["matrix_4x4"], float)
            planes, ply, m = detect.to_frame(planes, F), plyio.transform(ply, F), detect.transform_model(m, F)
        ims = list(m.images.values())
        cams = np.array([im.center for im in ims]) if ims else None
        r = repair.wall_seethrough(ply, planes, cams)
        out = {"walls_pct": r["walls_pct"], "all_pct": r["all_pct"], "cell": r["cell"], "min_cover": r["min_cover"],
               "faces": r["faces"], "seconds": r["seconds"]}
        if mode == "detect":
            out["frame"] = DETECTED
        if cams is not None:
            try:
                views = repair.novel_views(cams, np.array([im.R for im in ims]), planes)
                out["novel"] = repair.novel_seethrough(ply, planes, views)
            except Exception as e:  # noqa: BLE001
                ctx.log(f"warning: novel-view see-through % failed: {e}")
            wc = ctx.project.cfg.walls
            if wc.vr_seethrough:      # 12-04 N1: VR eye-height views + only plane ±vr_band blocks (walls/vrview.py)
                try:
                    from ..walls import vrview
                    vv = vrview.vr_views(planes, cams, np.array([im.R for im in ims]))
                    out["vr"] = vrview.vr_seethrough(ply, planes, vv, band=wc.vr_band)
                except Exception as e:  # noqa: BLE001
                    ctx.log(f"warning: VR-view see-through % failed: {e}")
        return out
    except Exception as e:  # noqa: BLE001
        ctx.log(f"warning: wall see-through % failed: {e}")
        return None


class Walls(Stage):
    name = "walls"
    invalidate_when_skipped = True

    def applies(self, ctx: StageContext) -> bool:
        return walls_mode(ctx) is not None

    def is_done(self, ctx: StageContext) -> bool:
        """Outputs exist and planes.json came from the current mode (plan vs detected)."""
        if not super().is_done(ctx):
            return False
        p = ctx.paths
        if (p.data_seed / "sparse" / "0").exists() and not check_image_link(p.data_seed / "images",
                                                                            source_dir(ctx) / "images", ctx.log):
            return False
        try:
            d = schemas.read_json(ctx.paths.planes_json)
            if planes_stale(ctx, d):
                ctx.log("walls: planes.json is from another model than the current data_clean -> rerun")
                return False
            return _source_matches(ctx, d) and not seed_settings_changed(ctx, d) and not detect_settings_changed(ctx, d)
        except Exception:  # noqa: BLE001
            return False

    def outputs(self, ctx: StageContext) -> list[Path]:
        p = ctx.paths
        outs = [p.planes_json]
        if ctx.project.cfg.walls.seed or ctx.project.cfg.walls.depth_seed:
            outs.append(p.data_seed / "sparse" / "0")
        return outs

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.walls, ctx.paths.data_seed]

    def run(self, ctx: StageContext) -> StageResult:
        from ..walls import refine, seed

        p, wc = ctx.paths, ctx.project.cfg.walls
        src = source_dir(ctx)
        if not (src / "sparse" / "0").exists():
            return StageResult(False, "no COLMAP model in data_clean/ or data/ (run diagnose first)")
        m = cmodel.read_model(src / "sparse" / "0")
        if walls_mode(ctx) == "detect":
            return self._run_detect(ctx, m, src)
        from ..colmap.scale_cue import plan_for_section
        plan, kz = plan_for_section(schemas.load_plan(ctx.project.plan_json), p.colmap)
        if kz:
            ctx.log(f"plan size estimated: ceiling/door heights scaled to plan coords x{kz:.3f} (from camera height)")
        centers = np.array([im.center for im in m.images.values()]) if m.images else np.zeros((0, 3))
        from .. import scope
        try:
            rooms, rooms_source, scope_rec = scope.resolve(plan, ctx.section, p, centers, ctx.log)
        except scope.ScopeError as e:
            return StageResult(False, str(e))
        if not rooms:
            return StageResult(False, "no room contains the cameras (check plan coords: diagnose.json outside_space, "
                                      "or pick the capture scope in the GUI path tab)")
        if rooms_source == "manual":
            inside = wp.cameras_in_rooms(plan, centers, rooms)
            ctx.log(f"capture scope manual ({scope_rec['origin']}): {rooms} (auto: {scope_rec['rooms_auto']}), "
                    f"{inside:.0%} of cameras inside")
            if len(centers) and inside < 0.5:
                ctx.log("warning: over half the cameras outside selected rooms; check capture scope or plan coords")
            scope_rec["cameras_inside"] = round(inside, 3)
        planes = wp.planes_from_plan(plan, rooms)
        xyz = np.array([pt.xyz for pt in m.points.values()]) if m.points else np.zeros((0, 3))
        w = np.array([len(pt.track) for pt in m.points.values()], float) if m.points else None
        rep: dict = {}
        # if plan size is estimated (source.scale), don't compare ceiling height (guessed m) with model (plan coords)
        # height (space/plan_scale.py)
        from ..space import plan_scale
        est = plan_scale.is_estimated(plan.source)
        skip_axes, skip_kinds = (("z",), ("ceiling",)) if est else ((), ())
        trust = plan_scale.plan_trust(plan.source)
        search = wc.search if wc.search is not None else (
            plan_scale.SEARCH_EXACT if trust == "exact" else plan_scale.SEARCH_WEAK)
        search_m = search
        if kz:          # plan coords = kz x real metres (scale_cue.plan_for_section): metre search -> plan units
            search = search * kz
        trust_dims = bool(wc.trust_plan_dims) and trust == "exact"
        ctx.log(f"plan {trust} ({(plan.source or {}).get('kind', 'boxes')}): wall search +-{search_m:g} m"
                + (f" (x{kz:.3f} = {search:.3g} plan units)" if kz else "")
                + (" (walls.search set)" if wc.search is not None else "")
                + (", walls.trust_plan_dims ignored (plan not exact CAD)" if wc.trust_plan_dims and not trust_dims
                   else ""))
        fitted, info = refine.refine_planes(planes, xyz, weights=w, search=search,
                                            trust_plan_dims=trust_dims, scale_search=wc.scale_search,
                                            centers=centers, report=rep, scale_skip_axes=skip_axes)
        # seeds on fitted planes only
        trusted = [q for q, i in zip(fitted, info) if i.get("source") in seed_sources(wc)]
        before = refine.flatness(xyz, planes)
        after = refine.flatness(xyz, fitted)
        n_fit = sum(1 for i in info if i.get("source") in ("fit", "infer", "fit_scaled"))
        ctx.log(f"rooms {rooms}: refit {n_fit} of {len(planes)} planes from registration points")
        for i in info:
            if i.get("source") in ("fit", "fit_scaled") and abs(i.get("shift_m", 0)) >= 0.05:
                tag = " (scale-shifted wide search)" if i["source"] == "fit_scaled" else ""
                ctx.log(f"  {i['id']}: {i['shift_m'] * 100:+.0f}cm from plan, tilt {i.get('tilt_deg', 0):.1f} deg{tag}")
        # scale check: as used for the 2nd search (fit only) and final (fit + fit_scaled, incl. far end wall pairs)
        sc = refine.scale_check(planes, fitted, info, sources=("fit", "fit_scaled"), skip_axes=skip_axes)
        sc["used_for_search"] = rep.get("scale_check", {}).get("scale")
        if sc["warn"]:
            ctx.log("warning: " + sc["message"])
        # plan walls as scale/level reference: fitted -> plan similarity (recorded only; merge applies it if
        # walls.plan_align)
        from ..walls import plan_align
        pal = plan_align.fit_plan_align(planes, fitted, info, centers=centers, skip_kinds=skip_kinds)
        pal["enabled"] = bool(wc.plan_align)
        ctx.log(pal["message"] + ("" if wc.plan_align else " (walls.plan_align off: not used in merge)"))
        p.walls.mkdir(parents=True, exist_ok=True)
        out = {"version": schemas.VERSION, "rooms": rooms, **scope_rec, "source_model": src.name,
               "source_identity": model_identity(src / "sparse" / "0"),
               "planes": [wp.plane_to_json(q) for q in fitted],
               "plan_planes": [wp.plane_to_json(q) for q in planes],
               "fit": info, "room_widths": refine.room_widths(planes, fitted), "scale_check": sc,
               "scale_search": rep.get("scale_search"),
               "plan_trust": trust, "search_m": search_m, "plan_units_per_m": kz,
               "plan_align": pal,
               "points_flatness_before": before, "points_flatness_after": after}

        msg = f"{len(planes)} planes ({n_fit} fitted)"
        if sc["warn"]:
            msg += f", scale warning {sc['scale']:.3f}"
        if wc.seed or wc.depth_seed:
            if not (src / "images").is_dir():
                return StageResult(False, f"image folder {src / 'images'} missing: cannot build data_seed "
                                          f"(rerun diagnose)")
            seed_dir = p.data_seed
            if seed_dir.exists():
                ctx.log(f"incomplete data_seed moved to {move_aside(seed_dir).name}")
            try:
                if not wc.seed:
                    sxyz, srgb = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
                    sinfo = {"n_added": 0, "reason": "walls.seed off"}
                elif trusted:
                    sxyz, srgb, sinfo = seed.seed_points(trusted, m, src / "images", spacing=wc.seed_spacing)
                    _check_seed_images(ctx, sinfo, src / "images")
                else:
                    sxyz, srgb = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
                    sinfo = {"n_added": 0, "reason": "no fitted planes"}
                sinfo["planes"] = [q.id for q in trusted]
                dxyz, drgb = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
                if wc.depth_seed:
                    dxyz, drgb, dinfo = self._depth_seed(ctx, m, plan, rooms, fitted, info, xyz, sxyz)
                    out["depth_seed"] = dinfo
                    msg += f", {len(dxyz):,} depth seed points"
                seed.write_seeded_model(m, np.concatenate([sxyz, dxyz]), np.concatenate([srgb, drgb]),
                                        seed_dir / "sparse" / "0_tmp")
                link_images(src / "images", seed_dir / "images")
                (seed_dir / "sparse" / "0_tmp").rename(seed_dir / "sparse" / "0")
            except Exception as e:  # noqa: BLE001
                old = move_aside(seed_dir)
                return StageResult(False, f"seeding failed: {e} (partial output {old.name if old else '-'})")
            out["seed"] = sinfo
            msg += f", {len(sxyz):,} seed points added (existing {len(m.points):,})"
        schemas.write_json(p.planes_json, out)
        return StageResult(True, msg, self.outputs(ctx))

    def _run_detect(self, ctx: StageContext, m, src: Path) -> StageResult:
        """walls.detect: auto. Planes from the model itself (walls/detect.py); refit and seed in the metric frame."""
        from ..walls import detect, refine, seed

        p, wc = ctx.paths, ctx.project.cfg.walls
        cam_h = ctx.project.cfg.register.route_free_camera_height
        ctx.log(f"no floor plan coords: detecting planes from the model (walls.detect: auto, camera height {cam_h} m)")
        opts = detect.DetectOpts(**wc.detect_opts)
        if wc.detect_opts:
            ctx.log(f"detect thresholds changed: {wc.detect_opts}")
        planes_m, rep = detect.detect_planes(m, cam_h, opts, log=ctx.log)
        frame_planes = rep.pop("frame_planes", [])
        xyz = np.array([pt.xyz for pt in m.points.values()]) if m.points else np.zeros((0, 3))
        w = np.array([len(pt.track) for pt in m.points.values()], float) if m.points else None
        out = {"version": schemas.VERSION, "planes_source": DETECTED, "rooms": [], "rooms_source": DETECTED,
               "source_model": src.name, "source_identity": model_identity(src / "sparse" / "0"),
               "planes": [], "fit": [], "detect": rep,
               "plan_align": {"apply": False, "message": "detected planes (no floor plan)"},
               "detect_settings": detect_settings(ctx)}
        fitted_f, info, F = [], [], None
        if "frame_4x4" in rep:
            F = np.asarray(rep["frame_4x4"], float)
            # the unit is known only from the camera height over a found floor; without a floor m_per_unit is a
            # frame-spacing guess, and cleanup/merge must not take it as metres (review 12-17: cleanup removed 100%)
            known = (rep.get("frame") or {}).get("scale_from") == "camera height" and \
                bool((rep.get("floor") or {}).get("ok")) and "reason" not in rep
            out["frame"] = {"matrix_4x4": rep["frame_4x4"], "unit_known": known,
                            "note": "model -> metric level frame (z up, floor z = 0); planes are in model coords"}
            if known:
                out["frame"]["m_per_unit"] = rep["m_per_unit"]
            else:
                out["frame"]["m_per_unit_guess"] = rep["m_per_unit"]
        if frame_planes:
            Fi = detect.invert(F)
            xyz_f = detect.apply(F, xyz)
            centers = detect.apply(F, np.array([im.center for im in m.images.values()]))
            fitted_f, info = refine.refine_planes(frame_planes, xyz_f, weights=w, search=DETECT_SEARCH,
                                                  centers=centers, scale_search=False)
            for i in info:
                if i.get("source") == "plan":       # not confirmed by the refit: kept for display, never used
                    i["source"] = DETECTED
            out.update(planes=[wp.plane_to_json(q) for q in detect.to_frame(fitted_f, Fi)],
                       detected_planes=[wp.plane_to_json(q) for q in planes_m], fit=info, search_m=DETECT_SEARCH,
                       points_flatness_before=refine.flatness(xyz_f, frame_planes),
                       points_flatness_after=refine.flatness(xyz_f, fitted_f))
        n_fit = sum(1 for i in info if i.get("source") == "fit")
        msg = f"{len(fitted_f)} detected planes ({n_fit} fitted)" if fitted_f else \
            f"no planes detected: {rep.get('reason') or rep.get('walls_reason') or 'nothing passed the checks'}"
        ctx.log(msg)
        if wc.seed or wc.depth_seed:
            if not (src / "images").is_dir():
                return StageResult(False, f"image folder {src / 'images'} missing: cannot build data_seed "
                                          f"(rerun diagnose)")
            seed_dir = p.data_seed
            if seed_dir.exists():
                ctx.log(f"incomplete data_seed moved to {move_aside(seed_dir).name}")
            trusted = [q for q, i in zip(fitted_f, info) if i.get("source") in seed_sources(wc)]
            if fitted_f:
                pairs = thin_pair_drops(fitted_f, xyz_f, centers, opts.min_points)
                if pairs:
                    out["thin_pairs"] = pairs
                    for r in pairs:
                        ctx.log(f"thin partition {r['id']} / {r['pair']} {r['gap_m'] * 100:.0f} cm apart: support "
                                f"{r['support']}, cameras on its side {r['cameras']}"
                                + (" -> no seeds on this face" if r["drop"] else ""))
                    gone = {r["id"] for r in pairs if r["drop"]}
                    trusted = [q for q in trusted if q.id not in gone]
            try:
                if not wc.seed:
                    sxyz, srgb, sinfo = np.zeros((0, 3)), np.zeros((0, 3), np.uint8), {"n_added": 0,
                                                                                        "reason": "walls.seed off"}
                elif trusted:
                    sxyz_f, srgb, sinfo = seed.seed_points(trusted, detect.transform_model(m, F), src / "images",
                                                           spacing=wc.seed_spacing,
                                                           skip_near_existing=wc.seed_skip_near)
                    _check_seed_images(ctx, sinfo, src / "images")
                    sxyz = detect.apply(detect.invert(F), sxyz_f)
                else:
                    sxyz, srgb, sinfo = np.zeros((0, 3)), np.zeros((0, 3), np.uint8), {"n_added": 0,
                                                                                        "reason": "no fitted planes"}
                sinfo["planes"] = [q.id for q in trusted]
                sinfo.setdefault("spacing", wc.seed_spacing)
                sinfo["skip_near"] = wc.seed_skip_near
                if wc.depth_seed:
                    ctx.log("walls.depth_seed: not supported for detected planes yet (0 depth points)")
                    out["depth_seed"] = {"n_added": 0, "reason": "detected planes"}
                seed.write_seeded_model(m, sxyz, srgb, seed_dir / "sparse" / "0_tmp")
                link_images(src / "images", seed_dir / "images")
                (seed_dir / "sparse" / "0_tmp").rename(seed_dir / "sparse" / "0")
            except Exception as e:  # noqa: BLE001
                old = move_aside(seed_dir)
                return StageResult(False, f"seeding failed: {e} (partial output {old.name if old else '-'})")
            out["seed"] = sinfo
            msg += f", {len(sxyz):,} seed points added (existing {len(m.points):,})"
        p.walls.mkdir(parents=True, exist_ok=True)
        schemas.write_json(p.planes_json, out)
        return StageResult(True, msg, self.outputs(ctx))

    @staticmethod
    def _depth_seed(ctx: StageContext, m, plan, rooms, fitted, info, sfm_xyz, plane_seed_xyz):
        """walls.depth_seed: colmap/depth_points.npz -> seed points (xyz, rgb, record). Missing or failed: 0 points +
        reason (stage continues)."""
        from .. import depth_cues as dc
        p, wc = ctx.paths, ctx.project.cfg.walls
        none = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        f = p.colmap / dc.DEPTH_POINTS
        if not f.exists():
            ctx.log("warning: walls.depth_seed on but colmap/depth_points.npz missing "
                    "(run register with register.lingbot_depth: true)")
            return (*none, {"n_added": 0, "reason": "no depth_points.npz"})
        try:
            dp = dc.load_points(f)
            planes_ok = [q for q, i in zip(fitted, info) if i.get("source") in ("fit", "infer", "fit_scaled")]
            horiz = []
            fp = p.colmap / dc.DEPTH_PLANES
            if fp.exists():
                rec = schemas.read_json(fp)
                polys = {r.id: [tuple(map(float, q)) for q in r.floor] for r in plan.rooms}
                groups = [(rid, g) for rid, g in (rec.get("rooms") or {}).items() if rid in rooms]
                if not groups and rec.get("section"):
                    groups = [(None, rec["section"])]
                for rid, g in groups:
                    for kind in ("floor", "ceiling"):
                        if g.get(f"{kind}_z") is not None:
                            horiz.append({"kind": kind, "z": float(g[f"{kind}_z"]), "polygon": polys.get(rid)})
            names = {im.name for im in m.images.values()}
            dxyz, drgb, dinfo = dc.seed_from_depth(
                dp, planes_ok, sfm_xyz, plane_seed_xyz, horizontal=horiz, cell=wc.depth_seed_cell,
                min_sfm=wc.depth_seed_min_sfm, max_frac=wc.depth_seed_max_frac, plane_tol=wc.depth_seed_plane_tol,
                min_frames=wc.depth_seed_min_frames, names=names)
            dinfo["planes"] = [q.id for q in planes_ok]
            dinfo["horizontal"] = horiz and [{k: h[k] for k in ("kind", "z")} for h in horiz]
        except Exception as e:  # noqa: BLE001
            ctx.log(f"warning: depth seed failed ({e}), 0 points")
            return (*none, {"n_added": 0, "reason": str(e)[:300]})
        ctx.log(f"depth seed points {dinfo['n_added']:,} (on-plane {dinfo.get('cells_on_plane', 0):,}, off-plane "
                f"{dinfo.get('cells_off_plane', 0):,}, dense SfM {dinfo.get('cells_dense_skipped', 0):,}, "
                f"cap {dinfo.get('cap', 0):,})")
        return dxyz, drgb, dinfo
