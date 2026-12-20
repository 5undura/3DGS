"""5. Fill (owner C). splat.ply + data_clean/ (+ plan.json) -> fill/holes_backdrop.ply

Port of tools/fill/fill_section.py (backdrop layer) + merge_holes.py (merge only backdrop where training splats leave
gaps).
- Planes: if the section is registered in plan coords (plan.json + register.json mapper = pose_prior_mapper,
  diagnose.model_in_plan_coords), use floor_z/ceiling_z/floor polygon of the rooms containing cameras, otherwise
  estimate from points as before.
- cfg.fill.enabled = True (default): when off, this stage is skipped and finetune/merge don't use holes_backdrop.ply.
- Input = stages/snap.best_ply (training splat.ply if cleanup is off - LichtFeld default). If fill.json "source" differs
  from the current input or is older, the result is stale and rebuilt (fill_valid; the old one goes to _prev_).
- cfg.fill.holes_only = True (default): no wall backdrop, floor/ceiling holes only. False also adds walls where holes.
- cfg.fill.walls (off | fitted | legacy; empty follows holes_only: True -> fitted (default), False -> legacy): fitted
  puts a disc backdrop behind fitted wall planes in walls/planes.json instead of the old wall backdrop
  (fillcore/wall_backdrop.py). Only for plan-coords sections whose planes.json came from the current model, else
  logged and treated as off. Test: fill.wall_judge (default novel = training + novel-view rays, 12-04
  experiments/seethrough). With fill.wall_floor_ceiling, the same discs also go on fitted floor/ceiling planes
  (floor/ceiling hole backdrop unchanged).
- Output = all training splats + selected backdrop (training PLY property order and comments kept).
- The seed sparse fill (fill_section step 6, for retraining) is not built in this stage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import plyio, schemas
from ..fillcore import backdrop as bd
from ..fillcore import colmap_io
from .base import Stage, StageContext, StageResult, settings_diff, settings_record

VIEW_STEP = 6          # photo step for coloring (fill_section default)
COVER_THR = 1.0        # coverage threshold (merge_holes default)
RADIUS_MUL = 3.0       # radius multiplier (PROGRESS: 3 used in L7_fill)


def train_ply(ctx: StageContext) -> Path:
    """Result of the latest training run (_2, _3 ...). repaired > clean > walls > splat.ply (stages/snap.best_ply)."""
    from .snap import train_ply as snapped
    return snapped(ctx)


def fill_settings(project) -> dict:
    return settings_record(project.cfg.fill, "fill", skip=("enabled",))


def fill_valid(project, paths) -> bool:
    """Whether fill/holes_backdrop.ply is usable: it exists, fill.json "source" is the same file (run folder/name) as
    the currently selected training result (best_ply; splat.ply when cleanup is off), and it is newer. 12-01: with
    cleanup off in LichtFeld, merge kept using an old fill built from the cleaned PLY."""
    import re
    from .snap import best_ply, chain_flags
    f = paths.fill_ply
    if not f.exists():
        return False
    t = project.cfg.train
    src = best_ply(paths.latest_train_run(t.trainer, t.preset), *chain_flags(project, paths))
    js = paths.fill / "fill.json"
    if js.exists():
        try:
            rj = schemas.read_json(js) or {}
        except Exception:  # noqa: BLE001
            rj = {}
        rec = rj.get("source")
        if rec and re.split(r"[\\/]", str(rec))[-2:] != [src.parent.name, src.name]:
            return False
        if settings_diff(rj.get("settings"), fill_settings(project)):    # fill.* changed: cheap, so redo
            return False
    return not src.exists() or f.stat().st_mtime >= src.stat().st_mtime


def model_dirs(ctx: StageContext) -> tuple[Path | None, Path]:
    """(COLMAP model folder, image folder). data_clean first, else data."""
    p = ctx.paths
    for root in (p.data_clean, p.data):
        m = colmap_io.find_model(root)
        if m is not None:
            return m, root / "images"
    return None, p.data_clean / "images"


def in_plan_coords(ctx: StageContext) -> bool:
    from .diagnose import model_in_plan_coords
    return ctx.project.has_space and model_in_plan_coords(ctx)


def make_fill(train: plyio.GaussianPly, model: Path, image_dir: Path, plan: schemas.Plan | None,
              holes_only: bool = True, log=lambda m: None, step: int = VIEW_STEP,
              thr: float = COVER_THR, rmul: float = RADIUS_MUL, wall_planes: list | None = None,
              wall_ids=None, wall_opts: dict | None = None,
              exclude: set[str] | None = None) -> tuple[plyio.GaussianPly, dict]:
    """Training PLY + COLMAP model (+ floor plan) -> (merged PLY, info).
    exclude: image names not used for colours (the training's held-out eval images, so the backdrop does not carry
    their colours into the scene the PSNR is measured on; geometry still uses every camera).
    If wall_planes is given (fill.walls = fitted), the old wall backdrop is dropped (holes_only ignored) and
    wall_backdrop.wall_backdrop discs are added behind the wall_ids walls. wall_planes = all planes for occlusion
    tests (model coords)."""
    cams = colmap_io.read_cameras(model / "cameras.bin")
    ims = colmap_io.read_images(model / "images.bin")
    pts = colmap_io.read_points3D(model / "points3D.bin")
    if not ims:
        raise ValueError("no registered images")
    C = np.array([-im["R"].T @ im["t"] for im in ims])
    log(f"images {len(ims)}, points {len(pts['xyz'])}")
    if plan is not None:
        rooms = bd.rooms_of_cameras(plan.rooms, C)
        sm = bd.samples_from_plan(rooms, C, pts["xyz"], log)
    else:
        down = np.array([im["R"].T @ [0, 1, 0] for im in ims])
        sm = bd.samples_from_points(C, down, pts["xyz"], pts["err"], log=log)
    log(f"backdrop samples {len(sm.P):,} (mode {sm.info['mode']})")
    ims_col = [im for im in ims if im["name"] not in exclude] if exclude else ims
    if exclude and not ims_col:
        log("warning: every image is an eval image; colouring the backdrop from all of them")
        ims_col = ims
    col = bd.colorize(sm, ims_col, cams[ims_col[0]["cam"]], image_dir, step, log, cams=cams)
    back = bd.to_splats(sm, col, train.names)
    fitted = wall_planes is not None
    hole = bd.hole_mask(train, back.xyz, sm.kind, thr, rmul, keep_walls=not (holes_only or fitted), log=log)
    parts = [train.data, back.data[hole]]
    info = dict(sm.info, samples=int(len(sm.P)), added=int(hole.sum()), train=int(train.n), holes_only=holes_only,
                walls="fitted" if fitted else ("off" if holes_only else "legacy"),
                eval_images_excluded=len(ims) - len(ims_col))
    if fitted:
        from ..colmap import model as cmodel
        from ..fillcore import wall_backdrop as wb
        m = cmodel.read_model(model)
        opts = dict(wall_opts or {})
        ids = wall_ids if wall_ids is not None else [p.id for p in wall_planes if p.kind in opts.get("kinds", ("wall",))]
        wback, winfo = wb.wall_backdrop(train, wall_planes, ids, m, image_dir, log=log, exclude_names=exclude, **opts)
        parts.append(wback.data)
        info["wall_backdrop"] = winfo
        info["added"] += int(wback.n)
    out = plyio.GaussianPly(np.concatenate(parts), list(train.comments))
    return out, info


def eval_images(project, paths, model: Path) -> tuple[set[str], str]:
    """(names, how) of the images the latest training held out for evaluation; empty when it trained on all.
    From its eval.json (eval_split, eval_list, eval_every); without one, from train.eval_split. The every-N rule
    counts registered images sorted by name, as Brush / LichtFeld do (trainers/evalsplit.py)."""
    t = project.cfg.train
    run = paths.latest_train_run(t.trainer, t.preset)
    try:
        ev = schemas.read_json(run / "eval.json") if (run / "eval.json").exists() else None
    except Exception:  # noqa: BLE001
        ev = None
    ev = ev if isinstance(ev, dict) else {}
    if not (ev["eval_split"] if "eval_split" in ev else t.eval_split):
        return set(), ""
    rec = ev.get("eval_list")
    if isinstance(rec, dict):
        return set(rec.get("stable", [])) | set(rec.get("extra", [])) | set(rec.get("dropped", [])), "pinned eval list"
    try:
        every = max(1, int(ev.get("eval_every") or 8))
    except (TypeError, ValueError):
        every = 8
    names = sorted(im["name"] for im in colmap_io.read_images(model / "images.bin"))
    return {n for i, n in enumerate(names) if i % every == 0}, f"every {every}th image"


def fitted_wall_planes(ctx: StageContext, model: Path) -> tuple[list | None, list[str] | None, str]:
    """(all planes, backdrop plane ids, reason) for fill.walls = fitted. (None, None, reason) if unusable.
    Conditions: wall feature applies to this section (plan coords, walls.enabled), planes.json came from the model
    fill uses, at least one fitted wall (fit source on the same basis as seed: fit/infer, plus fit_scaled with
    walls.seed_scaled). With fill.wall_floor_ceiling, also floor/ceiling ids fitted on the same basis (appended after
    walls)."""
    from .snap import load_planes
    from .walls import model_identity, seed_sources, walls_apply
    p = ctx.paths
    if not walls_apply(ctx):
        return None, None, "not a plan-coords section or walls.enabled off"
    if not p.planes_json.exists():
        return None, None, "walls/planes.json missing (run walls first)"
    try:
        planes, fit, d = load_planes(p)
    except Exception as e:  # noqa: BLE001
        return None, None, f"failed to read planes.json: {e}"
    if d.get("source_identity") != model_identity(model):
        return None, None, "planes.json model differs from the model fill uses"
    ok = seed_sources(ctx.project.cfg.walls)
    ids = [q.id for q in planes if q.kind == "wall" and (fit.get(q.id) or {}).get("source") in ok]
    if not ids:
        return None, None, f"no fitted walls (source {list(ok)})"
    if getattr(ctx.project.cfg.fill, "wall_floor_ceiling", False):
        ids += [q.id for q in planes if q.kind in ("floor", "ceiling") and (fit.get(q.id) or {}).get("source") in ok]
    return planes, ids, "ok"


def refit_from_splats(planes: list, ids: list[str], P: np.ndarray, op_logit: np.ndarray, max_scale: np.ndarray, *,
                      band: float = 0.5, bin_m: float = 0.02, peak_m: float = 0.03, min_frac: float = 0.25,
                      min_cover: float = 0.3, cell: float = 0.25, max_scale_m: float = 0.05, min_n: int = 500,
                      log=lambda m: None) -> tuple[list, list[str], list[dict]]:
    """Refit wall planes not in ids from training splats (plan coords P): small splats (longest axis <
    max_scale_m) inside the plane extent and within ±band; if the opacity-weighted normal-distance histogram peak
    ±peak_m holds >= min_frac of the weight and >= min_cover of plane cells have splats, move the plane to the peak
    (normal kept from plan = vertical). Returns (new planes, extended ids, records)."""
    from dataclasses import replace
    small = max_scale < max_scale_m
    w_all = 1.0 / (1.0 + np.exp(-op_logit))
    out, new_ids, recs = [], list(ids), []
    for q in planes:
        if q.kind != "wall" or q.id in ids:
            out.append(q)
            continue
        sd = q.signed_dist(P)
        m = small & (np.abs(sd) < band)
        if m.any():
            m[m] = q.contains_uv(q.uv(P[m]))
        n = int(m.sum())
        rec = {"id": q.id, "splats": n}
        if n < min_n:
            recs.append({**rec, "applied": False, "reason": f"{n} splats"})
            out.append(q)
            continue
        d, w = sd[m], w_all[m]
        hist, edges = np.histogram(d, bins=np.arange(-band, band + bin_m, bin_m), weights=w)
        k = int(np.argmax(hist))
        c0 = 0.5 * (edges[k] + edges[k + 1])
        near = np.abs(d - c0) < peak_m
        off = float(np.average(d[near], weights=w[near])) if near.any() else c0
        frac = float(w[np.abs(d - off) < peak_m].sum() / w.sum())
        uv = q.uv(P[m][np.abs(d - off) < peak_m])
        nu, nv = max(1, int(np.ceil(q.size[0] / cell))), max(1, int(np.ceil(q.size[1] / cell)))
        iu = np.clip((uv[:, 0] / cell).astype(int), 0, nu - 1)
        iv = np.clip((uv[:, 1] / cell).astype(int), 0, nv - 1)
        cover = len(set(zip(iu.tolist(), iv.tolist()))) / float(nu * nv)
        rec.update(offset_m=round(off, 4), peak_frac=round(frac, 3), cover=round(cover, 3))
        if frac < min_frac or cover < min_cover:
            recs.append({**rec, "applied": False, "reason": f"peak {frac:.0%} / covered cells {cover:.0%} too low"})
            out.append(q)
            continue
        out.append(replace(q, d=float(q.d + off), origin=np.asarray(q.origin, float) + off * np.asarray(q.n, float)))
        new_ids.append(q.id)
        recs.append({**rec, "applied": True})
        log(f"wall {q.id}: refit from splats ({off * 100:+.1f} cm from plan, peak {frac:.0%}, cells {cover:.0%})")
    return out, new_ids, recs


class Fill(Stage):
    name = "fill"

    def applies(self, ctx: StageContext) -> bool:
        # fill.enabled: false skips (merge doesn't use fill output either)
        return bool(ctx.project.cfg.fill.enabled)

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.fill_ply]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.fill]

    def is_done(self, ctx: StageContext) -> bool:
        # rerun if the input changed (e.g. cleanup turned off)
        return super().is_done(ctx) and fill_valid(ctx.project, ctx.paths)

    def run(self, ctx: StageContext) -> StageResult:
        src = train_ply(ctx)
        if not src.exists():
            return StageResult(False, f"no training result: {src} (run train first)")
        if ctx.paths.fill_ply.exists() and not fill_valid(ctx.project, ctx.paths):
            from ..colmap.runner import move_aside
            # move old results with a changed input aside, don't overwrite
            for old in (ctx.paths.fill_ply, ctx.paths.fill / "fill.json"):
                if old.exists():
                    ctx.log(f"input or fill settings changed, moved old {old.name} to {move_aside(old, 'prev').name}")
        model, image_dir = model_dirs(ctx)
        if model is None:
            return StageResult(False, "no COLMAP model (sparse/0) in data_clean/ or data/")
        plan = None
        if in_plan_coords(ctx):
            from ..colmap.scale_cue import plan_for_section
            plan, _ = plan_for_section(schemas.load_plan(ctx.project.plan_json), ctx.paths.colmap)
            ctx.log("plan-coords section: floor/ceiling from plan.json rooms")
        elif ctx.project.has_space:
            ctx.log("plan.json present but section not in plan coords (register.json mapper != pose_prior_mapper)"
                    "; estimating from points")
        fc = ctx.project.cfg.fill
        from ..config import fill_walls_mode
        mode = fill_walls_mode(fc)
        wall_planes = wall_ids = None
        if mode == "fitted":
            wall_planes, wall_ids, why = fitted_wall_planes(ctx, model)
            if wall_planes is None:
                ctx.log(f"wall backdrop skipped (fill.walls = fitted): {why}")
            else:
                ctx.log(f"backdrop discs: {len(wall_ids)} fitted planes {wall_ids} (judge {fc.wall_judge})")
        try:
            train = plyio.read(src)
            refit_recs = None
            if wall_planes is not None and getattr(fc, "wall_refit_splats", False):
                dd = train.data
                P = np.stack([dd["x"], dd["y"], dd["z"]], 1).astype(np.float64)
                ms = np.exp(np.max(np.stack([dd["scale_0"], dd["scale_1"], dd["scale_2"]], 1), 1))
                n0 = len(wall_ids)
                wall_planes, wall_ids, refit_recs = refit_from_splats(
                    wall_planes, wall_ids, P, np.asarray(dd["opacity"], float), ms,
                    band=float(fc.wall_refit_band), log=ctx.log)
                del P, ms
                ctx.log(f"walls refit from splats: {len(wall_ids) - n0}, backdrop planes: {len(wall_ids)}")
            excl, how = eval_images(ctx.project, ctx.paths, model)
            if excl:
                ctx.log(f"backdrop colours: {len(excl)} eval images left out ({how}, train.eval_split)")
            out, info = make_fill(train, model, image_dir, plan, fc.holes_only or mode != "legacy", ctx.log,
                                  exclude=excl or None,
                                  wall_planes=wall_planes, wall_ids=wall_ids,
                                  wall_opts=dict(behind=fc.wall_behind, spacing=fc.wall_spacing,
                                                 min_cover=fc.wall_min_cover, judge=fc.wall_judge,
                                                 novel_frac=fc.wall_novel_frac,
                                                 kinds=("wall", "floor", "ceiling") if fc.wall_floor_ceiling
                                                 else ("wall",)))
        except plyio.PlyError as e:
            return StageResult(False, f"fill failed: {e}")
        except ValueError as e:
            # the backdrop could not be estimated (few points, no floor, not a room-like scene): hole filling is an
            # extra, so pass the trained splats through unchanged instead of stopping the whole run
            ctx.log(f"warning: backdrop not built ({e}); passing the trained splats through unchanged")
            out = plyio.read(src)
            info = {"added": 0, "train": out.n, "skipped": str(e)}
        plyio.write(ctx.paths.fill_ply, out)
        schemas.write_json(ctx.paths.fill / "fill.json", {"version": 1, "source": str(src), "model": str(model),
                                                              "settings": fill_settings(ctx.project), **{
            k: v for k, v in info.items()}, **({"wall_refit_splats": refit_recs} if refit_recs is not None else {})})
        if info.get("skipped"):
            return StageResult(True, f"no backdrop added ({info['skipped']}); trained splats kept", [ctx.paths.fill_ply])
        return StageResult(True, f"added {info['added']:,} backdrop splats (training {info['train']:,})",
                           [ctx.paths.fill_ply])
