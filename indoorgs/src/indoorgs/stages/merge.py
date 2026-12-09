"""6. Merge (owner C, project scope). Final per-section PLY -> merged/building.ply + layout.json

Section PLY: valid train/<run>/finetune/splat_ft.ply > fill/holes_backdrop.ply > best_ply of the newest
train/<trainer>_<preset>[_N].
Section transform (model coordinates -> building coordinates, 4x4):
1. Spatially registered section (plan.json + section register.json mapper = pose_prior_mapper): already in floor plan
   coordinates -> identity.
   If walls.plan_align and walls/planes.json plan_align.apply, that similarity (fits route scale error and tilt to the
   measured floor plan using pairs of facing fitted planes, plan_align_matrix). source "floorplan+walls".
   Then (after the 12-01 real-video corridors 1 and 2; seams.py; merge.level_floor and seam_align on by default),
   in section order: floor leveling (splat floor plane -> plan floor_z, up to 3 deg tilt / 0.3 m height) -> yaw
   (dominant wall direction -> plan wall direction, up to seam_max_yaw) -> later sections shifted horizontally by
   cross-correlating seam wall slices with earlier sections (per axis, only when distinct, up to seam_max_shift).
   Recorded in layout.json sections[].level, seam, seam_correction_4x4. source gets "+seam".
   Sections overlapping near plan.json doors get a small rigid alignment (point-to-point ICP, rotation <= 3 deg,
   shift <= 0.3 m, no transform unless it improves, merge.door_icp). Only yaw and horizontal shift are used (height
   and tilt dropped, icp_dropped_z_m: with little overlap it actually skewed height by 12 cm). The first section is
   the reference; later sections are fitted to earlier ones.
2. Otherwise a user-provided merged/layout.json:
   - IndoorGS format {"version":1, "sections": {"<section>": {"matrix_4x4": [[..]]}}}
   - or tools/layout_v4.json format {"<key>": {"matrix_4x4": [[..]], ...}}. If keys differ from section names,
     map them with top-level "section_keys": {"<section>": "<key>"}. p_building = M[:3,:3] p + M[:3,3]
     (same formula as realign_layout.py).
     unity_fix_4x4 (a correction applied later in Unity coordinates) is not applied; noted in layout.json notes.
3. A single section gets the identity.
Split (merge.split = trajectory, default, 2+ sections): each splat is kept only by the section whose registered camera
centers are horizontally closer. Seams within split_band (0.5 m) of distance difference go to the section with more
cameras viewing the spot; split_bias {section: m} for manual correction (seams.split_owner).
Sections without cameras (registration model) keep everything. layout.json sections[].split gets kept/dropped.
Decided after applying the placement.
Old overlap crop (merge.crop_to_scope, off by default since 12-01: it also dropped out-of-room splats that gave walls
their color (black holes), and overlap remained when two sections owned the same room): per section, drop splat
centers outside the floor polygons + crop_margin of the scope rooms (scope.json, project.yaml rooms = "manual",
else rooms containing cameras = "auto", scope.py). Within door width/2 + crop_door of scope room door centers is
always kept. No height crop. layout.json sections[].crop records kept/dropped. When on, crop runs before the split.
Sections placed by layout.json (not plan coordinates) are not cropped.
Before writing, a user-provided layout.json is moved to merged/layout_input_<time>.json and kept.
Manual position (12-02, GUI "manual position adjust"): sections/<section>/manual_offset.json
{"dx", "dy", "yaw_deg", "pivot": [x, y]} is applied after the section transform (plan_align etc.) and before floor
leveling and seam alignment (plan coordinates x' = R(yaw)(x - pivot) + pivot + (dx, dy)).
Automatic seam alignment refines from there (a rough manual move is enough for offsets over 2.5 m).
layout.json sections[].manual, source "+manual".
If manual_offset.json is newer than building.ply, merge counts as not done. On re-run the old building.ply -> _prev_.
Seam image alignment (12-04, merge.seam_image_align on by default, colmap/seam_register.py): for a later section (B)
whose cameras, in the start placement including the manual position, are within seam_image_dist (3 m) of an earlier
section (A), seam images are attached to A's model with image_registrator to get a similarity S (B model -> A model),
and M_B = M_A S (joined to A's final placement after its floor leveling, ICP etc.). On success, B skips the plan
transform, floor leveling, wall direction, seam shift and door ICP (replaced by this). On failure (no COLMAP, too few
images, large residual, too far from the start placement), the old path is used.
layout.json sections[].seam_image_align, source gets "+seamimg". The start placement (floor plan, layout.json,
manual position) is only used to pick seam images and for the "too far" check -> the manual position and layout_v4
matrices can be rough. Temp work in merged/seam_work/<B>__<A>/ (section outputs untouched).
"""
from __future__ import annotations

import datetime as dt
import math
import shutil
import warnings
from pathlib import Path

import numpy as np

from .. import plyio, schemas, seams
from ..colmap import seam_register
from ..fillcore import align
from ..walls import planes
from .base import Stage, StageContext, StageResult

DOOR_RADIUS = 1.5      # splats within this horizontal distance of a door center are used for ICP (m)
ICP_MAX_PTS = 20000
ICP_MIN_PTS = 200


def section_ply(project, sec, paths) -> Path:
    """Valid fine-tune result (train/<run>/finetune/splat_ft.ply) > fill/holes_backdrop.ply > newest training (_2, _3 ...):
    filled > cleaned > wall-snapped > splat.ply (checks settings, time and inputs, stages/finetune.section_ply)."""
    from .finetune import section_ply as pick
    return pick(project, paths)


def read_layout(path: Path, names: list[str]) -> tuple[dict[str, np.ndarray], list[str]]:
    """{section: 4x4}, notes. Format in the module docstring."""
    d = schemas.read_json(path)
    notes = []
    if isinstance(d.get("sections"), dict):
        table, keys = d["sections"], {n: n for n in names}
        fmt = "indoorgs"
    else:
        table = {k: v for k, v in d.items() if isinstance(v, dict) and "matrix_4x4" in v}
        keys = {n: str(d.get("section_keys", {}).get(n, n)) for n in names}
        fmt = "layout_v4"
    out = {}
    for n in names:
        e = table.get(keys[n])
        if e is None:
            continue
        if fmt == "indoorgs" and str(e.get("source", "")).startswith("room_hint"):
            continue                          # room-hint placements are recomputed each time (captured room may change)
        # re-reading the last merge result: start placement before manual position / auto alignment
        # (else the final matrix, as before)
        M = np.array(e.get("input_matrix_4x4") or e["matrix_4x4"], float)
        plyio.similarity_parts(M)             # check it is a similarity (else ValueError)
        out[n] = M
        if "unity_fix_4x4" in e:
            notes.append(f"{n}: unity_fix_4x4 not applied (correction applied separately in Unity coordinates)")
    notes.insert(0, f"input layout format: {fmt}")
    return out, notes


def door_points(ply: plyio.GaussianPly, door, plan, seed: int = 0, matrix: np.ndarray | None = None) -> np.ndarray:
    """Splat centers within DOOR_RADIUS of a door center horizontally, floor to door height + 0.5 m, opacity > 0.5
    (max ICP_MAX_PTS).
    matrix: section placement (4x4, e.g. plan_align) applied before selecting (returned points are in that frame too)."""
    rooms = [r for r in plan.rooms if r.id in door.rooms]
    fz = min((r.floor_z for r in rooms), default=0.0)
    P = ply.xyz if matrix is None else align.apply(matrix, ply.xyz)
    m = (np.hypot(P[:, 0] - door.center[0], P[:, 1] - door.center[1]) < DOOR_RADIUS) \
        & (P[:, 2] > fz - 0.2) & (P[:, 2] < fz + door.height + 0.5) & (ply.opacity() > 0.5)
    Q = P[m]
    if len(Q) > ICP_MAX_PTS:
        Q = Q[np.random.default_rng(seed).choice(len(Q), ICP_MAX_PTS, replace=False)]
    return Q


def refine_at_doors(names: list[str], door_pts: dict[str, dict[str, np.ndarray]], log=lambda m: None,
                    fixed: set | None = None, **icp_kw) -> dict[str, tuple[np.ndarray, dict]]:
    """door_pts[section][door id] = points. First section is the reference; later sections are fitted to earlier ones.
    fixed: sections not fitted (seam-image-aligned; still used as reference for others).
    Returns {section: (correction 4x4, record)}"""
    out: dict[str, tuple[np.ndarray, dict]] = {}
    for i, n in enumerate(names):
        if i == 0:
            out[n] = (np.eye(4), {"icp": "reference section"})
            continue
        if fixed and n in fixed:
            out[n] = (np.eye(4), {"icp": "skipped: seam-image-aligned"})
            continue
        best = None
        for m in names[:i]:
            for did, P in door_pts.get(n, {}).items():
                Q = door_pts.get(m, {}).get(did)
                if Q is None or len(P) < ICP_MIN_PTS or len(Q) < ICP_MIN_PTS:
                    continue
                k = min(len(P), len(Q))
                if best is None or k > best[0]:
                    best = (k, m, did)
        if best is None:
            out[n] = (np.eye(4), {"icp": "no overlapping door"})
            continue
        _, m, did = best
        T, info = align.icp(door_pts[n][did], align.apply(out[m][0], door_pts[m][did]), **icp_kw)
        rec = {"icp_door": did, "icp_to": m, **info}
        if T is None:
            log(f"{n}: door {did}: ICP to {m} skipped ({info.get('reason')})")
            out[n] = (np.eye(4), rec)
        else:
            log(f"{n}: door {did}: ICP to {m} (rot {info['rot_deg']} deg, shift {info['trans']} m, "
                f"median dist {info['median_before']} -> {info['median_after']})")
            out[n] = (T, rec)
    return out


def plan_align_matrix(project, paths) -> tuple[np.ndarray | None, str]:
    """walls/planes.json plan_align of a plan-coordinate section
    (fitted planes -> plan planes similarity, walls/plan_align.py).
    Used when: walls.plan_align is on, planes.json exists with plan_align.apply, and the source model id in planes.json
    matches the current data_clean (else data) (same model coordinates as the trained PLY). Returns (4x4 or None, reason)."""
    if not project.cfg.walls.plan_align:
        return None, "walls.plan_align off"
    if not paths.planes_json.exists():
        return None, "no walls/planes.json"
    try:
        d = schemas.read_json(paths.planes_json)
    except Exception as e:  # noqa: BLE001
        return None, f"planes.json read failed: {e}"
    pal = d.get("plan_align") or {}
    if not pal:
        return None, "no plan_align in planes.json (re-run walls)"
    if not pal.get("apply"):
        return None, "not applied: " + str(pal.get("message", ""))
    from .walls import model_identity
    src = paths.data_clean if (paths.data_clean / "sparse" / "0").exists() else paths.data
    if d.get("source_identity") != model_identity(src / "sparse" / "0"):
        return None, "planes.json model differs from current data_clean (re-run walls)"
    M = np.asarray(pal["matrix_4x4"], float)
    plyio.similarity_parts(M)
    return M, (f"scale {pal.get('scale')}, rot {pal.get('rot_deg')} deg, shift {pal.get('shift_m')} m, "
               f"plane residual RMS {pal.get('rms_before_m')} -> {pal.get('rms_after_m')} m")


def scope_rooms(sec, paths, plan, log=lambda m: None) -> tuple[list[str], str, dict]:
    """Crop scope rooms. Manual (scope.resolve) > walls/planes.json rooms (auto-generated) > camera positions. Record dict."""
    from .. import scope
    rooms, source, rec = scope.resolve(plan, sec, paths, None, log)      # rooms = [] unless manual
    if source == "manual":
        return rooms, source, rec
    if paths.planes_json.exists():
        try:
            d = schemas.read_json(paths.planes_json)
            if d.get("rooms_source", "auto") == "auto" and d.get("rooms"):
                ok, _ = scope.check_rooms(plan, d["rooms"])
                if ok:
                    return ok, "auto", {"rooms_source": "auto", "basis": "walls/planes.json"}
        except Exception:  # noqa: BLE001
            pass
    from ..walls.planes import rooms_for_cameras
    C = scope.camera_centers(paths)
    if C is None or not len(C):
        return [], "auto", {"rooms_source": "auto", "basis": "no cameras (no registration model)"}
    return rooms_for_cameras(plan, C), "auto", {"rooms_source": "auto", "basis": "cameras"}


def crop_mask(P: np.ndarray, plan, rooms, margin: float, door_m: float) -> tuple[np.ndarray, list[str]]:
    """Points P (N, 3) in plan coordinates inside room floor polygons + margin, or near those rooms' doors
    (door width/2 + door_m). (mask, door ids)"""
    from ..walls.planes import DOOR_TOL_ROOM, in_polygon
    keep = np.zeros(len(P), bool)
    polys = [r.floor for r in plan.rooms if r.id in rooms]
    for poly in polys:
        keep |= in_polygon(P[:, 0], P[:, 1], poly, margin)
    doors = []
    for d in plan.doors:
        mine = bool(set(d.rooms) & set(rooms)) if d.rooms else any(
            in_polygon(np.array([d.center[0]]), np.array([d.center[1]]), poly, DOOR_TOL_ROOM)[0] for poly in polys)
        if mine:
            keep |= np.hypot(P[:, 0] - d.center[0], P[:, 1] - d.center[1]) < d.width / 2 + door_m
            doors.append(d.id)
    return keep, doors


def section_geometry(secs, layout: dict) -> tuple[dict, dict]:
    """Per section, fitted planes (walls/planes.json, source fit/fit_scaled) and median camera xy, moved by the current
    placement (layout matrix). Returns ({section: [Plane]}, {section: (x, y)}). Sections without planes.json or model
    are skipped (for known_length and consistency checks)."""
    from ..colmap import known_length as kl
    from ..colmap import model as cm
    from ..walls.plan_align import apply_to_plane
    sp, ref = {}, {}
    for sec, paths in secs:
        if sec.name not in layout:
            continue
        M = np.asarray(layout[sec.name]["matrix"], float)
        try:
            if paths.planes_json.exists():
                d = schemas.read_json(paths.planes_json)
                fit = {f["id"]: f for f in d.get("fit", [])}
                pl = [planes.plane_from_json(q) for q in d["planes"]
                      if (fit.get(q["id"]) or {}).get("source") in kl.MEASURE_SOURCES]
                if pl:
                    sp[sec.name] = [apply_to_plane(M, q) for q in pl]
            mdir = next((dd / "sparse" / "0" for dd in (paths.data_clean, paths.data)
                         if (dd / "sparse" / "0" / "images.bin").exists()), None)
            if mdir is not None:
                ims = cm._read_images_bin(mdir / "images.bin")
                if ims:
                    C = np.array([im.center for im in ims.values()]) @ M[:3, :3].T + M[:3, 3]
                    ref[sec.name] = (float(np.median(C[:, 0])), float(np.median(C[:, 1])))
            if sec.name not in ref and sec.name in sp:        # no model: floor plane center (else mean plane origin)
                fl = [q for q in sp[sec.name] if q.kind == "floor"]
                c = (fl[0].point(fl[0].size[0] / 2, fl[0].size[1] / 2) if fl
                     else np.mean([q.point(q.size[0] / 2, q.size[1] / 2) for q in sp[sec.name]], 0))
                ref[sec.name] = (float(c[0]), float(c[1]))
        except Exception:  # noqa: BLE001  (measurement for the record only; do not stop merge)
            continue
    return sp, ref


def _scaled(sp: dict, ref: dict, f: float) -> tuple[dict, dict]:
    from ..walls.plan_align import apply_to_plane
    if f == 1.0:
        return sp, ref
    S = np.diag([f, f, f, 1.0])
    return ({k: [apply_to_plane(S, q) for q in v] for k, v in sp.items()},
            {k: (v[0] * f, v[1] * f) for k, v in ref.items()})


def scale_correction(project, secs, on_plan: list[str], layout: dict, log=lambda m: None) -> dict:
    """Real scale (colmap/scale_cue.py, colmap/known_length.py). Returns the layout.json "scale" record.
    If "applied", every section transform is preceded by scaling by factor about the origin (floor z = 0 unchanged).
    1. If scale.known_length (tape measurements) exists, use only that (first; independent of plan source and
       scale.auto). Per-item residuals recorded.
    2. Otherwise as before: if the plan scale is estimated (plan.json source.scale) and scale.auto, collect
       per-section camera height cues (register.json scale_cue.cue.k = model/real) times the section transform
       scale (plan_align, ICP) as plan/real k_i, combine with the plan estimate prior (scale_cue.combine),
       factor = 1/k.
    Always: ceiling height / corridor width consistency check across sections in the final placement
    ("consistency", warn if > 2% apart)."""
    sp, ref = section_geometry(secs, layout)
    rec = _scale_correction(project, secs, on_plan, layout, log, sp, ref)
    f = float(rec.get("factor") or 1.0) if rec.get("applied") else 1.0
    from ..colmap import known_length as kl
    con = kl.consistency(*_scaled(sp, ref, f), tol=project.cfg.scale.consistency_tol)
    rec["consistency"] = con
    if con.get("warn"):
        log("warning: " + con["warn"])
    elif con.get("message"):
        log(con["message"])
    return rec


def _known(project, sp: dict, ref: dict, log) -> dict | None:
    from ..colmap import known_length as kl
    entries = project.cfg.scale.known_length or []
    if not entries:
        return None
    cur = 1.0
    if project.layout_json.exists():          # last merge result (for items without building_factor)
        try:
            ps = schemas.read_json(project.layout_json).get("scale") or {}
            cur = float(ps.get("factor") or 1.0) if ps.get("applied") else 1.0
        except Exception:  # noqa: BLE001
            cur = 1.0
    items = [kl.measure(e, sp, ref, cur) for e in entries]
    for it in items:
        if it.get("error"):
            log(f"warning: tape {it['kind']} {it['value_m']} m: {it['error']}")
        elif it.get("warn"):
            log(f"note: tape {it['kind']}: {it['warn']}")
    comb = kl.combine(items)
    return {"items": items, **(comb or {"used": 0})}


def _scale_correction(project, secs, on_plan: list[str], layout: dict, log, sp: dict, ref: dict) -> dict:
    from ..colmap import scale_cue
    from ..space import plan_scale
    known = _known(project, sp, ref, log)
    if known and known.get("used"):
        out = {"applied": True, "source": "known_length", "factor": known["factor"], "k": known["k"],
               "message": known["message"], "known_length": known}
        log(known["message"])
        for it in known["items"]:
            if it.get("k"):
                log(f"  {it['kind']} measured {it['value_m']} m, corrected {it['after_m']} m ({it['resid_pct']:+.1f}%) [{it['how']}]")
        return out
    if not (project.has_space and on_plan):
        out = {"applied": False, "reason": "no plan-coordinate section"}
        if known:
            out["known_length"] = known
            out["warn"] = "no tape measurement usable (layout.json scale.known_length errors), scale unchanged"
        return out
    plan = schemas.load_plan(project.plan_json)
    pinfo = plan_scale.plan_scale_info(plan.source)
    cues, per = [], {}
    for sec, paths in secs:
        if sec.name not in on_plan:
            continue
        f = paths.colmap / "register.json"
        rec = (schemas.read_json(f).get("scale_cue") or {}) if f.exists() else {}
        cue = rec.get("cue")
        if not cue:
            per[sec.name] = {"used": False, "reason": rec.get("reason", "no camera height record (re-run register)")}
            continue
        sM = float(np.cbrt(np.linalg.det(np.asarray(layout[sec.name]["matrix"], float)[:3, :3])))
        k = float(cue["k"]) * sM
        cues.append({"k": k, "rel_sigma": float(cue["rel_sigma"])})
        per[sec.name] = {"used": True, "k_model": cue["k"], "section_scale": round(sM, 5), "k_plan": round(k, 5),
                         "rel_sigma": cue["rel_sigma"], "h_model": cue.get("h_model"), "h_assumed": cue.get("h_assumed")}
    comb = scale_cue.combine(pinfo["rel_sigma"], cues)
    out = {"plan_scale": pinfo, "sections": per, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in comb.items()}}
    if known:          # tape items given but none measured -> record and fall back
        out["known_length"] = known
        out["known_warn"] = "no tape measurement usable (layout.json scale.known_length.items errors), using camera height/plan"
        log("warning: " + out["known_warn"])
    if pinfo["source"] == "measured":
        out.update(applied=False, factor=1.0, reason="plan is measured scale (unchanged; camera height for checking only)")
        if cues and abs(math.log(comb.get("k_cues", 1.0))) > 0.15:
            out["warn"] = f"camera height gives plan scale x{comb['k_cues']:.2f}: check plan dimensions or path.json camera_height"
            log("note: " + out["warn"])
        return out
    if not project.cfg.scale.auto:
        out.update(applied=False, factor=1.0, reason="scale.auto off")
        return out
    if not cues:
        out.update(applied=False, factor=1.0, reason=comb["message"])
        log("warning: " + comb["message"])
        return out
    out["applied"] = True
    log(comb["message"])
    return out


MANUAL_OFFSET = "manual_offset.json"


def manual_matrix(paths) -> tuple[np.ndarray | None, dict]:
    """sections/<section>/manual_offset.json -> (plan-coordinate 4x4, record). (None, record) if missing or all zero."""
    f = paths.root / MANUAL_OFFSET
    if not f.exists():
        return None, {}
    d = schemas.read_json(f)
    dx, dy, yaw = float(d.get("dx", 0.0)), float(d.get("dy", 0.0)), float(d.get("yaw_deg", 0.0))
    piv = [float(v) for v in (d.get("pivot") or [0.0, 0.0])[:2]]
    rec = {"dx": dx, "dy": dy, "yaw_deg": yaw, "pivot": piv}
    if abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(yaw) < 1e-9:
        return None, rec
    M = seams.rot_z(yaw, (piv[0], piv[1], 0.0))
    M[0, 3] += dx
    M[1, 3] += dy
    return M, rec


def convert_input_layout(pr, mats: dict, plan, secmap: dict, log=lambda m: None) -> tuple[dict, dict | None]:
    """For layout_v4 input: up axis y-down -> z-up, old building -> plan (placement.convert_layout). Other formats unchanged."""
    from .. import placement, scope
    d = schemas.read_json(pr.layout_json)
    if isinstance(d.get("sections"), dict) or not mats:
        return mats, None
    mc = pr.cfg.merge

    def rooms_of(n):
        try:
            return scope.manual_rooms(*secmap[n])[0]
        except Exception:  # noqa: BLE001
            return []

    def cams_of(n):
        c = seams.section_cameras(secmap[n][1])
        return None if c is None else c[0]
    return placement.convert_layout(d, mats, has_plan=plan is not None, axes_mode=mc.layout_axes,
                                    to_plan_mode=mc.layout_to_plan, plan=plan, rooms_of=rooms_of, cameras_of=cams_of,
                                    log=log)


def plan_camera_height(models_paths, log=lambda m: None) -> tuple[float | None, dict]:
    """Median camera height above the floor (model units = plan units) of plan-coordinate sections."""
    from ..colmap import model as cmodel, scale_cue
    hs, rec = [], {}
    for name, paths in models_paths:
        model = None
        for src in (paths.data_clean, paths.data):
            try:
                model = cmodel.read_model(src / "sparse" / "0")
                break
            except FileNotFoundError:
                continue
        if model is None or not model.images or not model.points:
            rec[name] = "no model"
            continue
        ims = sorted(model.images.values(), key=lambda im: im.name)
        C = np.array([im.center for im in ims])
        pts = list(model.points.values())
        X = np.array([q.xyz for q in pts])
        tl = np.array([len(q.track) for q in pts])
        meas = scale_cue.measure_floor(C, X, tl, 1.0)
        if meas.get("ok") and meas.get("cam_height", 0) > 0:
            hs.append(float(meas["cam_height"]))
            rec[name] = round(float(meas["cam_height"]), 4)
        else:
            rec[name] = meas.get("reason", "not measured")
    return (float(np.median(hs)) if hs else None), rec


def splat_cam_height(ply, M: np.ndarray, C: np.ndarray, radius: float = 0.6) -> dict:
    """Camera height above the floor on trained splats (building units after M). C: camera centers (section coords).
    Floor = strongest 2 cm peak of the absolute z of opaque splats within radius (horizontal) of a camera, 0.3~4
    units below the median camera z (strongest, not lowest: floor reflections make a weaker copy below the floor).
    Absolute z, not z relative to the nearest camera: a handheld camera goes up and down 0.7~1.3 along the path and
    that smeared the relative peak (corridor12 gave 1.20 instead of 1.01).
    Camera height = median camera z - floor z."""
    from ..colmap import scale_cue
    P = align.apply(M, seams.read_cloud(ply))
    Cw = align.apply(M, np.asarray(C, float))
    _, d = scale_cue._nearest_cam(P[:, :2], Cw[:, :2])
    cz = float(np.median(Cw[:, 2]))
    z = P[d < radius, 2]
    sel = z[(z >= cz - 4.0) & (z <= cz - 0.3)]
    if len(sel) < 200:
        return {"ok": False, "reason": f"only {len(sel)} splats below the cameras"}
    e = np.arange(cz - 4.0, cz - 0.3 + 0.02, 0.02)
    h, e = np.histogram(sel, e)
    hs = np.convolve(h, np.array([1, 2, 3, 2, 1.0]) / 9, mode="same")
    f0 = e[int(np.argmax(hs))] + 0.01
    f = float(np.median(sel[np.abs(sel - f0) <= 0.06]))
    return {"ok": True, "cam_height": round(cz - f, 4), "floor_z": round(f, 4), "n": int(len(sel))}


def _section_cams(paths) -> np.ndarray | None:
    from ..colmap import model as cmodel
    for src in (paths.data_clean, paths.data):
        try:
            m = cmodel.read_model(src / "sparse" / "0")
        except FileNotFoundError:
            continue
        if m.images:
            return np.array([im.center for im in sorted(m.images.values(), key=lambda im: im.name)])
    return None


def rescale_rooms(names, on_plan, layout, plys, secmap, log=lambda m: None, k_lim=(0.6, 1.6)) -> dict:
    """merge.room_scale_splats: scale each room_hint section about its floor point under its camera centroid so its
    splat camera height equals the median of the plan sections'. Returns a record (also put in layout[n])."""
    refs = {}
    for n in on_plan:
        C = _section_cams(secmap[n][1])
        if C is None:
            continue
        r = splat_cam_height(plys[n], layout[n]["matrix"], C)
        if r["ok"]:
            refs[n] = r["cam_height"]
    rec = {"ref": refs}
    if not refs:
        log("room scale (splats): no plan-section camera height measured, rooms unchanged")
        return rec
    h_ref = float(np.median(list(refs.values())))
    rec["h_ref"] = round(h_ref, 4)
    for n in names:
        if n in on_plan or not layout.get(n, {}).get("source", "").startswith("room_hint"):
            continue
        C = _section_cams(secmap[n][1])
        if C is None:
            continue
        M = layout[n]["matrix"]
        r = splat_cam_height(plys[n], M, C)
        if not r["ok"]:
            log(f"{n}: room scale (splats) not measured ({r['reason']}), unchanged")
            continue
        k = h_ref / r["cam_height"]
        r["k"] = round(k, 4)
        if not k_lim[0] <= k <= k_lim[1]:
            r["applied"] = False
            log(f"{n}: room scale (splats) x{k:.3f} outside {k_lim}, unchanged (camera height {r['cam_height']} vs "
                f"plan sections {h_ref:.3f})")
        else:
            Cw = align.apply(M, C)
            piv = np.array([*np.median(Cw[:, :2], 0), r["floor_z"]])
            S = np.eye(4)
            S[:3, :3] *= k
            S[:3, 3] = piv - k * piv
            layout[n]["matrix"] = S @ M
            r["applied"], r["pivot"] = True, [round(float(v), 4) for v in piv]
            log(f"{n}: room scale (splats) x{k:.3f}: camera height {r['cam_height']} -> {h_ref:.3f} (plan sections "
                f"{refs})")
        layout[n]["room_scale"] = r
        rec[n] = r
    return rec


def room_hint_section(pr, sec, paths, plan, log=lambda m: None,
                      h_cam: float | None = None) -> tuple[np.ndarray | None, dict]:
    """Section without placement: if a captured room (manual) is set, place roughly with placement.room_hint
    (refined by seam image alignment). h_cam: camera height in plan units (None = register.route_free_camera_height)."""
    from .. import placement, scope
    from ..colmap import model as cmodel
    try:
        ids = scope.manual_rooms(sec, paths)[0]
    except Exception as e:  # noqa: BLE001
        return None, {"applied": False, "reason": str(e)}
    if not ids:
        return None, {"applied": False, "reason": "no captured room chosen"}
    model = None
    for src in (paths.data_clean, paths.data):
        try:
            model = cmodel.read_model(src / "sparse" / "0")
            break
        except FileNotFoundError:
            continue
    if model is None:
        return None, {"applied": False, "reason": "no registration model"}
    reg = schemas.read_json(paths.colmap / "register.json") if (paths.colmap / "register.json").exists() else {}
    h = float(h_cam) if h_cam else float(pr.cfg.register.route_free_camera_height)
    M, rec = placement.room_hint_model(model, plan, ids, h_cam=h)
    rec["cam_height_used"] = round(h, 4)
    if M is not None:
        rec["register_mode"] = reg.get("mode")
        log(f"{sec.name}: rough placement in captured room {ids} (yaw {rec['yaw_deg']} deg, wall fit {rec['fit']:.0%}, "
            f"scale x{rec['scale']}" + (", 180° flip similar, check seam alignment/manual position"
                                        if rec.get("ambiguous") else "") + ")")
    else:
        log(f"{sec.name}: captured-room placement failed ({rec.get('reason')})")
    return M, rec


class _Points:
    """Lightweight point set for door_points (avoids reading the whole PLY)."""

    def __init__(self, xyz: np.ndarray, opacity_logit: np.ndarray):
        self.xyz, self._o = xyz, opacity_logit

    def opacity(self) -> np.ndarray:
        return seams.sigmoid(self._o)


def align_sections(on_plan: list[str], plys: dict, layout: dict, plan, mc, log=lambda m: None,
                   img: dict | None = None) -> None:
    """Per plan-coordinate section (in order): floor leveling -> yaw (plan wall direction) -> seam shift against
    earlier sections.
    Prepended to layout[n]["matrix"] and recorded in layout[n]["level"], ["seam"] (see seams.py docstring).
    img {section: (reference section, S)}: seam-image-aligned sections get M = M_ref S and skip the three steps
    (still a reference for later shifts)."""
    placed: list[np.ndarray] = []
    for n in on_plan:
        if img and n in img:
            ref, S = img[n]
            layout[n]["matrix"] = layout[ref]["matrix"] @ S
            layout[n]["seam"] = {"skipped": f"seam image alignment (attached to {ref})"}
            if mc.seam_align:
                placed.append(seams.wall_band(align.apply(layout[n]["matrix"], seams.read_cloud(plys[n])), plan))
            continue
        M0 = layout[n]["matrix"]
        P = align.apply(M0, seams.read_cloud(plys[n]))
        T = np.eye(4)
        if mc.level_floor:
            L, rec = seams.level_floor(P, plan)
            layout[n]["level"] = rec
            if rec.get("applied"):
                T, P = L @ T, align.apply(L, P)
                log(f"{n}: floor level (tilt {rec['tilt_deg']} deg, dz {rec['dz_m']:+.3f} m, {rec['cells']} floor cells)")
            else:
                log(f"{n}: floor level skipped ({rec.get('reason')})")
        if mc.seam_align:
            Q = seams.wall_band(P, plan)
            ref = np.concatenate(placed) if placed else None
            yaw, yrec = seams.yaw_to_plan(Q, plan, mc.seam_max_yaw)
            srec: dict = {"yaw": yrec}
            if yaw:
                near = Q[seams._dilated_mask(Q, ref, mc.seam_max_shift + 0.5)] if ref is not None else Q[:0]
                piv = (near if len(near) >= 500 else Q).mean(0)
                R = seams.rot_z(yaw, piv)
                T, P, Q = R @ T, align.apply(R, P), align.apply(R, np.c_[Q, np.zeros(len(Q))])[:, :2]
                yrec["pivot"] = [round(float(v), 3) for v in piv]
                log(f"{n}: yaw {yaw:+.2f} deg (wall {yrec['wall_deg']} deg -> plan {yrec['plan_deg']}, pivot {yrec['pivot']})")
            elif yrec.get("reason"):
                log(f"{n}: yaw skipped ({yrec['reason']})")
            if ref is not None and "over limit" in str(yrec.get("reason", "")):
                srec["shift"] = {"applied": False, "reason": "yaw over limit, not rotated; wall slice correlation untrusted"}
                log(f"{n}: seam shift skipped (yaw over limit)")
            elif ref is not None:
                axis = yrec["wall_deg"] + yaw if "wall_deg" in yrec else (seams.plan_angles(plan) or [0.0])[0]
                d, shrec = seams.seam_shift(Q, ref, axis, mc.seam_max_shift)
                srec["shift"] = shrec
                if shrec.get("applied"):
                    S = np.eye(4)
                    S[:2, 3] = d
                    T, Q = S @ T, Q + d
                    log(f"{n}: seam wall shift {shrec['shift_m']} m (per-axis peak ratio {shrec['ratio_uv']})")
                else:
                    log(f"{n}: seam shift skipped ({shrec.get('reason')})")
            layout[n]["seam"] = srec
            placed.append(Q)
        if not np.allclose(T, np.eye(4)):
            layout[n]["matrix"] = T @ M0
            layout[n]["source"] += "+seam"
            layout[n]["seam_correction_4x4"] = [[round(float(v), 8) for v in row] for row in T]


def _seam_leaves_room(n: str, cams_start, lay: dict, M_new: np.ndarray, plan, min_in: float = 0.4,
                      max_drop: float = 0.2) -> str | None:
    """Reason if a section placed by captured room (room_hint) leaves that room after image alignment
    (12-07 final_v2 room4: attached to a similar other door, 90% of cameras in the corridor, 3% in the room).
    Rejected if the in-room fraction drops by more than max_drop from the start placement and is below min_in."""
    from ..walls.planes import in_polygon
    ids = set((lay.get("room_hint") or {}).get("rooms") or [])
    rooms = [r for r in plan.rooms if r.id in ids]
    if not rooms or cams_start is None:
        return None
    C0 = np.asarray(cams_start, float)
    M0 = np.asarray(lay["matrix"], float)
    C_model = (C0 - M0[:3, 3]) @ np.linalg.inv(M0[:3, :3]).T
    C1 = C_model @ np.asarray(M_new, float)[:3, :3].T + np.asarray(M_new, float)[:3, 3]

    def frac(C):
        k = np.zeros(len(C), bool)
        for r in rooms:
            k |= in_polygon(C[:, 0], C[:, 1], r.floor, 0.1)
        return float(k.mean())
    f0, f1 = frac(C0), frac(C1)
    if f1 < min_in and f1 < f0 - max_drop:
        return (f"left captured room {sorted(ids)} ({f0:.0%} -> {f1:.0%} in room, likely a similar door)"
                ", rejected")
    return None


def image_seams(names: list[str], secmap: dict, layout: dict, plan, cfg, root: Path,
                log=lambda m: None) -> dict[str, tuple[str, np.ndarray]]:
    """Seam image alignment (module docstring, colmap/seam_register.py). For each later section, try up to two
    earlier sections whose cameras are within seam_image_dist in the start placement (or both have cameras near
    the same plan door), most nearby cameras first.
    Returns {section: (reference section, S = section model -> reference model 4x4)}.
    Recorded in layout[n]["seam_image_align"]."""
    from scipy.spatial import cKDTree
    mc = cfg.merge
    out: dict[str, tuple[str, np.ndarray]] = {}
    if not mc.seam_image_align or len(names) < 2:
        return out
    opts = seam_register.Opts(dist=float(mc.seam_image_dist), max_images=int(mc.seam_image_max),
                              min_images=int(mc.seam_image_min), max_resid=float(mc.seam_image_max_resid),
                              max_change=float(mc.seam_image_max_change))
    srcs = {n: seam_register.section_source(n, secmap[n][1]) for n in names}
    cams = {}
    for n in names:
        c = seams.section_cameras(secmap[n][1]) if srcs[n] is not None else None
        cams[n] = None if c is None else seams.place_cameras(c, layout[n]["matrix"])[0]
    doors = [(d.id, tuple(d.center[:2])) for d in plan.doors] if plan is not None else None

    def near_door(C) -> set:
        return {did for did, c in (doors or []) if np.any(np.hypot(C[:, 0] - c[0], C[:, 1] - c[1]) < opts.dist)}
    for i, n in enumerate(names):
        if i == 0:
            continue
        if cams[n] is None:
            layout[n]["seam_image_align"] = {"applied": False, "reason": "no registration model"}
            continue
        cand = []
        for m in names[:i]:
            if cams[m] is None:
                continue
            close = int((cKDTree(cams[m][:, :2]).query(cams[n][:, :2])[0] < opts.dist).sum())
            if close or (near_door(cams[m]) & near_door(cams[n])):
                cand.append((close, m))
        if not cand:
            layout[n]["seam_image_align"] = {"applied": False,
                                             "reason": f"no earlier section with cameras within {opts.dist} m (start placement)"}
            continue
        cand.sort(key=lambda t: -t[0])
        tried = []
        for _, m in cand[:2]:
            S, rec = seam_register.align_pair(cfg.tools.colmap, srcs[m], srcs[n], layout[m]["matrix"], layout[n]["matrix"],
                                              root / seam_register.SEAM_DIR / f"{n}__{m}", opts, log,
                                              cfg.register.extract_args, cfg.register.match_args, doors)
            if S is not None and plan is not None:
                why = _seam_leaves_room(n, cams[n], layout[n], layout[m]["matrix"] @ S, plan)
                if why:
                    rec = {**rec, "applied": False, "reason": why}
                    S = None
            if S is not None:
                out[n] = (m, S)
                layout[n]["seam_image_align"] = rec
                vs = rec.get("vs_start", {})
                log(f"{n}: seam image alignment -> {m} ({rec.get('inliers')} inliers of {rec.get('registered_b')} B images, "
                    f"resid {rec['resid_cm']['rms']} cm / {rec['resid_deg']['median']} deg, vs start {vs.get('shift_m')} m, "
                    f"rot {vs.get('rot_deg')} deg, scale x{vs.get('scale_ratio')})")
                break
            tried.append(rec)
            log(f"{n}: seam image alignment ({m}) rejected: {rec.get('reason')}")
        else:
            layout[n]["seam_image_align"] = {**tried[0], "applied": False,
                                             "tried": [t.get("ref") for t in tried]}
    return out


def split_sections(names: list[str], plys: dict, layout: dict, secmap: dict, masks: dict, mc, notes: list,
                   log=lambda m: None) -> None:
    """Masks keeping each splat only in the section whose camera centers are horizontally closer
    (seams.split_owner). Sections without cameras (registration model) cannot own and keep all their splats. layout[n]["split"] gets kept/dropped."""
    cams = []
    for n in names:
        c = seams.section_cameras(secmap[n][1])
        cams.append(None if c is None else seams.place_cameras(c, layout[n]["matrix"]))
    have = [n for n, c in zip(names, cams) if c is not None]
    if len(have) < 2:
        notes.append(f"no split: fewer than two sections with cameras (registration model) ({have})")
        return
    bias = [float(mc.split_bias.get(n, 0.0)) for n in names]
    # pass 1: owner per section (in placed coordinates)
    pts, owners, recs = {}, {}, {}
    for i, n in enumerate(names):
        if cams[i] is None:
            continue
        pts[n] = align.apply(layout[n]["matrix"], plyio.read_xyz(plys[n]))
        owners[n], recs[n] = seams.split_owner(pts[n], cams, mc.split_band, bias)
    forced = {}
    if getattr(mc, "split_floor", False):
        forced = floor_ownership(names, pts, plys, cams, owners, float(mc.split_floor_cell), log)
    # pass 2 (12-05 hole diagnosis): splats handed to another owner are dropped only if that owner actually kept
    # splats there (within split_cover m). Dropping splats other sections lack, like the 'backdrop' behind walls,
    # makes semi-transparent surfaces see-through (corridor 2: 270k dropped).
    cover = float(getattr(mc, "split_cover", 0.0) or 0.0)
    # Within 3D split_cover_cam_m of the walked path (all section camera centers) is open corridor air -> not kept
    # (merge_v4: floating seam blobs came back).
    # 3D distance: merge_v5 used horizontal distance and also erased the backdrop under the floor below the path
    # (more pink floor).
    near_m = float(getattr(mc, "split_cover_cam_m", 0.0) or 0.0)
    trees, camtree = {}, None
    if cover > 0:
        from scipy.spatial import cKDTree
        if near_m > 0:
            camtree = cKDTree(np.concatenate([c[0][:, :3] for c in cams if c is not None]))
        for i, n in enumerate(names):
            if n in owners:
                own = owners[n] == i
                trees[i] = cKDTree(pts[n][own]) if own.any() else None
    for i, n in enumerate(names):
        if cams[i] is None:
            layout[n]["split"] = {"applied": False, "reason": "no registration model (all kept)"}
            notes.append(f"{n}: no split (no registration model)")
            continue
        owner, rec, P = owners[n], recs[n], pts[n]
        keep = owner == i
        rescued = 0
        if cover > 0:
            for j, t in trees.items():
                if j == i:
                    continue
                cand = np.flatnonzero(owner == j)
                if not len(cand):
                    continue
                if t is None:
                    lone = cand
                    if camtree is not None:
                        dc, _ = camtree.query(P[lone, :3], k=1)
                        lone = lone[dc > near_m]
                    keep[lone] = True
                    rescued += len(lone)
                    continue
                d, _ = t.query(P[cand], k=1, distance_upper_bound=cover)
                lone = cand[~np.isfinite(d)]
                if camtree is not None and len(lone):
                    dc, _ = camtree.query(P[lone, :3], k=1)
                    lone = lone[dc > near_m]
                keep[lone] = True
                rescued += len(lone)
        if n in forced:
            keep &= ~forced[n]
        if n in masks:
            keep &= masks[n]
        k = int(keep.sum())
        masks[n] = keep
        layout[n]["split"] = {"applied": True, "kept": k, "dropped": int(len(keep) - k), "cameras": int(len(cams[i][0])),
                              "bias_m": bias[i], "cover_m": cover, "kept_no_cover": int(rescued), **rec}
        msg = (f"{n}: trajectory split kept {k:,}, dropped {len(keep) - k:,} "
               f"(seam {rec['seam_points']:,}, decided by view count {rec['seam_by_views']:,}"
               + (f", kept {rescued:,} owned elsewhere with no splat within {cover} m there" if cover > 0 else "") + ")")
        notes.append(msg)
        log(msg)
    del pts, trees


def floor_density(P: np.ndarray, opacity: np.ndarray, lo, shape, cell: float, z_tol: float = 0.12) -> np.ndarray:
    """Opaque floor splats (|z| <= z_tol, plan floor 0) per cell, 3x3 box-smoothed."""
    from scipy import ndimage
    op = 1.0 / (1.0 + np.exp(-opacity))
    X = P[(op > 0.5) & (np.abs(P[:, 2]) <= z_tol), :2]
    ij = np.floor((X - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    D = np.zeros(shape, np.float32)
    np.add.at(D, (ij[ok, 0], ij[ok, 1]), 1.0)
    return ndimage.uniform_filter(D, 3)


def floor_ownership(names, pts, plys, cams, owners, cell: float, log=lambda m: None,
                    ratio: float = 4.0, min_count: float = 2.0) -> dict:
    """merge.split_floor (12-09): change owners in place by floor masks; return {section: splats forced to drop}
    (over only other sections' floors: not rescued by split_cover)."""
    idx = [i for i, n in enumerate(names) if n in owners]
    allp = np.concatenate([pts[names[i]][:, :2] for i in idx])
    lo = np.percentile(allp, 0.1, axis=0) - 1.0
    hi = np.percentile(allp, 99.9, axis=0) + 1.0
    shape = tuple(np.ceil((hi - lo) / cell).astype(int) + 1)
    D = {}
    for i in idx:
        n = names[i]
        D[i] = floor_density(pts[n], plyio.read_fields(plys[n], ["opacity"])["opacity"], lo, shape, cell)
    # a section owns a floor cell when its floor is dense there and several times denser than every other section's
    # (a room floor seen by the corridor only through the door is sparse in the corridor model); else shared
    F = {}
    for i in idx:
        other = np.max([D[j] for j in idx if j != i], 0) if len(idx) > 1 else np.zeros(shape, np.float32)
        F[i] = (D[i] >= min_count) & (D[i] >= ratio * other)
    shared = np.zeros(shape, bool)
    for i in idx:
        shared |= D[i] >= min_count
    for i in idx:
        shared &= ~F[i]
    forced = {}
    for i in idx:
        n = names[i]
        ij = np.clip(np.floor((pts[n][:, :2] - lo) / cell).astype(int), 0, np.array(shape) - 1)
        own = F[i][ij[:, 0], ij[:, 1]]
        other = np.full(len(ij), -1, np.int32)
        for j in idx:
            if j != i:
                other[(other < 0) & F[j][ij[:, 0], ij[:, 1]]] = j
        o = owners[n]
        sh = shared[ij[:, 0], ij[:, 1]]
        mine = own
        theirs = other >= 0
        wall = ~own & ~theirs & ~sh
        o[mine | wall] = i
        o[theirs] = other[theirs]
        forced[n] = theirs
        log(f"{n}: floor ownership: own floor {int(mine.sum()):,}, walls/outside kept {int(wall.sum()):,}, "
            f"over other floors dropped {int(theirs.sum()):,}, shared floor (trajectory rule) {int(sh.sum()):,}")
    return forced


def far_mask(P: np.ndarray, plan=None, cams: np.ndarray | None = None, *, margin: float = 1.0, z_pad: float | None = 0.5,
             cam_m: float = 8.0, cam_z: float | None = 3.0) -> tuple[np.ndarray | None, str]:
    """Drop splats floating far outside the captured area (True = keep). P in building (plan) coordinates.
    With a floor plan: inside all room floor polygons + margin, height from lowest floor - z_pad to highest ceiling + z_pad.
    Without: within horizontal cam_m of camera centers, height within camera height range ± cam_z. Neither: (None, reason)."""
    if plan is not None and plan.rooms:
        x, y = P[:, 0], P[:, 1]
        lo = np.array([np.min(np.asarray(r.floor)[:, :2], 0) for r in plan.rooms]).min(0) - margin
        hi = np.array([np.max(np.asarray(r.floor)[:, :2], 0) for r in plan.rooms]).max(0) + margin
        keep = np.zeros(len(P), bool)
        box = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
        idx = np.flatnonzero(box)
        for r in plan.rooms:                                   # skip outside the bbox (most far floaters)
            if not len(idx):
                break
            inside = planes.in_polygon(x[idx], y[idx], r.floor, margin)
            keep[idx[inside]] = True
            idx = idx[~inside]
        if z_pad is None:
            return keep, f"plan rooms + {margin} m (no height crop)"
        fz = min(r.floor_z for r in plan.rooms)
        cz = max((r.ceiling_z if r.ceiling_z is not None else r.floor_z + 3.0) for r in plan.rooms)
        keep &= (P[:, 2] >= fz - z_pad) & (P[:, 2] <= cz + z_pad)
        return keep, f"plan rooms + {margin} m, height {fz - z_pad:.2f}..{cz + z_pad:.2f} m"
    if cams is not None and len(cams):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(cams[:, :2]).query(P[:, :2], distance_upper_bound=cam_m + 1e-6)
        keep = np.isfinite(d) & (d <= cam_m)
        if cam_z is None:
            return keep, f"horizontal {cam_m} m from cameras (no height crop)"
        keep &= (P[:, 2] >= cams[:, 2].min() - cam_z) & (P[:, 2] <= cams[:, 2].max() + cam_z)
        return keep, f"horizontal {cam_m} m from cameras, height ±{cam_z} m"
    return None, "no floor plan or registration model"


def _space_exit(C: np.ndarray, D: np.ndarray, dist: np.ndarray, plan, step: float) -> np.ndarray:
    """Distance from camera C along unit direction D to where it first leaves the plan rooms
    (floor polygon + floor..ceiling); dist if never."""
    fz = min(r.floor_z for r in plan.rooms)
    cz = max((r.ceiling_z if r.ceiling_z is not None else r.floor_z + 3.0) for r in plan.rooms)
    out = dist.copy()
    todo = np.ones(len(C), bool)
    t = step
    while todo.any() and t < float(dist.max()):
        idx = np.flatnonzero(todo & (t < dist))
        if not len(idx):
            break
        X = C[idx] + D[idx] * t
        inside = np.zeros(len(idx), bool)
        for r in plan.rooms:
            inside |= planes.in_polygon(X[:, 0], X[:, 1], r.floor, 0.0)
        inside &= (X[:, 2] >= fz) & (X[:, 2] <= cz)
        hit = idx[~inside]
        out[hit] = t
        todo[hit] = False
        todo[idx[inside & (t + step >= dist[idx])]] = False
        t += step
    return out


def pull_far(n, plys, layout, far: np.ndarray, plan, cams: np.ndarray | None, mc, out_dir: Path | None) -> dict:
    """merge.far_action pull (12-06 B): pull far shell splats toward the nearest camera along the same direction.
    New distance = distance to first leaving the plan rooms + far_pull_behind (far_pull_m without a plan),
    never farther than before. Size is scaled by the same ratio, so position and size seen from that camera
    are unchanged. Result: out_dir/<section>.ply (section coordinates) replaces plys[n]."""
    from scipy.spatial import cKDTree
    M = layout[n]["matrix"]
    s, R, t = plyio.similarity_parts(M)
    ply = plyio.read(plys[n])
    d = ply.data
    idx = np.flatnonzero(far)
    P = np.stack([d["x"][idx], d["y"][idx], d["z"][idx]], 1).astype(np.float64)
    Pb = s * P @ R.T + t
    if cams is None or not len(cams):
        return {"pulled": 0, "reason": "no cameras", "dist_before_median_m": None, "dist_after_median_m": None}
    _, j = cKDTree(cams).query(Pb, k=1)
    C = cams[j]
    V = Pb - C
    dist = np.linalg.norm(V, axis=1)
    D = V / np.maximum(dist[:, None], 1e-9)
    behind = float(getattr(mc, "far_pull_behind", 0.5))
    if plan is not None and plan.rooms:
        new = _space_exit(C, D, dist, plan, step=0.2) + behind
    else:
        new = np.full(len(dist), float(getattr(mc, "far_pull_m", 4.0)))
    new = np.minimum(new, dist)
    f = new / np.maximum(dist, 1e-9)
    Qb = C + V * f[:, None]
    Q = ((Qb - t) @ R) / s                                  # building -> section coordinates
    d = d.copy()
    d["x"][idx], d["y"][idx], d["z"][idx] = Q[:, 0], Q[:, 1], Q[:, 2]
    lf = np.log(np.maximum(f, 1e-6)).astype(d["scale_0"].dtype)
    for k in range(3):
        if f"scale_{k}" in d.dtype.names:
            d[f"scale_{k}"][idx] += lf
    out_dir = Path(out_dir) if out_dir is not None else Path(plys[n]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    outp = out_dir / f"{n}.ply"
    plyio.write(outp, plyio.GaussianPly(d, ply.comments))
    plys[n] = outp
    return {"pulled": int(len(idx)), "dist_before_median_m": round(float(np.median(dist)), 2),
            "dist_after_median_m": round(float(np.median(new)), 2), "behind_m": behind, "ply": str(outp)}


def far_crop(names, plys, layout, secmap, masks, plan, on_plan, mc, notes, log=lambda m: None,
             out_dir: Path | None = None) -> None:
    """Multiply far_mask into masks per section. layout[n]["far_crop"] records kept/dropped.
    The plan basis uses **captured rooms** only (union of all plan sections' scope rooms, scope_rooms), so floaters
    over uncaptured rooms of the evacuation map are dropped too. If captured rooms are unknown, all plan rooms.
    Also drops anything farther than horizontal far_cam_m from all section cameras (for a badly wrong plan)."""
    sub, room_note = plan, "all plan rooms"
    if plan is not None and on_plan:
        ids: set[str] = set()
        for n in on_plan:
            try:
                rooms, _, _ = scope_rooms(*secmap[n], plan)
            except Exception:  # noqa: BLE001
                rooms = []
            ids |= set(rooms)
        if ids:
            sub = schemas.Plan(rooms=[r for r in plan.rooms if r.id in ids], doors=list(plan.doors))
            room_note = f"captured rooms {sorted(ids)}"
    allcams = []
    for n in names:
        c = seams.section_cameras(secmap[n][1])
        if c is not None:
            allcams.append(seams.place_cameras(c, layout[n]["matrix"])[0])
    allcams = np.concatenate(allcams) if allcams else None
    for n in names:
        P = plyio.read_xyz(plys[n])
        M = layout[n]["matrix"]
        if not np.allclose(M, np.eye(4)):
            P = align.apply(M, P)
        use_plan = sub if (n in on_plan and sub is not None and getattr(mc, "far_plan", False)) else None
        keep, how = far_mask(P, use_plan, None if use_plan is not None else allcams, margin=mc.far_margin,
                             z_pad=mc.far_z, cam_m=mc.far_cam_m, cam_z=mc.far_cam_z)
        if keep is not None and use_plan is not None and allcams is not None:
            k2, how2 = far_mask(P, None, allcams, cam_m=mc.far_cam_m, cam_z=mc.far_cam_z)
            keep &= k2
            how = f"{how} ({room_note}) + {how2}"
        del P
        if keep is None:
            layout[n]["far_crop"] = {"applied": False, "reason": how}
            notes.append(f"{n}: far floater crop skipped ({how})")
            continue
        before = np.ones(len(keep), bool) if n not in masks else masks[n]
        far = before & ~keep
        nfar = int(far.sum())
        action = getattr(mc, "far_action", "drop")
        if action == "keep":
            layout[n]["far_crop"] = {"applied": False, "action": "keep", "basis": how, "far": nfar}
            msg = (f"{n}: kept {nfar:,} far splats outside captured area (merge.far_action keep: backdrop shell, "
                   f"12-06 J2) ({how})")
        elif action == "pull" and nfar:
            rec = pull_far(n, plys, layout, far, sub if use_plan is not None else None, allcams, mc, out_dir)
            layout[n]["far_crop"] = {"applied": True, "action": "pull", "basis": how, **rec}
            msg = (f"{n}: pulled {nfar:,} far splats outside captured area toward nearest camera (same direction/apparent size, "
                   f"median dist {rec['dist_before_median_m']} -> {rec['dist_after_median_m']} m) ({how})")
        else:
            masks[n] = keep if n not in masks else masks[n] & keep
            layout[n]["far_crop"] = {"applied": True, "action": "drop", "basis": how, "dropped": nfar}
            msg = f"{n}: dropped {nfar:,} far floating splats outside captured area ({how})"
        notes.append(msg)
        log(msg)


class Merge(Stage):
    name = "merge"
    scope = "project"

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.building_ply, ctx.project.layout_json]

    def is_done(self, ctx: StageContext) -> bool:
        if not super().is_done(ctx):
            return False
        t = ctx.project.building_ply.stat().st_mtime      # re-run if manual position or captured room changed
        return not any(f.exists() and f.stat().st_mtime > t
                       for _, p in ctx.project.sections() for f in (p.root / MANUAL_OFFSET, p.scope_json))

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        # layout.json is also the next merge's input -> keep it; run preserves it as layout_input_<time>.json
        return [ctx.project.building_ply]

    def run(self, ctx: StageContext) -> StageResult:
        pr = ctx.project
        secs = pr.sections()
        if pr.building_ply.exists():                      # re-run after changing manual position (no overwrite)
            from ..colmap.runner import move_aside
            old = move_aside(pr.building_ply, "prev")
            ctx.log(f"previous result {pr.building_ply.name} -> {old.name}")
        names = [s.name for s, _ in secs]
        plys = {s.name: section_ply(pr, s, p) for s, p in secs}
        missing = [f"{n} ({p})" for n, p in plys.items() if not p.exists()]
        if missing:
            return StageResult(False, "missing section PLY: " + ", ".join(missing))
        from .diagnose import paths_in_plan_coords
        on_plan = [s.name for s, p in secs if pr.has_space and paths_in_plan_coords(p)]
        user_layout, notes = {}, []
        secmap = {s.name: (s, p) for s, p in secs}
        plan_any = schemas.load_plan(pr.plan_json) if pr.has_space else None
        layout_input = None
        if pr.layout_json.exists():
            try:
                user_layout, notes = read_layout(pr.layout_json, [n for n in names if n not in on_plan])
                user_layout, layout_input = convert_input_layout(pr, user_layout, plan_any, secmap, ctx.log)
            except (ValueError, KeyError) as e:
                return StageResult(False, f"merged/layout.json read failed: {e}")
            if layout_input:
                tp = layout_input.get("to_plan") or {}
                notes.append(f"layout_v4 conversion: up axis {layout_input.get('axes_applied') or 'unchanged'}, plan fit "
                             + (f"{tp.get('how')} (rot {tp.get('yaw_deg')} deg, shift {tp.get('shift')})" if tp.get("applied")
                                else f"skipped ({tp.get('reason', '-')})"))
        layout: dict[str, dict] = {}
        pal_by = {s.name: plan_align_matrix(pr, p) for s, p in secs if s.name in on_plan}
        # With a rough plan (evacuation map photo etc.) the wall-fit scale strays far from 1 -> if any section does,
        # use it for none (partial use makes scale/position differ between sections; route priors already place them)
        far_scale = {n: round(float(np.cbrt(np.linalg.det(M[:3, :3]))), 4) for n, (M, _) in pal_by.items()
                     if M is not None and abs(np.cbrt(np.linalg.det(M[:3, :3])) - 1) > pr.cfg.merge.plan_align_max_scale}
        if far_scale:
            why = (f"plan wall transform not used: scale outside 1 ± {pr.cfg.merge.plan_align_max_scale} in {far_scale} "
                   "(plan dimensions off, keeping route-prior coordinates)")
            ctx.log(why)
            notes.append(why)
            pal_by = {n: (None, why) for n in pal_by}
        h_room = pr.cfg.merge.room_hint_cam_height
        need_hint = plan_any is not None and pr.cfg.merge.room_hint and any(
            n not in on_plan and n not in user_layout for n in names) and len(names) > 1
        if need_hint and h_room is None and on_plan:
            h_room, hrec_all = plan_camera_height([(n, secmap[n][1]) for n in on_plan])
            if h_room:
                ctx.log(f"room scale: camera height {h_room:.3f} plan units, measured in plan sections {hrec_all} "
                        f"(not the assumed {pr.cfg.register.route_free_camera_height} m: rooms match the corridor)")
            else:
                ctx.log(f"room scale: camera height not measured in plan sections ({hrec_all}), "
                        f"using register.route_free_camera_height {pr.cfg.register.route_free_camera_height}")
        for n in names:
            if n in on_plan:
                M, why = pal_by[n]
                if M is not None:
                    layout[n] = {"matrix": M, "source": "floorplan+walls", "plan_align": why}
                    ctx.log(f"{n}: plan wall transform applied ({why})")
                else:
                    layout[n] = {"matrix": np.eye(4), "source": "floorplan", "plan_align": why}
            elif n in user_layout:
                layout[n] = {"matrix": user_layout[n], "source": "layout.json", "input": user_layout[n].copy()}
            elif len(names) == 1:
                layout[n] = {"matrix": np.eye(4), "source": "single"}
            elif plan_any is not None and pr.cfg.merge.room_hint:
                M, hrec = room_hint_section(pr, *secmap[n], plan_any, ctx.log, h_cam=h_room)
                if M is not None:
                    layout[n] = {"matrix": M, "source": "room_hint", "room_hint": hrec}
        lost = [n for n in names if n not in layout]
        if lost:
            return StageResult(False, f"sections without placement {lost}: need plan registration (plan.json + "
                                      "pose_prior_mapper), per-section matrix_4x4 in merged/layout.json, or a captured "
                                      "room picked in the GUI (\"Which room is this video?\")")
        # room scale from splat camera height (merge.room_scale_splats), before the manual position
        if pr.cfg.merge.room_scale_splats and on_plan and any(
                layout[n].get("source") == "room_hint" for n in names):
            rescale_rooms(names, on_plan, layout, plys, secmap, ctx.log)
        # manual position (GUI "manual position adjust"): applied before auto alignment
        for s, p in secs:
            try:
                Mm, mrec = manual_matrix(p)
            except (ValueError, TypeError, KeyError) as e:
                return StageResult(False, f"{s.name}: {MANUAL_OFFSET} read failed: {e}")
            if Mm is not None:
                layout[s.name]["matrix"] = Mm @ layout[s.name]["matrix"]
                layout[s.name]["source"] += "+manual"
                layout[s.name]["manual"] = mrec
                ctx.log(f"{s.name}: manual position (shift {mrec['dx']:+.2f}, {mrec['dy']:+.2f} m, yaw {mrec['yaw_deg']:+.1f} deg)")
        mc = pr.cfg.merge
        plan = plan_any if on_plan else None
        # seam image alignment (start placement = everything above): on success the section uses M = M_ref S
        # instead of the wall lines / ICP below
        img = image_seams(names, secmap, layout, plan, pr.cfg, pr.merged, ctx.log)
        # floor leveling, wall direction, seam shift (plan-coordinate sections, seams.py)
        if plan is not None and (mc.level_floor or mc.seam_align):
            align_sections(on_plan, plys, layout, plan, mc, ctx.log, img)
        # fine alignment near doors (plan-coordinate sections): yaw and horizontal shift only (height/tilt from floor leveling)
        if plan is not None and len(on_plan) > 1 and plan.doors and mc.door_icp:
            pts = {}
            for n in on_plan:
                f = plyio.read_fields(plys[n], ["x", "y", "z", "opacity"])
                cloud = _Points(np.stack([f["x"], f["y"], f["z"]], 1), f["opacity"])
                del f
                M0 = layout[n]["matrix"]
                pts[n] = {d.id: door_points(cloud, d, plan, matrix=None if np.allclose(M0, np.eye(4)) else M0)
                          for d in plan.doors}
                del cloud
            doors = {d.id: d for d in plan.doors}
            for n, (T, rec) in refine_at_doors(on_plan, pts, ctx.log, fixed=set(img)).items():
                if not np.allclose(T, np.eye(4)):
                    d = doors[rec["icp_door"]]
                    fz = min((r.floor_z for r in plan.rooms if r.id in d.rooms), default=0.0)
                    T2 = seams.planar(T, (d.center[0], d.center[1], fz + d.height / 2))
                    rec["icp_dropped_z_m"] = round(float(T[2, 3] - T2[2, 3]), 4)
                    rec["icp_planar"] = True
                    T = T2
                    layout[n]["source"] += "+icp"
                layout[n]["matrix"] = T @ layout[n]["matrix"]
                layout[n].update(rec)
        # seam-image-aligned sections: join to the reference section's final placement
        # (in order, so the reference is set first; also off-plan sections)
        for n in names:
            if n in img:
                ref, S = img[n]
                layout[n]["matrix"] = layout[ref]["matrix"] @ S
                if "+seamimg" not in layout[n]["source"]:
                    layout[n]["source"] += "+seamimg"
        # old: crop outside scope rooms (merge.crop_to_scope, off by default)
        masks: dict[str, np.ndarray] = {}
        if mc.crop_to_scope and plan is not None and len(on_plan) > 1:
            for n in on_plan:
                try:
                    rooms, src_kind, rec = scope_rooms(*secmap[n], plan, ctx.log)
                except Exception as e:  # noqa: BLE001  (scope.ScopeError, scope.json error)
                    return StageResult(False, f"{n}: capture scope error: {e}")
                if not rooms:
                    layout[n]["crop"] = {"applied": False, **rec, "reason": "no scope rooms"}
                    notes.append(f"{n}: no crop (no scope rooms, {rec.get('basis', '')})")
                    continue
                M = layout[n]["matrix"]
                P = plyio.read_xyz(plys[n])
                if not np.allclose(M, np.eye(4)):
                    P = align.apply(M, P)
                keep, doors_kept = crop_mask(P, plan, rooms, mc.crop_margin, mc.crop_door)
                k, dropped = int(keep.sum()), int(len(keep) - keep.sum())
                masks[n] = keep
                layout[n]["crop"] = {"applied": True, "rooms": rooms, **rec, "doors_kept": doors_kept,
                                     "margin_m": mc.crop_margin, "door_m": mc.crop_door,
                                     "kept": k, "dropped": dropped}
                msg = (f"{n}: dropped {dropped:,} splats outside scope, kept {k:,} (rooms {rooms}, {src_kind}, "
                       f"margin {mc.crop_margin} m, doors {doors_kept})")
                notes.append(msg)
                ctx.log(msg)
                del P
        elif mc.crop_to_scope and on_plan:
            notes.append("room crop skipped: only one plan-coordinate section (nothing overlaps)")
        # trajectory split (merge.split = trajectory, default)
        if mc.split == "trajectory" and len(names) > 1:
            split_sections(names, plys, layout, secmap, masks, mc, notes, ctx.log)
        elif len(names) > 1:
            notes.append("no split: merge.split off")
        # drop splats floating far outside the captured area (merge.far_crop, on by default, even for one section)
        if mc.far_crop:
            far_crop(names, plys, layout, secmap, masks, plan, on_plan, mc, notes, ctx.log, out_dir=pr.merged / "far_pull")
        # real scale (plan scale estimated): same factor about the origin for all sections (cropping done in plan coords)
        scale_rec = scale_correction(pr, secs, on_plan, layout, ctx.log)
        if scale_rec.get("applied"):
            S = np.diag([scale_rec["factor"]] * 3 + [1.0])
            for n in names:
                layout[n]["matrix"] = S @ layout[n]["matrix"]
            notes.append(scale_rec["message"])
        elif scale_rec.get("warn"):
            notes.append(scale_rec["warn"])
        if scale_rec.get("known_warn"):
            notes.append(scale_rec["known_warn"])
        if (scale_rec.get("consistency") or {}).get("warn"):
            notes.append(scale_rec["consistency"]["warn"])
        # merge
        items = [(plys[n], None if np.allclose(layout[n]["matrix"], np.eye(4)) else layout[n]["matrix"]) for n in names]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", plyio.ShNotRotatedWarning)
            res = plyio.merge_files(pr.building_ply, items,
                                    comments=["comment IndoorGS merged building", "comment Vertical axis: see layout.json"],
                                    masks=[masks.get(n) for n in names])
        if mc.write_parts:     # also per section (same transform and crop, building coordinates) -> merged/parts/<section>.ply
            parts = pr.merged / "parts"
            parts.mkdir(parents=True, exist_ok=True)
            for n, it in zip(names, items):
                outp = parts / f"{n}.ply"
                if outp.exists():
                    from ..colmap.runner import move_aside
                    move_aside(outp, "prev")
                plyio.merge_files(outp, [it], comments=[f"comment IndoorGS section {n} (building coords)"],
                                  warn_sh=False, masks=[masks.get(n)])
            notes.append(f"per-section PLY: merged/parts/<section>.ply ({len(names)})")
        for w in {str(w.message) for w in caught}:
            ctx.log("warning: " + w)
            notes.append(w)
        if pr.layout_json.exists():
            keep = pr.merged / f"layout_input_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
            shutil.move(str(pr.layout_json), str(keep))
            notes.append(f"input layout.json moved to {keep.name}")
        out = {"version": 1, "count": res["count"], "notes": notes, "scale": scale_rec, "sections": {}}
        if layout_input:
            out["layout_input"] = layout_input
        for n, k in zip(names, res["parts"]):
            e = layout[n]
            out["sections"][n] = {"matrix_4x4": [[round(float(v), 8) for v in row] for row in e["matrix"]],
                                  "source": e["source"], "ply": str(plys[n]), "count": k,
                                  **{a: b for a, b in e.items() if a not in ("matrix", "source", "input")}}
            if e.get("input") is not None:      # next merge reads it as start placement (manual position not applied twice)
                out["sections"][n]["input_matrix_4x4"] = [[round(float(v), 10) for v in row] for row in e["input"]]
        schemas.write_json(pr.layout_json, out)
        return StageResult(True, f"{len(names)} sections, {res['count']:,} splats", [pr.building_ply, pr.layout_json])
