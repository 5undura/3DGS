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
   - merge's own result is read back only for hand placements ("source": "manual": pinned, not moved by seam images
     or link unless "pin": false) and user/older entries; auto_*, room_hint, floorplan*, single are recomputed
     (read_layout). model_identity / written_sha1 per entry: a re-registered section's old matrix is not reused
     silently, an edited matrix_4x4 wins over input_matrix_4x4, and an edited layout.json makes merge not done.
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
{"dx", "dy", "yaw_deg", "pivot": [x, y], optional "scale" (12-09, about pivot and floor z=0)} is applied after the section transform (plan_align etc.) and before floor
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
from ..colmap import runner, seam_register
from ..fillcore import align
from ..walls import planes
from .base import Stage, StageContext, StageResult

DOOR_RADIUS = 1.5      # splats within this horizontal distance of a door center are used for ICP (m)
ICP_MAX_PTS = 20000
ICP_MIN_PTS = 200


def section_identity(paths) -> dict | None:
    """walls.model_identity of the section's training input model (data_clean, else data; cached)."""
    from .walls import model_identity
    src = paths.data_clean if (paths.data_clean / "sparse" / "0").exists() else paths.data
    try:
        return model_identity(src / "sparse" / "0")
    except OSError:
        return None


def unplaced_reason(lost: list[str], has_plan: bool, auto_on: bool, no_model: list[str]) -> str:
    """Why sections have no placement and what to do (review 12-20: the message did not say)."""
    hand = ("or place it by hand: in merged/layout.json give it an entry {\"matrix_4x4\": [[..]], \"source\": "
            "\"manual\"} (section -> building, last column = x, y, z shift in metres)")
    if has_plan:
        return ("not in floor plan coordinates and no captured room chosen. Fix: register it to the plan (plan.json "
                "+ pose_prior_mapper), pick its room in the GUI (\"Which room is this video?\"), " + hand)
    if not auto_on:
        return "automatic placement is off (merge.auto_place: false). Fix: turn merge.auto_place on, " + hand
    if no_model:
        return (f"no registration model for automatic placement ({', '.join(no_model)}: sparse/0 missing). Fix: run "
                "register for it, " + hand)
    return "automatic placement found no model to start from. Fix: check register's result, " + hand


def section_ply(project, sec, paths) -> Path:
    """Valid fine-tune result (train/<run>/finetune/splat_ft.ply) > fill/holes_backdrop.ply > newest training (_2, _3 ...):
    filled > cleaned > wall-snapped > splat.ply (checks settings, time and inputs, stages/finetune.section_ply)."""
    from .finetune import section_ply as pick
    return pick(project, paths)


RECOMPUTED = ("auto_", "room_hint", "floorplan", "single")   # merge-made placements: worked out again on every run


def _mat_sha1(M) -> str:
    """Hash of a 4x4 as numbers (rounded to 1e-6, -0 = 0): reformatting the JSON does not change it."""
    import hashlib
    import json
    a = np.round(np.asarray(M, float), 6) + 0.0
    return hashlib.sha1(json.dumps(a.tolist()).encode()).hexdigest()[:16]


def entry_sha1(e: dict) -> str:
    """Hash of what a layout.json entry says about placement (source, pin, matrix_4x4, input_matrix_4x4). merge
    stores it as written_sha1.entry; a different value later = the user edited the entry."""
    import hashlib
    parts = [str(e.get("source", "")), str(e.get("pin", "")), _mat_sha1(e["matrix_4x4"]) if "matrix_4x4" in e else "",
             _mat_sha1(e["input_matrix_4x4"]) if e.get("input_matrix_4x4") else ""]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def entry_kind(e: dict) -> str:
    """"manual" (source manual*: placed by hand, kept where it is), "recompute" (auto_*, room_hint, floorplan*,
    single: merge works it out again), else "layout" (read as start placement and refined: a user-written entry
    without source, layout_v4, and older merges' "layout.json*")."""
    src = str(e.get("source", ""))
    if src.startswith("manual"):
        return "manual"
    if src.startswith(RECOMPUTED):
        return "recompute"
    return "layout"


def edited_entries(d: dict) -> list[str]:
    """Sections whose layout.json entry differs from what merge last wrote there (written_sha1.entry). Entries
    without written_sha1 (older merges, user-written) are not counted."""
    out = []
    for n, e in ((d or {}).get("sections") or {}).items():
        w = (e or {}).get("written_sha1") if isinstance(e, dict) else None
        if isinstance(w, dict) and w.get("entry") and "matrix_4x4" in e:
            try:
                if entry_sha1(e) != w["entry"]:
                    out.append(n)
            except (ValueError, TypeError):
                out.append(n)
    return out


LEGACY_LAYOUT_HINT = (
    "merged/layout.json is from IndoorGS 0.2.0 (every entry \"source\": \"layout.json\", no \"written_sha1\"): "
    "it no longer says which section was placed by hand, so all are kept as start placements and refined. If you "
    "placed a section by hand, set that entry's \"source\" to \"manual\" (kept where it is), delete the other "
    "entries (placed again automatically) and run `indoorgs run <project> --rerun merge`")


def legacy_layout_hint(d) -> str | None:
    """LEGACY_LAYOUT_HINT when every layout.json entry is a 0.2.0 read-back ("source": "layout.json*" without
    written_sha1): 0.2.0 wrote hand placements and automatic ones the same way, so 0.2.1 cannot tell them apart
    (upgrade review 12-20). None otherwise; once this merge has written the file, the entries carry written_sha1."""
    sec = (d or {}).get("sections") if isinstance(d, dict) else None
    if not isinstance(sec, dict) or not sec:
        return None
    for e in sec.values():
        if not (isinstance(e, dict) and str(e.get("source", "")).startswith("layout.json")
                and not e.get("written_sha1")):
            return None
    return LEGACY_LAYOUT_HINT


def read_layout(path: Path, names: list[str], info: dict | None = None,
                identity: dict | None = None) -> tuple[dict[str, np.ndarray], list[str]]:
    """{section: 4x4}, notes. Format in the module docstring.
    info: filled with {section: {"kind", "pinned", "edited"}} for the entries read.
    identity: {section: current walls.model_identity or None}. An entry whose recorded model_identity differs (the
    section was registered again since merge wrote it) no longer fits its model: a "layout" entry is dropped (placed
    again automatically, note), a "manual" one raises ValueError unless the user touched it since (entry edited or its
    model_identity deleted)."""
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
    # the last merge's real-scale factor is in its final matrices; it is worked out again on every run, so take it
    # back out (review 12-17: marking one section manual multiplied every section by the factor a second time)
    sc = d.get("scale") if fmt == "indoorgs" and isinstance(d.get("scale"), dict) else {}
    unscale = np.diag([1.0 / float(sc["factor"])] * 3 + [1.0]) \
        if sc.get("applied") and isinstance(sc.get("factor"), (int, float)) and sc["factor"] > 0 else None
    # review 12-20: only hand placements ("source": "manual") and user/older entries are read back. Automatic ones
    # (auto_*, room_hint, floorplan*, single) are recomputed every run, also next to a hand-placed section
    # (auto_place then attaches to it), so registration, walls frame or scale changes reach them
    for n in names:
        e = table.get(keys[n])
        if not isinstance(e, dict):
            continue
        kind = entry_kind(e) if fmt == "indoorgs" else "layout"
        if kind == "recompute":
            continue
        w = e.get("written_sha1") if isinstance(e.get("written_sha1"), dict) else {}
        edited = bool(w.get("entry")) and entry_sha1(e) != w["entry"]
        rec_id, cur = e.get("model_identity"), (identity or {}).get(n)
        if rec_id and cur and rec_id != cur:
            if kind == "layout":
                notes.append(f"{n}: registration changed since merged/layout.json was written; placed again "
                             "automatically (its old matrix was for the old model)")
                continue
            if not edited:
                raise ValueError(
                    f"{n}: placed by hand (\"source\": \"manual\"), but its registration model changed since "
                    "(register was run again), so that matrix_4x4 was made for the old model. Check the placement "
                    "against the new model: fix matrix_4x4 if needed and set \"source\" back to \"manual\" (any "
                    "edit of the entry, or deleting its \"model_identity\", confirms it), or delete the entry to "
                    "place the section automatically; then run merge again")
        # start placement: input_matrix_4x4 (before manual position / auto alignment) unless the user edited
        # matrix_4x4 since merge wrote it (review 12-20: an edit of matrix_4x4 was silently ignored)
        mat_edited = bool(w.get("matrix")) and _mat_sha1(e["matrix_4x4"]) != w["matrix"]
        use_input = bool(e.get("input_matrix_4x4")) and not mat_edited
        M = np.array(e["input_matrix_4x4"] if use_input else e["matrix_4x4"], float)
        if unscale is not None and not use_input:
            M = unscale @ M                   # (input_matrix_4x4 is from before the factor)
        plyio.similarity_parts(M)             # check it is a similarity (else ValueError)
        out[n] = M
        if info is not None:
            info[n] = {"kind": kind, "pinned": kind == "manual" and e.get("pin", True) is not False,
                       "edited": edited, "matrix_edited": mat_edited}
        if mat_edited and e.get("input_matrix_4x4"):
            notes.append(f"{n}: matrix_4x4 edited since the last merge -> used as start placement "
                         "(input_matrix_4x4 ignored)")
        if "unity_fix_4x4" in e:
            notes.append(f"{n}: unity_fix_4x4 not applied (correction applied separately in Unity coordinates)")
    notes.insert(0, f"input layout format: {fmt}")
    hint = legacy_layout_hint(d) if fmt == "indoorgs" else None
    if hint:
        notes.insert(1, hint)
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
    sc = float(d.get("scale", 1.0))
    if not 0.5 <= sc <= 2.0:
        raise ValueError(f"{f}: scale {sc} outside [0.5, 2]")
    piv = [float(v) for v in (d.get("pivot") or [0.0, 0.0])[:2]]
    rec = {"dx": dx, "dy": dy, "yaw_deg": yaw, "pivot": piv}
    if abs(sc - 1.0) > 1e-9:
        rec["scale"] = sc
    if abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(yaw) < 1e-9 and abs(sc - 1.0) < 1e-9:
        return None, rec
    M = seams.rot_z(yaw, (piv[0], piv[1], 0.0))
    if abs(sc - 1.0) > 1e-9:  # 12-09: uniform scale about (pivot, floor z=0), e.g. from seam image registration
        S = np.diag([sc, sc, sc, 1.0])
        S[0, 3], S[1, 3] = piv[0] * (1 - sc), piv[1] * (1 - sc)
        M = M @ S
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
        meas = scale_cue.measure_floor_any_unit(C, X, tl, 1.0)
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
            ims = cmodel.read_images(src / "sparse" / "0")
        except FileNotFoundError:
            continue
        if ims:
            return np.array([im.center for im in sorted(ims.values(), key=lambda im: im.name)])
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


MAX_DZ = 1.5      # cameras this much higher or lower are on another floor (not a seam, review 12-20)


def close_cameras(A: np.ndarray, B: np.ndarray, dist: float, max_dz: float = MAX_DZ, k: int = 16) -> int:
    """Number of B cameras with an A camera within dist horizontally and max_dz in height (building frame)."""
    from scipy.spatial import cKDTree
    A, B = np.asarray(A, float), np.asarray(B, float)
    if not len(A) or not len(B):
        return 0
    k = min(k, len(A))
    d, j = cKDTree(A[:, :2]).query(B[:, :2], k=k, distance_upper_bound=dist)
    d, j = d.reshape(len(B), k), j.reshape(len(B), k)
    ok = np.isfinite(d) & (d < dist)
    jj = np.where(ok, j, 0)
    ok &= np.abs(A[jj, 2] - B[:, None, 2]) <= max_dz
    return int(ok.any(1).sum())


def image_seams(names: list[str], secmap: dict, layout: dict, plan, cfg, root: Path,
                log=lambda m: None) -> dict[str, tuple[str, np.ndarray]]:
    """Seam image alignment (module docstring, colmap/seam_register.py). For each later section, try up to two
    earlier sections whose cameras are within seam_image_dist in the start placement (or both have cameras near
    the same plan door), most nearby cameras first.
    Returns {section: (reference section, S = section model -> reference model 4x4)}.
    Recorded in layout[n]["seam_image_align"]."""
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
        if str(layout[n].get("source", "")).startswith("auto_images"):
            layout[n]["seam_image_align"] = {"applied": False, "reason": "already placed from images (auto_place)"}
            continue
        if layout[n].get("pinned"):           # review 12-20: a hand placement was snapped up to 3 m / 20 deg away
            layout[n]["seam_image_align"] = {"applied": False, "reason": "placed by hand (source manual; set "
                                             "\"pin\": false in its layout.json entry to let merge refine it)"}
            continue
        cand = []
        for m in names[:i]:
            if cams[m] is None:
                continue
            close = close_cameras(cams[m], cams[n], opts.dist, MAX_DZ)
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
    beside = [n for n, c in zip(names, cams) if c is not None and layout[n].get("source") == "auto_beside"]
    if beside:          # put next to the others, not where it really is: splitting there would cut real walls away
        cams = [None if n in beside else c for n, c in zip(names, cams)]
        notes.append(f"no split for {', '.join(beside)}: placed beside the others (keeps all its splats)")
    have = [n for n, c in zip(names, cams) if c is not None]
    if len(have) < 2:
        notes.append(f"no split: fewer than two sections with cameras (registration model) ({have})")
        return
    if getattr(mc, "split_partition", False):
        split_partition(names, plys, layout, cams, masks, mc, notes, log)
        return
    bias = [float(mc.split_bias.get(n, 0.0)) for n in names]
    half = [seams.section_half_fov(secmap[n][1]) for n in names]      # each section's own lens (review 12-17)
    # pass 1: owner per section (in placed coordinates)
    pts, owners, recs = {}, {}, {}
    for i, n in enumerate(names):
        if cams[i] is None:
            continue
        pts[n] = align.apply(layout[n]["matrix"], plyio.read_xyz(plys[n]))
        owners[n], recs[n] = seams.split_owner(pts[n], cams, mc.split_band, bias, half)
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


MAX_GRID_CELLS = 40_000_000   # 2D merge grids (split_floor, split_partition): ~2 km^2 at 5 cm; beyond this they need GBs


def _grid_shape(lo, hi, cell: float, what: str) -> tuple:
    shape = tuple(np.ceil((hi - lo) / cell).astype(int) + 1)
    if float(shape[0]) * float(shape[1]) > MAX_GRID_CELLS:
        raise ValueError(f"{what}: grid {shape[0]}x{shape[1]} cells of {cell} m is over {MAX_GRID_CELLS:,} cells "
                         f"(splats spread over {hi[0] - lo[0]:.0f} x {hi[1] - lo[1]:.0f} m). Use a larger cell or crop "
                         "far floaters first")
    return shape


def _count_grid(i: np.ndarray, j: np.ndarray, shape) -> np.ndarray:
    """float32 count of (i, j) cells (== np.add.at(zeros, (i, j), 1.0), without its per-element cost)."""
    flat = np.ravel_multi_index((i, j), shape) if len(i) else np.zeros(0, np.intp)
    return np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape).astype(np.float32)


def _disk(r: int) -> np.ndarray:
    a = np.arange(-r, r + 1) ** 2
    return np.add.outer(a, a) <= r * r


def trained_count(ply) -> int | None:
    """Rows of the trained splats at the head of a fill output (fill.json "train"); None if unknown."""
    f = Path(ply).parent / "fill.json"
    if not f.exists():
        return None
    try:
        return int(schemas.read_json(f).get("train")) or None
    except (TypeError, ValueError):
        return None


def walk_distance(region: np.ndarray, walls: np.ndarray, src_ij: np.ndarray, cell: float) -> np.ndarray:
    """Shortest 8-connected path length (m) from src cells to every cell of region, not entering walls; inf elsewhere."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    free = region & ~walls
    out = np.full(region.shape, np.inf)
    if not len(src_ij):
        return out
    src_ij = src_ij[free[src_ij[:, 0], src_ij[:, 1]]]
    if not len(src_ij):
        return out
    ids = -np.ones(region.shape, np.int64)
    ii, jj = np.nonzero(free)
    ids[ii, jj] = np.arange(len(ii))
    rows, cols, w = [], [], []
    H, Wd = region.shape
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        j0, j1 = max(0, -dj), Wd - max(0, dj)
        A = ids[0:H - di, j0:j1]
        B = ids[di:H, j0 + dj:j1 + dj]
        m = (A >= 0) & (B >= 0)
        rows.append(A[m]); cols.append(B[m]); w.append(np.full(int(m.sum()), cell * (2 ** 0.5 if di and dj else 1.0)))
    r, c, ww = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    G = coo_matrix((np.r_[ww, ww], (np.r_[r, c], np.r_[c, r])), shape=(len(ii), len(ii))).tocsr()
    d = dijkstra(G, indices=np.unique(ids[src_ij[:, 0], src_ij[:, 1]]), min_only=True)
    out[ii, jj] = d
    return out


def partition_owner_map(names, pts, ops, cams_xy, cell: float = 0.05, min_count: float = 2.0, open_m: float = 0.30,
                        wall_half_m: float = 0.15, wall_len_m: float = 0.8, grow_m: float = 0.5, door_head_m: float = 0.25, home_m: float = 0.6, log=lambda m: None) -> tuple:
    """merge.split_partition (12-09): exclusive 2D owner map -> (owner (nx,ny) int index into names, lo, record).
    pts/ops: placed trained splat centers and opacities (0..1); cams_xy: placed camera centers (N,2) or None.
    1 footprint per section: its opaque floor (trained splats only), small holes filled (not the long empty line under
      a wall: filling it joined a room's floor to the corridor floor it saw through its door), opened at door necks,
      kept where its home cameras stand, shaved edges given back only along its own floor (never across a wall)
    2 conflicts: the section that walks there shorter from its home cameras without crossing its own walls
    3 grow each claim up to its own walls; 4 the rest (wall cores, outside) to the nearest claim."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    allp = np.concatenate([pts[n][:, :2] for n in names])
    lo = np.percentile(allp, 0.1, axis=0) - 1.0
    hi = np.percentile(allp, 99.9, axis=0) + 1.0
    shape = _grid_shape(lo, hi, cell, "split_partition")

    def grid(X):
        ij = np.floor((X - lo) / cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        return _count_grid(ij[ok, 0], ij[ok, 1], shape)

    def cam_cells(C):
        if C is None or not len(C):
            return np.zeros((0, 2), int)
        ij = np.floor((C - lo) / cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        return ij[ok]

    idx = {n: i for i, n in enumerate(names)}
    home = {}  # home cameras: no camera of another section within home_m (a room video's corridor part is not home)
    for n in names:
        c = cams_xy.get(n)
        if c is None or not len(c):
            home[n] = np.zeros((0, 2))
            continue
        others = [cams_xy[m] for m in names if m != n and cams_xy.get(m) is not None and len(cams_xy[m])]
        if others:
            d, _ = cKDTree(np.concatenate(others)).query(c, k=1)
            home[n] = c[d > home_m]
        else:
            home[n] = c
    ro = max(1, int(round(open_m / cell)))

    def fill_small_holes(m):
        """fill holes in a floor mask except long thin ones (the empty line under a wall between two floors)"""
        lab, k = ndimage.label(~m)
        if not k:
            return m
        ids = np.arange(1, k + 1)
        size = np.asarray(ndimage.sum(np.ones(shape), lab, ids))
        half = np.asarray(ndimage.maximum(ndimage.distance_transform_edt(~m), lab, ids))  # half thickness, cells
        thin_long = (half <= wall_half_m / cell) & (size * cell * cell >= wall_half_m * 2 * wall_len_m)
        fill = np.r_[False, ~thin_long]
        edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        fill[edge] = False
        return m | fill[lab]

    def region(m, n):
        """cells of m in components (after opening = door necks cut) holding home cameras of n; the opening's shaved
        edges given back by growing ro steps inside m only. Worked on m's bounding box plus a margin wider than every
        step's reach (opening ro, growth inside m): the same cells as on the whole grid, at a fraction of the cost."""
        out = np.zeros(m.shape, bool)
        rows = np.flatnonzero(m.any(1))
        if not len(rows):
            return out
        cols = np.flatnonzero(m.any(0))
        pad = ro + 3
        w = (slice(max(0, rows[0] - pad), min(m.shape[0], rows[-1] + pad + 1)),
             slice(max(0, cols[0] - pad), min(m.shape[1], cols[-1] + pad + 1)))
        mw = m[w]
        mo = ndimage.binary_opening(mw, _disk(ro))
        lab, _ = ndimage.label(mo)
        ij = cam_cells(home[n]) - np.array([w[0].start, w[1].start])
        ij = ij[(ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < mw.shape[0]) & (ij[:, 1] < mw.shape[1])]
        hit = np.unique(lab[ij[:, 0], ij[:, 1]]) if len(ij) else np.zeros(0, int)
        keep = np.isin(lab, hit[hit > 0])
        if not keep.any():
            return out
        other = ndimage.binary_dilation(mo & ~keep, _disk(1))
        out[w] = ndimage.binary_dilation(keep, iterations=ro, mask=mw & ~other) | keep
        return out

    D = {}
    W = {}
    for n in names:
        P, op = pts[n], ops[n]
        D[n] = ndimage.uniform_filter(grid(P[(op > 0.5) & (np.abs(P[:, 2]) <= 0.12), :2]), 3)
        w = grid(P[(op > 0.5) & (P[:, 2] > 0.3) & (P[:, 2] < 1.8), :2]) >= 1
        W[n] = w | ndimage.binary_closing(w, _disk(2))  # own walls, gaps between big flat wall splats bridged
    F = {n: region(fill_small_holes(D[n] >= min_count), n) for n in names}
    partition_owner_map.last = {"F": F, "lo": lo, "W": W}  # for boundary drafting tools
    # conflicts: shorter walk from own home cameras without crossing own walls (density lied: a room video sees
    # corridor floor through its door denser than the corridor video)
    claim = np.full(shape, -1, np.int32)
    best = np.full(shape, np.inf)
    for n in names:
        g = walk_distance(ndimage.binary_dilation(F[n], _disk(2)), W[n], cam_cells(home[n]), cell)
        g[F[n] & ~np.isfinite(g)] = 1e6   # own floor unreachable on foot still beats nothing
        b = F[n] & (g < best)
        claim[b] = idx[n]
        best[b] = g[b]
    # overlapped areas where one section clearly stood more (cameras inside) go to it whole: the corridor video that
    # walked into room4 has fewer cameras there than the room4 video, though it is often nearer
    nF = sum(F[n].astype(np.int8) for n in names)
    olab, nol = ndimage.label(nF >= 2)
    if nol:
        votes = np.zeros((nol + 1, len(names)), np.int64)
        for n in names:
            ij = cam_cells(cams_xy.get(n))
            if len(ij):
                np.add.at(votes[:, idx[n]], olab[ij[:, 0], ij[:, 1]], 1)
        for k in range(1, nol + 1):
            v = votes[k]
            o = np.argsort(-v)
            if v[o[0]] >= 5 and v[o[0]] >= 2 * v[o[1]]:
                comp = (olab == k) & F[names[o[0]]]
                claim[comp] = o[0]
    rec = {"cell_m": cell, "sections": {}}
    for n in names:  # islands won inside another room go back
        m = claim == idx[n]
        keep = region(m, n)
        claim[m & ~keep] = -1
        rec["sections"][n] = {"home_cameras": int(len(home[n])), "floor_m2": round(float(keep.sum()) * cell * cell, 2),
                              "islands_m2": round(float((m & ~keep).sum()) * cell * cell, 2)}
    # grow each claim through its own free space up to its own walls, in lockstep; rooms first for door_head_m so a
    # doorway (no wall to stop at) is the room's: the corridor video saw a closed or dark opening there, which hid the
    # room behind it, and the room's door leaf and frame are better from inside
    hub = max(names, key=lambda n: rec["sections"][n]["floor_m2"])
    head = int(round(door_head_m / cell))
    grown = 0
    n_it = head + int(round(grow_m / cell))
    # each claim grows at most one cell per step: work on its bounding box + n_it + 2 cells (same cells as the whole
    # grid). A cell taken earlier in a step is no longer free (claim < 0) for the sections after it.
    win = {}
    for n in names:
        ii, jj = np.nonzero(claim == idx[n])
        win[n] = None if not len(ii) else (
            slice(max(0, ii.min() - n_it - 2), min(shape[0], ii.max() + n_it + 3)),
            slice(max(0, jj.min() - n_it - 2), min(shape[1], jj.max() + n_it + 3)))
    for it in range(n_it):
        taken = 0
        for n in names:
            if (it < head and n == hub) or win[n] is None:
                continue
            w = win[n]
            cl = claim[w]                                     # a view: writes go to claim
            c = ndimage.binary_dilation(cl == idx[n], _disk(1)) & (cl < 0) & ~W[n][w]
            cl[c] = idx[n]
            taken += int(c.sum())
        grown += taken
        if not taken and it >= head:
            break
    rec["hub"] = hub
    rec["grown_m2"] = round(grown * cell * cell, 2)
    if (claim < 0).all():
        return None, lo, rec
    _, (ii, jj) = ndimage.distance_transform_edt(claim < 0, return_indices=True)
    owner = claim[ii, jj]
    log(f"partition: owner map {shape[0]}x{shape[1]} cells of {cell} m, floors "
        + ", ".join(f"{n} {r['floor_m2']} m2" for n, r in rec["sections"].items()) + f", grown {rec['grown_m2']} m2")
    return owner, lo, rec


def partition_keep(P: np.ndarray, i: int, owner: np.ndarray, lo, cell: float, axes_xy: np.ndarray | None = None) -> np.ndarray:
    """Keep mask: center cell and (if given) both ends of the widest horizontal axis (N,2 offsets) owned by i.
    Points off the grid count as owned by the nearest edge cell."""
    def own(X):
        ij = np.floor((X - lo) / cell).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, owner.shape[0] - 1)
        ij[:, 1] = np.clip(ij[:, 1], 0, owner.shape[1] - 1)
        return owner[ij[:, 0], ij[:, 1]] == i
    keep = own(P[:, :2])
    if axes_xy is not None:
        keep &= own(P[:, :2] + axes_xy) & own(P[:, :2] - axes_xy)
    return keep


def widest_xy_axis(ply, M, sigma: float, chunk: int = 2_000_000) -> np.ndarray | None:
    """Per splat, sigma x the horizontal part of its widest (in xy) principal axis in placed coordinates (N,2)."""
    if sigma <= 0:
        return None
    try:
        f = plyio.read_fields(ply, ["scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    except Exception:  # noqa: BLE001
        return None
    M = np.asarray(M, float)
    A = M[:3, :3]
    n = len(f["scale_0"])
    out = np.zeros((n, 2), np.float32)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        q = np.stack([f["rot_0"][a:b], f["rot_1"][a:b], f["rot_2"][a:b], f["rot_3"][a:b]], 1).astype(np.float64)
        R = plyio.quat_to_mat(q)                                   # (k,3,3), columns = local axes
        S = np.exp(np.stack([f["scale_0"][a:b], f["scale_1"][a:b], f["scale_2"][a:b]], 1).astype(np.float64))
        V = np.einsum("ij,kjl->kil", A, R) * S[:, None, :]          # placed axes x scale, columns
        xy = V[:, :2, :]                                            # (k,2,3)
        k = np.argmax(np.linalg.norm(xy, axis=1), axis=1)
        out[a:b] = sigma * xy[np.arange(b - a), :, k]
    return out


def read_bounds(path) -> dict:
    """merge.split_bounds file -> {"hub", "rects": {room: keep rect}, "hub_rects": {room: rect the hub gives up}}.
    Each section entry has "rect" [x0, x1, y0, y1]; optional "keep" (what the room keeps) and "hub_rect" (what the
    hub loses) let the two sides stop at different lines, e.g. each at the other's wall face, overlapping only
    inside the wall where neither side can be seen. Both default to "rect"."""
    d = schemas.read_json(path)
    rects, hub_rects = {}, {}
    for n, r in (d.get("sections") or {}).items():
        for key, dst in (("keep", rects), ("hub_rect", hub_rects)):
            v = r.get(key, r["rect"])
            x0, x1, y0, y1 = (float(t) for t in v)
            if not (x1 > x0 and y1 > y0):
                raise ValueError(f"{path}: {n} {key} {v} must be [x0, x1, y0, y1] with x1 > x0, y1 > y0")
            dst[n] = (x0, x1, y0, y1)
    return {"hub": d.get("hub"), "rects": rects, "hub_rects": hub_rects}


def bounds_distances(P: np.ndarray, n: str, bounds: dict) -> np.ndarray:
    """(N,4) distance from each xy to the edge of section n's own region along -x, +x, -y, +y (inf = no edge).
    Room: its rectangle (negative = outside). Hub: distance to the first room rectangle the ray enters."""
    x, y = P[:, 0], P[:, 1]
    rects = bounds["rects"]
    out = np.full((len(P), 4), np.inf)
    if n in rects:
        x0, x1, y0, y1 = rects[n]
        return np.stack([x - x0, x1 - x, y - y0, y1 - y], 1)
    for (x0, x1, y0, y1) in bounds.get("hub_rects", rects).values():
        iny = (y > y0) & (y < y1)
        inx = (x > x0) & (x < x1)
        out[:, 0] = np.where(iny & (x >= x1), np.minimum(out[:, 0], x - x1), out[:, 0])
        out[:, 1] = np.where(iny & (x <= x0), np.minimum(out[:, 1], x0 - x), out[:, 1])
        out[:, 2] = np.where(inx & (y >= y1), np.minimum(out[:, 2], y - y1), out[:, 2])
        out[:, 3] = np.where(inx & (y <= y0), np.minimum(out[:, 3], y0 - y), out[:, 3])
        inside = inx & iny
        out[inside] = -1.0
    return out


def squash_cov(Sl: np.ndarray, u_l: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Covariances (k,3,3) shrunk by factor f (k,) along unit directions u_l (k,3)."""
    A = np.eye(3)[None] - (1.0 - f)[:, None, None] * np.einsum("ki,kj->kij", u_l, u_l)
    return A @ Sl @ np.transpose(A, (0, 2, 1))


def _xyz_sample(path: Path, at_most: int = 200_000) -> np.ndarray:
    """Finite splat centres, every k-th row (bounds only)."""
    P = plyio.read_xyz(path)
    P = P[:: max(1, len(P) // at_most)]
    return P[np.isfinite(P).all(1)]


def finite_copy(path: Path, out_dir: Path, name: str, log=lambda m: None) -> Path:
    """path, or a copy without NaN/inf splats in out_dir/<name>.ply when it has any (the source is never changed)."""
    h = plyio.read_header(path)
    if h.count == 0:
        return path
    mm = np.memmap(path, dtype=h.dtype, mode="r", offset=h.data_offset, shape=(h.count,))
    try:
        bad = int((~plyio.finite_rows(mm)).sum())
    finally:
        del mm
    if not bad:
        return path
    ply, _ = plyio.drop_nonfinite(plyio.read(path))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.ply"
    plyio.write(out, ply)
    log(f"warning: {name}: {bad:,} splats with NaN/inf values left out (training diverged there?)")
    return out


def split_bounds(names, plys, layout, masks, mc, notes, log=lambda m: None, bounds_path=None, out_dir=None) -> None:
    """merge.split_bounds: fixed wall boundaries decided before merging; cut splats centered outside their own
    region, squash the ones reaching across it (rewritten PLY in out_dir/<section>.ply replaces plys[n])."""
    bounds = read_bounds(bounds_path)
    sigma = float(getattr(mc, "split_bounds_sigma", 2.0))
    hub = bounds["hub"]
    for n in names:
        if n != hub and n not in bounds["rects"]:
            notes.append(f"{n}: not in {Path(bounds_path).name}, kept whole (no boundary)")
            continue
        M = layout[n]["matrix"]
        P = align.apply(M, plyio.read_xyz(plys[n]))
        dist = bounds_distances(P, n, bounds)
        keep = (dist > 0).all(1)
        squashed = 0
        if sigma > 0:
            s, R, _ = plyio.similarity_parts(M)
            f = plyio.read_fields(plys[n], ["scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
            idx = np.flatnonzero(keep)

            def local_cov(rows):
                S = np.exp(np.stack([f["scale_0"][rows], f["scale_1"][rows], f["scale_2"][rows]], 1).astype(np.float64))
                Q = plyio.quat_to_mat(np.stack([f["rot_0"][rows], f["rot_1"][rows], f["rot_2"][rows], f["rot_3"][rows]], 1).astype(np.float64))
                return Q @ (S[:, :, None] ** 2 * np.transpose(Q, (0, 2, 1)))
            fx = np.ones(len(idx))
            fy = np.ones(len(idx))
            for a0 in range(0, len(idx), 1_000_000):                         # chunks: covariances are 9 doubles each
                sl = slice(a0, a0 + 1_000_000)
                Sp = (s * s) * np.einsum("ij,kjl,ml->kim", R, local_cov(idx[sl]), R)   # placed covariance
                ex = sigma * np.sqrt(np.maximum(Sp[:, 0, 0], 0))
                ey = sigma * np.sqrt(np.maximum(Sp[:, 1, 1], 0))
                d = dist[idx[sl]]
                fx[sl] = np.clip(np.minimum(d[:, 0], d[:, 1]) / np.maximum(ex, 1e-9), 0.02, 1.0)
                fy[sl] = np.clip(np.minimum(d[:, 2], d[:, 3]) / np.maximum(ey, 1e-9), 0.02, 1.0)
            sel = (fx < 1) | (fy < 1)
            if sel.any():
                k = np.flatnonzero(sel)
                C = local_cov(idx[k])
                for ax, ff in ((0, fx[k]), (1, fy[k])):
                    u_l = np.broadcast_to(R[ax], (len(k), 3))                   # placed axis in local coords (R^T e)
                    C = squash_cov(C, u_l, ff)
                lam, V = np.linalg.eigh(C)
                V = V * np.where(np.linalg.det(V) < 0, -1.0, 1.0)[:, None, None]
                ply = plyio.read(plys[n])
                dd = ply.data.copy()
                rows = idx[k]
                ls = 0.5 * np.log(np.maximum(lam, 1e-20))
                for j in range(3):
                    dd[f"scale_{j}"][rows] = ls[:, j].astype(dd[f"scale_{j}"].dtype)
                q = plyio.mat_to_quat(V)
                for j in range(4):
                    dd[f"rot_{j}"][rows] = q[:, j].astype(dd[f"rot_{j}"].dtype)
                out_dir = Path(out_dir) if out_dir is not None else Path(plys[n]).parent
                out_dir.mkdir(parents=True, exist_ok=True)
                outp = out_dir / f"{n}.ply"
                plyio.write(outp, plyio.GaussianPly(dd, ply.comments))
                plys[n] = outp
                squashed = int(len(k))
                del ply, dd
        if n in masks:
            keep &= masks[n]
        masks[n] = keep
        kept = int(keep.sum())
        layout[n]["split"] = {"applied": True, "mode": "bounds", "kept": kept, "dropped": int(len(keep) - kept),
                              "squashed": squashed, "sigma": sigma, "hub": n == hub,
                              "rect": list(bounds["rects"].get(n, ())) or None}
        msg = (f"{n}: wall bounds kept {kept:,}, cut {len(keep) - kept:,} centered outside, squashed {squashed:,} "
               f"reaching across the boundary ({'hub: outside all rooms' if n == hub else bounds['rects'][n]})")
        notes.append(msg)
        log(msg)


def hub_sides(bounds: dict) -> list[dict]:
    """Room rectangle sides that face the hub (probe 5 cm outside is in no other room), with their span."""
    rects = bounds["rects"]
    out = []
    for m, (x0, x1, y0, y1) in rects.items():
        for side, ax, b, sign, (s0, s1) in (("x0", 0, x0, 1, (y0, y1)), ("x1", 0, x1, -1, (y0, y1)),
                                            ("y0", 1, y0, 1, (x0, x1)), ("y1", 1, y1, -1, (x0, x1))):
            out.append({"room": m, "side": side, "ax": ax, "b": b, "sign": sign, "s0": s0, "s1": s1})
    return out


def _probe_other(rects, room, ax, b, sign, along):
    probe = np.zeros((len(along), 2))
    probe[:, ax] = b - sign * 0.05
    probe[:, 1 - ax] = along
    other = np.zeros(len(along), bool)
    for m, (a0, a1, c0, c1) in rects.items():
        if m != room:
            other |= (probe[:, 0] > a0) & (probe[:, 0] < a1) & (probe[:, 1] > c0) & (probe[:, 1] < c1)
    return other


def bounds_flatten(names, plys, layout, masks, bounds: dict, doors, out_dir: Path, band: float = 0.25,
                   angle_deg: float = 20.0, plane_tol: float = 0.01, normal_max: float = 0.005,
                   inplane_max: float = 0.08, max_split: int = 8, door_half: float = 0.45,
                   log=lambda m: None) -> dict:
    """merge.split_bounds_flatten: on both sides of every hub-shared wall (band m, doorways excluded) make the two
    wall faces thin and fine so centre-distance sorting cannot interleave them (leak if L_hub + L_room > 2*gap):
    wall-face splats (shortest axis within angle_deg of the wall normal) get their centre clamped to the face's
    median plane +- plane_tol and normal 2-sigma <= normal_max; any splat in the band whose longest 2-sigma
    exceeds inplane_max is split along that axis into n = ceil(len / inplane_max) (<= max_split) copies,
    sigma / n each, same opacity. Masks are applied first (rows change). Rewritten PLY in out_dir/<section>.ply."""
    rects = bounds["rects"]
    hub = bounds["hub"]
    sides = hub_sides(bounds)
    cos_a = np.cos(np.radians(angle_deg))
    rec = {}
    for n in names:
        mine = [sd for sd in sides if sd["room"] == n] if n in rects else (sides if n == hub else [])
        if not mine:
            continue
        M = np.asarray(layout[n]["matrix"], float)
        sc, R, _ = plyio.similarity_parts(M)
        ply = plyio.read(plys[n])
        dd = ply.data[masks[n]] if n in masks else ply.data.copy()
        P = align.apply(M, np.stack([dd["x"], dd["y"], dd["z"]], 1).astype(np.float64))
        S = np.stack([dd[f"scale_{j}"] for j in range(3)], 1).astype(np.float64)        # local log sigma
        Q = plyio.quat_to_mat(np.stack([dd[f"rot_{j}"] for j in range(4)], 1).astype(np.float64))
        op = 1.0 / (1.0 + np.exp(-dd["opacity"].astype(np.float64)))
        Lc = np.stack([dd["x"], dd["y"], dd["z"]], 1).astype(np.float64)
        sel_any = np.zeros(len(dd), bool)
        flat = 0
        for sd in mine:
            ax, oth, b, sign = sd["ax"], 1 - sd["ax"], sd["b"], sd["sign"]
            d = (P[:, ax] - b) * sign
            inband = ((d >= 0) & (d < band)) if n != hub else ((d < 0) & (d >= -band))
            sel = inband & (P[:, oth] > sd["s0"]) & (P[:, oth] < sd["s1"])
            if not sel.any():
                continue
            sel &= ~_probe_other(rects, sd["room"], ax, b, sign, P[:, oth])
            for dr in doors or []:
                if dr["room"] == sd["room"] and dr["side"] == sd["side"]:
                    sel &= np.abs(P[:, oth] - dr["s"]) > door_half
            idx = np.flatnonzero(sel)
            if not len(idx):
                continue
            sel_any[idx] = True
            kmin = np.argmin(S[idx], 1)
            axis_l = Q[idx, :, kmin]                                   # local direction of the shortest axis
            axis_p = axis_l @ R.T                                      # placed direction
            aligned = np.abs(axis_p[:, ax]) > cos_a
            ia = idx[aligned]
            if len(ia) < 20:
                continue
            w = op[ia] > 0.3
            plane = float(np.median(P[ia[w] if w.sum() >= 20 else ia, ax]))
            target = np.clip(P[ia, ax], plane - plane_tol, plane + plane_tol)
            shift_p = np.zeros((len(ia), 3))
            shift_p[:, ax] = target - P[ia, ax]
            Lc[ia] += (shift_p @ R) / sc                               # placed -> local (R^T v / s)
            cap = np.log(normal_max / 2.0 / sc)
            S[ia, kmin[aligned]] = np.minimum(S[ia, kmin[aligned]], cap)
            flat += len(ia)
            rec.setdefault(n, {})[f"{sd['room']}:{sd['side']}"] = {"plane": round(plane, 4), "flattened": int(len(ia))}
        # split long splats in the bands
        idx = np.flatnonzero(sel_any)
        kmax = np.argmax(S[idx], 1)
        two_sig = 2.0 * sc * np.exp(S[idx, kmax])
        long_ = two_sig > inplane_max
        ib, kb = idx[long_], kmax[long_]
        nsplit = np.minimum(max_split, np.ceil(two_sig[long_] / inplane_max)).astype(int)
        dd = dd.copy()
        for j, c in enumerate("xyz"):
            dd[c] = Lc[:, j].astype(dd[c].dtype)
        for j in range(3):
            dd[f"scale_{j}"] = S[:, j].astype(dd[f"scale_{j}"].dtype)
        new = []
        for k in np.unique(nsplit):
            g = nsplit == k
            rows, kk = ib[g], kb[g]
            sig = np.exp(S[rows, kk])
            dirs = Q[rows, :, kk]
            for i in range(k):
                t = (-1.0 + (2 * i + 1) / k) * np.sqrt(3.0) * sig
                part = dd[rows].copy()
                pos = Lc[rows] + dirs * t[:, None]
                for j, c in enumerate("xyz"):
                    part[c] = pos[:, j].astype(part[c].dtype)
                for j in range(3):
                    col = S[rows, j].copy()
                    col[kk == j] -= np.log(k)
                    part[f"scale_{j}"] = col.astype(part[f"scale_{j}"].dtype)
                new.append(part)
        keep = np.ones(len(dd), bool)
        keep[ib] = False
        out = np.concatenate([dd[keep]] + new) if new else dd
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        outp = out_dir / f"{n}.ply"
        plyio.write(outp, plyio.GaussianPly(out, ply.comments))
        plys[n] = outp
        masks.pop(n, None)
        r = rec.setdefault(n, {})
        r["_total"] = {"flattened": int(flat), "split": int(len(ib)), "rows_before": int(len(dd)), "rows_after": int(len(out))}
        log(f"{n}: flatten {flat:,} wall-face splats, split {len(ib):,} long splats -> {len(out):,} rows "
            f"(band {band} m, normal <= {normal_max} m, in-plane <= {inplane_max} m)")
        del ply, dd, out, new
    return rec


def bounds_inset(names, plys, layout, masks, bounds: dict, doors, width: float, shift: float, out_dir: Path,
                 log=lambda m: None, door_half: float = 0.45, taper: float = 0.15) -> dict:
    """merge.split_bounds_inset: room splats within `width` of a rectangle side shared with the hub are pushed
    into the room by a continuous compression d' = shift + d * (width - shift) / width (shift at the side, 0 at
    d = width). Splats are sorted by centre distance, so a room wall face only ~10 cm behind the hub's wall face
    gets drawn in front of it at oblique views (teal bleeding through an opaque corridor wall, 12-09 test).
    Doorways (camera crossings) are left alone, with a linear taper of `taper` m beside each jamb.
    Centres only; covariances untouched. Rewritten PLY in out_dir/<section>.ply replaces plys[n]."""
    rects = bounds["rects"]
    rec = {}
    for n in names:
        if n not in rects:
            continue
        x0, x1, y0, y1 = rects[n]
        M = layout[n]["matrix"]
        P = align.apply(M, plyio.read_xyz(plys[n]))
        Q = P.copy()
        moved = 0
        for side, ax, b, sign, (s0, s1) in (("x0", 0, x0, 1, (y0, y1)), ("x1", 0, x1, -1, (y0, y1)),
                                            ("y0", 1, y0, 1, (x0, x1)), ("y1", 1, y1, -1, (x0, x1))):
            oth = 1 - ax
            d = (P[:, ax] - b) * sign                                   # distance into the room
            band = (d >= 0) & (d < width) & (P[:, oth] > s0) & (P[:, oth] < s1)
            if not band.any():
                continue
            # hub-shared: a probe just outside the side is not inside another room
            probe = np.zeros((len(P), 2))
            probe[:, ax] = b - sign * 0.05
            probe[:, oth] = P[:, oth]
            other = np.zeros(len(P), bool)
            for m, (a0, a1, c0, c1) in rects.items():
                if m != n:
                    other |= (probe[:, 0] > a0) & (probe[:, 0] < a1) & (probe[:, 1] > c0) & (probe[:, 1] < c1)
            sel = band & ~other
            if not sel.any():
                continue
            f = np.ones(len(P))
            for dr in doors or []:
                if dr["room"] == n and dr["side"] == side:
                    off = np.abs(P[:, oth] - dr["s"])
                    f = np.minimum(f, np.clip((off - door_half) / taper, 0.0, 1.0))
            new_d = shift + d * (width - shift) / width
            delta = (new_d - d) * f * sel
            Q[:, ax] += sign * delta
            k = int(((np.abs(delta) > 1e-4)).sum())
            moved += k
            rec.setdefault(n, {})[side] = k
        if moved:
            ply = plyio.read(plys[n])
            dd = ply.data.copy()
            L = align.apply(np.linalg.inv(M), Q)
            for j, c in enumerate("xyz"):
                dd[c] = L[:, j].astype(dd[c].dtype)
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            outp = out_dir / f"{n}.ply"
            plyio.write(outp, plyio.GaussianPly(dd, ply.comments))
            plys[n] = outp
            del ply, dd
        log(f"{n}: inset {moved:,} splats near hub-shared walls (width {width} m, shift {shift} m) {rec.get(n, {})}")
    return rec


def bounds_finetune(names, plys, masks, secmap, cfg, out_dir: Path, iters: int, log=lambda m: None,
                    layout: dict | None = None, bounds: dict | None = None, growth: bool = False) -> dict:
    """merge.split_bounds_finetune: write each section's cut PLY (kept rows only, squashed covariances) as init.ply,
    retrain it iters iterations on the section's own images (Brush, no growth/prune, fixed lr) and use the result
    in place of plys[n] (mask dropped: the PLY now holds only kept rows). Section data folders are only linked."""
    from ..trainers import REGISTRY
    from .finetune import build_data_view, remove_data_view
    ad = REGISTRY["brush"]
    exe = cfg.tools.brush
    fc = cfg.finetune
    rec = {}
    from . import bounds_masks as bm
    from ..colmap.model import read_images
    quads = None
    if layout is not None and bounds is not None:   # doorways from every video's camera path (time = image name order)
        cams = {}
        for n in names:
            sp = secmap[n][1]
            sp = (sp.data_clean if sp.data_clean.exists() else sp.root / "data") / "sparse"
            ims = sorted(read_images(sp).values(), key=lambda i: i.name)
            cams[n] = align.apply(layout[n]["matrix"], np.array([i.center for i in ims]))
        doors = bm.door_crossings(bounds, cams)
        quads = bm.door_quads(doors)
        rec["_doors"] = doors
        log("bounds finetune doorways: " + ", ".join(f"{d['room']} {d['side']} at {d['s']:.2f}" for d in doors))
    for n in names:
        sec, paths = secmap[n]
        src = paths.data_clean if paths.data_clean.exists() else paths.root / "data"
        d = out_dir / n
        if d.exists():                    # an earlier layout.json "ply" may point here: move, never delete
            from ..colmap.runner import move_aside
            log(f"{n}: previous bounds finetune -> {move_aside(d, 'prev').name}")
        d.mkdir(parents=True)
        ply = plyio.read(plys[n])
        if n in masks:
            ply.data = ply.data[masks[n]]
        init = d / "init.ply"
        plyio.write(init, ply)
        view = d / "data"
        build_data_view(src.resolve(), view, init)
        mrec = None
        if quads is not None and len(quads):
            op = 1.0 / (1.0 + np.exp(-ply.data["opacity"].astype(np.float64)))
            X = np.c_[ply.data["x"], ply.data["y"], ply.data["z"]][op > 0.2]
            ql = np.array([align.apply(np.linalg.inv(layout[n]["matrix"]), q) for q in quads])
            mrec = bm.door_masks(src.resolve() / "sparse", ql, view / "masks", kept=X)
            log(f"{n}: doorway masks {mrec['images']} images, mean {mrec['masked_mean']:.1%} of pixels left out")
        preset = ad.presets()["default"]
        cmd = ad.finetune_command(exe, view, d / "out", preset, preset.iters, iters, fc.lr_mean, fc.lr_scale,
                                  False, eval_split=False, growth=growth)
        log(f"{n}: bounds finetune {len(ply.data):,} splats, {iters} iterations{' with growth' if growth else ''} on {src}")
        r = runner.run(cmd, log_file=d / "train_log.txt")
        remove_data_view(view)
        out = ad.find_result(d / "out")
        if not r.ok or out is None:
            raise RuntimeError(f"{n}: bounds finetune failed (code {r.code}): {' / '.join(r.tail[-3:])}")
        init.unlink()
        plys[n] = out
        masks.pop(n, None)
        rec[n] = {"splats": int(len(ply.data)), "iters": int(iters), "ply": str(out), "data": str(src),
                  "door_masks": mrec, "growth": bool(growth)}
        if growth:
            rec[n]["splats_after"] = int(len(plyio.read_xyz(out)))
            log(f"{n}: after growth {rec[n]['splats_after']:,} splats")
    return rec


def bounds_curtain(names, plys, layout, masks, bounds: dict, out_path, cell: float = 0.05, depth: float = 0.2,
                   z_top: float = 2.0, cams: dict | None = None, door_half_m: float = 0.5, log=lambda m: None) -> dict:
    """merge.split_bounds_curtain: opaque two-layer curtain on room boundaries where both sides have wall.
    Writes out_path (building/placed coords, SH0) and returns a record. Uses the already cut masks."""
    rects = bounds["rects"]
    secs = {}
    for n in names:
        M = layout[n]["matrix"]
        P = align.apply(M, plyio.read_xyz(plys[n]))
        f = plyio.read_fields(plys[n], ["opacity", "f_dc_0", "f_dc_1", "f_dc_2"])
        k = (1.0 / (1.0 + np.exp(-f["opacity"])) > 0.5) & (P[:, 2] > -0.05) & (P[:, 2] < z_top)
        if n in masks:
            k &= masks[n]
        secs[n] = (P[k], np.stack([f["f_dc_0"][k], f["f_dc_1"][k], f["f_dc_2"][k]], 1))
    from scipy import ndimage
    pos, col, normal_axis = [], [], []
    rec = {"sides": []}
    for n, (x0, x1, y0, y1) in rects.items():
        if n not in secs:
            continue
        for side, ax, b, sgn in (("x0", 0, x0, -1), ("x1", 0, x1, 1), ("y0", 1, y0, -1), ("y1", 1, y1, 1)):
            oth = 1 - ax
            s0, s1 = (y0, y1) if ax == 0 else (x0, x1)
            ns, nz = int(np.ceil((s1 - s0) / cell)), int(np.ceil(z_top / cell))
            layers = {}
            for which, pool in (("in", [n]), ("out", [m for m in names if m != n])):
                occ = np.zeros((ns, nz), np.float32)
                csum = np.zeros((ns, nz, 3), np.float32)
                for m in pool:
                    P, C = secs[m]
                    dpt = (P[:, ax] - b) * sgn                    # >0 outside the room
                    sel = ((dpt < 0) & (dpt > -depth)) if which == "in" else ((dpt > 0) & (dpt < depth))
                    sel &= (P[:, oth] > s0) & (P[:, oth] < s1)
                    i = np.clip(((P[sel, oth] - s0) / cell).astype(int), 0, ns - 1)
                    j = np.clip((P[sel, 2] / cell).astype(int), 0, nz - 1)
                    np.add.at(occ, (i, j), 1.0)
                    np.add.at(csum, (i, j), C[sel])
                occ3 = ndimage.uniform_filter(occ, 3) * 9
                c3 = np.stack([ndimage.uniform_filter(csum[..., c], 3) * 9 for c in range(3)], -1)
                layers[which] = (occ3 >= 1.0, c3 / np.maximum(occ3, 1e-6)[..., None])
            wall = layers["in"][0] & layers["out"][0]
            # doorways: where any video's camera path crosses this boundary line (consecutive frames on both sides)
            doors = []
            for C in (cams or {}).values():
                if C is None or len(C) < 2:
                    continue
                dd = (C[:, ax] - b) * sgn
                k = np.flatnonzero((np.sign(dd[:-1]) != np.sign(dd[1:])) & (np.abs(dd[:-1] - dd[1:]) < 1.0))
                sc = (C[k, oth] + C[k + 1, oth]) / 2
                doors += [float(v) for v in sc if s0 - door_half_m < v < s1 + door_half_m]
            for v in doors:
                lo_i = int(np.floor((v - door_half_m - s0) / cell))
                hi_i = int(np.ceil((v + door_half_m - s0) / cell))
                wall[max(0, lo_i):max(0, min(ns, hi_i)), :] = False
            wall = ndimage.binary_opening(wall, np.ones((3, 3), bool)) if wall.any() else wall   # no lone specks
            if not wall.any():
                continue
            i, j = np.nonzero(wall)
            s = s0 + (i + 0.5) * cell
            z = (j + 0.5) * cell
            for which, off in (("in", -0.01), ("out", 0.01)):
                q = np.zeros((len(i), 3))
                q[:, ax] = b + sgn * off
                q[:, oth] = s
                q[:, 2] = z
                pos.append(q)
                col.append(layers[which][1][i, j])
                normal_axis.append(np.full(len(i), ax))
            rec["sides"].append({"section": n, "side": side, "cells": int(len(i)), "doors_at": sorted({round(v, 1) for v in doors}),
                                 "m2": round(len(i) * cell * cell, 2)})
    if not pos:
        rec["count"] = 0
        return rec
    Q = np.concatenate(pos)
    Cc = np.concatenate(col)
    A = np.concatenate(normal_axis)
    ply = plyio.make(len(Q), plyio.brush_names(0), ["comment IndoorGS bounds curtain (building coords)"])
    d = ply.data
    d["x"], d["y"], d["z"] = Q[:, 0], Q[:, 1], Q[:, 2]
    wide, thin = np.log(cell * 0.6), np.log(0.002)
    d["scale_0"] = np.where(A == 0, thin, wide)
    d["scale_1"] = np.where(A == 1, thin, wide)
    d["scale_2"] = wide
    d["rot_0"] = 1.0
    d["opacity"] = 6.0
    for c in range(3):
        d[f"f_dc_{c}"] = Cc[:, c]
    plyio.write(out_path, ply)
    rec["count"] = int(len(Q))
    rec["ply"] = str(out_path)
    log(f"bounds curtain: {len(Q):,} splats on " + ", ".join(f"{r['section']} {r['side']} {r['m2']} m2" for r in rec["sides"]))
    return rec


def split_partition(names, plys, layout, cams, masks, mc, notes, log=lambda m: None) -> None:
    """merge.split_partition: exclusive owner map; every splat kept by exactly the section owning its cell(s)."""
    cell = float(getattr(mc, "split_partition_cell", 0.05))
    sigma = float(getattr(mc, "split_partition_sigma", 2.0))
    pts, ops, allp, cams_xy = {}, {}, {}, {}
    for i, n in enumerate(names):
        P = align.apply(layout[n]["matrix"], plyio.read_xyz(plys[n]))
        op = 1.0 / (1.0 + np.exp(-plyio.read_fields(plys[n], ["opacity"])["opacity"]))
        t = trained_count(plys[n]) or len(P)
        allp[n] = P
        pts[n], ops[n] = P[:t], op[:t]   # fill backdrops follow the floor plan, not the real rooms: not evidence
        cams_xy[n] = None if cams[i] is None else cams[i][0][:, :2]
    owner, lo, rec = partition_owner_map(names, pts, ops, cams_xy, cell, log=log)
    del pts, ops
    if owner is None:
        notes.append("split_partition: no floor found, nothing split")
        return
    for i, n in enumerate(names):
        P = allp.pop(n)
        c_ok = partition_keep(P, i, owner, lo, cell)
        ax = widest_xy_axis(plys[n], layout[n]["matrix"], sigma)
        keep = c_ok if ax is None else partition_keep(P, i, owner, lo, cell, ax)
        by_extent = int((c_ok & ~keep).sum())
        if n in masks:
            keep &= masks[n]
        k = int(keep.sum())
        masks[n] = keep
        layout[n]["split"] = {"applied": True, "mode": "partition", "kept": k, "dropped": int(len(keep) - k),
                              "dropped_by_extent": by_extent, "sigma": sigma, **rec["sections"].get(n, {})}
        msg = (f"{n}: partition split kept {k:,}, dropped {len(keep) - k:,} (of which {by_extent:,} centered in own "
               f"cells but reaching across into another section at {sigma} sigma)")
        notes.append(msg)
        log(msg)


def floor_density(P: np.ndarray, opacity: np.ndarray, lo, shape, cell: float, z_tol: float = 0.12) -> np.ndarray:
    """Opaque floor splats (|z| <= z_tol, plan floor 0) per cell, 3x3 box-smoothed."""
    from scipy import ndimage
    op = 1.0 / (1.0 + np.exp(-opacity))
    X = P[(op > 0.5) & (np.abs(P[:, 2]) <= z_tol), :2]
    ij = np.floor((X - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    return ndimage.uniform_filter(_count_grid(ij[ok, 0], ij[ok, 1], shape), 3)


def floor_ownership(names, pts, plys, cams, owners, cell: float, log=lambda m: None,
                    ratio: float = 4.0, min_count: float = 2.0) -> dict:
    """merge.split_floor (12-09): change owners in place by floor masks; return {section: splats forced to drop}
    (over only other sections' floors: not rescued by split_cover)."""
    idx = [i for i, n in enumerate(names) if n in owners]
    allp = np.concatenate([pts[names[i]][:, :2] for i in idx])
    lo = np.percentile(allp, 0.1, axis=0) - 1.0
    hi = np.percentile(allp, 99.9, axis=0) + 1.0
    shape = _grid_shape(lo, hi, cell, "split_floor")
    D = {}
    for i in idx:
        n = names[i]
        D[i] = floor_density(pts[n], plyio.read_fields(plys[n], ["opacity"])["opacity"], lo, shape, cell)
    # a section owns a floor cell when its floor is dense there and several times denser than every other section's
    # (a room floor seen by the corridor only through the door is sparse in the corridor model); else shared
    F = {}
    if len(idx) > 1:          # densest other section per cell from the top two (was a max over the others per section)
        Ds = np.stack([D[i] for i in idx])
        top = np.argmax(Ds, 0)
        m1 = np.take_along_axis(Ds, top[None], 0)[0]
        m2 = np.partition(Ds, len(idx) - 2, axis=0)[len(idx) - 2]
        del Ds
    for k, i in enumerate(idx):
        other = np.where(top == k, m2, m1) if len(idx) > 1 else np.zeros(shape, np.float32)
        F[i] = (D[i] >= min_count) & (D[i] >= ratio * other)
    shared = np.zeros(shape, bool)
    for i in idx:
        shared |= D[i] >= min_count
    for i in idx:
        shared &= ~F[i]
    forced = {}
    # ratio > 1: the floors are disjoint (each is >= ratio x every other), so one owner grid answers "whose floor" for
    # every section at once; else the first other floor in idx order per splat, as before
    first = None
    if ratio > 1 and min_count > 0:
        first = np.full(shape, -1, np.int32)
        for j in idx:
            first[F[j]] = j
    for i in idx:
        n = names[i]
        ij = np.clip(np.floor((pts[n][:, :2] - lo) / cell).astype(int), 0, np.array(shape) - 1)
        own = F[i][ij[:, 0], ij[:, 1]]
        if first is not None:
            other = first[ij[:, 0], ij[:, 1]]
            other[other == i] = -1
        else:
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
            msg = (f"{n}: kept {nfar:,} far splats outside captured area (merge.far_action keep: backdrop shell) "
                   f"({how})")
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



def _walls_frame(paths, src) -> tuple[np.ndarray, float] | None:
    """walls.detect frame of this section (planes.json "frame") if it was built from the same model merge places;
    else None (auto_place measures the floor itself)."""
    if src is None or not paths.planes_json.exists():
        return None
    try:
        from .walls import model_identity
        d = schemas.read_json(paths.planes_json)
        fr = d.get("frame") or {}
        if d.get("planes_source") != "detected" or "matrix_4x4" not in fr or not fr.get("unit_known", True) \
                or not fr.get("m_per_unit"):
            return None             # no floor found: its scale is a guess, auto_place measures (and warns) itself
        if not d.get("source_identity") or d["source_identity"] != model_identity(src.model_dir):
            return None
        return np.asarray(fr["matrix_4x4"], float), fr.get("m_per_unit")
    except Exception:  # noqa: BLE001
        return None

def _rel_to(p: Path, root: Path) -> str:
    """Path relative to the project folder (posix), so moving or renaming the project keeps layout.json valid;
    absolute if outside it."""
    try:
        return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(p)


def _same_source(rec: str, now: Path, root: Path) -> bool:
    """layout.json source_ply record vs the PLY a section picks now. Older records are absolute: after a project
    move they still match when their last parts equal the path relative to the project."""
    rel = _rel_to(now, root)
    if rec == rel or Path(rec) == Path(now):
        return True
    rp, np_ = Path(rec).parts, Path(rel).parts
    return Path(rec).is_absolute() and not Path(rel).is_absolute() and len(rp) >= len(np_) \
        and tuple(rp[-len(np_):]) == tuple(np_)


class Merge(Stage):
    name = "merge"
    scope = "project"

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.building_ply, ctx.project.layout_json]

    def is_done(self, ctx: StageContext) -> bool:
        if not super().is_done(ctx):
            return False
        t = ctx.project.building_ply.stat().st_mtime      # re-run if manual position or captured room changed
        if any(f.exists() and f.stat().st_mtime > t
               for _, p in ctx.project.sections() for f in (p.root / MANUAL_OFFSET, p.scope_json)):
            return False
        return not self._inputs_changed(ctx, t)

    @staticmethod
    def _inputs_changed(ctx: StageContext, t: float) -> str | None:
        """Why the merged result is out of date (review 12-17): a section added or removed since, a section now picking
        another PLY (rerun train, cleanup or fill toggled), or its PLY newer than building.ply. None = up to date or
        unknown (layout.json from before it recorded source_ply)."""
        try:
            d = schemas.read_json(ctx.project.layout_json) or {}
            lay = d.get("sections") or {}
        except Exception:  # noqa: BLE001
            return None
        ed = edited_entries(d)        # review 12-20: an edited layout.json left merge "done" (link used the edit)
        if ed:
            return f"merged/layout.json edited by hand ({', '.join(ed)})"
        secs = ctx.project.sections()
        if not lay or not all(isinstance(e, dict) and e.get("source_ply") for e in lay.values()):
            return None
        if set(lay) != {s.name for s, _ in secs}:
            return "sections changed"
        for s, p in secs:
            try:
                now = section_ply(ctx.project, s, p)
            except Exception:  # noqa: BLE001
                return None
            if not _same_source(lay[s.name]["source_ply"], now, ctx.project.root):
                return f"{s.name}: now uses {now.name}"
            if now.exists() and now.stat().st_mtime > t:
                return f"{s.name}: {now.name} is newer than the merged result"
        return None

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        # layout.json is also the next merge's input -> keep it; run preserves it as layout_input_<time>.json
        return [ctx.project.building_ply]

    def run(self, ctx: StageContext) -> StageResult:
        from .base import Cancelled, restore_prev
        moved: list[tuple[Path, Path]] = []
        try:
            res = self._run(ctx, moved)
        except Cancelled:
            raise
        except Exception:
            restore_prev(self, ctx, moved)
            raise
        if not res.ok:          # review 12-20: a failed merge left the project without its previous building.ply
            restore_prev(self, ctx, moved)
        return res

    def _run(self, ctx: StageContext, moved: list) -> StageResult:
        pr = ctx.project
        secs = pr.sections()
        names = [s.name for s, _ in secs]
        plys = {s.name: section_ply(pr, s, p) for s, p in secs}
        missing = [f"{n} ({p})" for n, p in plys.items() if not p.exists()]
        if missing:                                       # checked before moving the old result aside: keep it
            return StageResult(False, "missing section PLY: " + ", ".join(missing))
        if pr.building_ply.exists():                      # re-run after changing manual position (no overwrite)
            from ..colmap.runner import move_aside
            old = move_aside(pr.building_ply, "prev")
            ctx.log(f"previous result {pr.building_ply.name} -> {old.name}")
            if old is not None:
                moved.append((pr.building_ply, old))
        source_plys = dict(plys)                          # what each section gave (plys[n] may be rewritten below)
        for n in names:                                   # NaN/inf splats (diverged training) -> finite copy
            plys[n] = finite_copy(plys[n], pr.merged / "finite", n, ctx.log)
        from .diagnose import paths_in_plan_coords
        on_plan = [s.name for s, p in secs if pr.has_space and paths_in_plan_coords(p)]
        user_layout, notes = {}, []
        secmap = {s.name: (s, p) for s, p in secs}
        plan_any = schemas.load_plan(pr.plan_json) if pr.has_space else None
        layout_input = None
        idents = {s.name: section_identity(p) for s, p in secs}
        lay_info: dict[str, dict] = {}
        if pr.layout_json.exists():
            try:
                user_layout, notes = read_layout(pr.layout_json, [n for n in names if n not in on_plan], lay_info,
                                                 idents)
                user_layout, layout_input = convert_input_layout(pr, user_layout, plan_any, secmap, ctx.log)
            except (ValueError, KeyError) as e:
                return StageResult(False, f"merged/layout.json read failed: {e}")
            if LEGACY_LAYOUT_HINT in notes:
                ctx.log("note: " + LEGACY_LAYOUT_HINT)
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
                li = lay_info.get(n) or {}
                layout[n] = {"matrix": user_layout[n], "input": user_layout[n].copy(),
                             "source": "manual" if li.get("kind") == "manual" else "layout.json"}
                if li.get("kind") == "manual":
                    layout[n]["pinned"] = bool(li.get("pinned"))
                    if not li.get("pinned"):
                        layout[n]["pin"] = False
            elif len(names) == 1 and (plan_any is not None or not pr.cfg.merge.auto_place):
                layout[n] = {"matrix": np.eye(4), "source": "single"}
            elif plan_any is not None and pr.cfg.merge.room_hint:
                M, hrec = room_hint_section(pr, *secmap[n], plan_any, ctx.log, h_cam=h_room)
                if M is not None:
                    layout[n] = {"matrix": M, "source": "room_hint", "room_hint": hrec}
        lost = [n for n in names if n not in layout]
        no_model = []
        if lost and plan_any is None and pr.cfg.merge.auto_place:
            # review 12-20: also next to hand-placed sections (they are references to attach to); before, any
            # manual entry turned auto placement off and a new section failed with "need plan registration"
            from ..colmap import auto_place
            mc0 = pr.cfg.merge
            opts = seam_register.Opts(max_images=int(mc0.auto_place_images), min_images=int(mc0.seam_image_min),
                                      max_resid=float(mc0.seam_image_max_resid))
            srcs = {n: seam_register.section_source(n, secmap[n][1]) for n in lost}
            no_model = [n for n in lost if srcs[n] is None]
            refs = {}
            for n in names:
                if n in layout:
                    src = seam_register.section_source(n, secmap[n][1])
                    refs[n] = (layout[n]["matrix"], src)
            given = {}
            for n in lost:
                g = _walls_frame(secmap[n][1], srcs.get(n))
                if g is not None:
                    given[n] = g
            placed = auto_place.place(lost, srcs, pr.cfg.tools.colmap, pr.merged, opts,
                                      pr.cfg.register.route_free_camera_height, pr.cfg.register.extract_args,
                                      pr.cfg.register.match_args, ctx.log, given=given,
                                      extents={n: _xyz_sample(plys[n]) for n in [*lost, *refs]},
                                      placed=refs or None, anchor=names[0] if refs else None)
            for n, rec in placed.items():
                layout[n] = rec
                if rec.get("warning"):
                    notes.append(f"{n}: {rec['warning']}")
            if len(names) == 1 and names[0] not in layout:      # no model to level: keep it as it is
                layout[names[0]] = {"matrix": np.eye(4), "source": "single"}
            lost = [n for n in names if n not in layout]
        if lost:
            return StageResult(False, f"sections without placement {lost}: "
                                      + unplaced_reason(lost, plan_any is not None, bool(pr.cfg.merge.auto_place),
                                                        [n for n in lost if n in no_model]))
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
        curtain = None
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
        if getattr(mc, "split_bounds", "") and len(names) > 1:
            bp = Path(mc.split_bounds)
            bp = bp if bp.is_absolute() else Path(pr.root) / bp
            split_bounds(names, plys, layout, masks, mc, notes, ctx.log, bounds_path=bp, out_dir=pr.merged / "bounds")
            shutil.copy2(bp, pr.merged / bp.name)
            if getattr(mc, "split_bounds_finetune", 0):
                grow = bool(getattr(mc, "split_bounds_finetune_growth", False))
                ft = bounds_finetune(names, plys, masks, secmap, pr.cfg, pr.merged / "bounds_ft",
                                     int(mc.split_bounds_finetune), log=ctx.log, layout=layout, bounds=read_bounds(bp),
                                     growth=grow)
                doors = ft.pop("_doors", None)
                if grow or getattr(mc, "split_bounds_recut", False):
                    # retrained (scale lr) or grown splats may reach across the walls again: cut/squash once more
                    first = {n: layout[n].get("split") for n in ft}
                    split_bounds(list(ft), plys, layout, masks, mc, notes, ctx.log, bounds_path=bp,
                                 out_dir=pr.merged / "bounds_after_ft")
                    for n in ft:
                        layout[n]["split"] = {**(first[n] or {}), "after_finetune": layout[n]["split"]}
                for n, r in ft.items():
                    layout[n].setdefault("split", {})["finetune"] = r
                ins = getattr(mc, "split_bounds_inset", None)
                if ins:
                    ir = bounds_inset(names, plys, layout, masks, read_bounds(bp), doors, float(ins.get("width", 0.3)),
                                      float(ins.get("shift", 0.1)), pr.merged / "bounds_inset", log=ctx.log)
                    for n, r in ir.items():
                        layout[n].setdefault("split", {})["inset"] = r
                    notes.append(f"bounds inset: room wall faces pushed {ins.get('shift', 0.1)} m away from the hub")
                fl = getattr(mc, "split_bounds_flatten", None)
                if fl:
                    fr = bounds_flatten(names, plys, layout, masks, read_bounds(bp), doors, pr.merged / "bounds_flatten",
                                        band=float(fl.get("band", 0.25)), normal_max=float(fl.get("normal", 0.005)),
                                        inplane_max=float(fl.get("inplane", 0.08)), log=ctx.log)
                    for n, r in fr.items():
                        layout[n].setdefault("split", {})["flatten"] = r
                    notes.append("bounds flatten: wall faces on both sides of hub-shared walls made thin and split fine")
                if doors is not None:
                    notes.append(f"bounds finetune doorways (masked out of retraining): {len(doors)}")
                notes.append(f"bounds finetune: {len(ft)} sections retrained {int(mc.split_bounds_finetune)} iterations after the cut")
            if getattr(mc, "split_bounds_curtain", False):
                walk = {}
                for n in names:
                    c = seams.section_cameras(secmap[n][1])
                    walk[n] = None if c is None else seams.place_cameras(c, layout[n]["matrix"])[0]
                curtain = bounds_curtain(names, plys, layout, masks, read_bounds(bp), pr.merged / "bounds" / "_curtain.ply",
                                         cams=walk, log=ctx.log)
                notes.append(f"bounds curtain: {curtain['count']:,} opaque splats on room boundaries with wall on both sides")
        elif mc.split == "trajectory" and len(names) > 1:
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
        out_names = list(names)
        if curtain and curtain.get("count"):   # placed coords: only the real-scale factor (if any) applies
            items.append((Path(curtain["ply"]), np.diag([scale_rec["factor"]] * 3 + [1.0]) if scale_rec.get("applied") else None))
            out_names.append("_curtain")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", plyio.ShNotRotatedWarning)
            res = plyio.merge_files(pr.building_ply, items,
                                    comments=["comment IndoorGS merged building", "comment Vertical axis: see layout.json"],
                                    masks=[masks.get(n) for n in out_names])
        if mc.write_parts:     # also per section (same transform and crop, building coordinates) -> merged/parts/<section>.ply
            parts = pr.merged / "parts"
            parts.mkdir(parents=True, exist_ok=True)
            for n, it in zip(out_names, items):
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
        if not res["count"]:
            from ..colmap.runner import move_aside
            move_aside(pr.building_ply, "empty")
            return StageResult(False, "merged result has no splats (every section empty or cropped away)")
        for n, k in zip(names, res["parts"]):
            if not k:
                ctx.log(f"warning: section {n} adds no splats to the building")
                notes.append(f"section {n} adds no splats")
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
                                  "source": e["source"], "ply": str(plys[n]), "source_ply": _rel_to(source_plys[n], pr.root), "count": k,
                                  **{a: b for a, b in e.items() if a not in ("matrix", "source", "input")}}
            if e.get("input") is not None:      # next merge reads it as start placement (manual position not applied twice)
                out["sections"][n]["input_matrix_4x4"] = [[round(float(v), 10) for v in row] for row in e["input"]]
            o = out["sections"][n]
            if idents.get(n):                   # review 12-20: a later --rerun register makes this matrix stale
                o["model_identity"] = idents[n]
            o["written_sha1"] = {"entry": entry_sha1(o), "matrix": _mat_sha1(o["matrix_4x4"])}
        schemas.write_json(pr.layout_json, out)
        return StageResult(True, f"{len(names)} sections, {res['count']:,} splats", [pr.building_ply, pr.layout_json])
