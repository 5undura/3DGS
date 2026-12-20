"""Placement without a floor plan (merge, no plan.json): put every section in one building frame from images alone.

Why: the floor-plan route is what places sections for the validation building. Someone with only videos (no plan)
got "sections without placement" at merge as soon as there were two sections.

1 frame    Each section model on its own: up = pair_verify.up_direction (horizon level, gimbal or a steady hand),
           scale = assumed camera height / camera height above the floor measured from the points
           (scale_cue.measure_floor), floor at z = 0, median camera at x = y = 0. If no floor is found the scale comes
           from the median step between consecutive cameras (FALLBACK_STEP m: a slow walk at the extract defaults),
           which is rough; the report says which one was used.
2 attach   Sections in project.yaml order. Section k is attached to an already placed section by the seam image
           alignment of colmap/seam_register.align_pair in "ends" mode: no start placement is trusted, images are
           sampled with extra weight at both ends of each video (where consecutive captures usually overlap) and
           every A x B pair is matched. Placed sections are tried newest first. M_k = M_ref @ S.
3 fallback A section that attaches to nothing is put beside the others (no overlap) and flagged: the result still
           opens, and merged/layout.json (no plan: the GUI's "Adjust position in the building" needs one) can fix it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import model as cmodel, seam_register
from .pair_verify import level_rotation
from .scale_cue import STEP_GUESS, measure_floor_any_unit

FALLBACK_STEP = STEP_GUESS     # m between consecutive kept frames when no floor is visible (rough)
GAP = 2.0                # m between unattached sections placed side by side
WORK = "auto_place"
MIN_SPREAD_ENDS = 0.25   # m: the overlap between two videos is often only a few metres of walking


def section_frame(m: cmodel.Model, cam_height: float = 1.4) -> tuple[np.ndarray, dict]:
    """4x4 from section model coordinates to a level, roughly metric frame (floor z = 0, cameras around x = y = 0)."""
    names, Rw, C, _ = seam_register.cam_table(m)
    rec: dict = {"images": len(names)}
    if len(C) < 3:
        return np.eye(4), {**rec, "scale_from": "none (too few cameras)", "scale": 1.0}
    Q = level_rotation(Rw, C)
    Cl = C @ Q.T
    pts = list(m.points.values())
    X = np.array([p.xyz for p in pts]) @ Q.T if pts else np.zeros((0, 3))
    tl = np.array([len(p.track) for p in pts]) if pts else None
    meas = measure_floor_any_unit(Cl, X, tl, cam_height)       # COLMAP units are arbitrary
    if meas.get("ok") and meas["cam_height"] > 0:
        # P19 (12-17): scale from the median camera height above the measured floor, like walls.detect's frame. The
        # floor-peak height (meas cam_height, a mode of point-minus-nearest-camera z) differs from it, so cameras
        # landed at 1.16-1.19 m instead of cam_height on three sections. The peak value is kept when the two disagree
        # by more than 2x (a bad floor_z).
        floor = meas["floor_z"]
        h_med = float(np.median(Cl[:, 2])) - floor
        h = h_med if 0.5 < h_med / meas["cam_height"] < 2.0 else meas["cam_height"]
        s = cam_height / h
        if h != h_med:
            floor = float(np.median(Cl[:, 2])) - h
        rec.update(scale_from="camera height", cam_height_model=round(h, 5),
                   cam_height_peak=round(meas["cam_height"], 5), cam_height_median=round(h_med, 5),
                   unit_guess_from=meas.get("unit_guess_from"), cam_height_chunks=meas.get("cam_height_chunks"))
    else:
        s = meas.get("unit_guess", 1.0)                         # FALLBACK_STEP m per camera step
        floor = float(np.median(Cl[:, 2])) - cam_height / s
        rec.update(scale_from=f"camera step (no floor: {meas.get('reason', '-')})")
    M = np.eye(4)
    M[:3, :3] = s * Q
    c = s * np.median(Cl, 0)
    M[:3, 3] = [-c[0], -c[1], -s * floor]
    rec["scale"] = round(float(s), 6)
    return M, rec


def walls_frame(m: cmodel.Model, F: np.ndarray, m_per_unit: float | None = None) -> tuple[np.ndarray, dict]:
    """Section frame from walls.detect (planes.json "frame": model -> level metric frame, floor z = 0, refitted on the
    detected floor plane), cameras moved to x = y = 0 like section_frame. 12-17: merge re-measured the floor with
    scale_cue alone and came out 14-17% smaller than walls on every detected section (corridor12 x1.156 vs 1.391,
    room5 x0.310 vs 0.366), so the final PLY and the planes/seeds disagreed in size."""
    M = np.asarray(F, float).copy()
    _, _, C, _ = seam_register.cam_table(m)
    if len(C):
        c = np.median(C @ M[:3, :3].T + M[:3, 3], 0)
        M[:2, 3] -= c[:2]
    s = float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))
    return M, {"images": len(C), "scale_from": "walls floor plane (planes.json frame)", "scale": round(s, 6),
               "m_per_unit": m_per_unit}


def _extent(M: np.ndarray, C: np.ndarray, X: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Placed bounds of the cameras C, widened to the bulk (1-99 %) of the section's splats X when given (review
    12-17: from the cameras alone a 5 m room walked in a 2 m loop was put 2 m beside the next and the two overlapped)."""
    P = np.asarray(C, float).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    lo, hi = (P.min(0), P.max(0)) if len(P) else (np.full(3, np.inf), np.full(3, -np.inf))
    if X is not None and len(X):
        Q = np.quantile(X @ M[:3, :3].T + M[:3, 3], [0.01, 0.99], axis=0)
        lo, hi = np.minimum(lo, Q[0]), np.maximum(hi, Q[1])
    return lo, hi


def _placed_cams(src) -> np.ndarray | None:
    if src is None:
        return None
    try:
        return seam_register.cam_table(cmodel.read_model(src.model_dir))[2]
    except (FileNotFoundError, OSError, ValueError):
        return None


def place(names: list[str], sources: dict, exe: str | None, root: Path, opts: seam_register.Opts,
          cam_height: float = 1.4, extract_args=(), match_args=(), log=lambda m: None,
          given: dict | None = None, extents: dict | None = None, placed: dict | None = None,
          anchor: str | None = None) -> dict[str, dict]:
    """{name: {"matrix": 4x4, "source": "auto_images"|"auto_frame"|"auto_beside", ...}} for sections with a model.
    sources: {name: seam_register.Source | None}. given: {name: (4x4 frame, m_per_unit)} from walls.detect planes.json
    (same model) used instead of measuring the floor again. extents: {name: (N, 3) splat centres in model coords} so
    sections put side by side do not overlap.
    placed: {name: (4x4, seam_register.Source | None)} sections already placed (by hand or layout.json): references
    to attach to (not returned). With placed, only `anchor` (the project's first section) gets its own frame
    (auto_frame, it defines the building frame the hand placements were made in); the others attach or go beside."""
    placed = {k: v for k, v in (placed or {}).items() if k not in names}
    out: dict[str, dict] = {}
    frames, cams = {}, {}
    for n in names:
        src = sources.get(n)
        if src is None:
            continue
        try:
            m = cmodel.read_model(src.model_dir)
        except (FileNotFoundError, OSError, ValueError) as e:
            log(f"{n}: auto placement skipped, model read failed: {e}")
            continue
        g = (given or {}).get(n)
        frames[n] = walls_frame(m, g[0], g[1]) if g is not None else section_frame(m, cam_height)
        cams[n] = seam_register.cam_table(m)[2]
        log(f"{n}: level frame, scale from {frames[n][1]['scale_from']} (x{frames[n][1]['scale']})")
        if str(frames[n][1]["scale_from"]).startswith(("camera step", "none")):
            log(f"warning: {n} size is a guess ({STEP_GUESS} m between frames; photo sets are often far sparser). "
                "Add a tape-measured distance under scale.known_length for true size")
    ends = seam_register.Opts(**{**opts.__dict__, "select": "ends", "min_spread": MIN_SPREAD_ENDS})
    for n in names:
        if n not in frames:
            continue
        M0, frec = frames[n]
        if (not out and not placed) or n == anchor:
            out[n] = {"matrix": M0, "source": "auto_frame", "frame": frec}
            continue
        tried = []
        refs = [(k, v[0], v[1]) for k, v in placed.items() if v[1] is not None] + \
            [(k, o["matrix"], sources[k]) for k, o in out.items() if o["source"] != "auto_beside"]
        for ref, M_ref, src_ref in reversed(refs):
            guess = str(frec.get("scale_from", "")).startswith(("camera step", "none"))
            S, rec = seam_register.align_pair(exe, src_ref, sources[n], M_ref, M0,
                                              root / WORK / f"{n}__{ref}", ends, log, extract_args, match_args,
                                              b_scale_guess=guess)
            if S is not None:
                out[n] = {"matrix": M_ref @ S, "source": "auto_images", "ref": ref, "frame": frec,
                          "seam": rec}
                log(f"{n}: attached to {ref} from images ({rec.get('inliers')} of {rec.get('registered_b')} images, "
                    f"resid {rec['resid_cm']['rms']} cm)")
                break
            tried.append({"ref": ref, "reason": rec.get("reason")})
            log(f"{n}: not attached to {ref}: {rec.get('reason')}")
        else:
            ex = extents or {}
            his = [_extent(o["matrix"], cams[k], ex.get(k))[1][0] for k, o in out.items()]
            for k, (Mk, sk) in placed.items():
                Ck = _placed_cams(sk)
                if Ck is not None or ex.get(k) is not None:
                    his.append(_extent(Mk, Ck if Ck is not None else np.zeros((0, 3)), ex.get(k))[1][0])
            if not his:                          # nothing placed has a model or splats: keep its own frame
                out[n] = {"matrix": M0, "source": "auto_frame", "frame": frec}
                continue
            hi = max(his)
            lo = _extent(M0, cams[n], ex.get(n))[0][0]
            M = M0.copy()
            M[0, 3] += hi + GAP - lo
            out[n] = {"matrix": M, "source": "auto_beside", "frame": frec, "tried": tried,
                      "warning": "no overlapping images with any placed section: put beside the others. Fix it in "
                                 "merged/layout.json: change the last column (x, y shift in metres) of its matrix_4x4, "
                                 "set its \"source\" to \"manual\" so the next merge keeps it, then `indoorgs run "
                                 "<project> --rerun merge`; or film an overlap between videos"}
            log(f"{n}: WARNING {out[n]['warning']}")
    return out
