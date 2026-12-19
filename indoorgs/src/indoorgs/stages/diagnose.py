"""3. Diagnose and clean (owner A). data/ -> diagnose.json + data_clean/

- teleports: repo tools/diagnose.py report_jumps as a function. Along capture order (source frame number in the file
  name), measure speed and find jumps above 5x the median (and in the top 10%). Images around the 15 fastest are dropped
  (corridor 1: top 15 spots, 25 images dropped -> PSNR +0.25)
- outside_space: only with a space (plan.json) and a model in floor-plan coords (registered by pose_prior_mapper, or fit
  to priors by register). Cameras outside every room
- far_from_prior: only with priors.json and a model in floor-plan coords. Cameras farther than the threshold from their
  prior position. Threshold: default 1 m. For a model register fit directly to priors (aligned), measured in fitted
  coords, with threshold proportional to the median fit residual (register.json align.resid_median_m): clip(FAR_K
  x residual, 1 m, FAR_CAP_M) (e2e_v4: residual 0.28 m, 1 m dropped 18 correct images (7%); truly wrong images were >
  3 m off). Threshold used is in diagnose.json far_from_prior_threshold. With raw COLMAP placement, correct images get
  flagged too (prior_matching RESULTS sec. 5)
- orientation (floor-plan coords only): gimbal video, so camera up (second row of -R) should be near +z. If the median z
  is below FLIP_UP_Z the model is flipped (upside down / mirrored, one e2e_v4 registration -0.83) -> fail without making
  data_clean (never pass a flipped model to train; an existing data_clean is moved to _prev_). Also fails if
  register.json align rotation determinant is negative (mirror). Below TILT_UP_Z: warning only.
- route_timing (register.mode anchored): copy register.json anchored_timing route timing check; add to warnings if it
  warns. If register registered with the retimed route (priors_retimed.json), far_from_prior compares against that too
- rotation_jumps: along capture order, sudden rotation jumps relative to neighbors (5 steps each side) (gimbal video
  turns smoothly). Single-image spike (spikes: differs from both neighbors, neighbors close to each other) -> that
  image; jump between two images (jumps) -> both. Threshold max(15°, 5 x median local rotation rate x frame gap).
  Catches images with right position but wrong orientation (missed by teleports)
- excursions (12-04, colmap/excursion.py): sections where an index-neighbor step jumps in by more than 6x the local (10
  steps each side) median step and then back out (rotation: larger of 5x local rotation rate and 20° = higher threshold
  where turning fast). Images in sections of <= 12 images are dropped. Corridor 1 external #612~618 (1.3~1.5 m, 38~47°,
  neighbors within cm) was missed by teleports (speed over source frame number x 5 overall median) and rotation jumps.
  register's neighbor-frame re-registration runs the same check first, so what remains here is what it could not fix.
  Longer sections: warning only. 12-04 round 2: rotation-only sections (kind rot) are warning only (corridor 2 fast head
  turns were real motion)
- low_observations: images with fewer 3D point observations than min(30, 0.1 x median). high_reproj_error: images whose
  mean reprojection error exceeds max(2 px, 3 x median) (OPENCV-family distortion included). If either exceeds 15% of
  images, warn instead of dropping
- revisit (diagnose.revisit_check, floor-plan coords only, no images dropped): pairs more than revisit_min_gap images
  apart in time with many matches in db.db (same place captured again); measure epipolar error with the model register
  used (register.json model) (colmap/revisit.py). Pairs whose same-feature 3D offset exceeds
  register.refine_max_offset_m are look-alike places (evacuation maps, signs) and are dropped. Also measures the
  distance between the 3D points of the same feature on the two visits (0 if linked). Per 50-image block, if median
  epipolar error > revisit_warn_px or median 3D offset > revisit_warn_m -> warning (suspected doubling). Corridor 1
  doubling: 25~59 px before fix, 0.8~0.9 px after. Synthetic revisit-scene doubling (20 cm, along the corridor) is
  invisible in epipolar error (0.5 px) but shows as 39~53 cm 3D offset (PSNR passed since it only looks near the
  captured path, RESULT_5070_CORRIDOR12.md 3-4)
- paired_jumps (12-18, report only, nothing dropped or moved): along capture order, position jumps (> 20 x median step)
  that are all whole multiples of one vector = blocks of images put one look-alike stretch further on (repeating
  corridor; corridor 1 plain runs: one block of 200~400 images 4.4~4.6 m off, experiments/period_shift). Warning for
  blocks of 20+ images. find_paired_jumps also returns the moved-back positions (2~9 cm from the final model on the 5
  runs) for a later repair
- if register judged a fold (register.json folded), copy it to warnings with the problem sections
- excluded = union of checks with evidence the image itself is wrong (teleport, rotation jump, excursion, low
  observations, high reprojection) -> data_clean/sparse/0 (original data/ untouched). 12-03: outside_space,
  far_from_prior are warning only (diagnose.exclude_by_position auto default: dropped only when register judged the
  model folded — folded pieces are self-consistent and pass the other checks). Distance from a rough route / floor plan
  is not evidence of a wrong image (corridor 1: dropping 75 "far from route" images left holes). Wrong poses are
  re-attached or dropped by register's neighbor-frame re-registration (recover_neighbors); folds are register warnings.
  true = always drop as before, false = never drop even if folded. diagnose.json excluded_by = {reason: count} (an image
  with several reasons counts for each), position_warnings = count of warn-only images

data_clean/images does not copy images but points to data/images:
  Windows: directory junction. Needs no admin rights / developer mode (symlinks do), and other programs
  (Brush, LichtFeld) usually see it as a folder. If a junction fails, per-file hard links (same drive, no rights
  needed), else copy.  Linux/macOS: symlink.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np

from .. import schemas
from ..colmap import model as cmodel
from ..colmap.runner import move_aside
from ..fsutil import is_dir_link
from ..pathing import FRAME_RE
from .base import Stage, StageContext, StageResult

JUMP_FACTOR = 5.0      # teleport from this multiple of the median speed
JUMP_TOP = 15          # how many fastest spots to drop (corridor 1 experiment value)
SHIFT_JUMP_X = 20.0    # paired_jumps: a step this many x the median step is a jump
SHIFT_TOL = 0.15       # paired_jumps: a jump matches k x shift within this fraction of the shift (+ 3 median steps)
SHIFT_CLUSTER = 10     # paired_jumps: jumps this close (images) to an unexplained one are taken together
SHIFT_WARN_BLOCK = 20  # paired_jumps: warn only for blocks this long (shorter ones are teleports/excursions; room 3: 6)
FAR_FROM_PRIOR_M = 1.0   # lower limit of threshold (used if no direct-fit residual)
FAR_K = 5.0              # 'near prior' up to this multiple of the direct-fit (aligned) median residual
# upper limit of threshold (large residual may mean a folded model; keep it from getting too loose)
FAR_CAP_M = 2.0
FLIP_UP_Z = -0.5         # flipped model if the median camera-up z is below this (fail)
TILT_UP_Z = 0.7          # warn below this (up tilted more than 45°)
# if more than this fraction is outside, coords are assumed mismatched and nothing is dropped (warning only)
OUTSIDE_MAX_FRAC = 0.5
# pose/observation quality (what the position-only teleport check misses). Gimbal video, so rotation should flow
# smoothly between neighbors
ROT_JUMP_MIN_DEG = 15.0  # rotation difference to neighbors below this is not a jump (allows fast turns)
ROT_JUMP_FACTOR = 5.0    # jump from this multiple of the local (ROT_WINDOW steps each side) median rotation rate
ROT_WINDOW = 5
ROT_TOP = 15             # max spots (same as teleport JUMP_TOP)
LOW_OBS_ABS = 30         # fewer 3D point observations than this
LOW_OBS_REL = 0.1        #   and below this fraction of the median per-image observations = 'low observations'
REPROJ_ABS_PX = 2.0      # per-image mean reprojection error above this
# and above this multiple of the per-image median = 'high reprojection error' (COLMAP observation threshold default
# 4 px)
REPROJ_K = 3.0
# if low obs / high reproj exceed this fraction, treat as threshold/data problem and do not drop (warning only)
QUALITY_MAX_FRAC = 0.15


def frame_no(name: str) -> int | None:
    m = FRAME_RE.match(Path(name).name)
    return int(m.group(2)) if m else None


def _photo_input(ctx) -> bool:
    """Section built from a photo folder (extract wrote source "images"), not a video."""
    try:
        return schemas.read_json(ctx.paths.frames_done).get("source") == "images"
    except Exception:  # noqa: BLE001
        return False


def find_teleports(names: list[str], C: np.ndarray, k: float = JUMP_FACTOR, top: int = JUMP_TOP) -> list[dict]:
    """Spots along capture order where speed jumps above k x median (fastest first, up to top).
    C: camera centers (N,3). Returns [{"from", "to", "speed_x_median", "frames"}]"""
    fr = np.array([frame_no(n) if frame_no(n) is not None else -1 for n in names])
    if np.sum(fr >= 0) < 10:
        return []
    o = np.argsort(fr, kind="stable")
    o = o[fr[o] >= 0]
    C, fr = C[o], fr[o]
    nm = [names[i] for i in o]
    df = np.maximum(np.diff(fr), 1)
    v = np.linalg.norm(np.diff(C, axis=0), axis=1) / df
    mv = max(float(np.median(v)), 1e-12)
    bad = np.where((v > k * mv) & (v >= np.percentile(v, 90)))[0]
    bad = bad[np.argsort(-v[bad])][:top]
    return [{"from": nm[i], "to": nm[i + 1], "speed_x_median": round(float(v[i] / mv), 1), "frames": int(df[i])}
            for i in bad]


def find_paired_jumps(names: list[str], C: np.ndarray, k: float = SHIFT_JUMP_X, tol: float = SHIFT_TOL,
                      gap: int = SHIFT_CLUSTER) -> dict:
    """Blocks of images moved by one constant vector (a repeating corridor: the mapper put a run of images one
    look-alike stretch further on). Along capture order, every position jump (> k x median step) must be a whole
    multiple of one shift vector; state = running sum of those multiples, the most common state is taken as right.
    A single image thrown off and back is 'unsure'. An unexplained jump takes the jumps within `gap` images of it as one
    unit: if together they move by a multiple of the shift, their inner images are 'unsure'; else reject.
    Corridor 1 (experiments/period_shift): 5 plain runs, one block of 200~400 images 4.4~4.6 m off; moving the blocks
    back gave 2~9 cm median against the final model (1.2~1.8 m before).
    Report only. Returns {"jumps", "shift", "shift_steps", "blocks": [{"first", "last", "n", "state"}], "unsure",
    "net", "reject"} and, when not rejected, "corrected": {name: xyz} (not for json)."""
    out = {"jumps": 0, "shift": None, "shift_steps": 0.0, "blocks": [], "unsure": [], "net": 0, "reject": None}
    fr = np.array([frame_no(n) if frame_no(n) is not None else -1 for n in names])
    o = np.argsort(fr, kind="stable")
    o = o[fr[o] >= 0]
    if len(o) < 10:
        out["reject"] = "too few images in capture order"
        return out
    P = np.asarray(C, float)[o]
    nm = [names[i] for i in o]
    df = np.maximum(np.diff(fr[o]), 1).astype(float)
    df = df / max(float(np.median(df)), 1.0)      # frame gap in median gaps: a longer gap may walk further (video)
    s = np.diff(P, axis=0)
    L = np.linalg.norm(s, axis=1)
    med = max(float(np.median(L)), 1e-12)
    J = np.where((L > k * med) & (L > 3 * med * df))[0]     # far more than walking the gap would give
    out["jumps"] = int(len(J))
    if len(J) < 2:
        out["reject"] = "no paired jumps"
        return out
    calm = np.setdiff1d(np.arange(len(s)), J)
    s = s.copy()
    for j in J:                                   # a jump = shift + the walk's own step there: take the step out
        near = calm[np.abs(calm - j) <= gap]
        if len(near):
            s[j] = s[j] - np.median(s[near], axis=0)
    d0 = s[J[np.argmax(L[J])]] / L[J].max()
    sg = np.where(s[J] @ d0 >= 0, 1.0, -1.0)
    iso = np.array([(j - 1 not in J) and (j + 1 not in J) for j in J])   # edges that flip back and forth come in
    use = iso if iso.any() else np.ones(len(J), bool)                    # runs of jumps with noisy positions
    shift = np.median((s[J] * sg[:, None])[use], axis=0)
    sl = float(np.linalg.norm(shift))
    if sl < k * med:
        out["reject"] = "jumps point different ways"
        return out
    lim = tol * sl + 3 * med
    mult = np.rint((s[J] @ shift) / sl ** 2).astype(int)
    ok = (mult != 0) & (np.linalg.norm(s[J] - mult[:, None] * shift, axis=1) <= lim)
    out["shift"] = [round(float(x), 4) for x in shift]
    out["shift_steps"] = round(sl / med, 1)
    steps = {int(j): int(m) for j, m, g in zip(J, mult, ok) if g}
    unsure: set[int] = set()
    done: set[int] = set()
    for t, j in enumerate(J):
        j = int(j)
        if ok[t] or j in done:
            continue
        if (t + 1 < len(J) and J[t + 1] == j + 1 and not ok[t + 1]
                and np.linalg.norm(s[j] + s[j + 1]) <= lim):     # one image out and back
            unsure.add(j + 1)
            done.update({j, j + 1})
            continue
        lo = hi = j
        while True:
            near = [int(x) for x in J if lo - gap <= x <= hi + gap]
            if min(near) == lo and max(near) == hi:
                break
            lo, hi = min(near), max(near)
        walk = calm[np.abs(calm - lo) <= gap]
        step = np.median(s[walk], axis=0) if len(walk) else np.zeros(3)
        tot = P[hi + 1] - P[lo] - (hi + 1 - lo) * step
        m = int(np.rint(tot @ shift / sl ** 2))
        if np.linalg.norm(tot - m * shift) > lim:
            out["reject"] = f"jumps not a multiple of one vector ({nm[lo]} .. {nm[hi + 1]})"
            return out
        for x in [x for x in steps if lo <= x <= hi]:
            del steps[x]
        if m:
            steps[hi] = m
        unsure.update(range(lo + 1, hi + 1))
        done.update(int(x) for x in J if lo <= x <= hi)
    st = np.zeros(len(P), int)
    for j, m in steps.items():
        st[j + 1:] += m
    out["net"] = int(st[-1])
    vals, cnt = np.unique(st, return_counts=True)
    st = st - int(vals[np.argmax(cnt)])
    i = 0
    while i < len(st):
        j = i
        while j + 1 < len(st) and st[j + 1] == st[i]:
            j += 1
        if st[i]:
            out["blocks"].append({"first": nm[i], "last": nm[j], "n": j - i + 1, "state": int(st[i])})
        i = j + 1
    out["unsure"] = sorted(nm[i] for i in unsure)
    Pc = P - st[:, None] * shift
    out["corrected"] = {n: Pc[t] for t, n in enumerate(nm)}
    return out


def rotation_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle between two rotations (deg)."""
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def find_rotation_jumps(names: list[str], Rs: list[np.ndarray] | np.ndarray, min_deg: float = ROT_JUMP_MIN_DEG,
                        k: float = ROT_JUMP_FACTOR, window: int = ROT_WINDOW, top: int = ROT_TOP) -> dict:
    """Sudden rotation jumps along capture order. Rs: cam_from_world rotations (N,3,3).
    - spikes: single-image jump = differs a lot from both previous (a_prev) and next (a_next) but neighbors are close to
      each other (a_skip < 0.5 min(a_prev, a_next)) -> drop that image only
    - jumps: rotation between two neighbors jumps well above local (not explained by a spike) -> drop both, like
      teleports
    'well above' = max(min_deg, k x local median rotation per step x frame gap). Returns {"spikes": [...], "jumps":
    [...]}"""
    out = {"spikes": [], "jumps": []}
    fr = np.array([frame_no(n) if frame_no(n) is not None else -1 for n in names])
    if np.sum(fr >= 0) < 10:
        return out
    o = np.argsort(fr, kind="stable")
    o = o[fr[o] >= 0]
    R = [np.asarray(Rs[i], float) for i in o]
    nm = [names[i] for i in o]
    fr = fr[o]
    n = len(R)
    df = np.maximum(np.diff(fr), 1).astype(float)
    a = np.array([rotation_deg(R[i + 1], R[i]) for i in range(n - 1)])
    v = a / df

    def ref(i_excl: set[int], center: int) -> float:
        lo, hi = max(0, center - window), min(n - 1, center + window + 1)
        loc = [v[j] for j in range(lo, hi) if j not in i_excl]
        return float(np.median(loc)) if loc else float(np.median(v))

    spikes = []
    for i in range(1, n - 1):
        ap, an = a[i - 1], a[i]
        lim = max(min_deg, k * ref({i - 1, i}, i) * max(df[i - 1], df[i]))
        if min(ap, an) <= lim:
            continue
        ask = rotation_deg(R[i + 1], R[i - 1])
        if ask < 0.5 * min(ap, an):
            spikes.append((min(ap, an), i, ap, an, ask))
    spikes.sort(reverse=True)
    spikes = spikes[:top]
    sp_idx = {s[1] for s in spikes}
    jumps = []
    for i in range(n - 1):
        if i in sp_idx or (i + 1) in sp_idx:
            continue
        lim = max(min_deg, k * ref({i}, i) * df[i])
        if a[i] > lim:
            jumps.append((a[i], i, lim))
    jumps.sort(reverse=True)
    jumps = jumps[:max(0, top - len(spikes))]
    out["spikes"] = [{"image": nm[i], "deg_prev": round(float(ap), 1), "deg_next": round(float(an), 1),
                      "deg_skip": round(float(ask), 1)} for _, i, ap, an, ask in spikes]
    out["jumps"] = [{"from": nm[i], "to": nm[i + 1], "deg": round(float(ai), 1), "limit_deg": round(float(lim), 1),
                     "frames": int(df[i])} for ai, i, lim in jumps]
    return out


def find_excursions(names: list[str], Rs, C: np.ndarray) -> dict:
    """Out-and-back sections (colmap/excursion.find_excursions). Rs: cam_from_world (N,3,3). Returns {"short", "long",
    ...}."""
    from ..colmap import excursion
    if len(names) < 3:
        return {"short": [], "long": [], "unpaired": 0, "jumps": 0}
    R_wc = np.transpose(np.asarray(Rs, float).reshape(-1, 3, 3), (0, 2, 1))
    return excursion.find_excursions(list(names), R_wc, np.asarray(C, float))


def find_excursion_images(names: list[str], Rs, C: np.ndarray) -> set[str]:
    """Images of short (<= 12 images) sections, excluding rotation-only sections (register neighbor-frame
    re-registration targets, diagnose excludes)."""
    from ..colmap import excursion
    return excursion.excursion_images(find_excursions(names, Rs, C))


def _project(cam: cmodel.Camera, Xc: np.ndarray) -> np.ndarray | None:
    """Camera-coord points (N,3, z>0) -> pixels. SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV only (else
    None)."""
    p = cam.params
    x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    if cam.model == 0:
        fx = fy = p[0]; cx, cy = p[1], p[2]; k1 = k2 = p1 = p2 = 0.0
    elif cam.model == 1:
        fx, fy, cx, cy = p[:4]; k1 = k2 = p1 = p2 = 0.0
    elif cam.model == 2:
        fx = fy = p[0]; cx, cy, k1 = p[1], p[2], p[3]; k2 = p1 = p2 = 0.0
    elif cam.model == 3:
        fx = fy = p[0]; cx, cy, k1, k2 = p[1], p[2], p[3], p[4]; p1 = p2 = 0.0
    elif cam.model == 4:
        fx, fy, cx, cy, k1, k2, p1, p2 = p[:8]
    else:
        return None
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([fx * xd + cx, fy * yd + cy], 1)


def image_quality(m: cmodel.Model) -> dict[str, dict]:
    """Per image {"n_obs": observations with 3D points, "reproj_px": mean reprojection error (None if not
    computable)}."""
    if m.points:
        ids = np.fromiter(m.points.keys(), np.int64, len(m.points))
        xyz = np.array([pt.xyz for pt in m.points.values()], float)
        order = np.argsort(ids)
        ids, xyz = ids[order], xyz[order]
    else:
        ids, xyz = np.zeros(0, np.int64), np.zeros((0, 3))
    out = {}
    for im in m.images.values():
        pid = np.asarray(im.pid, np.int64)
        sel = pid >= 0
        if len(ids):
            pos = np.clip(np.searchsorted(ids, pid[sel]), 0, len(ids) - 1)
            ok = ids[pos] == pid[sel]
        else:
            pos, ok = np.zeros(0, int), np.zeros(int(sel.sum()), bool)
        rec = {"n_obs": int(ok.sum()), "reproj_px": None}
        cam = m.cameras.get(im.camera_id)
        if cam is not None and ok.sum() >= 5:
            X = xyz[pos[ok]]
            Xc = X @ im.R.T + im.t
            front = Xc[:, 2] > 1e-6
            if front.sum() >= 5:
                uv = _project(cam, Xc[front])
                if uv is not None:
                    obs = np.asarray(im.xy, float)[sel][ok][front]
                    rec["reproj_px"] = round(float(np.mean(np.linalg.norm(uv - obs, axis=1))), 3)
        out[im.name] = rec
    return out


def quality_flags(q: dict[str, dict]) -> dict:
    """image_quality result -> {"low_obs": [...], "high_reproj": [...], "thresholds": {...}} (thresholds are module
    constants)."""
    nob = np.array([r["n_obs"] for r in q.values()], float)
    med_obs = float(np.median(nob)) if len(nob) else 0.0
    obs_thr = min(LOW_OBS_ABS, LOW_OBS_REL * med_obs)
    rp = np.array([r["reproj_px"] for r in q.values() if r["reproj_px"] is not None], float)
    med_rp = float(np.median(rp)) if len(rp) else None
    rp_thr = max(REPROJ_ABS_PX, REPROJ_K * med_rp) if med_rp is not None else None
    low = sorted(n for n, r in q.items() if r["n_obs"] < obs_thr)
    high = sorted(n for n, r in q.items() if rp_thr is not None and r["reproj_px"] is not None and r["reproj_px"] > rp_thr)
    return {"low_obs": low, "high_reproj": high,
            "thresholds": {"obs": round(obs_thr, 2), "obs_median": med_obs,
                           "reproj_px": None if rp_thr is None else round(rp_thr, 3),
                           "reproj_median_px": None if med_rp is None else round(med_rp, 3)}}


def link_images(src: Path, dst: Path) -> str:
    """Make dst point to the src image folder. Returns the method name used.
    Raises FileNotFoundError when src is not a folder (a dangling link would only fail later, and differently per
    OS: os.symlink accepts a missing target, Windows junction/copy does not)."""
    src = Path(src).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"image folder {src} not found (cannot link {dst} to it)")
    if sys.platform == "win32":
        try:
            import _winapi  # stdlib (undocumented but present since 3.5)
            _winapi.CreateJunction(str(src), str(dst))
            return "junction"
        except Exception:  # noqa: BLE001
            pass
        dst.mkdir(parents=True, exist_ok=True)
        try:
            for f in src.iterdir():
                os.link(f, dst / f.name)
            return "hardlink"
        except OSError:
            shutil.rmtree(dst, ignore_errors=True)
            # files the cleanup could not remove are hard links to src: keep them (copy2 onto itself fails)
            shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=_copy_unless_same)
            return "copy"
    # relative, so the link still works after the project folder is moved or copied
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.relpath(src, dst.parent.resolve()), dst, target_is_directory=True)
    return "symlink"


def _copy_unless_same(s, d):
    if os.path.exists(d) and os.path.samefile(s, d):
        return d
    return shutil.copy2(s, d)


def _is_link(p: Path) -> bool:
    """Symlink or Windows junction (also on Python 3.10/3.11, where os.path cannot see junctions)."""
    return is_dir_link(p)


def check_image_link(dst: Path, src: Path, log=lambda m: None) -> bool:
    """dst (data_clean/images, data_seed/images) made by link_images must point at this project's src image folder.
    A project moved or copied elsewhere keeps an absolute link (Windows junction, older versions) to the old place:
    relink it. Copied/hard-linked folders are left alone. False if the link is wrong and cannot be fixed."""
    dst, src = Path(dst), Path(src)
    if not _is_link(dst):
        return True
    try:
        if src.is_dir() and dst.resolve() == src.resolve():
            return True
        if not src.is_dir():
            # cannot relink: the stage reruns and its link_images reports the missing folder
            log(f"{dst.parent.name}/images is a link but source image folder {src} is missing (cannot relink)")
            return False
        try:
            os.unlink(dst)                    # removes the link only, never the images it points to
        except OSError:
            os.rmdir(dst)                     # Windows junction / directory symlink
        how = link_images(src, dst)
        log(f"{dst.parent.name}/images pointed elsewhere (project moved/copied) -> relinked to {src} via {how}")
        return True
    except OSError:
        return False


def paths_in_plan_coords(paths) -> bool:
    """Whether the section model is in floor-plan coords (register.json mapper == pose_prior_mapper, or aligned = fit
    directly to priors). All stages use this single test (diagnose space check, walls/snap, fill floor/ceiling, merge
    layout). Not if the mapper was switched and no direct fit was done, even with priors.json."""
    info = paths.colmap / "register.json"
    if not info.exists():
        return False
    d = schemas.read_json(info)
    return bool(d.get("aligned")) or d.get("mapper") == "pose_prior_mapper"


def model_in_plan_coords(ctx: StageContext) -> bool:
    return paths_in_plan_coords(ctx.paths)


def far_threshold(reg: dict | None) -> dict:
    """far_from_prior threshold. If register.json is a direct fit (aligned) with align.resid_median_m:
    clip(FAR_K x residual, FAR_FROM_PRIOR_M, FAR_CAP_M), else FAR_FROM_PRIOR_M. Returns {"m", "basis", ...}."""
    al = (reg or {}).get("align") or {}
    r = al.get("resid_median_m")
    if (reg or {}).get("aligned") and isinstance(r, (int, float)) and r > 0:
        thr = min(FAR_CAP_M, max(FAR_FROM_PRIOR_M, FAR_K * float(r)))
        return {"m": round(thr, 3), "basis": "align_resid", "resid_median_m": round(float(r), 4), "k": FAR_K,
                "min_m": FAR_FROM_PRIOR_M, "cap_m": FAR_CAP_M}
    return {"m": FAR_FROM_PRIOR_M, "basis": "default"}


def orientation_check(m: cmodel.Model, reg: dict | None = None) -> dict:
    """Check the floor-plan model is not flipped (gimbal video: camera up ≈ +z).
    up = world direction of camera -y axis = -R[1] (R = cam_from_world). Returns {"up_z_median", "up_down_frac",
    "flipped", "mirrored", "tilted", "message"}. mirrored = register.json align rotation determinant < 0."""
    ims = list(m.images.values())
    out = {"n": len(ims), "up_z_median": None, "up_down_frac": None, "flipped": False, "mirrored": False,
           "tilted": False, "message": ""}
    if ims:
        uz = np.array([-im.R[1, 2] for im in ims])
        out["up_z_median"] = round(float(np.median(uz)), 3)
        out["up_down_frac"] = round(float((uz < 0).mean()), 3)
        out["flipped"] = bool(np.median(uz) < FLIP_UP_Z)
        out["tilted"] = bool(not out["flipped"] and np.median(uz) < TILT_UP_Z)
    rot = (((reg or {}).get("align") or {}).get("transform") or {}).get("rotation")
    if rot is not None:
        try:
            out["mirrored"] = bool(np.linalg.det(np.asarray(rot, float)) < 0)
        except Exception:  # noqa: BLE001
            pass
    if out["flipped"]:
        out["message"] = (f"model flipped in floor-plan coords: camera-up z median {out['up_z_median']:+.2f} "
                          f"({out['up_down_frac'] * 100:.0f}% of images upside down); folded or flipped registration. "
                          "Re-register with register pair_verify on (gimbal leveling)")
    elif out["mirrored"]:
        out["message"] = "register.json align transform is a mirror (det < 0); re-register"
    elif out["tilted"]:
        out["message"] = f"camera up tilted > 45° from +z (z median {out['up_z_median']:+.2f}); check leveling"
    return out


def diagnose_model(m: cmodel.Model, plan=None, priors: dict | None = None, far_m: float = FAR_FROM_PRIOR_M) -> dict:
    ims = list(m.images.values())
    names = [im.name for im in ims]
    C = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
    tele = find_teleports(names, C)
    rot = find_rotation_jumps(names, [im.R for im in ims])
    exc = find_excursions(names, [im.R for im in ims], C)
    pj = find_paired_jumps(names, C)
    pj.pop("corrected", None)
    qual = quality_flags(image_quality(m)) if ims else {"low_obs": [], "high_reproj": [], "thresholds": {}}
    outside, far = [], []
    if plan is not None:
        outside = sorted(n for n, c in zip(names, C) if plan.room_at(float(c[0]), float(c[1])) is None)
    if priors:
        pri = {f["image"]: np.asarray(f["xyz"], float) for f in priors.get("frames", [])}
        far = sorted(n for n, c in zip(names, C) if n in pri and np.linalg.norm(c - pri[n]) > far_m)
    return {"teleports": tele, "outside_space": outside, "far_from_prior": far, "rotation_jumps": rot,
            "excursions": {"short": exc["short"], "long": [{k: v for k, v in s.items() if k != "images"}
                                                           for s in exc["long"]]},
            "low_observations": qual["low_obs"], "high_reproj_error": qual["high_reproj"],
            "quality_thresholds": qual["thresholds"], "paired_jumps": pj}


def revisit_check(ctx: StageContext, reg: dict | None) -> dict:
    """Revisit consistency (see module docstring). Returns diagnose.json revisit: {"pairs", "median_px", ..., "blocks",
    "kinds", "warn", "message"} or {"skipped": reason}."""
    from ..colmap import revisit
    from .register import best_model
    p, dc = ctx.paths, ctx.project.cfg.diagnose
    pr = (reg or {}).get("period_repair") or {}
    rel = pr.get("output") if pr.get("applied") else (reg or {}).get("model")   # the model data/ came from
    mdir = p.colmap / rel if rel else best_model(p.sparse)[0]
    if mdir is None or not Path(mdir).exists():
        return {"skipped": "no registered model"}
    if not p.db.exists():
        return {"skipped": "no db.db"}
    m = cmodel.read_model(mdir)
    if not m.cameras:
        return {"skipped": "no cameras"}
    pd = revisit.read_pairs(p.db, next(iter(m.cameras.values())), min_gap=dc.revisit_min_gap, cameras=m.cameras)
    recs = revisit.assess(m, pd, ctx.project.cfg.register.refine_max_offset_m)
    kinds: dict[str, int] = {}
    for r in recs:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    out = {"model": str(Path(mdir).relative_to(p.colmap).as_posix()) if Path(mdir).is_relative_to(p.colmap) else str(mdir),
           "min_gap": dc.revisit_min_gap, "warn_px": dc.revisit_warn_px, "warn_m": dc.revisit_warn_m, "kinds": kinds,
           **revisit.summarize(recs, dc.revisit_warn_px)}
    bl = revisit.blocks(recs, pd.names, warn_px=dc.revisit_warn_px, warn_m=dc.revisit_warn_m)
    out["blocks"] = bl
    out["warn"] = bool(bl)
    refined = bool(((reg or {}).get("refine") or {}).get("applied"))
    if bl:
        where = ", ".join(f"{b['a']} <-> {b['b']} {b['off_median_m'] * 100:.0f} cm/{b['median_px']} px "
                          f"({b['pairs']} pairs)"
                          for b in bl[:5])
        out["message"] = (f"revisit consistency: {out.get('pairs', 0)} same-place pairs, median 3D offset "
                          f"{(out.get('off_median_m') or 0) * 100:.0f} cm, median epipolar {out.get('median_px')} px. "
                          f"offset blocks (image ranges, 3D offset/epipolar): {where}"
                          "; possible doubling where the path was revisited, check these sections in 3D"
                          + (" (remains after revisit refinement)" if refined else
                             " (enable register.refine_revisits and rerun register: move data aside, then run)"))
    elif out.get("pairs"):
        out["message"] = (f"revisit consistency OK: {out['pairs']} same-place pairs, median 3D offset "
                          f"{(out.get('off_median_m') or 0) * 100:.0f} cm, median epipolar {out['median_px']} px, "
                          f"pairs > 10 px {out['over_10px_frac']:.0%} "
                          f"({kinds.get('lookalike', 0)} look-alikes dropped)")
    else:
        out["message"] = "revisit consistency: no revisit pairs (nothing to check)"
    return out


class Diagnose(Stage):
    name = "diagnose"

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.diagnose, ctx.paths.data_clean / "sparse" / "0"]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.diagnose, ctx.paths.data_clean]

    def is_done(self, ctx: StageContext) -> bool:
        """Also not done when data/sparse/0 changed since data_clean was built (a cut-off --rerun register).
        diagnose.json without the record (older versions) counts as current."""
        if not super().is_done(ctx):
            return False
        if not check_image_link(ctx.paths.data_clean / "images", ctx.paths.data / "images", ctx.log):
            return False
        try:
            old = schemas.read_json(ctx.paths.diagnose).get("input_model")
        except (OSError, ValueError):
            return True
        from .walls import model_identity
        return old is None or old == model_identity(ctx.paths.data_model)

    def run(self, ctx: StageContext) -> StageResult:
        p = ctx.paths
        if not p.data_model.exists():
            return StageResult(False, "no data/sparse/0 (run register first)")
        m = cmodel.read_model(p.data_model)
        total = len(list(p.frames.glob("f_*.jpg"))) if p.frames.exists() else len(m.images)
        in_plan = model_in_plan_coords(ctx)
        plan = schemas.load_plan(ctx.project.plan_json) if (in_plan and ctx.project.has_space) else None
        priors = schemas.read_json(p.priors) if (in_plan and p.priors.exists()) else None
        if ctx.project.has_space and not in_plan:
            ctx.log("note: model not in floor-plan coords (no pose_prior_mapper); space check skipped")
        reg = None
        if in_plan and (p.colmap / "register.json").exists():
            try:
                reg = schemas.read_json(p.colmap / "register.json")
            except Exception:  # noqa: BLE001
                reg = None
        far = far_threshold(reg)
        timing = (reg or {}).get("anchored_timing") or None
        if priors and timing and timing.get("retimed") and (p.colmap / str(timing.get("priors"))).exists():
            # register re-divided knot distances after a route timing warning -> compare against those priors (original
            # route deemed wrong)
            priors = schemas.read_json(p.colmap / str(timing["priors"]))
            ctx.log(f"comparing against retimed priors ({timing['priors']})")
        zs = float(((reg or {}).get("scale_cue") or {}).get("z_shift_m") or 0.0)
        if priors and zs:
            # register moved the floor to z = 0 due to floor-plan scale estimate -> shift prior heights the same (xy
            # unchanged)
            priors = {**priors, "frames": [{**f, "xyz": [f["xyz"][0], f["xyz"][1], f["xyz"][2] + zs]}
                                           for f in priors.get("frames", [])]}
            ctx.log(f"prior heights shifted by floor offset ({zs:+.2f})")
        r = diagnose_model(m, plan, priors, far_m=far["m"])
        warn = []
        rv = None
        if in_plan and ctx.project.cfg.diagnose.revisit_check:
            try:
                rv = revisit_check(ctx, reg)
            except Exception as e:  # noqa: BLE001
                rv = {"skipped": f"check failed: {type(e).__name__}: {e}"}
            if rv.get("warn"):
                warn.append(rv["message"])
            elif rv.get("message"):
                ctx.log(rv["message"])
            elif rv.get("skipped"):
                ctx.log(f"revisit consistency check skipped: {rv['skipped']}")
        if (reg or {}).get("folded"):
            from ..colmap import fold
            att = [a for a in (reg.get("pass2_attempts") or []) if a.get("chosen")]
            loc = fold.where((att[0].get("fold") if att else None) or {})
            warn.append("register judged pass 2 folded (" + "; ".join((att[0].get("why") if att else None) or [])
                        + ")" + (f". problem sections: {loc}" if loc else "") + "; check in 3D")
        if timing and timing.get("warn"):
            warn.append(str(timing.get("message", "route timing may be wrong"))
                        + ("; register re-registered with retimed route" if timing.get("retimed") else ""))
        pj = r["paired_jumps"]
        long_blocks = [b for b in pj["blocks"] if b["n"] >= SHIFT_WARN_BLOCK]
        if long_blocks and not pj["reject"]:
            nb = sum(b["n"] for b in long_blocks)
            big = max(long_blocks, key=lambda b: b["n"])
            warn.append(("photo input (capture order = name order): " if _photo_input(ctx) else "")
                        + f"{nb} images sit one repeating stretch off along the route ({len(long_blocks)} blocks of "
                        f"{SHIFT_WARN_BLOCK}+ images, largest {big['first']} .. {big['last']}, shift "
                        f"{pj['shift_steps']:g} x median step): look-alike places joined wrongly (repeating corridor). "
                        "Not fixed (register.period_repair true moves it back, then --rerun register); check the model in a viewer")
        orient = orientation_check(m, reg) if in_plan else None
        if priors and far["basis"] != "default":
            ctx.log(f"far_from_prior threshold {far['m']:.2f} m "
                    f"(median fit residual {far['resid_median_m']:.2f} m x {FAR_K:g})")
        if r["outside_space"] and len(r["outside_space"]) > OUTSIDE_MAX_FRAC * len(m.images):
            warn.append(f"{len(r['outside_space'])} cameras outside rooms: over half, coords mismatched?, not dropped")
            outside_ex = []
        else:
            outside_ex = r["outside_space"]
        dc = ctx.project.cfg.diagnose
        by: dict[str, set] = {}
        folded = bool((reg or {}).get("folded"))
        pos_ex = dc.exclude_by_position is True or (dc.exclude_by_position == "auto" and folded)
        if pos_ex:
            by["outside_space"] = set(outside_ex)
            by["far_from_prior"] = set(r["far_from_prior"])
            n_pos = len(by["outside_space"] | by["far_from_prior"])
            if folded and dc.exclude_by_position == "auto" and n_pos:
                warn.append(f"register judged fold: dropped {n_pos} images far from route/floor plan "
                            "(folded pieces are self-consistent and pass other checks). "
                            "If not a fold, rerun with diagnose.exclude_by_position: false")
        else:
            pos_only = sorted(set(r["outside_space"]) | set(r["far_from_prior"]))
            if pos_only:
                from ..colmap.recover import ranges
                warn.append(f"{len(pos_only)} images far from route/floor plan ({ranges(pos_only)}): "
                            f"may be fine with a rough route, not dropped "
                            f"({len(r['far_from_prior'])} > {far['m']:.1f} m from route, "
                            f"{len(r['outside_space'])} outside rooms). Check that section in 3D (to drop as before: "
                            "diagnose.exclude_by_position: true)"
                            + (" [fold judged but exclude_by_position false]" if folded else ""))
        excluded = set().union(*by.values()) if by else set()
        tel = set()
        for t in r["teleports"]:
            tel |= {t["from"], t["to"]}
        rj = r["rotation_jumps"]
        rot = {s_["image"] for s_ in rj["spikes"]}
        for t in rj["jumps"]:
            rot |= {t["from"], t["to"]}
        photos = _photo_input(ctx)
        if photos and (tel or rot):
            # photo sets: no smooth capture order (stand-and-turn, walk-and-snap) -> jumps are normal, warn only
            # (12-17 review: 11~17% of correct photos dropped on synthetic photo walks)
            from ..colmap.recover import ranges
            warn.append(f"photo input: {len(tel)} position jumps / {len(rot)} rotation jumps between consecutive "
                        f"names, not dropped (photos have no smooth capture order) ({ranges(tel | rot)})")
            tel, rot = set(), set()
        by["teleports"] = tel
        excluded |= tel
        by["rotation_jumps"] = rot
        excluded |= rot
        exs = r["excursions"]
        # rotation only = may be a fast head turn (corridor 2) -> warning only
        ex_cut = [s_ for s_ in exs["short"] if s_.get("kind") != "rot"]
        ex_rot = [s_ for s_ in exs["short"] if s_.get("kind") == "rot"]
        if photos and ex_cut:                 # capture-order rule too: photo sets warn only
            warn.append(f"photo input: {len(ex_cut)} short excursions along name order, not dropped")
            ex_cut = []
        exi = set().union(*[set(s_["images"]) for s_ in ex_cut]) if ex_cut else set()
        by["excursions"] = exi
        excluded |= exi
        if ex_cut:
            from ..colmap.recover import ranges
            ctx.log(f"dropped {len(ex_cut)} excursions, {len(exi)} images ({ranges(exi)}): neighbor step "
                    + ", ".join(f"{s_['enter_ratio']:g}/{s_['leave_ratio']:g}x {s_['enter_deg']:g}°"
                                for s_ in ex_cut[:4])
                    + " (not fixed by neighbor-frame re-registration)")
        if ex_rot:
            warn.append(f"{len(ex_rot)} short rotation-only excursions ("
                        + ", ".join(f"{s_['first']}~{s_['last']} {s_['enter_deg']:g}°" for s_ in ex_rot[:4])
                        + "): possibly fast head turns, not dropped")
        if exs["long"]:
            warn.append(f"{len(exs['long'])} long excursions ("
                        + ", ".join(f"{s_['first']}~{s_['last']} {s_['n']} images" for s_ in exs["long"][:3])
                        + "): not dropped. Check orientation of these sections in 3D")
        for key, label in (("low_observations", "low 3D observations"),
                           ("high_reproj_error", "high reprojection error")):
            bad = r[key]
            if bad and len(bad) > QUALITY_MAX_FRAC * len(m.images):
                warn.append(f"{len(bad)} images with {label}: over {QUALITY_MAX_FRAC:.0%}, "
                            "threshold/data issue?, not dropped")
            else:
                by[key] = set(bad)
                excluded |= set(bad)
        out = {"version": schemas.VERSION, "registered": len(m.images), "total": total,
               "reproj_error_px": None if m.mean_reproj_error() is None else round(m.mean_reproj_error(), 3),
               "teleports": r["teleports"], "outside_space": r["outside_space"],
               "far_from_prior": r["far_from_prior"],
               "rotation_jumps": r["rotation_jumps"], "low_observations": r["low_observations"],
               "excursions": {"short": [{k: v for k, v in s_.items() if k != "images"} for s_ in exs["short"]],
                              "long": exs["long"], "images": sorted(exi)},
               "high_reproj_error": r["high_reproj_error"], "quality_thresholds": r["quality_thresholds"],
               "far_from_prior_threshold": far if priors else None,
               "orientation": orient, "excluded": sorted(excluded), "warnings": warn,
               "exclude_by_position": dc.exclude_by_position, "excluded_position": pos_ex,
               "excluded_by": {k: len(v) for k, v in by.items() if v},
               "position_warnings": 0 if pos_ex else len(set(r["outside_space"]) | set(r["far_from_prior"])),
               "route_timing": None if not timing else {k: timing.get(k) for k in (
                   "warn", "spread", "retimed", "anchor_shift_s", "message", "skipped")},
               "revisit": rv, "paired_jumps": r["paired_jumps"]}
        from .walls import model_identity
        out["input_model"] = model_identity(p.data_model)
        if orient and orient["tilted"]:
            warn.append(orient["message"])
        for w in warn:
            ctx.log("warning: " + w)
        if orient and (orient["flipped"] or orient["mirrored"]):
            out["failed"] = orient["message"]
            clean = p.data_clean
            if clean.exists():   # keep train from running on an old data_clean (moved, not deleted)
                ctx.log(f"old data_clean -> {move_aside(clean).name} (flipped model, not rebuilt)")
            schemas.write_json(p.diagnose, out)
            return StageResult(False, "flipped model: " + orient["message"], [p.diagnose])

        clean = p.data_clean
        if clean.exists():
            ctx.log(f"unfinished data_clean -> {move_aside(clean).name}")
        try:
            new, n = cmodel.remove_images(m, excluded)
            cmodel.write_model(new, clean / "sparse" / "0_tmp")
            how = link_images(p.data / "images", clean / "images")
            (clean / "sparse" / "0_tmp").rename(clean / "sparse" / "0")
        except Exception as e:  # noqa: BLE001
            old = move_aside(clean)
            return StageResult(False, f"data_clean build failed: {e} (partial output {old.name if old else '-'})")
        schemas.write_json(p.diagnose, out)
        ctx.log(f"images linked via {how}")
        return StageResult(True, f"registered {len(m.images)}/{total}, teleports {len(r['teleports'])}, "
                                 f"rotation jumps {len(rj['spikes']) + len(rj['jumps'])}, excursions {len(ex_cut)}, "
                                 f"low obs {len(r['low_observations'])}, "
                                 f"high reproj {len(r['high_reproj_error'])}, "
                                 f"outside rooms {len(r['outside_space'])}, far from prior {len(r['far_from_prior'])}"
                                 + (" (dropped: fold)" if pos_ex and folded else "" if pos_ex else " (warn only)")
                                 + f"; {n} images dropped",
                           [p.diagnose, clean / "sparse" / "0"])
