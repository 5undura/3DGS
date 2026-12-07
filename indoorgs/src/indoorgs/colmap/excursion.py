"""Find 'out-and-back' error sections (excursions) in a pose trajectory + fix external initial poses. numpy (+ DB check
uses OpenCV, sqlite, anchored).

Corridor 1 external real case (experiments/lingbot/README.md sec. 4): 5 images #612~618 were off by 1.3~1.5 m and
38~47°, but diagnose's teleport check (speed over source frame numbers x 5 times overall median + top 10%) and rotation
jump missed them, while compare_poses (index step of 1 x 6) caught 611->612, 618->620. So the same criterion, using the
'local median step':

  step jump      a move between index neighbors exceeds the local median step (window steps each side, excluding itself)
                 x k_pos x index gap, and also overall median step x floor_k x gap (so mm jitter at stops is not a
                 jump). Rotation: exceeds the larger of local median rotation rate x k_rot x gap and rot_min_deg (where
                 turning fast, the local rate and thus the threshold is large = reflects yaw rate)
  excursion      entering jump i and leaving jump j undo each other: position e + l ≈ 0 (the whole section shifted as
                 one block), rotation Q_l Q_e ≈ I (block rotation on the world side or camera side). Pair only same kind
                 (position/rotation), shortest first -> length <= max_short = short (interpolate from neighbors),
                 <= max_long_frac of images = long (corridor 2's 90° block)
  DB check       (optional) for verified sequential pairs (index gap <= seq), pairs whose inlier-derived relative
                 rotation differs from the external relative rotation by more than tol -> ratio per boundary those
                 pairs span. If the adjacent pair is wrong and >= cut_frac of the pairs spanning the boundary are wrong,
                 that step is added as a rotation jump (real fast turns rotate the matches too, so they pass)

clean_external: short -> interpolate from good neighboring poses (recover.predict: rotation slerp, position linear,
ratio = source frame number), long -> uncertain (excluded from the initial model and pair-cleanup reference -> later
attached by image_registrator / neighbor-frame re-registration).

12-04 round 2 (round 1 made real corridor 1 worse, README sec. 6): registered 1042 -> 910, 155 correct images #252~406
falsely flagged long (58°). Most of LingBot's 153 rotation jumps are real turns and cannot be told apart from the
trajectory alone -> check each section with DB matches (segment_evidence):
  short: sections with only a rotation jump are not fixed (corridor 2 head turns); position-jump sections are
         interpolated only when the DB confirms an error.
  long: uncertain only with strong DB evidence, otherwise just a warning. external_clean itself is off by default
        (after corridor 2 results).
  Adding DB jumps to trajectory jumps (extra_rot, external_clean_db) is off by default.
drift_guard: compare poses after finishing with the original external poses -> images deviating much more than their
neighbors (like #612, where LingBot and COLMAP agree but only the external final is wrong) -> targets for register's
neighbor-frame re-registration.
"""
from __future__ import annotations

import math

import numpy as np

from .revisit import seq_no

K_POS = 6.0            # position jump from this multiple of the local median step (same as compare_poses teleports)
FLOOR_K = 3.0          # moves below this multiple of the overall median step are not jumps (jitter at stops)
# rotation jump from this multiple of the local median rotation rate (same as diagnose ROT_JUMP_FACTOR)
K_ROT = 5.0
ROT_MIN_DEG = 20.0     # rotations below this angle are not jumps
WINDOW = 10            # local neighborhood = this many steps each side
MAX_SHORT = 12         # sections of at most this many images = short (interpolate, same value as recover_max_gap)
MAX_LONG_FRAC = 0.3    # sections up to this fraction of images are long (uncertain)
PAIR_FRAC = 0.5        # undo tolerance: |e + l| <= PAIR_FRAC x min(|e|, |l|) + local step share
# lower limit of rotation undo tolerance (deg), plus local rotation rate x 1.5 x (gap between the two steps)
PAIR_ROT_DEG = 10.0
# long sections need both entering and leaving jumps above this multiple of the threshold (40° rotation, 12x local step)
# (blocks bogus pairs)
LONG_K = 2.0
DB_SEQ = 3             # DB check: pairs with index gap at most this
DB_TOL_DEG = 10.0      # wrong pair if it differs from the DB relative rotation by more than this
DB_CUT_FRAC = 0.75     # rotation jump if at least this fraction of pairs spanning the boundary are wrong
DB_MIN_INLIERS = 30
# wrong pair if it differs from the DB translation direction by more than this (for checking position-jump sections)
DB_DIR_TOL_DEG = 45.0
# "agrees with DB" if at most this fraction of pairs spanning the boundary are wrong (that jump is real motion)
DB_OK_FRAC = 0.25
DB_STRONG_CROSS = 4    # long-section uncertain: at least this many pairs spanning both boundaries
# comparison with external poses after finishing: flagged if off by more than this (floor-plan m) beyond the local
# difference
GUARD_POS_M = 0.5
GUARD_ROT_DEG = 15.0   # same, rotation
GUARD_GROW = 0.4       # neighbors adjacent to a flagged image are flagged at only this multiple of the threshold
# if more than this fraction is flagged, the external poses are treated as wholly off and only a warning is given
GUARD_MAX_FRAC = 0.1


def _order(names) -> list[int]:
    return sorted(range(len(names)), key=lambda i: (seq_no(names[i]) if seq_no(names[i]) is not None else 10 ** 9,
                                                   names[i]))


def _ang(R: np.ndarray) -> np.ndarray:
    """Angles (deg) of rotations (n,3,3)."""
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def _local_median(v: np.ndarray, i: int, window: int, fallback: float) -> float:
    lo, hi = max(0, i - window), min(len(v), i + window + 1)
    loc = np.concatenate([v[lo:i], v[i + 1:hi]])
    return float(np.median(loc)) if len(loc) else fallback


def step_jumps(names: list[str], R_wc, C, *, k_pos: float = K_POS, floor_k: float = FLOOR_K, k_rot: float = K_ROT,
               rot_min_deg: float = ROT_MIN_DEG, window: int = WINDOW, extra_rot: set | None = None) -> dict:
    """Judge position/rotation jumps per index-order step. R_wc: world_from_cam (n,3,3), C: centers (n,3). extra_rot:
    steps to add as rotation jumps (set of index-ordered name pairs (a, b), DB check). Returns {"names" (index order),
    "R", "C", "gap", "d", "a", "pos", "rot", "lm", "lr", "med"}."""
    o = _order(names)
    nm = [names[i] for i in o]
    R = np.asarray(R_wc, float).reshape(-1, 3, 3)[o]
    C = np.asarray(C, float).reshape(-1, 3)[o]
    n = len(nm)
    out = {"names": nm, "R": R, "C": C, "n": n}
    if n < 3:
        out.update(gap=np.ones(0), d=np.zeros(0), a=np.zeros(0), pos=np.zeros(0, bool), rot=np.zeros(0, bool),
                   lm=np.zeros(0), lr=np.zeros(0), med=0.0)
        return out
    seq = np.array([seq_no(x) if seq_no(x) is not None else k for k, x in enumerate(nm)], float)
    gap = np.maximum(np.diff(seq), 1.0)
    d = np.linalg.norm(np.diff(C, axis=0), axis=1)
    a = _ang(np.einsum("nji,njk->nik", R[:-1], R[1:]))
    v, w = d / gap, a / gap
    med = max(float(np.median(v)), 1e-12)
    medr = float(np.median(w))
    lm = np.array([_local_median(v, i, window, med) for i in range(n - 1)])
    lr = np.array([_local_median(w, i, window, medr) for i in range(n - 1)])
    pos = (d > k_pos * np.maximum(lm, 1e-12) * gap) & (d > floor_k * med * gap)
    rot = a > np.maximum(rot_min_deg, k_rot * lr * gap)
    if extra_rot:
        for i in range(n - 1):
            if (nm[i], nm[i + 1]) in extra_rot:
                rot[i] = True
    out.update(gap=gap, d=d, a=a, pos=pos, rot=rot, lm=lm, lr=lr, med=med)
    return out


def find_excursions(names: list[str], R_wc, C, *, max_short: int = MAX_SHORT, max_long_frac: float = MAX_LONG_FRAC,
                    extra_rot: set | None = None, **kw) -> dict:
    """Sections where entering and leaving jumps undo each other. Returns {"short": [sections], "long": [sections],
    "unpaired": unpaired jump count, "jumps": jump step count}. Section = {"first", "last", "images", "n", "kind"
    (pos|rot|both), "enter_ratio", "leave_ratio" (multiple of the local median step), "enter_deg", "leave_deg", "offset"
    (entering move, original units), "offset_deg"}."""
    s = step_jumps(names, R_wc, C, extra_rot=extra_rot, **kw)
    n = s["n"]
    out = {"short": [], "long": [], "unpaired": 0, "jumps": 0}
    if n < 3:
        return out
    nm, R, Cc, d, a, pos, rot, lm, gap = s["names"], s["R"], s["C"], s["d"], s["a"], s["pos"], s["rot"], s["lm"], s["gap"]
    jump = np.flatnonzero(pos | rot)
    out["jumps"] = int(len(jump))
    max_long = max(max_short, int(max_long_frac * n))
    used: set[int] = set()

    lr = s["lr"]

    def consistent(i: int, j: int, long: bool) -> str | None:
        kinds = []
        if pos[i] and pos[j]:
            e, l_ = Cc[i + 1] - Cc[i], Cc[j + 1] - Cc[j]
            allow = PAIR_FRAC * min(d[i], d[j]) + 2.0 * (lm[i] * gap[i] + lm[j] * gap[j])
            big = not long or min(d[i] / max(lm[i] * gap[i], 1e-12), d[j] / max(lm[j] * gap[j], 1e-12)) >= LONG_K * K_POS
            if np.linalg.norm(e + l_) <= allow and big:
                kinds.append("pos")
        if rot[i] and rot[j]:
            Qe_w, Ql_w = R[i + 1] @ R[i].T, R[j + 1] @ R[j].T            # world-side block rotation
            Qe_c, Ql_c = R[i].T @ R[i + 1], R[j].T @ R[j + 1]            # camera side
            res = min(float(_ang((Ql_w @ Qe_w)[None])[0]), float(_ang((Qe_c @ Ql_c)[None])[0]))
            allow = max(PAIR_ROT_DEG, PAIR_FRAC * min(a[i], a[j])) + 1.5 * (lr[i] * gap[i] + lr[j] * gap[j])
            big = not long or min(a[i], a[j]) >= LONG_K * ROT_MIN_DEG
            if res <= allow and big:
                kinds.append("rot")
        if not kinds:
            return None
        return "both" if len(kinds) == 2 else kinds[0]

    # shortest sections first (so a single-image jump is not paired with a distant jump by mistake)
    cands = sorted(((int(j - i), int(i), int(j)) for i in jump for j in jump if i < j <= i + max_long))
    for ln, i, j in cands:
        if i in used or j in used:
            continue
        kind = consistent(i, j, ln > max_short)
        if kind is None:
            continue
        seg = {"first": nm[i + 1], "last": nm[j], "images": nm[i + 1:j + 1], "n": ln, "kind": kind,
               "enter_ratio": round(float(d[i] / max(lm[i] * gap[i], 1e-12)), 1),
               "leave_ratio": round(float(d[j] / max(lm[j] * gap[j], 1e-12)), 1),
               "enter_deg": round(float(a[i]), 1), "leave_deg": round(float(a[j]), 1),
               "offset": round(float(d[i]), 4), "offset_deg": round(float(a[i]), 1)}
        out["short" if ln <= max_short else "long"].append(seg)
        used |= {i, j}
    for k in ("short", "long"):
        out[k].sort(key=lambda sg: sg["first"])
    out["unpaired"] = int(len([i for i in jump if i not in used]))
    return out


def excursion_images(res: dict, long: bool = False, rot: bool = False) -> set[str]:
    """Section images. If rot is False, sections with only a rotation jump (kind rot) are excluded: in real corridor 2
    (README sec. 8) fast head turns showed up as sections going 30~50° in rotation only and back, and LingBot and COLMAP
    round 2 agreed within 5° — real motion (interpolating gave 25~46° error)."""
    out = set()
    for seg in res.get("short", []) + (res.get("long", []) if long else []):
        if rot or seg.get("kind") != "rot":
            out |= set(seg["images"])
    return out


def seg_summary(seg: dict, action: str | None = None) -> dict:
    """For register.json / diagnose.json (without the name lists)."""
    o = {k: v for k, v in seg.items() if k != "images"}
    if action:
        o["action"] = action
    return o


# ---------------------------------------------------------------- DB relative rotation check
def db_pair_errors(dbd, names: list[str], R_wc: dict, K: np.ndarray, dist: np.ndarray, C: dict | None = None,
                   seq: int = DB_SEQ, min_inliers: int = DB_MIN_INLIERS) -> dict:
    """For each verified pair with index gap <= seq: inlier relative pose (anchored.relative_pose) vs external poses.
    dbd: anchored.read_db result. names: names in index order. R_wc: {name: world_from_cam}. C: {name: center} (if
    given, also checks translation direction). Returns {(ka, kb) index-order numbers: {"rot": relative rotation
    difference deg, "dir": translation direction difference deg or None, "db_deg": match relative rotation deg,
    "ext_deg": external relative rotation deg}}. Direction only when parallax > 1° and the external step is more than
    half the median step."""
    from .anchored import relative_pose
    idx = {n: k for k, n in enumerate(names)}
    id2k = {iid: idx[nm] for iid, nm in dbd.names.items() if nm in idx}
    med = None
    if C is not None and len(names) > 2:
        st = [float(np.linalg.norm(C[names[k + 1]] - C[names[k]])) for k in range(len(names) - 1)
              if names[k] in C and names[k + 1] in C]
        med = float(np.median(st)) if st else None
    err: dict[tuple[int, int], dict] = {}
    for (ia, ib), g in dbd.geoms.items():
        if ia not in id2k or ib not in id2k or len(g["m"]) < min_inliers or ia not in dbd.keypoints \
                or ib not in dbd.keypoints:
            continue
        ka, kb = id2k[ia], id2k[ib]
        if not 0 < abs(ka - kb) <= seq:
            continue
        m = g["m"]
        r = relative_pose(dbd.keypoints[ia][m[:, 0]], dbd.keypoints[ib][m[:, 1]], K, dist)
        if r is None:
            continue
        Rab, dab = r[0], r[1]                              # cam_b_from_cam_a, direction of b center in cam_a coords
        na, nb = names[ka], names[kb]
        Ra, Rb = R_wc[na], R_wc[nb]
        Rext = Rb.T @ Ra
        e = float(_ang((Rext.T @ Rab)[None])[0])
        de = None
        if dab is not None and C is not None and med and na in C and nb in C:
            v = Ra.T @ (np.asarray(C[nb], float) - np.asarray(C[na], float))
            if np.linalg.norm(v) > 0.5 * med * abs(ka - kb):
                c = float(np.dot(v / np.linalg.norm(v), dab))
                de = float(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
        # index order (direction/rotation differences treated symmetrically)
        if ka > kb:
            ka, kb = kb, ka
        err[(ka, kb)] = {"rot": e, "dir": de, "db_deg": float(_ang(Rab[None])[0]), "ext_deg": float(_ang(Rext[None])[0])}
    return err


def boundary_state(err: dict, b: int, kinds=("rot",), tol_deg: float = DB_TOL_DEG, dir_tol_deg: float = DB_DIR_TOL_DEG,
                   cut_frac: float = DB_CUT_FRAC, ok_frac: float = DB_OK_FRAC, min_cross: int = 2,
                   ok_kinds=None) -> dict:
    """Judge the external step across boundary b|b+1 using DB pairs spanning it. kinds: what to check, "rot" (relative
    rotation), "dir" (translation direction). bad = for any kind, the adjacent pair is wrong and >= cut_frac of spanning
    pairs are wrong; ok = for one of ok_kinds (default kinds), at most ok_frac of spanning pairs are wrong (matches
    agree with external poses). None if neither, or fewer than min_cross pairs. Returns {"state", "cross", "frac_*",
    "own_*", "db_deg"}."""
    out = {"state": None, "cross": 0}
    states = []
    okk = set(kinds if ok_kinds is None else ok_kinds)
    for kd in kinds:
        tol = tol_deg if kd == "rot" else dir_tol_deg
        cross = [v[kd] for (i, j), v in err.items() if i <= b < j and v.get(kd) is not None]
        own = (err.get((b, b + 1)) or {}).get(kd)
        if len(cross) < min_cross:
            continue
        frac = float(np.mean(np.array(cross) > tol))
        out.update({"cross": max(out["cross"], len(cross)), f"frac_{kd}": round(frac, 2)})
        if own is not None:
            out[f"own_{kd}"] = round(float(own), 1)
        if own is not None and own > tol and frac >= cut_frac:
            states.append("bad")
        elif frac <= ok_frac and kd in okk:
            states.append("ok")
    if (err.get((b, b + 1)) or {}).get("db_deg") is not None:
        out["db_deg"] = round(float(err[(b, b + 1)]["db_deg"]), 1)
    out["state"] = "bad" if "bad" in states else ("ok" if "ok" in states else None)
    return out


def db_rotation_check(dbd, names: list[str], R_wc: dict, K: np.ndarray, dist: np.ndarray, seq: int = DB_SEQ,
                      tol_deg: float = DB_TOL_DEG, cut_frac: float = DB_CUT_FRAC,
                      min_inliers: int = DB_MIN_INLIERS, err: dict | None = None) -> dict:
    """Rotation jumps per boundary from db_pair_errors relative rotations (external_clean_db, 12-04 round 1. On real
    corridor 1, 220 bad out of 2,582 pairs -> appears to have created long false sections, so off by default). Returns
    {"pairs", "bad", "tol_deg", "steps": set of (a, b) name pairs treated as rotation jumps, "bad_steps": their count,
    "median_deg"}."""
    if err is None:
        err = db_pair_errors(dbd, names, R_wc, K, dist, seq=seq, min_inliers=min_inliers)
    steps = set()
    for b in range(len(names) - 1):                        # boundary b|b+1
        if boundary_state(err, b, ("rot",), tol_deg=tol_deg, cut_frac=cut_frac, ok_frac=-1.0)["state"] == "bad":
            steps.add((names[b], names[b + 1]))
    v = np.array([e["rot"] for e in err.values()], float)
    return {"pairs": int(len(v)), "bad": int((v > tol_deg).sum()) if len(v) else 0, "tol_deg": tol_deg,
            "median_deg": round(float(np.median(v)), 2) if len(v) else None, "steps": steps, "bad_steps": len(steps)}


def db_bad_summary(err: dict, tol_deg: float = DB_TOL_DEG) -> dict:
    v = np.array([e["rot"] for e in err.values()], float)
    d = np.array([e["dir"] for e in err.values() if e.get("dir") is not None], float)
    return {"pairs": int(len(v)), "bad": int((v > tol_deg).sum()) if len(v) else 0, "tol_deg": tol_deg,
            "median_deg": round(float(np.median(v)), 2) if len(v) else None,
            "dir_pairs": int(len(d)), "dir_bad": int((d > DB_DIR_TOL_DEG).sum()) if len(d) else 0}


def segment_evidence(err: dict | None, names: list[str], seg: dict) -> dict:
    """Judge a section's entering and leaving boundaries with the DB. Returns {"verdict":
    confirmed|contradicted|unknown, "strong": bool, "enter", "leave": boundary_state}. Wrong (bad) checks both relative
    rotation and translation direction. Right (ok) checks only the kind's side (pos sections: translation direction,
    rot: rotation — so a correct rotation does not veto a position-only jump section). confirmed = some boundary is bad
    and no boundary is ok. contradicted = some boundary is ok (matches agree with the external step). strong (condition
    for long-section uncertain) = both boundaries bad, >= DB_STRONG_CROSS spanning pairs, match relative rotation < half
    the external jump (the images did not turn that much = the external jump disagrees with the images)."""
    if not err:
        return {"verdict": "unknown", "strong": False}
    idx = {n: k for k, n in enumerate(names)}
    i, j = idx[seg["first"]] - 1, idx[seg["last"]]
    okk = {"pos": ("dir",), "rot": ("rot",), "both": ("rot", "dir")}[seg["kind"]]
    en, lv = (boundary_state(err, b, ("rot", "dir"), ok_kinds=okk) for b in (i, j))
    st = [en["state"], lv["state"]]
    verdict = "contradicted" if "ok" in st else ("confirmed" if "bad" in st else "unknown")
    strong = (st == ["bad", "bad"] and min(en["cross"], lv["cross"]) >= DB_STRONG_CROSS
              and all(x.get("db_deg") is not None and x["db_deg"] < 0.5 * a
                      for x, a in ((en, seg["enter_deg"]), (lv, seg["leave_deg"]))))
    return {"verdict": verdict, "strong": bool(strong), "enter": en, "leave": lv}


# ---------------------------------------------------------------- fixing external poses
def clean_external(E: dict, order: list[str], extra_rot: set | None = None, max_short: int = MAX_SHORT,
                   max_long_frac: float = MAX_LONG_FRAC, db_err: dict | None = None,
                   long_mode: str = "db") -> tuple[dict, set[str], dict]:
    """E: {name: (R_wc, C)} (external poses, original units). order: name order (= time order).
    db_err: db_pair_errors result (numbers = index order among order entries present in E). If given, each section is
    checked against the DB:
      short -> rotation-only sections (kind rot) are always kept as is (corridor 2: interpolating 67 images at 12 fast
      head turns gave 25~46° error).
               position-jump sections (pos, both) are interpolated only when the DB confirms the error; with no or empty
               DB, interpolate from the trajectory alone
      long  -> long_mode "db": uncertain only with strong DB evidence (segment_evidence strong), otherwise warn only
      (12-04 round 2: corridor 1 #252~406
               155 false positives lost 100 images) | "warn": always warn only | "always": always uncertain (12-04 round
               1, experimental)
    Returns (fixed copy of E, set of uncertain names, stats {"short", "long", "interpolated", "uncertain", "segments",
    "kept", ...})."""
    from .recover import predict
    nm = [n for n in order if n in E]
    R = np.array([E[n][0] for n in nm]).reshape(-1, 3, 3)
    C = np.array([E[n][1] for n in nm]).reshape(-1, 3)
    res = find_excursions(nm, R, C, max_short=max_short, max_long_frac=max_long_frac, extra_rot=extra_rot)
    nmo = [nm[k] for k in _order(nm)]
    segs, do_short, do_long = [], [], []
    for sg in res["short"]:
        ev = segment_evidence(db_err, nmo, sg)
        # rotation only: indistinguishable from a fast head turn -> not fixed (corridor 2)
        if sg["kind"] == "rot":
            act = "kept_rot"
        elif ev["verdict"] == "confirmed" or (not db_err and ev["verdict"] == "unknown"):
            act = "interpolated"
        # DB says it is right, or DB exists but cannot judge -> keep as is
        else:
            act = "kept_db_ok" if ev["verdict"] == "contradicted" else "kept_unknown"
        if act == "interpolated":
            do_short.append(sg)
        segs.append({**seg_summary(sg, act), "db": ev["verdict"]})
    for sg in res["long"]:
        ev = segment_evidence(db_err, nmo, sg)
        unc_ok = long_mode == "always" or (long_mode == "db" and ev["strong"])
        if unc_ok:
            do_long.append(sg)
        segs.append({**seg_summary(sg, "uncertain" if unc_ok else "warn"), "db": ev["verdict"], "db_strong": ev["strong"]})
    short_imgs = excursion_images({"short": do_short})
    long_imgs = excursion_images({"long": do_long}, long=True, rot=True)
    good = {n: E[n] for n in nm if n not in short_imgs and n not in long_imgs}
    pr = predict(nm, good, sorted(short_imgs), max_gap=max_short + 2, extrap=0)
    out = dict(E)
    for n, p in pr.items():
        out[n] = (np.asarray(p["R"], float), np.asarray(p["C"], float))
    unc = set(long_imgs) | (short_imgs - set(pr))
    segs.sort(key=lambda s_: s_["first"])
    st = {"short": len(res["short"]), "long": len(res["long"]), "interpolated": len(pr), "uncertain": len(unc),
          "kept_db_ok": sum(s_["action"] == "kept_db_ok" for s_ in segs),
          "kept_rot": sum(s_["action"] == "kept_rot" for s_ in segs),
          "kept_unknown": sum(s_["action"] == "kept_unknown" for s_ in segs),
          "long_warn": sum(s_["action"] == "warn" for s_ in segs), "long_mode": long_mode,
          "unpaired_jumps": res["unpaired"], "jumps": res["jumps"], "segments": segs}
    return out, unc, st


# ---------------------------------------------------------------- comparison with external poses after finishing (12-04
# round 2)
def _nearest_refs(k: int, ok: np.ndarray, window: int, reach: int) -> list[int]:
    """ok indices around index k, window on each side (nearest first, within reach)."""
    out = []
    for step in (-1, 1):
        got, j = 0, k + step
        while 0 <= j < len(ok) and abs(j - k) <= reach and got < window:
            if ok[j]:
                out.append(j)
                got += 1
            j += step
    return out


def _robust_rot_mean(Q: np.ndarray, keep: float = 0.5, iters: int = 3) -> np.ndarray:
    """Robust mean of rotations (n,3,3): repeatedly keep only the keep fraction closest to the mean (works even if
    nearly half the neighbors drifted)."""
    from .pose_compare import _polar
    M = _polar(Q.sum(0))
    for _ in range(iters):
        a = _ang(np.einsum("ji,njk->nik", M, Q))
        k = max(3, int(math.ceil(keep * len(Q))))
        M = _polar(Q[np.argsort(a)[:k]].sum(0))
    return M


def drift_guard(model: dict, ext: dict, trusted: set | None = None, pos_tol: float = GUARD_POS_M,
                rot_tol: float = GUARD_ROT_DEG, window: int = WINDOW, grow: float = GUARD_GROW) -> dict:
    """Compare poses model after finishing (fixed-pose triangulation, BA, revisit correction) with the original external
    poses ext (both {name: (R_wc, C)}). Corridor 1 external #612~618: LingBot and COLMAP round 2 agree, but only the
    external final is off by 1.3~1.75 m and 40~60° -> align external poses to model coordinates by similarity transform
    (pose_compare.align_sim3, trusted images only), and compare each image's difference (position r, world-side rotation
    Q) with the median difference of its neighbors (window images each side, excluding flagged) (neighbors absorb
    LingBot's slow drift). Flagged above pos_tol (model units, floor-plan m) / rot_tol; neighbors adjacent to flagged
    images are flagged at only grow times that (smoothly drifted edges). trusted: images whose external poses are
    trusted (excluding interpolated and uncertain). Other images are not checked. Returns {"flagged": name list, "pred":
    {name: recover.predict-style prediction (external pose + neighbor difference)}, "fit", "dev_pos", "dev_rot",
    "worst", "far_abs": number of images more than 2 x pos_tol off the overall median difference (long blocks that
    drifted with their neighbors, warning only)}."""
    from . import pose_compare as pc
    names = pc.order_names([n for n in model if n in ext])
    tr = [n for n in names if trusted is None or n in trusted]
    out = {"flagged": [], "pred": {}, "checked": len(tr), "fit": None}
    if len(tr) < max(10, 2 * window):
        out["skipped"] = f"only {len(tr)} images to compare"
        return out
    s, A, b, fit = pc.align_sim3({n: ext[n] for n in tr}, {n: model[n] for n in tr})
    out["fit"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fit.items()}
    Ee = pc.apply_sim({n: ext[n] for n in names}, s, A, b)
    n_ = len(names)
    Rm = np.array([model[n][0] for n in names])
    Cm = np.array([model[n][1] for n in names])
    Re = np.array([Ee[n][0] for n in names])
    Ce = np.array([Ee[n][1] for n in names])
    r = Cm - Ce
    Q = np.einsum("nij,nkj->nik", Rm, Re)                  # R_m R_e^T (world side)
    tmask = np.array([trusted is None or n in trusted for n in names], bool)

    def devs(ok: np.ndarray):
        dp, dr, ref = np.zeros(n_), np.zeros(n_), [None] * n_
        for k in range(n_):
            nb = _nearest_refs(k, ok, window, 3 * window)
            if len(nb) < 3:
                continue
            mr = np.median(r[nb], axis=0)
            Qn = _robust_rot_mean(Q[nb])
            dp[k] = float(np.linalg.norm(r[k] - mr))
            dr[k] = float(_ang((Qn.T @ Q[k])[None])[0])
            ref[k] = (mr, Qn)
        return dp, dr, ref

    dp, dr, _ = devs(tmask)
    core = tmask & ((dp > pos_tol) | (dr > rot_tol))
    flag = core.copy()
    for _ in range(n_):                                    # grow to neighbors adjacent to flagged images
        nb = np.zeros(n_, bool)
        nb[1:] |= flag[:-1]
        nb[:-1] |= flag[1:]
        add = nb & ~flag & tmask & ((dp > grow * pos_tol) | (dr > grow * rot_tol))
        if not add.any():
            break
        flag |= add
    # redo the neighbor reference excluding flagged images (for prediction)
    dp2, dr2, ref = devs(tmask & ~flag)
    for k in np.flatnonzero(flag):
        if ref[k] is None:
            continue
        mr, Qn = ref[k]
        out["pred"][names[k]] = {"R": Qn @ Re[k], "C": Ce[k] + mr, "how": "external", "gap": 0, "turn": 0.0}
    out["flagged"] = [names[k] for k in np.flatnonzero(flag)]
    out["core"] = int(core.sum())
    # blocks that drifted with their neighbors (longer than window) are not caught by neighbor comparison -> only count
    # images far from the overall median (warning)
    ra = np.linalg.norm(r - np.median(r[tmask], axis=0), axis=1)
    far = tmask & (ra > 2 * pos_tol)
    out["far_abs"] = int(far.sum())
    out["far_abs_names"] = [names[k] for k in np.flatnonzero(far)]
    trd = dp[tmask]
    out["dev_pos"] = {"median": round(float(np.median(trd)), 4), "p95": round(float(np.percentile(trd, 95)), 4),
                      "max": round(float(trd.max()), 3)}
    out["dev_rot"] = {"median": round(float(np.median(dr[tmask])), 2), "max": round(float(dr[tmask].max()), 1)}
    worst = np.argsort(-(dp / pos_tol + dr / rot_tol) * tmask)[:10]
    out["worst"] = [{"image": names[k], "pos": round(float(dp[k]), 3), "rot": round(float(dr[k]), 1)} for k in worst]
    return out


# ---------------------------------------------------------------- final registration only near predictions (12-04 round
# 3)
def prior_predict(model: dict, prior: dict, targets, window: int = WINDOW) -> dict[str, dict]:
    """Predictions for images not in the model (targets) = initial poses (prior: external poses / pose graph, initial
    model) in current model coordinates. After the prior -> model similarity transform (shared images), add per image
    the median (position) / robust mean (rotation) of neighbor differences (index window images each side that are in
    the model) (neighbors absorb slow drift fixed by BA). No prediction with fewer than 3 neighbors. model, prior:
    {name: (R_wc, C)}. Returns {name: recover.predict-style {"R", "C", "how": "prior", "gap", "turn"}}."""
    from . import pose_compare as pc
    common = [n for n in model if n in prior]
    if len(common) < 3:
        return {}
    s, A, b, _ = pc.align_sim3({n: prior[n] for n in common}, {n: model[n] for n in common})
    names = pc.order_names(set(common) | {t for t in targets if t in prior})
    Pe = pc.apply_sim({n: prior[n] for n in names}, s, A, b)
    have = np.array([n in model for n in names], bool)
    r = np.array([model[n][1] - Pe[n][1] if n in model else np.zeros(3) for n in names])
    Q = np.array([model[n][0] @ Pe[n][0].T if n in model else np.eye(3) for n in names])
    out = {}
    tset = set(targets)
    for k, n in enumerate(names):
        if n not in tset or have[k]:
            continue
        nb = _nearest_refs(k, have, window, 3 * window)
        if len(nb) < 3:
            continue
        Qn = _robust_rot_mean(Q[nb])
        out[n] = {"R": Qn @ Pe[n][0], "C": Pe[n][1] + np.median(r[nb], axis=0), "how": "prior",
                  "gap": int(min(abs(j - k) for j in nb)), "turn": 0.0}
    return out


def chunk_far(model: dict, prior: dict, pos_tol: float = GUARD_POS_M) -> list[str]:
    """Re-check after BA: after similarity-aligning prior to model, images more than 2 x pos_tol off the overall median
    difference (block drift). Synthetic seed 1: dropping images with too few observations (#106~111, #199~205) and
    running BA twice made #108~#201 drift 0.5~2.8 m in the second BA."""
    g = drift_guard(model, prior, pos_tol=pos_tol)
    return list(g.get("far_abs_names") or [])


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ Rb) - 1) / 2)))))
