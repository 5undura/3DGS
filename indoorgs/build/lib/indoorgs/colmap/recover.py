"""Re-register using neighboring frames (register.recover_neighbors). numpy + OpenCV + sqlite only.

Corridor 1 real case (docs/RESULT_5070_CORRIDOR12.md, REPORT.md 11-2): of 1,100 images, 83 unregistered + 75 dropped by
diagnose + 118 eval -> about 820 for training -> holes and floating splats. Neighboring video frames are a few cm apart,
but COLMAP's incremental mapper ignores this. So instead of discarding missing images (unregistered) and wrong-pose
images (teleport, rotation jump):

  predict      predict position/rotation from good neighboring frame poses (rotation slerp, position linear, time
               = source frame number). Only when the index gap between good neighbors on both sides is <= max_gap. With
               one side only, extend from two images on that side within extrap
  restrict_db  in the model DB copy, keep only target-image pairs with "window images either side + good images within
  near_m of the predicted position"
               (pairs come from the original db.db = sequential pairs deleted by pair verification are reused). Missing
               images without prediction lose all pairs (so COLMAP image_registrator does not attach them anywhere)
  judge        accept a pose attached by image_registrator if within pos_tol / rot_tol of the prediction and
               observations / reprojection error are fine
register runs image_registrator, judge, point_triangulator (rounds times), bundle_adjuster, back to original coords,
judge again.
"""
from __future__ import annotations

import bisect
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from . import model as cmodel
from .pair_verify import pair_id, slerp_pose, MAX_ID

REASONS = {"no_prediction": "no prediction (good neighbors too far)", "not_registered": "not registered by COLMAP",
           "far": "far from predicted position", "rotation": "rotation differs from prediction",
           "reprojection": "high reprojection error",
           "few_points": "few 3D point observations", "after_ba": "teleport/rotation jump after refinement"}


def frame_time(name: str) -> int | None:
    """f_<index>_<source frame number>.jpg -> source frame number (None if absent)."""
    a = Path(name).stem.split("_")
    try:
        return int(a[2])
    except (IndexError, ValueError):
        return None


def poses_of(m: cmodel.Model, names=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{name: (R_world_from_cam, center)}."""
    return {im.name: (im.R.T, im.center) for im in m.images.values() if names is None or im.name in names}


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


def predict(order: list[str], good: dict[str, tuple[np.ndarray, np.ndarray]], targets, max_gap: int,
            extrap: int) -> dict[str, dict]:
    """Predicted poses of targets. order = name order (= time order). good = poses of good images.
    Returns {name: {"R": R_wc, "C": center, "how": "interp"|"extrap", "gap": index gap of good neighbors,
    "turn": rotation between the two good images used (deg; for extrapolation, the extrapolated amount)}} (absent if no
    prediction). With a large turn (fast turning), slerp rotation prediction is less accurate -> judge widens the
    rotation tolerance by half of turn (synthetic revisit scene U-turn: images 0.1° from ground truth were 10~16° off
    the prediction)."""
    idx = {n: k for k, n in enumerate(order)}
    gi = sorted(idx[n] for n in good if n in idx)
    tm = [frame_time(n) for n in order]
    if any(v is None for v in tm):
        tm = list(range(len(order)))

    def u_of(i, a, b):
        d = tm[b] - tm[a]
        return None if d == 0 else (tm[i] - tm[a]) / d

    out = {}
    for t in targets:
        if t not in idx:
            continue
        i = idx[t]
        pos = bisect.bisect_left(gi, i)
        L = gi[pos - 1] if pos > 0 else None
        R = gi[pos] if pos < len(gi) else None
        if R == i:                                  # the good image itself (caller error) -> its pose
            Rw, C = good[order[i]]
            out[t] = {"R": Rw, "C": C, "how": "self", "gap": 0, "turn": 0.0}
            continue
        if L is not None and R is not None and R - L <= max_gap:
            u = u_of(i, L, R)
            if u is not None:
                Rw, C = slerp_pose(*good[order[L]], *good[order[R]], u)
                out[t] = {"R": Rw, "C": C, "how": "interp", "gap": R - L,
                          "turn": rot_deg(good[order[L]][0], good[order[R]][0])}
                continue
        # one-sided extrapolation: two good images on the near side (their gap also <= max_gap)
        cands = []
        if L is not None and i - L <= extrap and pos - 2 >= 0 and L - gi[pos - 2] <= max_gap:
            cands.append((i - L, gi[pos - 2], L))
        if R is not None and R - i <= extrap and pos + 1 < len(gi) and gi[pos + 1] - R <= max_gap:
            cands.append((R - i, gi[pos + 1], R))
        if not cands:
            continue
        d, a, b = min(cands)
        u = u_of(i, a, b)
        if u is None:
            continue
        Rw, C = slerp_pose(*good[order[a]], *good[order[b]], u)
        out[t] = {"R": Rw, "C": C, "how": "extrap", "gap": d,
                  "turn": rot_deg(good[order[a]][0], good[order[b]][0]) * max(1.0, abs(u - 1.0))}
    return out


def rot_tol_for(pred: dict, rot_tol: float) -> float:
    """Rotation tolerance (deg) = rot_tol + half the rotation used for prediction (turn)."""
    return float(rot_tol) + 0.5 * float(pred.get("turn") or 0.0)


def pose_error(Rw: np.ndarray, C: np.ndarray, pred: dict) -> tuple[float, float]:
    """(position difference, rotation difference deg)."""
    return float(np.linalg.norm(np.asarray(C) - pred["C"])), rot_deg(Rw, pred["R"])


def split_suspects(model: cmodel.Model, order: list[str], suspects, max_gap: int, extrap: int, pos_tol: float,
                   rot_tol: float) -> tuple[set[str], set[str], set[str]]:
    """Split images flagged by teleport / rotation jump (suspects). Predictions use unflagged good images.
    Returns (bad = differs from prediction, re-attach; ok = matches prediction, keep; unknown = no prediction, keep)."""
    sus = {s for s in suspects if any(im.name == s for im in model.images.values())}
    good = poses_of(model)
    for s in sus:
        good.pop(s, None)
    pr = predict(order, good, sus, max_gap, extrap)
    cur = poses_of(model, sus)
    bad, ok, unknown = set(), set(), set()
    for s in sus:
        if s not in pr:
            unknown.add(s)
            continue
        dp, dr = pose_error(*cur[s], pr[s])
        (ok if dp <= pos_tol and dr <= rot_tol_for(pr[s], rot_tol) else bad).add(s)
    return bad, ok, unknown


def restrict_db(dbr: Path, db_full: Path, order: list[str], good_C: dict[str, np.ndarray], preds: dict[str, dict],
                window: int, near_m: float, keep=()) -> dict:
    """Modify dbr (model DB copy): delete pairs of all images that are not good (good_C), then for targets with
    predictions (preds) re-insert from db_full (db.db) only pairs "within window in index" or "with good images / other
    targets within near_m of the predicted position". keep: images whose pairs with good images are kept (may attach
    without prediction; uncertain in register's final registration). Returns stats {"deleted", "restored",
    "restored_temporal", "restored_spatial", "targets_without_pairs"}."""
    oi = {n: k for k, n in enumerate(order)}
    out = {"deleted": 0, "restored": 0, "restored_temporal": 0, "restored_spatial": 0, "targets_without_pairs": 0}
    with closing(sqlite3.connect(str(dbr))) as c:
        ids = {n: i for i, n in c.execute("SELECT image_id, name FROM images")}
        name = {i: n for n, i in ids.items()}
        good_ids = {ids[n] for n in good_C if n in ids}
        keep_ids = {ids[n] for n in keep if n in ids}
        rows = [r[0] for r in c.execute("SELECT pair_id FROM two_view_geometries")]
        drop = []
        for pid in rows:
            b = pid % MAX_ID
            a = (pid - b) // MAX_ID
            if (a not in good_ids or b not in good_ids) and not (
                    (a in keep_ids and b in good_ids) or (b in keep_ids and a in good_ids)):
                drop.append(pid)
        with c:
            c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", [(int(p),) for p in drop])
        out["deleted"] = len(drop)
        # target pair candidates (only those in db_full are actually inserted)
        tgt = [t for t in preds if t in ids]
        want: dict[int, str] = {}
        gnames = [n for n in good_C if n in ids]
        G = np.array([good_C[n] for n in gnames]) if gnames else np.zeros((0, 3))
        for t in tgt:
            ct = np.asarray(preds[t]["C"], float)
            it = oi.get(t)
            for j in range(max(0, it - window), min(len(order), it + window + 1)) if it is not None else []:
                nj = order[j]
                if nj != t and nj in ids and (ids[nj] in good_ids or nj in preds):
                    want.setdefault(pair_id(ids[t], ids[nj]), "temporal")
            if len(G):
                d = np.linalg.norm(G - ct, axis=1)
                for k in np.where(d <= near_m)[0]:
                    want.setdefault(pair_id(ids[t], ids[gnames[k]]), "spatial")
            for t2 in tgt:
                if t2 != t and np.linalg.norm(np.asarray(preds[t2]["C"], float) - ct) <= near_m:
                    want.setdefault(pair_id(ids[t], ids[t2]), "spatial")
    # ATTACH outside a transaction
    con = sqlite3.connect(str(dbr), isolation_level=None)
    try:
        con.execute("ATTACH DATABASE ? AS src", (str(Path(db_full).resolve()),))
        have = {r[0] for r in con.execute("SELECT pair_id FROM src.two_view_geometries")}
        got = [p for p in want if p in have]
        con.execute("BEGIN")
        con.executemany("INSERT OR REPLACE INTO main.two_view_geometries SELECT * FROM src.two_view_geometries "
                        "WHERE pair_id=?", [(int(p),) for p in got])
        con.execute("COMMIT")
        con.execute("DETACH DATABASE src")
    finally:
        con.close()
    out["restored"] = len(got)
    out["restored_temporal"] = sum(1 for p in got if want[p] == "temporal")
    out["restored_spatial"] = len(got) - out["restored_temporal"]
    paired = set()
    for p in got:
        b = p % MAX_ID
        a = (p - b) // MAX_ID
        paired |= {name.get(a), name.get(b)}
    out["targets_without_pairs"] = sum(1 for t in tgt if t not in paired)
    return out


def drop_pairs_of(dbr: Path, names) -> int:
    """Delete all pairs of names images from dbr (so images rejected by judge do not re-attach next round)."""
    names = set(names)
    if not names:
        return 0
    with closing(sqlite3.connect(str(dbr))) as c:
        ids = {i for i, n in c.execute("SELECT image_id, name FROM images") if n in names}
        rows = [r[0] for r in c.execute("SELECT pair_id FROM two_view_geometries")]
        drop = [p for p in rows if (p // MAX_ID) in ids or (p % MAX_ID) in ids]
        with c:
            c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", [(int(p),) for p in drop])
    return len(drop)


def judge(m: cmodel.Model, names, preds: dict[str, dict], pos_tol: float, rot_tol: float,
          quality: dict | None = None) -> tuple[list[str], dict[str, str]]:
    """Judge newly attached images (names). quality = diagnose.quality_flags result (low_obs, high_reproj).
    Returns (accepted names, {rejected name: reason key})."""
    cur = poses_of(m, set(names))
    low = set((quality or {}).get("low_obs") or [])
    high = set((quality or {}).get("high_reproj") or [])
    acc, rej = [], {}
    for n in sorted(names):
        if n not in cur or n not in preds:
            rej[n] = "not_registered" if n in preds else "no_prediction"
            continue
        dp, dr = pose_error(*cur[n], preds[n])
        if dp > pos_tol:
            rej[n] = "far"
        elif dr > rot_tol_for(preds[n], rot_tol):
            rej[n] = "rotation"
        elif n in low:
            rej[n] = "few_points"
        elif n in high:
            rej[n] = "reprojection"
        else:
            acc.append(n)
    return acc, rej


def count_reasons(rej: dict[str, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in rej.values():
        out[v] = out.get(v, 0) + 1
    return out


def reason_text(counts: dict[str, int]) -> str:
    return ", ".join(f"{REASONS.get(k, k)} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))


def ranges(names, top: int = 6) -> str:
    """Image names -> '#12~#15, #40' (runs of consecutive indices)."""
    seq = sorted(int(Path(n).stem.split("_")[1]) for n in names if len(Path(n).stem.split("_")) > 1
                 and Path(n).stem.split("_")[1].isdigit())
    if not seq:
        return ""
    groups, a, b = [], seq[0], seq[0]
    for s in seq[1:]:
        if s == b + 1:
            b = s
        else:
            groups.append((a, b))
            a = b = s
    groups.append((a, b))
    txt = [f"#{x}" if x == y else f"#{x}~#{y}" for x, y in groups]
    return ", ".join(txt[:top]) + (f" +{len(txt) - top} more" if len(txt) > top else "")
