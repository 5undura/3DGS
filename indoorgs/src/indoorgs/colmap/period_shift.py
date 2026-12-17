"""Find blocks of a capture that registered one corridor period away (no floor plan, no reference).

A corridor with repeating doors, pillars or ceiling lights can register a run of consecutive images at the
neighbouring repetition: the block is rigid and only translated by one period. On the real corridor (1,053 photos,
experiments/period_shift/RESULTS.md, 12-18) every plain run had one such block of 200-400 images moved 4.4-4.6 m
along the corridor, entered and left through a "jump" between consecutive images; near the edges some images even
alternate between the two positions. diagnose's teleport check only removes the images around a jump, so the block
stays as a ghost copy of the corridor.

Here, as in phase unwrapping, every jump that matches the common jump vector v (or -v) moves a counter up or down;
an image's counter is how many periods it sits away. The level most images share is taken as right, and the others
are moved back by level x v. Only the camera centres are used, in capture order. The jump vector is measured against
the local walking step, so walking speed does not bias it.

This module only finds and proposes; the caller decides whether to apply it (the 3D points of a moved block need
triangulating again).
"""
from __future__ import annotations

import numpy as np

JUMP_K = 20.0          # a step this many times the median step is a jump (P8-5 used 20-40x)
LEN_TOL = 0.2          # jumps of the same period: length within 20 %
DIR_TOL_DEG = 15.0     # ... and direction within 15 degrees
ROT_MAX_DEG = 20.0     # a pure shift keeps the viewing direction across the jump


def _local_step(D: np.ndarray, i: int, big: np.ndarray, w: int = 3) -> np.ndarray:
    """Median of the normal steps around step i (walking velocity), jumps excluded."""
    lo, hi = max(0, i - w), min(len(D), i + w + 1)
    idx = [k for k in range(lo, hi) if k != i and not big[k]]
    return np.median(D[idx], axis=0) if idx else np.zeros(D.shape[1])


def _angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def find_shift(C: np.ndarray, R: np.ndarray | None = None, jump_k: float = JUMP_K, len_tol: float = LEN_TOL,
               dir_tol_deg: float = DIR_TOL_DEG, rot_max_deg: float = ROT_MAX_DEG) -> dict:
    """C: (N, 3) camera centres in capture order (one connected model). R: optional (N, 3, 3) camera rotations; a
    jump that also turns the camera by more than rot_max_deg is not a pure shift and is left unexplained.
    Returns {"found": bool, "shift": v (3,) or None, "level": (N,) int, "moved": indices with level != reference,
    "fixed": (N, 3) centres after moving back, "jumps": [{"step": i, "sign": +1/-1/0, "length": .}],
    "unexplained": steps of jumps that are not +-v, "residual_jumps": steps still a jump after the fix, "reason"}.
    found is True only when both signs occur (the block is entered and left, or the levels otherwise return) and no
    jump stays after the fix."""
    C = np.asarray(C, float)
    n = len(C)
    out = {"found": False, "shift": None, "level": np.zeros(n, int), "moved": np.zeros(0, int), "fixed": C.copy(),
           "jumps": [], "unexplained": [], "residual_jumps": [], "reason": ""}
    if n < 6:
        out["reason"] = "too few images"
        return out
    D = np.diff(C, axis=0)
    L = np.linalg.norm(D, axis=1)
    med = float(np.median(L))
    if med <= 0:
        out["reason"] = "cameras do not move"
        return out
    big = L > jump_k * med
    J = np.flatnonzero(big)
    if len(J) < 2:
        out["reason"] = f"{len(J)} jump(s)"
        out["jumps"] = [{"step": int(i), "sign": 0, "length": round(float(L[i]), 4)} for i in J]
        out["unexplained"] = [int(i) for i in J]
        return out
    E = np.array([D[i] - _local_step(D, i, big) for i in J])          # jump minus the walking step
    pure = np.ones(len(J), bool)
    if R is not None:
        R = np.asarray(R, float)
        pure = np.array([_angle_deg(R[i], R[i + 1]) <= rot_max_deg for i in J])
    cos_tol = np.cos(np.radians(dir_tol_deg))

    def same(a, b):
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        return abs(la - lb) <= len_tol * max(la, lb) and float(a @ b) / (la * lb) >= cos_tol

    sign = np.zeros(len(J), int)
    best, best_sup = None, -1
    for k in range(len(J)):                                           # the jump vector most jumps agree with (+ or -)
        if not pure[k]:
            continue
        sup = sum(1 for q in range(len(J)) if pure[q] and (same(E[q], E[k]) or same(E[q], -E[k])))
        if sup > best_sup:
            best, best_sup = k, sup
    if best is None:
        out["reason"] = "no jump keeps the viewing direction"
        out["unexplained"] = [int(i) for i in J]
        return out
    for q in range(len(J)):
        if pure[q]:
            sign[q] = 1 if same(E[q], E[best]) else (-1 if same(E[q], -E[best]) else 0)
    members = sign != 0
    v = np.mean(E[members] * sign[members, None], axis=0)
    out["jumps"] = [{"step": int(i), "sign": int(s), "length": round(float(L[i]), 4)} for i, s in zip(J, sign)]
    out["unexplained"] = [int(i) for i, s in zip(J, sign) if s == 0]
    out["shift"] = v
    if not ((sign > 0).any() and (sign < 0).any()):
        out["reason"] = "jumps all go the same way (a fold or a gap, not a shifted block)"
        return out
    level = np.zeros(n, int)
    for i, s in zip(J, sign):
        level[i + 1:] += s
    vals, cnt = np.unique(level, return_counts=True)
    ref = int(vals[np.argmax(cnt)])
    fixed = C - (level - ref)[:, None] * v
    Lf = np.linalg.norm(np.diff(fixed, axis=0), axis=1)
    resid = [int(i) for i in np.flatnonzero(Lf > jump_k * med)]
    out.update(level=level - ref, moved=np.flatnonzero(level != ref), fixed=fixed, residual_jumps=resid)
    if resid:
        out["reason"] = f"{len(resid)} jump(s) remain after moving the block"
        return out
    out["found"] = True
    out["reason"] = (f"{len(out['moved'])} images moved back by {np.linalg.norm(v):.3g} units "
                     f"({len(J) - len(out['unexplained'])} jumps of one period)")
    return out
