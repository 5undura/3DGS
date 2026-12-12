"""Held-out images as contiguous trajectory chunks (5th scan, experiments/final_v3/sfmjoint/make_eval_split.py).

Holding out every 8th frame overstates quality: the neighbours of a held-out frame are nearly the same picture.
Per section, take `chunks` contiguous runs of frames (about frac of the section in total): the first centred on the
camera closest to a contact (door / place where sections meet, the hardest part), the rest spread along the
trajectory. Runs stay inside one video (name prefix before f_<n>) and do not touch each other.
"""
from __future__ import annotations

import re

import numpy as np

_VIDEO = re.compile(r"(.*?)f_\d+")


def video_of(name: str) -> str:
    m = _VIDEO.match(name.rsplit("/", 1)[-1])
    return m.group(1) if m else ""


def natural_key(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def pick(rows: list[tuple[str, np.ndarray]], contacts: list[tuple[float, float]], frac: float = 0.1,
         chunks: int = 3, min_len: int = 5) -> tuple[list[str], list[dict]]:
    """rows = [(image name, camera centre xyz)] of one section. Returns (held-out names, chunk records)."""
    if not rows or frac <= 0:
        return [], []
    rows = sorted(rows, key=lambda r: (video_of(r[0]), natural_key(r[0])))
    names = [r[0] for r in rows]
    vids = [video_of(r[0]) for r in rows]
    C = np.array([r[1] for r in rows], float)
    n = len(rows)
    clen = max(min_len, int(round(frac * n / chunks)))
    if clen * chunks > n // 2:
        clen = max(1, n // (2 * chunks))
    if contacts:
        P = np.asarray(contacts, float)
        dd = np.min(np.hypot(C[:, None, 0] - P[None, :, 0], C[:, None, 1] - P[None, :, 1]), axis=1)
    else:
        dd = np.full(n, np.inf)
    taken = np.zeros(n, bool)
    recs: list[dict] = []

    def take(center: int, kind: str) -> bool:
        v = vids[center]
        lo = max(0, center - clen // 2)
        while lo < center and vids[lo] != v:
            lo += 1
        hi = min(n, lo + clen)
        while hi > lo + 1 and vids[hi - 1] != v:
            hi -= 1
        if taken[max(0, lo - clen):min(n, hi + clen)].any():
            return False
        taken[lo:hi] = True
        recs.append({"kind": kind, "first": names[lo], "last": names[hi - 1], "images": int(hi - lo),
                     "contact_dist_min_m": None if not np.isfinite(dd[lo:hi]).any() else round(float(dd[lo:hi].min()), 2)})
        return True

    if np.isfinite(dd).any():
        take(int(np.argmin(dd)), "contact")
    want = chunks - len(recs)
    for q in np.linspace(0, 1, want + 2)[1:-1]:
        c0 = int(q * (n - 1))
        for off in range(n):
            if any(0 <= c < n and take(c, "path") for c in (c0 + off, c0 - off)):
                break
    return [names[i] for i in np.flatnonzero(taken)], recs
