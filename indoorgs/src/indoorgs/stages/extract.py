"""1. Extraction (owner A). Video -> frames/*.jpg + frames/done.json

Port of the repo's 1_extract/pick_best.py as a function (same behavior):
keeps only frames that are sharp (>= sharp_ratio x local median) and differ enough (min_diff) from the last kept frame.
If nothing is kept for max_gap seconds, the sharpest frame in that span is forced (prevents gaps).
- Saved with cv2.imencode + tofile (cv2.imwrite fails silently on non-ASCII paths on Windows)
- File names f_<5-digit index>_<6-digit source frame number>.jpg; done.json holds fps, total_frames, count, args
- done.json is written last. frames/ without done.json = interrupted run -> moved to frames_failed_<time> and redone

Frame limit (max_frames > 0, project.yaml extract.max_frames default 1100):
Frames picked by the rules above are "candidates". Pass 1 only measures candidates and inter-frame difference
(motion) and saves nothing -> if candidates exceed max_frames, thin_candidates thins them -> pass 2 saves only the
picked ones (unpicked frames never become files).
Thinning: coordinate u = half time + half cumulative motion -> split u into equal-width bins, keep the sharpest
candidate per bin (forced candidates x0.85). Bin count = largest value with count <= max_frames (binary search).
Turns have high motion, so u grows fast and more frames are kept there.
Then gaps > gap_limit seconds are filled from candidates, and any excess is removed where gaps don't grow (smallest
u spacing first). Same input -> same output
"""
from __future__ import annotations

import math
import os
import re
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .. import schemas
from ..colmap.runner import move_aside
from .base import Stage, StageContext, StageResult, kept_note


@dataclass
class PickArgs:
    min_diff: float = 6.0        # mean brightness difference from the last kept frame (0-255)
    sharp_ratio: float = 0.75    # drop below this x the local (~2 s) median sharpness
    max_gap: float = 1.0         # seconds. If nothing is kept for this long, force the sharpest
    min_gap: int = 3             # frames. Never keep frames closer than this
    abs_floor_pct: float = 0.0   # drop below this percentile of whole-video sharpness (0 = off; reads the video twice)
    sharp_res: int = 960         # long side for sharpness measurement (0 = original)
    jpeg_quality: int = 95
    max_frames: int = 0          # frame limit (0 = no limit = single pass like pick_best)
    thin_time_weight: float = 0.5  # share of time in the thinning coordinate (rest is motion). 1 = evenly by time only
    thin_gap_s: float = 0.0      # allowed gap after thinning (s). 0 = auto max(1.5, 2.5 x duration/max_frames)


SPARSE_GAP_S = 0.7              # kept frames further apart than this (median) -> warning (40 min video at 1100: 2.17 s)
FORCED_PENALTY = 0.85            # thinning: forced (gap-fill) candidates get sharpness x this -> kept only if needed


def thin_candidates(idx, sharp, forced, fps: float, budget: int, cum_motion=None,
                    time_weight: float = 0.5, gap_s: float = 0.0) -> tuple[list[int], dict]:
    """Thin candidate frames (source index idx, sharpness, forced) to <= budget.
    Returns (kept source indices ascending, record dict).
    cum_motion: cumulative motion per source frame index (sum of inter-frame thumbnail diffs). None = time only."""
    import numpy as np
    idx = np.asarray(idx, dtype=np.int64)
    order = np.argsort(idx, kind="stable")
    idx = idx[order]
    sharp = np.asarray(sharp, dtype=float)[order]
    forced = np.asarray(forced, dtype=bool)[order]
    n = len(idx)
    info = {"method": "time_motion_bins", "budget": int(budget), "candidates": int(n),
            "forced_candidates": int(forced.sum()), "applied": False}
    if budget <= 0 or n <= budget:
        info.update(kept=int(n), forced_kept=int(forced.sum()))
        return idx.tolist(), info
    t = idx / float(fps)
    t0, t1 = float(t[0]), float(t[-1])
    T = max(t1 - t0, 1e-9)
    ut = (t - t0) / T
    um = ut
    if cum_motion is not None:
        c = np.asarray(cum_motion, dtype=float)[idx]
        if c[-1] - c[0] > 1e-9:
            um = (c - c[0]) / (c[-1] - c[0])
    w = float(min(max(time_weight, 0.0), 1.0))
    u = w * ut + (1 - w) * um
    score = sharp * np.where(forced, FORCED_PENALTY, 1.0)
    rank = np.empty(n, dtype=np.int64)
    rank[np.lexsort((idx, -score))] = np.arange(n)       # 0 = sharpest (ties: earlier frame)

    def pick(nb: int) -> np.ndarray:
        b = np.minimum((u * nb).astype(np.int64), nb - 1)
        o = np.lexsort((rank, b))                         # by bin, sharpest first within a bin
        first = np.ones(n, dtype=bool)
        first[1:] = b[o][1:] != b[o][:-1]
        return np.sort(o[first])

    lo, hi = int(budget), int(budget) * 64
    while lo < hi:                                        # largest bin count with count <= budget
        mid = (lo + hi + 1) // 2
        if len(pick(mid)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    ch = pick(lo).tolist()
    lim = gap_s if gap_s > 0 else max(1.5, 2.5 * T / budget)

    # Fill gaps: if the span between picks (start/end: up to first/last candidate time) exceeds lim s, add one
    # candidate in it (middle half first, sharpest)
    filled = 0
    while True:
        bounds = [None] + ch + [None]
        add = None
        for k in range(len(bounds) - 1):
            a, b = bounds[k], bounds[k + 1]
            ta = t0 if a is None else t[a]
            tb = t1 if b is None else t[b]
            if tb - ta <= lim + 1e-9:
                continue
            lo_i = 0 if a is None else a + 1
            hi_i = n if b is None else b
            if lo_i >= hi_i:
                continue                                  # gap with no candidates at all
            inside = np.arange(lo_i, hi_i)
            g = tb - ta
            mid = inside[(t[inside] >= ta + g / 4) & (t[inside] <= tb - g / 4)]
            pool = mid if len(mid) else inside
            add = int(pool[np.argmin(rank[pool])])
            break
        if add is None:
            break
        ch = sorted(ch + [add])
        filled += 1

    # Remove excess: among picks whose removal keeps gaps <= lim, the one with the smallest u spacing (before+after)
    # (ties: less sharp)
    removed = 0
    while len(ch) > budget:
        best, best_key = None, None
        for j in range(len(ch)):
            ta = t0 if j == 0 else t[ch[j - 1]]
            tb = t1 if j == len(ch) - 1 else t[ch[j + 1]]
            if tb - ta > lim + 1e-9:
                continue
            ua = 0.0 if j == 0 else u[ch[j - 1]]
            ub = 1.0 if j == len(ch) - 1 else u[ch[j + 1]]
            key = (ub - ua, -rank[ch[j]])
            if best_key is None or key < best_key:
                best, best_key = j, key
        if best is None:
            break
        ch.pop(best)
        removed += 1

    tt = [t0] + [float(t[i]) for i in ch] + [t1]
    info.update(applied=True, kept=len(ch), forced_kept=int(forced[ch].sum()), bins=int(lo),
                time_weight=w, gap_limit_s=round(float(lim), 3),
                max_gap_s=round(max(b - a for a, b in zip(tt, tt[1:])), 3),
                cand_max_gap_s=round(float(np.diff(t).max()) if n > 1 else 0.0, 3),
                filled=filled, removed=removed, over_budget=len(ch) > budget,
                motion=cum_motion is not None)
    return idx[ch].tolist(), info


def _sharpness(frame, sharp_res: int):
    """(Laplacian variance, 960px gray image). Same as pick_best.sharpness."""
    import cv2
    h, w = frame.shape[:2]
    s = 960.0 / max(h, w)
    gray = cv2.cvtColor(cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    if sharp_res == 960:
        return cv2.Laplacian(gray, cv2.CV_64F).var(), gray
    if sharp_res <= 0 or sharp_res >= max(h, w):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        r = sharp_res / max(h, w)
        g = cv2.cvtColor(cv2.resize(frame, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(g, cv2.CV_64F).var(), gray


def _open(video: str):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    return cap


def _floor(video: str, pct: float, sharp_res: int) -> float:
    import numpy as np
    cap = _open(video)
    vals = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vals.append(_sharpness(frame, sharp_res)[0])
    cap.release()
    if not vals:
        raise RuntimeError(f"no frames: {video}")
    return float(np.percentile(np.array(vals), pct))


MAX_FPS = 1000.0


def check_fps(fps, video="") -> float:
    """Frame rate from the video header; refuse values no real video has (frame times would be wrong)."""
    try:
        f = float(fps)
    except (TypeError, ValueError):
        f = float("nan")
    if not math.isfinite(f) or f <= 0 or f > MAX_FPS:
        raise ValueError(f"the video reports a frame rate of {fps!r} fps{f' ({video})' if video else ''}, which "
                         "cannot be right: frame times would be wrong. Re-save the video as constant frame rate "
                         "(e.g. ffmpeg -i in.mp4 -fps_mode cfr -c:a copy out.mp4) and point the section at it")
    return f


def _pos_s(cap, idx: int, fps: float) -> float:
    """Presentation time (s) of the frame just read (CAP_PROP_POS_MSEC); index / fps when the backend gives none."""
    import cv2
    try:
        ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
    except (TypeError, ValueError):
        ms = float("nan")
    if not math.isfinite(ms) or ms < 0 or (idx > 0 and ms == 0):
        return idx / fps
    return ms / 1000.0


def _monotonic(ts: list[float]) -> list[float]:
    """Frame times never go back (a stray backend timestamp would reorder the route)."""
    out, last = [], -1.0
    for t in ts:
        last = max(t, last)
        out.append(round(last, 4))
    return out


def kept_times(names: list[str], times: list[float]) -> dict:
    """done.json "times_s" {frame name: seconds} from the per-source-frame times of _scan."""
    out = {}
    for n in names:
        try:
            i = int(n.rsplit("_", 1)[1].split(".")[0])
        except (IndexError, ValueError):
            continue
        if 0 <= i < len(times):
            out[n] = times[i]
    return out


def truncated_note(total: int, header: int) -> str | None:
    """Frames read well below the video header's count: the file is likely cut short (copy stopped, broken
    recording) and only its start was extracted."""
    if header > 0 and total < 0.95 * header:
        return (f"warning: read only {total} of {header} frames in the video header ({total / header:.0%}); the file "
                "may be truncated or damaged, so only part of the walk was extracted. Check the video, then "
                "--rerun extract")
    return None


def min_diff_note(a) -> str:
    """Under 800 frames: suggest a lower extract.min_diff than the one in use (review 12-17: always said 'e.g. 4',
    which is the default)."""
    lower = max(1, int(a.min_diff) // 2)
    return (f"note: under 800 frames. If registration breaks, lower extract.min_diff (now {a.min_diff}, e.g. {lower})"
            if lower < a.min_diff else "note: under 800 frames")


def _scan(video: str, a: PickArgs, log: Callable[[str], None], on_keep) -> dict:
    """Read the video once with the pick_best rules. Calls on_keep(frame, index, forced) for each kept frame.
    Returns: fps, total (frames read), header (frame count from video info), forced,
    motion (inter-frame thumbnail diff per index)."""
    import cv2
    import numpy as np
    cap = _open(video)
    try:
        fps = check_fps(cap.get(cv2.CAP_PROP_FPS), video)
    except ValueError:
        cap.release()
        raise
    header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_gap = max(1, int(round(a.max_gap * fps)))
    hist: deque = deque(maxlen=max(1, int(2 * fps)))
    floor = _floor(video, a.abs_floor_pct, a.sharp_res) if a.abs_floor_pct > 0 else None

    last_thumb, last_keep, prev_thumb = None, -10 ** 9, None
    cand = None   # (sharpness, index, frame, thumbnail): sharpest since the last kept frame
    idx = kept = forced = 0
    motion: list[float] = []
    times: list[float] = []     # presentation time (s) of each frame read: variable frame rate safe (phones)
    t0 = time.time()
    from ..colmap.runner import check_cancel
    while True:
        if idx % 32 == 0:
            try:
                check_cancel()
            except BaseException:
                cap.release()
                raise
        ok, frame = cap.read()
        if not ok:
            break
        times.append(_pos_s(cap, idx, fps))
        sharp, gray = _sharpness(frame, a.sharp_res)
        hist.append(sharp)
        thumb = cv2.resize(gray, (160, int(160 * gray.shape[0] / gray.shape[1])),
                           interpolation=cv2.INTER_AREA).astype(np.int16)
        motion.append(0.0 if prev_thumb is None else float(np.abs(thumb - prev_thumb).mean()))
        prev_thumb = thumb
        if cand is None or sharp > cand[0]:
            cand = (sharp, idx, frame, thumb)
        med = statistics.median(hist)
        sharp_ok = sharp >= a.sharp_ratio * med
        far_enough = idx - last_keep >= a.min_gap
        diff = 255.0 if last_thumb is None else float(np.abs(thumb - last_thumb).mean())
        above = floor is None or sharp >= floor
        if sharp_ok and far_enough and diff >= a.min_diff and above:
            on_keep(frame, idx, False, sharp)
            kept += 1
            last_thumb, last_keep, cand = thumb, idx, None
        elif idx - last_keep >= max_gap and cand is not None and (floor is None or cand[0] >= floor):
            on_keep(cand[2], cand[1], True, cand[0])
            kept += 1
            forced += 1
            last_thumb, last_keep, cand = cand[3], cand[1], None
        idx += 1
        if idx % 3000 == 0:
            log(f"  {idx}/{header} frames, {kept} kept (forced {forced}), {idx / (time.time() - t0):.1f} f/s")
    cap.release()
    if idx == 0:
        raise RuntimeError(f"no frames read: {video}")
    note = truncated_note(idx, header)
    if note:
        log(note)
    return {"fps": fps, "total": idx, "header": header, "kept": kept, "forced": forced,
            "motion": motion, "times": _monotonic(times), "seconds": time.time() - t0}


def _writer(out_dir: Path, a: PickArgs):
    import cv2
    state = {"n": 0, "names": []}

    def save(frame, i):
        state["n"] += 1
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
        if not ok:
            raise RuntimeError(f"JPEG encoding failed (frame {i})")
        name = f"f_{state['n']:05d}_{i:06d}.jpg"
        buf.tofile(str(out_dir / name))
        state["names"].append(name)
    return save, state


def _save_selected(video: str, out_dir: Path, a: PickArgs, keep: list[int], log: Callable[[str], None],
                   names: list | None = None) -> int:
    """Pass 2: save only frames whose source index is in keep (grab the rest). names: filled with the saved names."""
    want = set(keep)
    last = max(keep)
    save, st = _writer(out_dir, a)
    cap = _open(video)
    idx = 0
    t0 = time.time()
    from ..colmap.runner import check_cancel
    while idx <= last:
        if idx % 32 == 0:
            try:
                check_cancel()
            except BaseException:
                cap.release()
                raise
        if idx in want:
            ok, frame = cap.read()
            if not ok:
                break
            save(frame, idx)
        elif not cap.grab():
            break
        idx += 1
        if idx % 3000 == 0:
            log(f"  saved {idx}/{last + 1} frames, {st['n']} kept, {idx / (time.time() - t0):.1f} f/s")
    cap.release()
    if st["n"] != len(want):
        raise RuntimeError(f"pass 2: not enough frames ({st['n']}/{len(want)}, ended at frame {idx})")
    if names is not None:
        names.extend(st["names"])
    return st["n"]


VFR_DRIFT_FRAMES = 2.0           # timestamps drift from index / fps by more than this many frames -> "vfr" true


def _time_fields(r: dict, names: list[str]) -> dict:
    """done.json "times_s" (frame name -> seconds from the video timestamps), "duration_s" and "vfr"."""
    ts = r.get("times") or []
    if not ts:
        return {}
    fps = float(r["fps"])
    drift = max(abs(t - i / fps) for i, t in enumerate(ts)) * fps
    vfr = drift > VFR_DRIFT_FRAMES
    last = ts[-1] - ts[-2] if len(ts) > 1 and ts[-1] > ts[-2] else 1.0 / fps     # the last frame's own length
    return {"times_s": kept_times(names, ts), "duration_s": round(ts[-1] + last, 4), "vfr": bool(vfr)}


def _vfr_note(r: dict, log) -> None:
    if _time_fields(r, []).get("vfr"):
        log("note: variable frame rate video: frame times come from the video timestamps (done.json times_s)")


def pick_frames(video: str, out_dir: Path, a: PickArgs,
                log: Callable[[str], None] = lambda m: None) -> dict:
    """Pick usable frames from the video and save to out_dir. Returns the done.json content (dict).
    With a.max_frames > 0, reads twice (pass 1: candidates and motion only, pass 2: save the thinned picks)."""
    import numpy as np
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    if a.max_frames <= 0:
        save, wst = _writer(out_dir, a)
        r = _scan(video, a, log, lambda fr, i, f, s: save(fr, i))
        _vfr_note(r, log)
        log(f"{video}: {r['fps']:.3f} fps, {r['total']} frames")
        log(f"done: {r['kept']} frames (forced to fill gaps {r['forced']}), {time.time() - t_start:.0f}s")
        if r["kept"] > 3000:
            log("warning: over 3000 frames -> slow registration. Set extract.max_frames (e.g. 1100)")
        elif r["kept"] < 800:
            log(min_diff_note(a))
        return {"version": schemas.VERSION, "video": str(video), "fps": r["fps"], "total_frames": r["total"], "header_frames": r["header"],
                "count": r["kept"], "forced": r["forced"], **_time_fields(r, wst["names"]), "args": asdict(a)}

    cands: list[tuple[int, float, bool]] = []
    r = _scan(video, a, log, lambda fr, i, f, s: cands.append((i, float(s), bool(f))))
    fps = r["fps"]
    _vfr_note(r, log)
    log(f"{video}: {fps:.3f} fps, {r['total']} frames. {len(cands)} candidates (forced {r['forced']}), "
        f"pass 1 {r['seconds']:.0f}s")
    if not cands:
        return {"version": schemas.VERSION, "video": str(video), "fps": fps, "total_frames": r["total"], "header_frames": r["header"],
                "count": 0, "forced": 0, "args": asdict(a)}
    cum = np.concatenate([[0.0], np.cumsum(r["motion"][1:])]) if r["motion"] else None
    keep, info = thin_candidates([c[0] for c in cands], [c[1] for c in cands], [c[2] for c in cands], fps,
                                 a.max_frames, cum, a.thin_time_weight, a.thin_gap_s)
    if info["applied"]:
        log(f"{len(cands)} candidates > max {a.max_frames}, thinned to {len(keep)} "
            f"(registration time). Sharpest first, denser in turns, longest gap {info['max_gap_s']:.1f}s"
            + (" (candidates themselves have a longer gap)" if info["max_gap_s"] > info["gap_limit_s"] else ""))
        if info["over_budget"]:
            log(f"note: {len(keep) - a.max_frames} over the limit to keep gaps <= {info['gap_limit_s']:.1f}s")
        gaps = np.diff(np.sort(np.asarray(keep, float))) / fps if len(keep) > 2 else np.zeros(0)
        if len(gaps) and float(np.median(gaps)) > SPARSE_GAP_S:
            log(f"warning: frames are sparse after the limit (median {float(np.median(gaps)):.2f} s apart, over "
                f"{SPARSE_GAP_S} s): registration may break on white walls. Split the video into sections or raise "
                "extract.max_frames")
    else:
        log(f"{len(cands)} candidates <= max {a.max_frames}, all kept")
    saved: list[str] = []
    n = _save_selected(video, out_dir, a, keep, log, saved)
    forced_kept = info["forced_kept"]
    log(f"done: {n} frames (forced to fill gaps {forced_kept}), {time.time() - t_start:.0f}s")
    if n < 800:
        log(min_diff_note(a))
    thin = dict(info)
    thin["read_seconds"] = round(r["seconds"], 1)
    return {"version": schemas.VERSION, "video": str(video), "fps": fps, "total_frames": r["total"], "header_frames": r["header"],
            "count": n, "forced": forced_kept, "candidates": len(cands), "forced_candidates": r["forced"],
            "thin": thin, **_time_fields(r, saved), "args": asdict(a)}


PHOTO_EXT = (".jpg", ".jpeg", ".png")


def natural_key(name: str) -> list:
    """Sort key: digit runs compare as numbers, the rest case-insensitively (IMG_2 < IMG_10). Ties fall back to the
    plain lower-case name, so the order is total."""
    parts = re.split(r"(\d+)", name.lower())
    return [int(t) if k % 2 else t for k, t in enumerate(parts)] + [name.lower(), name]


def list_photos(folder: Path) -> list[Path]:
    """Photos in a folder (not recursive), in natural file name order (IMG_2 before IMG_10; capture order on cameras
    and phones). EXIF capture time is not used. Folders extracted before this used plain name order; their frames
    and done.json "names" keep that order until extract is rerun."""
    return sorted((f for f in folder.iterdir()
                   if not f.name.startswith(".") and f.suffix.lower() in PHOTO_EXT and f.is_file()),
                  key=lambda f: natural_key(f.name))


SKIPPED_EXT = {".heic": "HEIC", ".heif": "HEIC", ".avif": "AVIF", ".dng": "RAW", ".cr2": "RAW", ".cr3": "RAW",
               ".nef": "RAW", ".arw": "RAW", ".orf": "RAW", ".rw2": "RAW", ".raf": "RAW", ".tif": "TIFF",
               ".tiff": "TIFF", ".webp": "WEBP", ".bmp": "BMP"}


def unused_photos(folder: Path, exclude=()) -> list[str]:
    """Why some photos in a photo folder will not be used (review: an iPhone folder with a few JPGs and many .HEIC
    files silently lost most photos): other formats next to the JPG/PNGs, and photos in sub-folders. A RAW/HEIC
    with a JPG/PNG of the same name (camera RAW+JPG) is not counted; hidden files (macOS ._*) are ignored;
    sub-folders in `exclude` (other sections' photo folders) are not reported."""
    out = []
    try:
        entries = [e for e in folder.iterdir() if not e.name.startswith(".")]
    except OSError:
        return out

    def is_file(e):
        try:
            return e.is_file()
        except OSError:
            return False

    def is_dir(e):
        try:
            return e.is_dir()
        except OSError:
            return False
    stems = {e.stem.lower() for e in entries if e.suffix.lower() in PHOTO_EXT}
    kinds: dict[str, int] = {}
    for f in entries:
        k = SKIPPED_EXT.get(f.suffix.lower())
        if k and f.stem.lower() not in stems and is_file(f):
            kinds[k] = kinds.get(k, 0) + 1
    if kinds:
        what = ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))
        hint = " (iPhone: Settings > Camera > Formats > Most Compatible)" if "HEIC" in kinds else ""
        out.append(f"{what} file(s) in {folder.name} are not used (only JPG/PNG are read): export or convert them "
                   f"to JPG{hint}")
    skip = set()
    for x in exclude or ():
        try:
            skip.add(os.path.normcase(str(Path(x).resolve())))
        except OSError:
            pass
    subs = []
    for d in entries:
        if not is_dir(d):
            continue
        try:
            if os.path.normcase(str(d.resolve())) in skip:
                continue
            if any(not f.name.startswith(".") and f.suffix.lower() in PHOTO_EXT for f in d.iterdir()):
                subs.append(d.name)
        except OSError:
            continue
    if subs:
        out.append(f"photos in sub-folders are not used ({', '.join(sorted(subs)[:3])}"
                   f"{', ...' if len(subs) > 3 else ''}): give each sub-folder as its own --images section")
    return out


def camera_groups(files: list[Path]) -> dict:
    """{"key": {file: exif.camera_key | None}, "groups": [(key, count), ...] largest first, no-EXIF left out,
    "focal35": {key: median 35 mm-equivalent focal length or None}}."""
    from .. import exif
    info = {f: exif.camera_info(f) for f in files}
    key = {f: exif.camera_key(i) for f, i in info.items()}
    cnt: dict = {}
    f35: dict = {}
    for f, k in key.items():
        if k is not None:
            cnt[k] = cnt.get(k, 0) + 1
            if info[f].get("focal35"):
                f35.setdefault(k, []).append(float(info[f]["focal35"]))
    return {"key": key, "groups": sorted(cnt.items(), key=lambda kv: (-kv[1], str(kv[0]))),
            "focal35": {k: (sorted(v)[len(v) // 2] if (v := f35.get(k)) else None) for k in cnt}}


def _key_label(k: tuple) -> str:
    eq = f" ({k[2]} mm equiv.)" if len(k) > 2 else ""
    return f"{k[0]} {k[1] if k[1] is not None else '?'} mm{eq}"


def pick_photos(folder: Path, out: Path, max_frames: int, log: Callable[[str], None] = print,
                jpeg_quality: int = 95, mixed_cameras: str = "largest", other_sections=()) -> dict:
    """Photo folder -> frames/f_<5-digit>_<6-digit photo index>.jpg like pick_frames, done.json dict (fps 1: one photo
    = one "second", so time-based code sees capture order). JPEGs that are upright as stored are copied byte for byte
    (EXIF focal length stays for COLMAP); others are decoded with their EXIF orientation applied (cv2) and re-saved,
    so every saved frame is upright; photos whose size differs from the most common size are left out (COLMAP
    gets one camera per section). Photos whose EXIF camera model / focal length differ (phone 0.5x + 1x, two phones) are
left out too except the largest group (mixed_cameras "largest"; "all" = keep them; photos with no EXIF are kept).
When more than one group is kept, done.json "camera_of" {frame name: group index into "cameras"} lets register give
each group its own COLMAP camera (colmap/database.split_cameras). Thinned evenly by order to max_frames (0 = all)."""
    import cv2
    import numpy as np
    files = list_photos(folder)
    unused = unused_photos(folder, exclude=other_sections)
    if not files:
        raise ValueError(f"no .jpg/.jpeg/.png photos in {folder}" + (f" ({'; '.join(unused)})" if unused else ""))
    for m in unused:
        log(f"warning: {m}")
    sizes = {}
    for f in files:
        im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        sizes[f] = None if im is None else im.shape[:2]
    bad = [f.name for f, s in sizes.items() if s is None]
    shapes = [s for s in sizes.values() if s is not None]
    if not shapes:
        raise ValueError(f"none of the {len(files)} photos could be read")
    main = max(set(shapes), key=shapes.count)
    turned = (main[1], main[0])               # the same camera held the other way (portrait vs landscape)
    keep = [f for f in files if sizes[f] in (main, turned)]
    orient = {f: int(sizes[f] != main) for f in keep}
    other = len(files) - len(keep) - len(bad)
    if bad:
        log(f"warning: photos not readable, left out: {len(bad)} (e.g. {bad[0]})")
    if other:
        log(f"warning: photos with another size than {main[1]}x{main[0]} (either way up) left out: {other} "
            "(put them in their own section)")
    cams = camera_groups(keep)
    cam_out = 0
    if len(cams["groups"]) > 1:
        desc = ", ".join(f"{_key_label(k)}: {n}" for k, n in cams["groups"])
        n_keyed = sum(n for _, n in cams["groups"])
        if mixed_cameras == "largest" and cams["groups"][0][1] * 2 < n_keyed:
            log(f"warning: photos from {len(cams['groups'])} cameras/focal lengths ({desc}), none with half the photos "
                "(zoom lens?); all kept, one COLMAP camera per focal length. Registration is steadier with a fixed zoom")
        elif mixed_cameras == "largest":
            big = cams["groups"][0][0]
            before = len(keep)
            keep = [f for f in keep if cams["key"][f] in (None, big)]
            cam_out = before - len(keep)
            log(f"warning: photos from {len(cams['groups'])} cameras/lenses ({desc}); kept the largest group, "
                f"left out {cam_out}. COLMAP uses one camera per section: put each camera/lens in its own section "
                "(or extract.mixed_cameras: all to keep them)")
        else:
            log(f"photos from {len(cams['groups'])} cameras/lenses ({desc}); all kept, one COLMAP camera per group "
                "(extract.mixed_cameras: all)")
    idx = list(range(len(keep)))
    if max_frames and len(keep) > max_frames:
        idx = sorted({int(round(v)) for v in np.linspace(0, len(keep) - 1, max_frames)})
        log(f"{len(keep)} photos > extract.max_photos {max_frames}: kept {len(idx)} evenly by name order")
    out.mkdir(parents=True, exist_ok=True)
    copied = 0
    for k, i in enumerate(idx, 1):
        raw = np.fromfile(str(keep[i]), np.uint8)
        im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        dst = out / f"f_{k:05d}_{i:06d}.jpg"
        if keep[i].suffix.lower() in (".jpg", ".jpeg"):
            as_stored = cv2.imdecode(raw, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if as_stored is not None and as_stored.shape == im.shape and np.array_equal(as_stored, im):
                raw.tofile(str(dst))          # upright already: keep the file as is (EXIF focal length for COLMAP)
                copied += 1
                continue
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            raise ValueError(f"could not write {keep[i].name}")
        buf.tofile(str(dst))
    log(f"done: {len(idx)} photos from {folder} ({copied} JPEGs copied as they are, {len(idx) - copied} re-saved)")
    gi = {k: g for g, (k, _) in enumerate(cams["groups"])}
    kept_g = [gi.get(cams["key"][keep[i]], 0) for i in idx]          # no EXIF -> the largest group
    cameras = [[k[0], k[1], n] for k, n in cams["groups"]]
    focal35 = [cams["focal35"].get(k) for k, _ in cams["groups"]]
    n_turned = sum(orient[keep[i]] for i in idx)
    if n_turned:
        # held the other way: its own COLMAP camera (width and height swapped), so each (camera, way up) is a group
        pairs = [(g, orient[keep[i]]) for i, g in zip(idx, kept_g)]
        order = sorted(set(pairs), key=lambda q: (-pairs.count(q), q))
        fin = {q: j for j, q in enumerate(order)}
        cams_all = cameras or [[None, None, 0]]
        cameras = [[*cams_all[g][:2], pairs.count((g, o)), "turned" if o else "main"] for g, o in order]
        focal35 = [focal35[g] if g < len(focal35) else None for g, _ in order]
        kept_g = [fin[q] for q in pairs]
        log(f"{n_turned} photos held the other way ({main[0]}x{main[1]}): kept, with their own COLMAP camera")
    camera_of = ({f"f_{k:05d}_{i:06d}.jpg": g for k, (i, g) in enumerate(zip(idx, kept_g), 1)}
                 if len(set(kept_g)) > 1 else None)
    return {"version": 1, "source": "images", "folder": str(folder), "fps": 1.0, "total_frames": len(keep),
            "count": len(idx), "size": [int(main[1]), int(main[0])], "turned": n_turned,
            "left_out": {"unreadable": len(bad), "other_size": other, "other_camera": cam_out},
            "cameras": cameras,
            "camera_focal35": focal35,
            **({"camera_of": camera_of} if camera_of else {}),
            "names": [keep[i].name for i in idx], "order": "natural", "args": {"max_frames": max_frames}}


def disk_full(ex: BaseException) -> bool:
    """No space left on the drive (ENOSPC; Windows ERROR_DISK_FULL / ERROR_HANDLE_DISK_FULL)."""
    import errno
    while ex is not None:
        if isinstance(ex, OSError) and (ex.errno == errno.ENOSPC or getattr(ex, "winerror", None) in (39, 112)):
            return True
        if "no space left on device" in str(ex).lower():
            return True
        ex = ex.__cause__ or ex.__context__
    return False


def _disk_full_result(frames: Path, ex: BaseException) -> StageResult:
    """Disk full while writing frames: delete this failed run's partial frames (moving them aside, as for other
    failures, would fill the drive further on every retry) and say so."""
    import shutil
    shutil.rmtree(frames, ignore_errors=True)
    try:
        free = shutil.disk_usage(frames.parent).free / 1e9
        where = f" ({free:.1f} GB free on the drive of {frames.parent})"
    except OSError:
        where = ""
    return StageResult(False, f"the drive is full{where}: {ex}. The partial frames of this run were deleted. Free "
                              "some space (old frames_failed_* / frames_prev_* folders you no longer need), or lower "
                              "extract.max_frames, then run extract again")


def _write_done(path: Path, done: dict, frames: Path) -> StageResult | None:
    """Write frames/done.json; a failure is a clean StageResult (next run redoes the frames) instead of a crash."""
    try:
        schemas.write_json(path, done)
    except OSError as ex:
        if disk_full(ex):
            return _disk_full_result(frames, ex)
        return StageResult(False, f"could not write {path}: {ex}. Run extract again")
    return None


class Extract(Stage):
    name = "extract"

    def applies(self, ctx: StageContext) -> bool:
        # Section importing an old registration (sections[].import_model): images come from that folder,
        # nothing extracted from video
        return not getattr(ctx.section, "import_model", None)

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.frames_done]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.frames]

    def stale_settings(self, ctx: StageContext) -> str | None:
        """The section's video / photo folder is not the one the frames came from (review 12-17), or the frame pick
        settings (extract.min_diff, sharp_ratio) changed since (min_diff_note tells the user to change min_diff)."""
        try:
            d = schemas.read_json(ctx.paths.frames_done) or {}
        except Exception:  # noqa: BLE001
            return None
        src = self._stale_source(ctx, d)
        if src or getattr(ctx.section, "images", None):
            return src
        a = d.get("args")
        if not isinstance(a, dict):
            return None
        e = ctx.project.cfg.extract
        diff = []
        for k in ("min_diff", "sharp_ratio"):
            try:
                if k in a and abs(float(a[k]) - float(getattr(e, k))) > 1e-9:
                    diff.append(f"extract.{k}")
            except (TypeError, ValueError):
                pass
        return ", ".join(diff) or None

    def _stale_source(self, ctx: StageContext, d: dict) -> str | None:
        photos = getattr(ctx.section, "images", None)
        key, now = ("folder", photos) if photos else ("video", ctx.section.video)
        had = d.get(key)
        if not had and (d.get("source") == "images") == bool(photos):
            return None

        def norm(x) -> str:
            return os.path.normcase(str(Path(x).resolve())) if x else ""
        if not had or norm(had) != norm(now):
            # a moved or copied project folder (other drive, other PC) names the same input by a new path: only a
            # different name, or an old path that still holds another input, counts (review 12-17)
            if had and Path(had).name == Path(now).name and not Path(had).exists():
                return None
            if not photos and d.get("video_size") is not None:
                try:
                    st = Path(now).stat()
                    if st.st_size == d["video_size"] and int(st.st_mtime) == d.get("video_mtime"):
                        return None            # renamed or moved, same file
                except (OSError, TypeError):
                    pass
            return (f"sections[].{'images' if photos else 'video'} is another {'folder' if photos else 'file'} than "
                    f"the frames came from ({had or d.get('source', '?')}); redo only if the footage changed")
        return None

    def is_done(self, ctx: StageContext) -> bool:
        done = super().is_done(ctx)
        if done and not ctx.rerun:     # done but above current max_frames: notice only (no auto re-extract)
            try:
                d = schemas.read_json(ctx.paths.frames_done)
                mf = ctx.project.cfg.extract.max_frames
                if mf > 0 and int(d.get("count", 0)) > mf and int((d.get("args") or {}).get("max_frames", 0)) != mf:
                    ctx.log(f"note: already extracted {d['count']} frames > extract.max_frames {mf}. "
                            f"To reduce: --rerun extract (previous frames kept as frames_prev_<time>)")
            except Exception:  # noqa: BLE001
                pass
        return done

    def run(self, ctx: StageContext) -> StageResult:
        photos = getattr(ctx.section, "images", None)
        if photos:
            return self._run_photos(ctx, Path(photos))
        video = ctx.section.video
        if not Path(video).exists():
            return StageResult(False, f"video not found: {video}")
        frames = ctx.paths.frames
        if frames.exists() and any(frames.iterdir()):
            old = move_aside(frames)
            ctx.log(f"unfinished frames -> moved to {old.name}, retrying")
        from ..videoprobe import hdr_note
        hdr = hdr_note(video)
        if hdr:
            ctx.log(hdr)
        e = ctx.project.cfg.extract
        args = PickArgs(min_diff=e.min_diff, sharp_ratio=e.sharp_ratio, max_frames=e.max_frames)
        try:
            done = pick_frames(video, frames, args, ctx.log)
        except Exception as ex:  # noqa: BLE001
            if disk_full(ex):
                return _disk_full_result(frames, ex)
            old = move_aside(frames)
            return StageResult(False, f"could not read frames from the video: {ex}{kept_note(old)}")
        if done["count"] == 0:
            old = move_aside(frames)
            return StageResult(False, f"0 frames kept{kept_note(old)}")
        try:                           # same file renamed / moved later is still the same input (stale_settings)
            st = Path(video).stat()
            done["video_size"], done["video_mtime"] = st.st_size, int(st.st_mtime)
        except OSError:
            pass
        note = truncated_note(int(done.get("total_frames") or 0), int(done.get("header_frames") or 0))
        if note:
            done["truncated"] = note
        if hdr:
            done["hdr"] = hdr
        bad = _write_done(ctx.paths.frames_done, done, frames)
        if bad:
            return bad
        return StageResult(True, f"{done['count']} kept / {done['total_frames']} frames ({done['fps']:.3f} fps)"
                                 + (f". {note}" if note else ""), [ctx.paths.frames_done])

    def _run_photos(self, ctx: StageContext, folder: Path) -> StageResult:
        if not folder.is_dir():
            return StageResult(False, f"photo folder not found: {folder}")
        frames = ctx.paths.frames
        # only the photo folder being the frames folder or inside it is a problem (this stage replaces frames); a
        # project inside the photo folder is fine (photos are listed without subfolders)
        rf, rp = frames.resolve(), folder.resolve()
        if rp == rf or rp.is_relative_to(rf):
            return StageResult(False, f"photo folder {folder} is (inside) the work folder {frames}, which this stage "
                                      "replaces; put the photos elsewhere and point sections[].images there")
        if frames.exists() and any(frames.iterdir()):
            old = move_aside(frames)
            ctx.log(f"unfinished frames -> moved to {old.name}, retrying")
        try:
            others = [Path(s.images) for s in ctx.project.cfg.sections
                      if getattr(s, "images", None) and s.name != ctx.section.name]
            done = pick_photos(folder, frames, ctx.project.cfg.extract.max_photos, ctx.log,
                               mixed_cameras=ctx.project.cfg.extract.mixed_cameras, other_sections=others)
        except Exception as ex:  # noqa: BLE001
            if disk_full(ex):
                return _disk_full_result(frames, ex)
            old = move_aside(frames) if frames.exists() else None
            return StageResult(False, f"could not import the photos: {ex}{kept_note(old)}")
        bad = _write_done(ctx.paths.frames_done, done, frames)
        if bad:
            return bad
        return StageResult(True, f"{done['count']} photos kept / {done['total_frames']}", [ctx.paths.frames_done])
