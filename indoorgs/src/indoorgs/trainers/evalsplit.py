"""Pinned evaluation images (12-04 N5, docs/REVIEW_LINGBOT_FABLE.md 2-1 "most PSNR comparisons are not like-for-like").

Problem: Brush (--eval-split-every N) and LichtFeld (--eval --test-every N) hold out i % N == 0, where i is the index
of registered images sorted by name (verified in source: Brush v0.3.0 crates/brush-dataset/src/formats/colmap.rs =
sorts images.bin by name, then enumerates (images without files still take an index); LichtFeld v0.5.4.3
src/training/trainer.cpp = sorts cameras with image files by name, then i % test_every). If the registered count
changes by one, every later eval image shifts, so PSNR across runs is measured on different images.
Neither trainer has a CLI option for an eval image list (LichtFeld CameraDataset's included_images is not on the CLI).

Fix: pin eval images by source frame number (train.eval_list) and build a separate data folder (data_eval/) so the
trainer's every-N rule picks exactly those images: image names get an index prefix "s00000_" so name order = desired
index, eval images at indices 0, N, 2N ..., training images in between. Images are hard links (else symlinks, else
copies). Poses and 3D points unchanged (only names in images.bin change; points3D.bin copied as is).
- More eval images than slots (not enough eval slots at the end): the rest are dropped from the data
  ("eval_dropped": neither trained nor evaluated).
- Leftover training images: those on later i % N == 0 slots are held out for evaluation ("eval_extra": outside the
  pinned list, excluded from the PSNR mean - Brush. LichtFeld averages metrics.csv so they can't be excluded ->
  n recorded). Usually only a few images either way.

train.eval_list:
  null (default)  as before (every 8th registered image = eval images may differ between runs)
  "auto"       images whose frame index (index in extract file name f_<index5>_<source6>.jpg = number within the
               frames folder) is a multiple of eval_every. If the indices share a stride > 1 (e.g. only odd frames
               kept), every eval_every-th kept frame instead (12-17: room5 had only odd frames, so auto picked none). Runs from the same frames folder evaluate on the same
               images regardless of registered count (only unregistered ones drop out).
               Without an index in the name, the last group of digits in the name is used.
  [name, ...]  list of image names (any extension) or "file.txt" (one name per line, # comments)
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from ..colmap import model as cm
from ..fsutil import rmtree_force

PREFIX_FMT = "s{:05d}_"
MARK = "split.json"
_F_RE = re.compile(r"^(?:([A-Za-z0-9]+)_)?f_(\d+)_(\d+)$")   # leading prefix (joint training c1_ etc.) ignored for the index


def frame_index(name: str) -> int | None:
    """f_<index>_<source>.jpg -> index. Else the last group of digits in the name. None if no digits."""
    stem = Path(name).stem
    m = _F_RE.match(stem)
    if m:
        return int(m.group(2))
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else None


def _frame_key(name: str):
    """(prefix, index) for f_ names, so c1_f_00008 and c2_f_00008 (two captures in one section) are different
    images with the same frame index; (None, index) otherwise."""
    m = _F_RE.match(Path(name).stem)
    return (m.group(1), int(m.group(2))) if m else (None, frame_index(name))


def _stem(name: str) -> str:
    return Path(name).stem


def read_list(spec, base: Path | None = None) -> list[str]:
    if isinstance(spec, str):
        p = Path(spec)
        if not p.is_absolute() and base is not None:
            p = base / p
        lines = p.read_text(encoding="utf-8").splitlines()
        return [ln.split("#", 1)[0].strip() for ln in lines if ln.split("#", 1)[0].strip()]
    return [str(x) for x in spec]


def pick_eval(names: list[str], spec, every: int, base: Path | None = None) -> set[str]:
    """Eval images among registered image names (original names). spec = "auto" | list | file path."""
    if spec == "auto":
        idx = {n: frame_index(n) for n in names}
        keys = [k for n in names if (k := _frame_key(n))[1] is not None]
        if len(set(keys)) < len(keys):       # numbers do not tell images apart (IMG_0001_v2 ...): name order rank
            # (prefix, index) pairs: c1_/c2_ captures sharing frame numbers keep the index rule (12-17 review)
            idx = {n: r for r, n in enumerate(sorted(names))}
        nums = sorted({i for i in idx.values() if i is not None})
        # frames kept at a regular stride (e.g. only odd numbers left after extract thinning): pick every `every`-th
        # kept frame, i % (every * stride) == phase. stride = most common gap, phase = most common i % stride, so a
        # lost image or a stray off-stride frame does not move the picks. Stride 1 keeps the old rule (i % every == 0).
        stride, off = 1, 0
        if len(nums) > 2:
            gaps, cnt = np.unique(np.diff(nums), return_counts=True)
            stride = int(gaps[np.argmax(cnt)])
            if stride > 1:
                ph, pc = np.unique(np.array(nums) % stride, return_counts=True)
                off = int(ph[np.argmax(pc)])
        period = every * stride
        return {n for n, i in idx.items() if i is not None and i % period == off}
    want = {_stem(x) for x in read_list(spec, base)}
    return {n for n in names if _stem(n) in want}


def plan_slots(names: list[str], eval_names: set[str], every: int) -> tuple[list[tuple[str, str]], dict]:
    """Ordered (original name, new name) list + record. Index i in new-name order with i % every == 0 is
    evaluation."""
    ev = sorted(n for n in names if n in eval_names)
    tr = sorted(n for n in names if n not in eval_names)
    order, extra, i = [], [], 0
    ie = it = 0
    while ie < len(ev) or it < len(tr):
        if i % every == 0:
            if ie < len(ev):
                order.append(ev[ie]); ie += 1
            elif it < len(tr):
                order.append(tr[it]); extra.append(tr[it]); it += 1
            else:
                break
        else:
            if it < len(tr):
                order.append(tr[it]); it += 1
            else:
                break                                  # no slots left for remaining eval images
        i += 1
    dropped = ev[ie:]
    pairs = [(n, PREFIX_FMT.format(k) + n) for k, n in enumerate(order)]
    stable = [n for k, n in enumerate(order) if k % every == 0 and n not in set(extra)]
    info = {"every": every, "n_images": len(order), "n_eval": sum(1 for k in range(len(order)) if k % every == 0),
            "eval_stable": stable, "eval_extra": extra, "eval_dropped": dropped}
    return pairs, info


def _link(src: Path, dst: Path) -> str:
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        pass
    try:
        os.symlink(src.resolve(), dst)
        return "symlink"
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)
        return "copy"


def build(data_dir: Path, out_dir: Path, spec, every: int, base: Path | None = None, log=lambda m: None) -> dict:
    """data_dir (images/ + sparse/0) -> out_dir (renamed image links + sparse/0). If out_dir has our marker
    (split.json), it is deleted and rebuilt (links/copies only; source images untouched). Stops if a folder without
    the marker exists. Returns split.json content."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if out_dir.exists():
        if not (out_dir / MARK).exists():
            raise FileExistsError(f"{out_dir} exists but is not an eval split folder (no {MARK}); check manually")
        rmtree_force(out_dir)          # read-only hard links (Windows) would make plain rmtree fail
    m = cm.read_model(data_dir / "sparse" / "0")
    names = [im.name for im in m.images.values()]
    ev = pick_eval(names, spec, every, base)
    if not ev:
        raise ValueError(f"no eval images selected (train.eval_list = {spec!r})")
    pairs, info = plan_slots(names, ev, every)
    ren = dict(pairs)
    out_dir.mkdir(parents=True)
    (out_dir / "images").mkdir()
    src_img = data_dir / "images"
    how = set()
    for old, new in pairs:
        f = src_img / old
        if not f.exists():
            raise FileNotFoundError(f"image not found: {f}")
        (out_dir / "images" / new).parent.mkdir(parents=True, exist_ok=True)
        how.add(_link(f, out_dir / "images" / new))
    keep = {iid: im for iid, im in m.images.items() if im.name in ren}
    if len(keep) != len(m.images):          # eval images dropped for lack of slots: remove from the model too
        m, _ = cm.remove_images(m, {im.name for im in m.images.values() if im.name not in ren})
    for im in m.images.values():
        im.name = ren[im.name]
    cm.write_model(m, out_dir / "sparse" / "0")
    for f in data_dir.iterdir():            # top-level files like init.ply (except images, sparse)
        if f.is_file():
            _link(f, out_dir / f.name)
    rec = {"version": 1, "source": str(data_dir), "spec": spec if isinstance(spec, str) else "list",
           "link": sorted(how), "rename": {new: old for old, new in pairs}, **info}
    (out_dir / MARK).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"pinned eval images ({rec['spec']}): {len(info['eval_stable'])} + {len(info['eval_extra'])} outside list, "
        f"{len(info['eval_dropped'])} dropped (no slot), images {'/'.join(sorted(how))} -> {out_dir.name}")
    return rec


def original_name(split: dict, new_stem: str) -> str | None:
    for new, old in split.get("rename", {}).items():
        if _stem(new) == new_stem:
            return old
    return None
