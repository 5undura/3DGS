"""Move a block registered one look-alike stretch off back into place (opt-in, register.period_repair).

In a repeating corridor the mapper can register a run of photos one "period" along the route away (diagnose
find_paired_jumps: a pure translation, the same vector at the block's two ends). This module:
 1 finds the block (find_paired_jumps on the mapper's model; no reject and a block of SHIFT_WARN_BLOCK+ images)
 2 writes the model with the block's camera centres moved back (rotations kept, unsure images left out, no 3D points,
   no frames/rigs: COLMAP rebuilds them)
 3 point_triangulator on a copy of the database (intrinsics fixed)
 4 keeps the result only if it is better in every way the original can be checked:
   registered images kept (all but the unsure ones), more 3D points, reprojection error at most +0.1 px, and the 3D
   points whose track joins images on both sides of the shift (look-alike places merged into one point): 50+ before,
   cut by 5x+
Experiments: experiments/period_shift/RESULTS.md (5 corridor runs: camera centres 1.2-1.8 m -> 2-9 cm from the final
model; the doubled doors/signs of the trained splat disappear).
"""
from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np

from indoorgs.colmap import model as cm
from indoorgs.stages.diagnose import SHIFT_WARN_BLOCK, find_paired_jumps

MAX_REPROJ_UP = 0.1     # px the mean reprojection error may grow (moved-back poses are not refined: +0.04 seen)
MIN_SPAN_CUT = 5.0      # cross-shift points must drop by at least this factor
MIN_SPAN = 50           # ... and there must be at least this many to begin with (5 corridor runs: 3,168-11,390)


def _px(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


def plan(m: cm.Model) -> dict | None:
    """find_paired_jumps on the model; None if there is nothing to repair. Else {pj, level: name -> int}."""
    ims = list(m.images.values())
    names = [im.name for im in ims]
    C = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
    pj = find_paired_jumps(names, C)
    if pj["reject"] or not any(b["n"] >= SHIFT_WARN_BLOCK and b["state"] for b in pj["blocks"]):
        return None
    sh = np.asarray(pj["shift"], float)
    s2 = float(sh @ sh)
    level = {n: int(round(float((C[i] - pj["corrected"][n]) @ sh) / s2)) for i, n in enumerate(names)}
    return {"pj": pj, "level": level}


def spanning_points(m: cm.Model, level: dict[str, int]) -> int:
    """3D points whose track has images on two different levels."""
    nm = {im.id: im.name for im in m.images.values()}
    n = 0
    for p in m.points.values():
        ls = {level.get(nm.get(int(i))) for i in p.track[:, 0]} - {None}
        n += len(ls) > 1
    return n


def init_model(m: cm.Model, pj: dict) -> cm.Model:
    fixed, unsure = pj["corrected"], set(pj["unsure"])
    images = {im.id: cm.Image(im.id, np.asarray(im.q, float), -im.R @ np.asarray(fixed[im.name], float),
                              im.camera_id, im.name)
              for im in m.images.values() if im.name not in unsure}
    return cm.Model(m.cameras, images, {})


def repair(colmap: Callable, db: Path, image_path: Path, model_dir: Path, work: Path,
           log: Callable[[str], None]) -> dict:
    """Returns {"applied": bool, "reason"|..., "output": Path when applied}. Nothing outside work is changed."""
    m = cm.read_model(model_dir)
    pl = plan(m)
    if pl is None:
        return {"applied": False, "reason": "no block one stretch off"}
    pj, level = pl["pj"], pl["level"]
    moved = sum(v != 0 for v in level.values())
    res = {"applied": False, "shift": pj["shift"], "moved": moved, "unsure": len(pj["unsure"]),
           "blocks": [{k: b[k] for k in ("first", "last", "n", "state")} for b in pj["blocks"]]}
    if work.exists():
        shutil.rmtree(work)
    init, out = work / "init", work / "0"
    out.mkdir(parents=True)
    cm.write_model(init_model(m, pj), init)
    dbc = work / "db.db"
    a, b = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True), sqlite3.connect(dbc)
    try:
        a.backup(b)                                  # backup API: includes the -wal part
    finally:
        a.close()                                    # `with` only commits; Windows keeps the file locked until close
        b.close()
    try:
        r = colmap("point_triangulator", "--database_path", dbc, "--image_path", image_path, "--input_path", init,
                   "--output_path", out, "--clear_points", "1", "--refine_intrinsics", "0")
    finally:
        dbc.unlink(missing_ok=True)
    if not r.ok or not (out / "images.bin").exists():
        res["reason"] = f"point_triangulator failed (code {r.code})"
        return res
    m2 = cm.read_model(out)
    before = {"images": len(m.images), "points": m.num_points, "reproj": m.mean_reproj_error(),
              "spanning": spanning_points(m, level)}
    after = {"images": len(m2.images), "points": m2.num_points, "reproj": m2.mean_reproj_error(),
             "spanning": spanning_points(m2, level)}
    res.update(before=before, after=after)
    bad = []
    if after["images"] < before["images"] - len(pj["unsure"]):
        bad.append("images lost")
    if after["points"] <= before["points"]:
        bad.append("fewer 3D points")
    if before["reproj"] is not None and (after["reproj"] is None or after["reproj"] > before["reproj"] + MAX_REPROJ_UP):
        bad.append("reprojection error up")
    if before["spanning"] < MIN_SPAN:
        bad.append("no look-alike points joining the two places")
    elif after["spanning"] * MIN_SPAN_CUT > before["spanning"]:
        bad.append("look-alike points not cut")
    log(f"period repair: {moved} images moved back by {np.linalg.norm(pj['shift']):.2f}, points "
        f"{before['points']:,} -> {after['points']:,}, cross-shift points {before['spanning']:,} -> "
        f"{after['spanning']:,}, reprojection {_px(before['reproj'])} -> {_px(after['reproj'])} px"
        + (f" -> rejected ({', '.join(bad)})" if bad else " -> used"))
    if bad:
        res["reason"] = ", ".join(bad)
        return res
    res.update(applied=True, output=out)
    return res
