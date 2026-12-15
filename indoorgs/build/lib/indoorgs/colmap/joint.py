"""Join section registrations into one COLMAP model in building coordinates
(12-05 PLAN_FIX_ALL item 1 J1: train corridors 1 and 2 together).

Each section's data (images + sparse/0, PINHOLE) is moved by its merged/layout.json matrix M = [s R | t]
(section -> building) and combined.
  Points: X' = M X.  Poses (cam_from_world R_c, t_c): R' = R_c R^T, t' = s t_c - R' t
  (camera coords scaled by s = same projection).
  Image names become "<prefix>_<original name>" (subfolders kept); camera, image and point ids are renumbered per section.
  Cameras stay per section (different intrinsics). frames/rigs are not used (trainers read only cameras/images/points).
Images are copied (sources read only). Stops if the output folder already exists.

Public API
  join_models(parts, out_dir, log) -> dict      parts = [(prefix, data folder, 4x4)]
  read_layout_matrices(layout_json) -> {section: 4x4}
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from .. import plyio, schemas
from . import model as cmodel
from .pair_verify import rot2qvec


def read_layout_matrices(path: Path) -> dict[str, np.ndarray]:
    """Final matrices from merged/layout.json written by merge (sections: {section: {matrix_4x4}})."""
    d = schemas.read_json(Path(path))
    secs = d.get("sections")
    if not isinstance(secs, dict):
        raise ValueError(f"{path}: not a merge layout.json (no sections table)")
    return {n: np.asarray(e["matrix_4x4"], float) for n, e in secs.items() if isinstance(e, dict) and "matrix_4x4" in e}


def transform_model(m: cmodel.Model, M: np.ndarray) -> None:
    """Move m to building coordinates in place (similarity M)."""
    s, R, t = plyio.similarity_parts(M)
    for im in m.images.values():
        Rc = cmodel.qvec2rot(im.q)
        Rn = Rc @ R.T
        im.q = rot2qvec(Rn)
        im.t = s * np.asarray(im.t, float) - Rn @ t
    for p in m.points.values():
        p.xyz = s * (R @ np.asarray(p.xyz, float)) + t


def join_models(parts: list[tuple[str, Path, np.ndarray]], out_dir: Path, log=lambda m: None,
                copy_images: bool = True) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists (give a new folder)")
    prefixes = [p for p, _, _ in parts]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"duplicate prefixes: {prefixes}")
    cams, imgs, pts = {}, {}, {}
    cid0 = iid0 = pid0 = 0
    rec = {"parts": []}
    todo = []
    for prefix, data, M in parts:
        data = Path(data)
        mdir, _ = cmodel.find_model(data / "sparse")
        m = cmodel.read_model(mdir)
        kinds = {cmodel.CAM_NAMES.get(c.model, str(c.model)) for c in m.cameras.values()}
        if not kinds <= {"SIMPLE_PINHOLE", "PINHOLE"}:
            raise ValueError(f"{data}: distorted cameras {sorted(kinds)} (use a PINHOLE folder such as data_clean/data)")
        transform_model(m, M)
        cmap = {c: cid0 + k + 1 for k, c in enumerate(sorted(m.cameras))}
        imap = {i: iid0 + k + 1 for k, i in enumerate(sorted(m.images))}
        pmap = {p: pid0 + k + 1 for k, p in enumerate(sorted(m.points))}
        for c, cam in m.cameras.items():
            cam.id = cmap[c]
            cams[cam.id] = cam
        for i, im in m.images.items():
            src = data / "images" / im.name
            im.id, im.camera_id = imap[i], cmap[im.camera_id]
            im.name = f"{prefix}_{im.name}"
            pid = np.asarray(im.pid, np.int64)
            if len(pid):
                im.pid = np.array([pmap.get(int(x), -1) if x >= 0 else -1 for x in pid], np.int64)
            imgs[im.id] = im
            todo.append((src, out_dir / "images" / im.name))
        for p, pt in m.points.items():
            pt.id = pmap[p]
            tr = np.asarray(pt.track, np.uint32).copy()
            if len(tr):
                tr[:, 0] = [imap[int(x)] for x in tr[:, 0]]
            pt.track = tr
            pts[pt.id] = pt
        s, _, _ = plyio.similarity_parts(M)
        rec["parts"].append({"prefix": prefix, "data": str(data), "images": len(m.images), "points": len(m.points),
                             "cameras": len(m.cameras), "scale": round(s, 5)})
        log(f"{prefix}: {len(m.images)} images, {len(m.points):,} points, {len(m.cameras)} cameras, scale x{s:.4f} <- {data}")
        cid0, iid0, pid0 = max(cams), max(imgs), max(pts) if pts else pid0
    missing = [str(s) for s, _ in todo if not s.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing (e.g. {missing[0]})")
    cmodel.write_model(cmodel.Model(cams, imgs, pts), out_dir / "sparse" / "0")
    if copy_images:
        for src, dst in todo:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    rec.update(images=len(imgs), points=len(pts), cameras=len(cams), out=str(out_dir),
               plan_coords=True)   # merge layout = plan (building) coords, so walls/fill run in plan coords on import
    schemas.write_json(out_dir / "joint.json", rec)
    log(f"joined: {len(imgs)} images, {len(pts):,} points, {len(cams)} cameras -> {out_dir}")
    return rec
