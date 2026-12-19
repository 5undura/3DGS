"""Import an existing registration (12-05, project.yaml sections[].import_model). Bring an existing COLMAP model into
the section data/ without re-registering.

Example: rooms 3~6 of scan 4 registered well with the old COLMAP pipeline (<old run>/<N>b/data = images
+ sparse/0, undistorted PINHOLE). Layout is merged/layout.json (tools/layout_v4.json + section_keys, read by merge).

Finding source (relative paths are from the project, {section} = section name):
  <folder>/images + <folder>/sparse/0 (or sparse, model directly in folder)  = training input folder (recommended)
  if only a model folder is given, images are looked up in <model>/images, <model>/../images, <model>/../../images
Import:
  all cameras PINHOLE/SIMPLE_PINHOLE (undistorted) -> copy model files to data/sparse/0 (txt is written as bin),
  only images in the model are hard-linked into data/images (copied if that fails). Source is read only.
  distorted cameras (OPENCV etc.) -> build data/ with COLMAP image_undistorter (same options as register) (needs
  tools.colmap). Model images with no image file are dropped from the model and logged (fails if fewer than 90% exist).

Public API
  resolve_source(spec, project_root, section) -> (model_dir, image_dir)     ImportError_
  import_model(spec, project_root, section, data_dir, exe=None, log)  -> record dict (register.json "import")
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from . import model as cmodel, runner

UNDISTORTED = {"SIMPLE_PINHOLE", "PINHOLE"}
MIN_FRAC = 0.9


class ImportError_(RuntimeError):
    pass


def resolve_source(spec: str, project_root: Path, section: str) -> tuple[Path, Path]:
    src = Path(str(spec).replace("{section}", section))
    if not src.is_absolute():
        src = Path(project_root) / src
    if not src.exists():
        raise ImportError_(f"import_model folder not found: {src}")
    try:
        mdir, _ = cmodel.find_model(src)
    except FileNotFoundError as e:
        raise ImportError_(f"no COLMAP model (images.bin/txt) in {src} (searched down to sparse/0)") from e
    for cand in (src / "images", mdir / "images", mdir.parent / "images", mdir.parent.parent / "images",
                 mdir.parent.parent.parent / "images"):
        if cand.is_dir():
            return mdir, cand
    raise ImportError_(f"no images folder near {src} (give a folder containing both images and sparse/0)")


def _link(src: Path, dst: Path, hardlink: bool = False) -> str:
    """Copy by default (source data is treated as read-only: a hard link is the same file, so in-place edits change the
    source too). hardlink=True (register.import_hardlink): try hard link first, copy on failure."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not hardlink:
        shutil.copy2(src, dst)
        return "copied"
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def import_model(spec: str, project_root: Path, section: str, data_dir: Path, exe: str | None = None,
                 log=lambda m: None, tool_log: Path | None = None, hardlink: bool = False) -> dict:
    """Create data_dir (section data/). ImportError_ if it already exists (register moves aside interrupted ones
    first)."""
    t0 = time.time()
    mdir, idir = resolve_source(spec, project_root, section)
    data_dir = Path(data_dir)
    if data_dir.exists():
        raise ImportError_(f"{data_dir} already exists")
    m = cmodel.read_model(mdir)
    if not m.images:
        raise ImportError_(f"{mdir}: 0 images")
    names = [im.name for im in m.images.values()]
    missing = {n for n in names if not (idir / n).is_file()}
    have = len(names) - len(missing)
    if have < MIN_FRAC * len(names):
        ex = sorted(missing)[0]
        raise ImportError_(f"only {have} of {len(names)} model images found in {idir} (e.g. {ex} missing)")
    kinds = sorted({cmodel.CAM_NAMES.get(c.model, str(c.model)) for c in m.cameras.values()})
    rec = {"source": str(spec), "model_dir": str(mdir), "image_dir": str(idir), "images": len(names),
           "missing": len(missing), "missing_examples": sorted(missing)[:5], "points": m.num_points,
           "camera_models": kinds, "cameras": len(m.cameras)}
    if missing:
        m, _ = cmodel.remove_images(m, missing)
        log(f"warning: dropped {len(missing)} images with no file from the model (e.g. {sorted(missing)[0]})")
    try:
        _build(m, mdir, idir, data_dir, kinds, missing, exe, log, tool_log, hardlink, rec)
    except BaseException:
        # a half-built data/ (failed copy, Ctrl+C) must not look finished: move it aside, never delete
        if data_dir.exists():
            old = runner.move_aside(data_dir)
            log(f"import interrupted: partial data -> {old.name if old else '-'}")
        raise
    rec["registered"] = len(m.images)
    _plan_coords(rec, idir, mdir)
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def _build(m, mdir: Path, idir: Path, data_dir: Path, kinds: list, missing: set, exe, log, tool_log, hardlink: bool,
           rec: dict) -> None:
    if set(kinds) <= UNDISTORTED:
        # images first, sparse/0 last (via a tmp folder): data/sparse/0 is register's done marker
        cnt = {"linked": 0, "copied": 0}
        for im in m.images.values():
            cnt[_link(idir / im.name, data_dir / "images" / im.name, hardlink)] += 1
        tmp = data_dir / "sparse_0_tmp"
        if missing or not mdir.joinpath("images.bin").is_file():
            cmodel.write_model(m, tmp)
        else:
            tmp.mkdir(parents=True)
            for f in ("cameras.bin", "images.bin", "points3D.bin", "frames.bin", "rigs.bin"):
                if (mdir / f).is_file():
                    shutil.copy2(mdir / f, tmp / f)
        (data_dir / "sparse").mkdir(parents=True, exist_ok=True)
        tmp.rename(data_dir / "sparse" / "0")
        rec.update(undistorted=False, **cnt)
        log(f"imported: {len(m.images)} images (hardlinked {cnt['linked']}, copied {cnt['copied']}), "
            f"{m.num_points:,} points, "
            f"camera {kinds} <- {mdir}")
    else:
        if not exe or not Path(exe).exists():
            raise ImportError_(f"distorted camera model {kinds} needs undistortion (COLMAP image_undistorter) "
                               "but COLMAP is not set (project.yaml tools.colmap). Or give an undistorted data folder (images + sparse/0)")
        src_model = mdir
        if missing:
            src_model = data_dir.parent / "colmap" / "import_model"
            if src_model.exists():
                runner.move_aside(src_model, "prev")
            cmodel.write_model(m, src_model)
        r = runner.run([exe, "image_undistorter", "--image_path", idir, "--input_path", src_model,
                        "--output_path", data_dir, "--output_type", "COLMAP"], log_file=tool_log)
        dsp = data_dir / "sparse"
        if not r.ok or not any((dsp / f"images.{e}").exists() for e in ("bin", "txt")):
            old = runner.move_aside(data_dir)
            raise ImportError_(f"image_undistorter failed (code {r.code}, partial output {old.name if old else '-'})")
        tmp = data_dir / "sparse_0_tmp"
        tmp.mkdir()
        for f in [f for f in dsp.iterdir() if f.is_file()]:
            shutil.move(str(f), str(tmp / f.name))
        tmp.rename(dsp / "0")
        rec.update(undistorted=True)
        log(f"imported (undistorted): {len(m.images)} images, camera {kinds} <- {mdir}")


def _plan_coords(rec: dict, idir: Path, mdir: Path) -> None:
    # build_joint bundles (colmap/joint.py) are already in floor-plan (building) coords -> register.json aligned (walls,
    # fill, merge use floor-plan reference)
    for j in (Path(spec_dir) / "joint.json" for spec_dir in {idir.parent, mdir.parent.parent}):
        if j.is_file():
            try:
                import json
                rec["plan_coords"] = bool(json.loads(j.read_text(encoding="utf-8")).get("plan_coords"))
            except (OSError, ValueError):
                pass
            break
