"""Write position priors (pose_priors) to the COLMAP DB (sqlite).

Schema checked: COLMAP 4.2.1 (tag 4.2.1, bd1fcf6) src/colmap/scene/database_sqlite.cc CreatePosePriorTable,
WritePosePrior + built a real DB with pycolmap 4.2.1 to check table layout and blobs (2026-11-27).

  pose_priors(pose_prior_id INTEGER PRIMARY KEY NOT NULL, corr_data_id INTEGER NOT NULL,
              corr_sensor_id INTEGER NOT NULL, corr_sensor_type INTEGER NOT NULL,
              position BLOB, position_covariance BLOB, gravity BLOB, coordinate_system INTEGER NOT NULL)
  UNIQUE INDEX pose_prior_data_assignment(corr_data_id, corr_sensor_id, corr_sensor_type)

- camera images: corr_data_id = images.image_id, corr_sensor_id = images.camera_id, corr_sensor_type = 0 (CAMERA)
- position: float64 x3, position_covariance: float64 3x3 (Eigen column-major; order irrelevant if diagonal), gravity:
  float64 x3 (NaN if unknown)
- coordinate_system: -1 UNDEFINED, 0 WGS84, 1 CARTESIAN
- 3.x pose_priors(image_id, ...) is migrated to the new format when 4.x opens it -> only the 4.x format is written here
"""
from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

SENSOR_CAMERA = 0
COORD = {"UNDEFINED": -1, "WGS84": 0, "CARTESIAN": 1}

CREATE_POSE_PRIORS = (
    "CREATE TABLE IF NOT EXISTS pose_priors"
    "   (pose_prior_id              INTEGER  PRIMARY KEY  NOT NULL,"
    "    corr_data_id               INTEGER               NOT NULL,"
    "    corr_sensor_id             INTEGER               NOT NULL,"
    "    corr_sensor_type           INTEGER               NOT NULL,"
    "    position                   BLOB,"
    "    position_covariance        BLOB,"
    "    gravity                    BLOB,"
    "    coordinate_system          INTEGER               NOT NULL);"
    "CREATE UNIQUE INDEX IF NOT EXISTS pose_prior_data_assignment ON "
    "   pose_priors(corr_data_id, corr_sensor_id, corr_sensor_type);")


def read_images(db: Path) -> dict[str, tuple[int, int]]:
    """name -> (image_id, camera_id)"""
    with closing(sqlite3.connect(str(db))) as c:
        return {n: (i, cid) for i, n, cid in c.execute("SELECT image_id, name, camera_id FROM images")}


def write_pose_priors(db: Path, priors: dict) -> tuple[int, list[str]]:
    """Write priors.json contents to the DB. Existing priors for the same image are replaced.
    Returns (number written, list of image names not in the DB)"""
    cs = COORD.get(str(priors.get("coordinate_system", "CARTESIAN")).upper())
    if cs is None:
        raise ValueError(f"unknown coordinate_system {priors.get('coordinate_system')!r}")
    images = read_images(db)
    missing, n = [], 0
    nan3 = np.full(3, np.nan).tobytes()
    # closing: on Windows an open DB file cannot be renamed (when moving aside on failure)
    with closing(sqlite3.connect(str(db))) as c, c:
        c.executescript(CREATE_POSE_PRIORS)
        for fr in priors.get("frames", []):
            name = fr["image"]
            if name not in images:
                missing.append(name)
                continue
            iid, cid = images[name]
            pos = np.asarray(fr["xyz"], np.float64)
            sig = np.asarray(fr.get("sigma", [1.0, 1.0, 1.0]), np.float64)
            cov = np.diag(sig ** 2).astype(np.float64)
            c.execute("DELETE FROM pose_priors WHERE corr_data_id=? AND corr_sensor_id=? AND corr_sensor_type=?",
                      (iid, cid, SENSOR_CAMERA))
            c.execute("INSERT INTO pose_priors (pose_prior_id, corr_data_id, corr_sensor_id, corr_sensor_type, "
                      "position, position_covariance, gravity, coordinate_system) VALUES (NULL,?,?,?,?,?,?,?)",
                      (iid, cid, SENSOR_CAMERA, pos.tobytes(), cov.T.copy().tobytes(), nan3, cs))
            n += 1
    return n, missing


def count_pose_priors(db: Path) -> int:
    with closing(sqlite3.connect(str(db))) as c:
        try:
            return c.execute("SELECT COUNT(*) FROM pose_priors").fetchone()[0]
        except sqlite3.OperationalError:
            return 0


# COLMAP 4.2.1 camera model ids whose params start with fx, fy (the others start with one f; 17 EQUIRECTANGULAR has no
# focal length). Listed from pycolmap 4.2.1 Camera(model=...).params_info
TWO_FOCAL_MODELS = {1, 4, 5, 6, 7, 10, 11, 13, 15, 16}
NO_FOCAL_MODELS = {17}


def split_cameras(db: Path, camera_of: dict[str, int], focal35: list | None = None) -> dict:
    """One COLMAP camera per photo group (P14-4). Works after feature_extractor with single_camera 1 (every image
    shares the first image's camera: other groups get a copy) and with single_camera 0 (one camera per image, needed
    when groups differ in size, e.g. portrait and landscape photos: each group keeps its first image's camera and the
    rest are dropped). A group with a 35 mm-equivalent focal length (EXIF) starts at f = focal35 / 43.27 x the image
    diagonal (prior_focal_length 1); a group whose camera is a copy of another group's starts at that value with
    prior_focal_length 0 (a guess) and BA refines it. Names not in camera_of stay on group 0.
    COLMAP 4.x also keeps rigs/frames/frame_data: each group camera gets its own single-sensor rig and the image's
    frame is moved to it (otherwise incremental_mapping stops at "frame.HasDataId(image.DataId())"; checked with
    pycolmap 4.2.1 extract_features + incremental_mapping). Returns {"cameras": n, "images": {group: count}}."""
    focal35 = focal35 or []
    with closing(sqlite3.connect(str(db))) as c, c:
        rows = c.execute("SELECT image_id, name, camera_id FROM images ORDER BY image_id").fetchall()
        if not rows:
            return {"cameras": 0, "images": {}}
        first_cam = {}            # group -> camera of its first image, in image order: the shared camera's EXIF
        for _, n, cid in rows:    # focal came from the first image, so that image's group keeps it
            first_cam.setdefault(int(camera_of.get(n, 0)), cid)
        groups = list(first_cam)
        used: set[int] = set()
        cam_of_group = {}
        for g in groups:
            src = first_cam[g]
            model, w, h, params, prior = c.execute(
                "SELECT model, width, height, params, prior_focal_length FROM cameras WHERE camera_id=?",
                (src,)).fetchone()
            p = np.frombuffer(params, np.float64).copy()
            pr = prior
            f35 = focal35[g] if g < len(focal35) else None
            if f35 and int(model) not in NO_FOCAL_MODELS:
                f = float(f35) / 43.27 * math.hypot(int(w), int(h))   # 35 mm equivalent: 43.27 mm diagonal
                p[0] = f
                if int(model) in TWO_FOCAL_MODELS:
                    p[1] = f
                pr = 1
            elif src in used:
                pr = 0                         # another lens's focal copied from the shared camera: a guess, not EXIF
            if src not in used:                    # first group on this camera keeps the camera feature_extractor made
                c.execute("UPDATE cameras SET params=?, prior_focal_length=? WHERE camera_id=?",
                          (p.tobytes(), pr, src))
                cam_of_group[g] = src
                used.add(src)
            else:
                cur = c.execute("INSERT INTO cameras (model, width, height, params, prior_focal_length) "
                                "VALUES (?, ?, ?, ?, ?)", (model, w, h, p.tobytes(), pr))
                cam_of_group[g] = cur.lastrowid
        counts: dict[int, int] = {}
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        rigs = {"rigs", "frames", "frame_data"} <= tables      # COLMAP 4.x: every image sits in a frame of a rig
        rig_of: dict[int, int] = {}
        for cid in set(cam_of_group.values()) if rigs else ():
            r = c.execute("SELECT rig_id FROM rigs WHERE ref_sensor_id=? AND ref_sensor_type=0", (cid,)).fetchone()
            rig_of[cid] = r[0] if r else c.execute(
                "INSERT INTO rigs (ref_sensor_id, ref_sensor_type) VALUES (?, 0)", (cid,)).lastrowid
        for iid, name, _ in rows:
            g = int(camera_of.get(name, 0))
            cid = cam_of_group[g]
            c.execute("UPDATE images SET camera_id=? WHERE image_id=?", (cid, iid))
            if rigs:     # frame_data.sensor_id must name the image's camera, and its frame the rig of that camera
                for (fid,) in c.execute("SELECT frame_id FROM frame_data WHERE data_id=? AND sensor_type=0",
                                        (iid,)).fetchall():
                    c.execute("UPDATE frame_data SET sensor_id=? WHERE frame_id=? AND data_id=? AND sensor_type=0",
                              (cid, fid, iid))
                    c.execute("UPDATE frames SET rig_id=? WHERE frame_id=?", (rig_of[cid], fid))
            counts[g] = counts.get(g, 0) + 1
        # per-image cameras (single_camera 0) no image points to any more: drop them and their empty rigs
        keep = set(cam_of_group.values())
        stale = [cid for (cid,) in c.execute("SELECT camera_id FROM cameras") if cid not in keep
                 and not c.execute("SELECT 1 FROM images WHERE camera_id=? LIMIT 1", (cid,)).fetchone()]
        for cid in stale:
            if rigs:
                for (rid,) in c.execute("SELECT rig_id FROM rigs WHERE ref_sensor_id=? AND ref_sensor_type=0",
                                        (cid,)).fetchall():
                    if not c.execute("SELECT 1 FROM frames WHERE rig_id=? LIMIT 1", (rid,)).fetchone():
                        c.execute("DELETE FROM rigs WHERE rig_id=?", (rid,))
                        if "rig_sensors" in tables:
                            c.execute("DELETE FROM rig_sensors WHERE rig_id=?", (rid,))
            c.execute("DELETE FROM cameras WHERE camera_id=?", (cid,))
    return {"cameras": len(cam_of_group), "images": counts}


def set_prior_focal(db: Path, focal35: float) -> int:
    """Single-camera photo folder: give cameras whose focal length COLMAP only guessed (prior_focal_length 0, e.g.
    the first image was re-saved upright and lost its EXIF) f = focal35 / 43.27 x the image diagonal with
    prior_focal_length 1, the value split_cameras gives each group. Cameras COLMAP already read from EXIF are left
    as they are. Returns the number of cameras changed."""
    if not focal35 or float(focal35) <= 0:
        return 0
    n = 0
    with closing(sqlite3.connect(str(db))) as c, c:
        for cid, model, w, h, params, prior in c.execute(
                "SELECT camera_id, model, width, height, params, prior_focal_length FROM cameras").fetchall():
            if prior or int(model) in NO_FOCAL_MODELS:
                continue
            p = np.frombuffer(params, np.float64).copy()
            f = float(focal35) / 43.27 * math.hypot(int(w), int(h))
            p[0] = f
            if int(model) in TWO_FOCAL_MODELS:
                p[1] = f
            c.execute("UPDATE cameras SET params=?, prior_focal_length=1 WHERE camera_id=?", (p.tobytes(), cid))
            n += 1
    return n
