"""Read/write COLMAP models (sparse/N) - numpy only. Ported and extended from the repo's tools/fill/colmap_io.py,
tools/diagnose.py.

Format checked against COLMAP 4.2.1 source src/colmap/scene/reconstruction_io_binary.cc (2026-11-27):
- cameras.bin  : u64 count, [i32 id, i32 model, u64 w, u64 h, f64 params...]
- images.bin   : u64 count, [u32 id, f64 qw qx qy qz, f64 tx ty tz, u32 camera_id, name\\0, u64 n, (f64 x, f64 y, u64
  point3D_id)*n]
- points3D.bin : u64 count, [u64 id, f64 xyz, u8 rgb, f64 error, u64 L, (u32 image_id, u32 point2D_idx)*L]
- frames.bin (4.x): u64 count, [u32 frame_id, u32 rig_id, f64 qw..tz(7), u32 n, (i32 sensor_type, u32 sensor_id, u64
  data_id)*n]
- rigs.bin (4.x): copied as is, untouched
txt models are read only (cameras/images/points3D). Always written as bin.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CAM_NAMES = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV",
             5: "OPENCV_FISHEYE", 6: "FULL_OPENCV", 7: "FOV", 8: "SIMPLE_RADIAL_FISHEYE",
             9: "RADIAL_FISHEYE", 10: "THIN_PRISM_FISHEYE"}
CAM_IDS = {v: k for k, v in CAM_NAMES.items()}
CAM_NP = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
SENSOR_CAMERA = 0


@dataclass
class Camera:
    id: int
    model: int
    width: int
    height: int
    params: np.ndarray


@dataclass
class Image:
    id: int
    q: np.ndarray          # w x y z (cam_from_world)
    t: np.ndarray
    camera_id: int
    name: str
    xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    pid: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))   # -1 = no 3D point

    @property
    def R(self) -> np.ndarray:
        return qvec2rot(self.q)

    @property
    def center(self) -> np.ndarray:
        """Camera center (world coords) = -R^T t"""
        return -self.R.T @ self.t


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    track: np.ndarray      # (L, 2) uint32: image_id, point2D_idx


@dataclass
class Frame:
    id: int
    rig_id: int
    pose: tuple            # qw qx qy qz tx ty tz
    data: list             # [(sensor_type, sensor_id, data_id)]


@dataclass
class Model:
    cameras: dict[int, Camera]
    images: dict[int, Image]
    points: dict[int, Point3D]
    frames: list[Frame] | None = None
    rigs_bytes: bytes | None = None

    @property
    def num_points(self) -> int:
        return len(self.points)

    def mean_reproj_error(self) -> float | None:
        if not self.points:
            return None
        return float(np.mean([p.error for p in self.points.values()]))


def qvec2rot(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def find_model(folder: Path) -> tuple[Path, str]:
    folder = Path(folder)
    for sub in ("", "sparse/0", "sparse", "0"):
        d = folder / sub
        for ext in ("bin", "txt"):
            if (d / f"images.{ext}").is_file():
                return d, ext
    raise FileNotFoundError(f"COLMAP model not found: {folder}")


# ---------------- read ----------------
def _read_cameras_bin(p: Path) -> dict[int, Camera]:
    data = p.read_bytes()
    off, cams = 8, {}
    for _ in range(struct.unpack_from("<Q", data, 0)[0]):
        cid, model, w, h = struct.unpack_from("<iiQQ", data, off); off += 24
        n = CAM_NP[model]
        params = np.array(struct.unpack_from(f"<{n}d", data, off)); off += 8 * n
        cams[cid] = Camera(cid, model, w, h, params)
    return cams


def check_image_name(name: str) -> str:
    """Image names are joined onto image folders everywhere (import, prep, joint): a model from a downloaded dataset
    must not name '../x' or an absolute path and so write outside them (12-17 security review). Sub-folders
    ('cam1/f_001.jpg') are fine."""
    parts = name.replace("\\", "/").split("/")
    if not name or name.startswith(("/", "\\")) or (len(name) > 1 and name[1] == ":") or ".." in parts:
        raise ValueError(f"unsafe image name in COLMAP model: {name!r} (absolute path or '..' not allowed)")
    return name


def _read_images_bin(p: Path) -> dict[int, Image]:
    data = p.read_bytes()
    off, imgs = 8, {}
    pt = np.dtype([("x", "<f8"), ("y", "<f8"), ("p", "<i8")])
    for _ in range(struct.unpack_from("<Q", data, 0)[0]):
        iid, = struct.unpack_from("<I", data, off); off += 4
        q = np.array(struct.unpack_from("<4d", data, off)); off += 32
        t = np.array(struct.unpack_from("<3d", data, off)); off += 24
        cid, = struct.unpack_from("<I", data, off); off += 4
        e = data.index(b"\0", off)
        name = check_image_name(data[off:e].decode("utf-8")); off = e + 1
        n, = struct.unpack_from("<Q", data, off); off += 8
        arr = np.frombuffer(data, pt, count=n, offset=off); off += 24 * n
        imgs[iid] = Image(iid, q, t, cid, name, np.stack([arr["x"], arr["y"]], 1) if n else np.zeros((0, 2)),
                          arr["p"].copy())
    return imgs


def _read_points_bin(p: Path) -> dict[int, Point3D]:
    data = p.read_bytes()
    off, pts = 8, {}
    for _ in range(struct.unpack_from("<Q", data, 0)[0]):
        pid, x, y, z, r, g, b, err, L = struct.unpack_from("<Q3d3BdQ", data, off); off += 51
        tr = np.frombuffer(data, "<u4", count=2 * L, offset=off).reshape(L, 2).copy(); off += 8 * L
        pts[pid] = Point3D(pid, np.array([x, y, z]), np.array([r, g, b], np.uint8), err, tr)
    return pts


def _read_frames_bin(p: Path) -> list[Frame]:
    data = p.read_bytes()
    off, out = 8, []
    for _ in range(struct.unpack_from("<Q", data, 0)[0]):
        fid, rid = struct.unpack_from("<II", data, off); off += 8
        pose = struct.unpack_from("<7d", data, off); off += 56
        n, = struct.unpack_from("<I", data, off); off += 4
        items = []
        for _ in range(n):
            st, sid, did = struct.unpack_from("<iIQ", data, off); off += 16
            items.append((st, sid, did))
        out.append(Frame(fid, rid, pose, items))
    return out


def _read_txt(d: Path) -> tuple[dict, dict, dict]:
    cams, imgs, pts = {}, {}, {}
    for line in (d / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            e = line.split()
            cams[int(e[0])] = Camera(int(e[0]), CAM_IDS[e[1]], int(e[2]), int(e[3]), np.array(e[4:], float))
    lines = [ln for ln in (d / "images.txt").read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        e = lines[i].split()
        p2 = lines[i + 1].split() if i + 1 < len(lines) else []
        xy = np.array(p2, float).reshape(-1, 3) if p2 else np.zeros((0, 3))
        iid = int(e[0])
        imgs[iid] = Image(iid, np.array(e[1:5], float), np.array(e[5:8], float), int(e[8]), check_image_name(" ".join(e[9:])),
                          xy[:, :2], xy[:, 2].astype(np.int64))
        i += 2
    pf = d / "points3D.txt"
    if pf.is_file():
        for line in pf.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                e = line.split()
                tr = np.array(e[8:], np.int64).reshape(-1, 2).astype(np.uint32)
                pts[int(e[0])] = Point3D(int(e[0]), np.array(e[1:4], float), np.array(e[4:7], np.uint8),
                                         float(e[7]), tr)
    return cams, imgs, pts


def read_model(folder: Path) -> Model:
    d, ext = find_model(folder)
    if ext == "txt":
        return Model(*_read_txt(d))
    pts = _read_points_bin(d / "points3D.bin") if (d / "points3D.bin").is_file() else {}
    frames = _read_frames_bin(d / "frames.bin") if (d / "frames.bin").is_file() else None
    rigs = (d / "rigs.bin").read_bytes() if (d / "rigs.bin").is_file() else None
    return Model(_read_cameras_bin(d / "cameras.bin"), _read_images_bin(d / "images.bin"), pts, frames, rigs)


def read_images(folder: Path) -> dict[int, Image]:
    """Images only (skips points3D.bin, which is most of the bytes of a large model)."""
    d, ext = find_model(folder)
    return _read_txt(d)[1] if ext == "txt" else _read_images_bin(d / "images.bin")


def read_cameras(folder: Path) -> dict[int, Camera]:
    """Cameras only (skips images.bin and points3D.bin)."""
    d, ext = find_model(folder)
    return _read_txt(d)[0] if ext == "txt" else _read_cameras_bin(d / "cameras.bin")


def count_images(folder: Path) -> int:
    """Number of registered images (reads only the first 8 bytes of images.bin). A file shorter than its header
    (0 bytes: a crash while writing) raises ValueError."""
    d, ext = find_model(folder)
    if ext == "bin":
        with (d / "images.bin").open("rb") as f:
            head = f.read(8)
        if len(head) < 8:
            raise ValueError(f"{d / 'images.bin'}: {len(head)} bytes, shorter than its header (truncated)")
        return struct.unpack("<Q", head)[0]
    return len(_read_txt(d)[1])


def check_images(folder: Path) -> int:
    """Walk images.bin record by record without loading the 2D points (seeks past them) and check that it holds the
    count its header says; returns that count. Raises ValueError for a truncated or damaged file
    (a model whose header looks fine but whose images cannot be read). Text models are parsed."""
    d, ext = find_model(folder)
    if ext != "bin":
        return len(_read_txt(d)[1])
    p = d / "images.bin"
    size = p.stat().st_size
    try:
        with p.open("rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            for _ in range(n):
                head = f.read(64)
                if len(head) < 64:
                    raise ValueError("truncated image record")
                name = bytearray()
                while True:
                    ch = f.read(64)
                    if not ch:
                        raise ValueError("truncated image name")
                    k = ch.find(b"\0")
                    if k >= 0:
                        name += ch[:k]
                        f.seek(k + 1 - len(ch), 1)
                        break
                    name += ch
                npt, = struct.unpack("<Q", f.read(8))
                if f.tell() + 24 * npt > size:
                    raise ValueError("truncated 2D points")
                f.seek(24 * npt, 1)
    except struct.error as e:
        raise ValueError(f"{p}: truncated or damaged ({e})") from e
    except ValueError as e:
        raise ValueError(f"{p}: truncated or damaged ({e})") from e
    return int(n)


# ---------------- write (bin) ----------------
def write_model(model: Model, out: Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(model.cameras)))
        for cid in sorted(model.cameras):
            c = model.cameras[cid]
            f.write(struct.pack("<iiQQ", c.id, c.model, c.width, c.height))
            f.write(struct.pack(f"<{len(c.params)}d", *map(float, c.params)))
    pt = np.dtype([("x", "<f8"), ("y", "<f8"), ("p", "<i8")])
    with (out / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(model.images)))
        for iid in sorted(model.images):
            im = model.images[iid]
            f.write(struct.pack("<I4d3dI", im.id, *map(float, im.q), *map(float, im.t), im.camera_id))
            f.write(im.name.encode("utf-8") + b"\0")
            f.write(struct.pack("<Q", len(im.pid)))
            arr = np.empty(len(im.pid), pt)
            if len(im.pid):
                arr["x"], arr["y"], arr["p"] = im.xy[:, 0], im.xy[:, 1], im.pid
            f.write(arr.tobytes())
    with (out / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(model.points)))
        for pid in sorted(model.points):
            p = model.points[pid]
            f.write(struct.pack("<Q3d3BdQ", p.id, *map(float, p.xyz), *map(int, p.rgb), float(p.error), len(p.track)))
            f.write(np.ascontiguousarray(p.track, "<u4").tobytes())
    if model.frames is not None:
        with (out / "frames.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(model.frames)))
            for fr in model.frames:
                f.write(struct.pack("<II7dI", fr.id, fr.rig_id, *fr.pose, len(fr.data)))
                for st, sid, did in fr.data:
                    f.write(struct.pack("<iIQ", st, sid, did))
    if model.rigs_bytes is not None:
        (out / "rigs.bin").write_bytes(model.rigs_bytes)


def remove_images(model: Model, names: set[str]) -> tuple[Model, int]:
    """New model with images removed (aims to match COLMAP image_deleter).
    - delete images, delete their observations from 3D point tracks, delete points left with fewer than 2 observations
      (points that had no track at all, e.g. wall seeds, are kept)
    - point3D_id of other images pointing to deleted points becomes -1
    - delete those images (data_id) from frames.bin, delete empty frames
    Returns (new model, number of images removed)"""
    drop = {iid for iid, im in model.images.items() if im.name in names}
    images = {iid: Image(im.id, im.q, im.t, im.camera_id, im.name, im.xy, im.pid.copy())
              for iid, im in model.images.items() if iid not in drop}
    points, dead = {}, set()
    for pid, p in model.points.items():
        tr = p.track[~np.isin(p.track[:, 0], list(drop))] if drop and len(p.track) else p.track
        if len(p.track) and len(tr) < 2:     # points with no track to begin with (wall seeds) are kept
            dead.add(pid)
            continue
        points[pid] = Point3D(p.id, p.xyz, p.rgb, p.error, tr)
    if dead:
        dead_arr = np.array(sorted(dead), np.int64)
        for im in images.values():
            if len(im.pid):
                im.pid[np.isin(im.pid, dead_arr)] = -1
    frames = None
    if model.frames is not None:
        frames = []
        for fr in model.frames:
            data = [d for d in fr.data if not (d[0] == SENSOR_CAMERA and d[2] in drop)]
            if data:
                frames.append(Frame(fr.id, fr.rig_id, fr.pose, data))
    return Model(dict(model.cameras), images, points, frames, model.rigs_bytes), len(drop)
