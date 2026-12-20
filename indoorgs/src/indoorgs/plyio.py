"""Shared 3DGS PLY read/write module (used by fill, merge and train stats).

- Attributes are always handled **by name**. Brush order: f_dc, f_rest, opacity, rot, scale, x,y,z (xyz last, f_rest in
  lexical order f_rest_0, f_rest_1, f_rest_10 ...); LichtFeld: x,y,z, nx,ny,nz, f_dc ... Reading by position is wrong.
- Data is a numpy structured array (field name = PLY attribute name). Only binary_little_endian (both trainers use it).
- 3DGS conventions: rot_0..3 = quaternion (w, x, y, z), scale_* = log(axis length), opacity = logit,
  f_rest_{c*K + k} = k-th higher-order coefficient of color channel c (0..2) (K = (degree+1)^2 - 1, grouped by channel).

Public API
  GaussianPly                      .data (structured array) .comments .names .n .xyz .sh_degree
  read(path) / write(path, ply)    read/write a file (write goes to .tmp then renames)
  read_header(path)                header only (count, attribute names) - preview of large files
  sh_degree(names)                 f_rest count -> SH degree
  common_dtype(name_lists)         common attributes for merging several PLYs (policy in the function docstring)
  conform(data, dtype)             fit one array to the common attributes (including SH degree)
  concat(plys)                     fit to the common attributes and concatenate
  similarity_parts(M)              4x4 -> (scale s, rotation R, translation t). ValueError if not a similarity
  transform(ply, M)                transform position, rotation, log scale, normals, SH higher-order coefs (deg 1-3)
  eval_sh(coef, dirs)              SH color (same basis and signs as 3DGS utils/sh_utils.eval_sh)
  sh_rotation(R, l)                (2l+1)x(2l+1) coefficient rotation matrix for degree l
  stats(ply)                       count, translucent_ratio, needle_ratio (same definition as tools/ply_stats.py)
  merge_files(out, [(path, M)])    read large PLYs one at a time, transform, merge and write directly (saves memory)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .fsutil import replace_retry

SH_C0 = 0.28209479177387814

_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "<i2", "int16": "<i2",
          "ushort": "<u2", "uint16": "<u2", "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
          "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}
_TYPE_NAME = {np.dtype("<f4"): "float", np.dtype("<f8"): "double", np.dtype("u1"): "uchar",
              np.dtype("i1"): "char", np.dtype("<i2"): "short", np.dtype("<u2"): "ushort",
              np.dtype("<i4"): "int", np.dtype("<u4"): "uint"}

REQUIRED = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2",
            "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0", "f_dc_1", "f_dc_2"]


class PlyError(ValueError):
    pass


class ShNotRotatedWarning(UserWarning):
    """(Legacy) warning for when transform did not rotate SH higher-order coefficients. Not raised now (deg 1-3 rotated)."""


@dataclass
class Header:
    count: int                       # vertex count
    dtype: np.dtype                  # layout of one vertex
    comments: list[str] = field(default_factory=list)
    data_offset: int = 0             # byte where vertex data starts in the file
    skip_before: int = 0             # bytes of other elements before vertex (already added to data_offset)

    @property
    def names(self) -> list[str]:
        return list(self.dtype.names)


@dataclass
class GaussianPly:
    data: np.ndarray                 # structured array
    comments: list[str] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return list(self.data.dtype.names)

    @property
    def n(self) -> int:
        return len(self.data)

    @property
    def xyz(self) -> np.ndarray:
        return np.stack([self.data["x"], self.data["y"], self.data["z"]], 1).astype(np.float64)

    @property
    def sh_degree(self) -> int:
        return sh_degree(self.names)

    def opacity(self) -> np.ndarray:
        """Opacity 0..1 after sigmoid"""
        return 1.0 / (1.0 + np.exp(-self.data["opacity"].astype(np.float64)))


# ---------------- read / write ----------------
def read_header(path: str | Path) -> Header:
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise PlyError(f"{path}: not a PLY file")
        elements: list[tuple[str, int, list[tuple[str, str]]]] = []
        comments, fmt = [], None
        while True:
            raw = f.readline()
            if not raw:
                raise PlyError(f"{path}: missing end_header")
            line = raw.decode("ascii", "replace").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] in ("comment", "obj_info"):
                comments.append(line)
            elif parts[0] == "element":
                try:
                    n = int(parts[2])
                except (IndexError, ValueError):
                    raise PlyError(f"{path}: bad element line ({line})") from None
                if n < 0:
                    raise PlyError(f"{path}: negative element count ({line})")
                elements.append((parts[1], n, []))
            elif parts[0] == "property":
                if not elements:
                    raise PlyError(f"{path}: property before element")
                if parts[1] == "list":
                    raise PlyError(f"{path}: list properties are not supported ({line})")
                if parts[1] not in _TYPES:
                    raise PlyError(f"{path}: unknown type {parts[1]}")
                elements[-1][2].append((parts[2], _TYPES[parts[1]]))
        offset = f.tell()
    if fmt != "binary_little_endian":
        raise PlyError(f"{path}: format {fmt} (only binary_little_endian is supported)")
    skip = 0
    for name, count, props in elements:
        dt = np.dtype(props)
        if name == "vertex":
            if len(set(dt.names)) != len(dt.names):
                raise PlyError(f"{path}: duplicate attribute name")
            # binary: the data size is known, so a header claiming more than the file holds stops here, before
            # anything allocates count x itemsize bytes (a crafted count would ask for terabytes)
            need, have = offset + skip + count * dt.itemsize, Path(path).stat().st_size
            if need > have:
                raise PlyError(f"{path}: not enough data ({max(0, have - offset - skip)}/{count * dt.itemsize} bytes "
                               "for the vertex element). Check that the file was fully downloaded")
            return Header(count, dt, comments, offset + skip, skip)
        skip += count * dt.itemsize
    raise PlyError(f"{path}: no element vertex")


def read(path: str | Path) -> GaussianPly:
    h = read_header(path)
    with open(path, "rb") as f:
        f.seek(h.data_offset)
        need = h.count * h.dtype.itemsize
        # Virtual drives (Google Drive etc.) may fail on large reads, so read 32MB at a time (tools/fill/merge_ply.py).
        # Read straight into the result array: peak memory = file size (was ~3x with bytearray + bytes + copy)
        arr = np.empty(h.count, dtype=h.dtype)
        mv, got = memoryview(arr.view(np.uint8).reshape(-1)), 0
        while got < need:
            n = f.readinto(mv[got:min(got + (32 << 20), need)])
            if not n:
                break
            got += n
    if got < need:
        raise PlyError(f"{path}: not enough data ({got}/{need} bytes). Check that the file was fully downloaded")
    return GaussianPly(arr, h.comments)


def finite_rows(data: np.ndarray) -> np.ndarray:
    """Rows whose position, scale, rotation and opacity are all finite (a diverged training step can leave NaN/inf
    splats; one of them breaks KD-trees and voxel grids downstream). Fields missing from the file are not checked."""
    ok = np.ones(len(data), bool)
    for k in ("x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "opacity"):
        if k in data.dtype.names:
            ok &= np.isfinite(np.asarray(data[k], float))
    return ok


def drop_nonfinite(ply: GaussianPly) -> tuple[GaussianPly, int]:
    """(ply without non-finite rows, number dropped). Returns the same object when nothing is dropped."""
    ok = finite_rows(ply.data)
    bad = int((~ok).sum())
    return (ply if not bad else GaussianPly(ply.data[ok], list(ply.comments))), bad


def read_xyz(path: str | Path) -> np.ndarray:
    """Splat centers (N, 3) float64 only (memmap, does not read the whole file; for merge cropping)."""
    h = read_header(path)
    if h.count == 0:
        return np.zeros((0, 3))
    mm = np.memmap(path, dtype=h.dtype, mode="r", offset=h.data_offset, shape=(h.count,))
    try:
        return np.stack([np.asarray(mm[k], float) for k in ("x", "y", "z")], 1)
    finally:
        del mm


def read_fields(path: str | Path, names: list[str]) -> dict[str, np.ndarray]:
    """A few attributes as float64 (memmap; for merge splitting and seam fitting). Missing names raise KeyError."""
    h = read_header(path)
    if h.count == 0:
        return {k: np.zeros(0) for k in names}
    mm = np.memmap(path, dtype=h.dtype, mode="r", offset=h.data_offset, shape=(h.count,))
    try:
        return {k: np.asarray(mm[k], float) for k in names}
    finally:
        del mm


def _header_bytes(dtype: np.dtype, count: int, comments: list[str]) -> bytes:
    lines = ["ply", "format binary_little_endian 1.0"]
    lines += [c if c.startswith(("comment", "obj_info")) else "comment " + c for c in comments]
    lines.append(f"element vertex {count}")
    for nm in dtype.names:
        t = dtype.fields[nm][0]
        if t.newbyteorder("<") not in _TYPE_NAME and t not in _TYPE_NAME:
            raise PlyError(f"unwritable type {t} ({nm})")
        lines.append(f"property {_TYPE_NAME.get(t, _TYPE_NAME.get(t.newbyteorder('<')))} {nm}")
    lines.append("end_header")
    return ("\n".join(lines) + "\n").encode("ascii", errors="replace")   # non-ASCII comment -> '?', not a crash


def _le(dtype: np.dtype) -> np.dtype:
    return np.dtype([(n, dtype.fields[n][0].newbyteorder("<")) for n in dtype.names])


def write(path: str | Path, ply: GaussianPly) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dt = _le(ply.data.dtype)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(_header_bytes(dt, len(ply.data), ply.comments))
            f.write(np.ascontiguousarray(ply.data.astype(dt, copy=False)).data)
        replace_retry(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def make(n: int, names: list[str], comments: list[str] | None = None) -> GaussianPly:
    """Zero-filled float32 PLY."""
    return GaussianPly(np.zeros(n, np.dtype([(k, "<f4") for k in names])), list(comments or []))


def brush_names(degree: int = 2) -> list[str]:
    """Brush export attribute order (same as fill_section.py: f_rest in lexical order)."""
    K = 3 * ((degree + 1) ** 2 - 1)
    return (["f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in sorted(range(K), key=str)]
            + ["opacity", "rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2", "x", "y", "z"])


def lichtfeld_names(degree: int = 2) -> list[str]:
    """LichtFeld (original 3DGS) attribute order: xyz, normals, f_dc, f_rest (numeric order), opacity, scale, rot."""
    K = 3 * ((degree + 1) ** 2 - 1)
    return (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(K)]
            + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])


# ---------------- SH degree / common attributes ----------------
def _rest_count(names) -> int:
    return sum(1 for k in names if k.startswith("f_rest_"))


def sh_degree(names) -> int:
    n = _rest_count(names)
    if n % 3:
        raise PlyError(f"f_rest count {n} is not a multiple of 3")
    K = n // 3
    d = int(round(np.sqrt(K + 1))) - 1
    if (d + 1) ** 2 - 1 != K:
        raise PlyError(f"cannot determine SH degree from f_rest count {n}")
    return d


def check_required(names, where="PLY"):
    miss = [k for k in REQUIRED if k not in names]
    if miss:
        raise PlyError(f"{where}: missing required 3DGS attributes {miss}")


def common_dtype(name_lists: list[list[str]]) -> np.dtype:
    """Attribute list for merging several PLYs (all float32).

    Policy
    - Order: follows the first PLY (Brush order if Brush comes first).
    - Required 3DGS attributes (position, opacity, scale, rotation, f_dc) must be in every PLY. PlyError otherwise.
    - SH higher order (f_rest): use the **highest degree**. Lower-degree PLYs get missing coefficients filled with 0
      (0 = color does not change with view -> the PLY looks as it did). conform fixes the per-channel grouping.
    - Other attributes (nx,ny,nz etc.): kept only if every PLY has them. Dropped if any lacks them (no invented values).
    """
    for i, nl in enumerate(name_lists):
        check_required(nl, f"PLY #{i}")
    deg = max(sh_degree(nl) for nl in name_lists)
    K = 3 * ((deg + 1) ** 2 - 1)
    first = name_lists[0]
    for nl in name_lists:
        if _rest_count(nl) > 45:              # SH degree 4+: transform() cannot rotate it, so stop before merging
            raise PlyError(f"a PLY has SH degree 4 or more ({_rest_count(nl)} f_rest values); 0-3 are supported")
    sets = [set(nl) for nl in name_lists]
    out, rest_done = [], False
    rest_names = [f"f_rest_{i}" for i in range(K)]
    if _rest_count(first) == K:
        rest_names = [k for k in first if k.startswith("f_rest_")]  # keep the first PLY's f_rest order
    for k in first:
        if k.startswith("f_rest_"):
            if not rest_done:
                out += rest_names
                rest_done = True
            continue
        if k in REQUIRED or all(k in s for s in sets):
            out.append(k)
        if k == "f_dc_2" and not rest_done and _rest_count(first) == 0 and K:
            out += rest_names                                     # after f_dc if the first PLY is SH0
            rest_done = True
    return np.dtype([(k, "<f4") for k in out])


def conform(data: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Fit a structured array to dtype's attributes. Missing ones become 0; f_rest coefficients are re-placed per channel."""
    out = np.zeros(len(data), dtype)
    src = set(data.dtype.names)
    Ks = _rest_count(data.dtype.names) // 3
    Kd = _rest_count(dtype.names) // 3
    for k in dtype.names:
        if k.startswith("f_rest_"):
            j = int(k[7:])
            c, kk = divmod(j, Kd)
            if kk < Ks:
                out[k] = data[f"f_rest_{c * Ks + kk}"]
        elif k in src:
            out[k] = data[k]
    return out


def concat(plys: list[GaussianPly]) -> GaussianPly:
    dt = common_dtype([p.names for p in plys])
    return GaussianPly(np.concatenate([conform(p.data, dt) for p in plys]), list(plys[0].comments))


# ---------------- transforms ----------------
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(N,4) w,x,y,z -> (N,3,3). Normalized first."""
    n = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(n > 1e-12, q, np.array([1.0, 0, 0, 0])) / np.where(n > 1e-12, n, 1.0)  # zero quat -> identity
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """(3,3) or (N,3,3) -> w,x,y,z (w >= 0). Numerically stable method."""
    R = np.asarray(R, np.float64)
    single = R.ndim == 2
    R = R.reshape(-1, 3, 3)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cand = np.stack([1 + tr, 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2],
                     1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2], 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2]], 1)
    k = np.argmax(cand, 1)
    q = np.zeros((len(R), 4))
    for i in range(4):
        m = k == i
        if not m.any():
            continue
        r = R[m]
        s = np.sqrt(np.maximum(cand[m, i], 1e-300)) * 2   # = 4 * that component
        if i == 0:
            q[m] = np.stack([s / 4, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 1, 0] - r[:, 0, 1]) / s], 1)
        elif i == 1:
            q[m] = np.stack([(r[:, 2, 1] - r[:, 1, 2]) / s, s / 4, (r[:, 0, 1] + r[:, 1, 0]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s], 1)
        elif i == 2:
            q[m] = np.stack([(r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, s / 4, (r[:, 1, 2] + r[:, 2, 1]) / s], 1)
        else:
            q[m] = np.stack([(r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s, (r[:, 1, 2] + r[:, 2, 1]) / s, s / 4], 1)
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    return q[0] if single else q


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a*b (w,x,y,z). a is (4,) or (N,4)."""
    a = np.broadcast_to(a, b.shape)
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def similarity_parts(M, tol: float = 2e-3) -> tuple[float, np.ndarray, np.ndarray]:
    """4x4 = [s R | t] -> (s, R, t). R is the nearest rotation (SVD).
    Allows relative error up to tol so matrices rounded to 6 decimals (like layout_v4.json) are accepted.
    Reflection (det<0) and shear (different scale per axis) cannot be expressed as quaternions, so ValueError."""
    M = np.asarray(M, np.float64)
    if M.shape != (4, 4) or not np.allclose(M[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError("must be a 4x4 homogeneous matrix (last row 0 0 0 1)")
    A = M[:3, :3]
    det = np.linalg.det(A)
    if det <= 0:
        raise ValueError("determinant <= 0 (reflection or degenerate) - cannot map to a 3DGS rotation")
    s = float(np.cbrt(det))
    U, _, Vt = np.linalg.svd(A / s)
    R = U @ Vt
    err = np.abs(A / s - R).max()
    if err > tol:
        raise ValueError(f"not a similarity transform (per-axis scale differs or sheared, error {err:.2e})")
    return s, R, M[:3, 3].copy()


# ---------------- SH rotation ----------------
# Constants and basis (with signs) from original 3DGS utils/sh_utils.py. Brush and LichtFeld write PLYs in the same basis.
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435]


def sh_basis(dirs: np.ndarray, l: int) -> np.ndarray:
    """(N,3) unit directions -> (N, 2l+1) degree-l basis values. Each term of eval_sh without the coefficient."""
    x, y, z = np.asarray(dirs, np.float64).T
    if l == 0:
        return np.full((len(x), 1), SH_C0)
    if l == 1:
        return np.stack([-SH_C1 * y, SH_C1 * z, -SH_C1 * x], 1)
    xx, yy, zz = x * x, y * y, z * z
    if l == 2:
        return np.stack([SH_C2[0] * x * y, SH_C2[1] * y * z, SH_C2[2] * (2 * zz - xx - yy),
                         SH_C2[3] * x * z, SH_C2[4] * (xx - yy)], 1)
    if l == 3:
        return np.stack([SH_C3[0] * y * (3 * xx - yy), SH_C3[1] * x * y * z, SH_C3[2] * y * (4 * zz - xx - yy),
                         SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy), SH_C3[4] * x * (4 * zz - xx - yy),
                         SH_C3[5] * z * (xx - yy), SH_C3[6] * x * (xx - 3 * yy)], 1)
    raise ValueError(f"SH degree {l} not supported (0-3)")


def eval_sh(coef: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """coef (N, 3, (d+1)^2) [channel, coef], dirs (N,3) unit dirs -> (N,3) color (before +0.5, same as sh_utils.eval_sh)."""
    nk = coef.shape[-1]
    d = int(round(np.sqrt(nk))) - 1
    B = np.concatenate([sh_basis(dirs, l) for l in range(d + 1)], 1)        # (N, nk)
    return np.einsum("nck,nk->nc", coef, B)


def _fib_dirs(n: int = 64) -> np.ndarray:
    """n directions spread evenly over the sphere (least-squares samples)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def sh_rotation(R: np.ndarray, l: int) -> np.ndarray:
    """Degree-l coefficient rotation matrix D ((2l+1)x(2l+1), orthogonal). For coefficient row vector c, c' = c @ D.T
    gives eval(c', R d) == eval(c, d). Same-degree bases are closed under rotation, so least squares on samples is exact:
    Y(R^T u) = Y(u) @ D  ->  c'·Y(u) = c·Y(R^T u) = (c @ D.T)·Y(u)."""
    U = _fib_dirs()
    D, *_ = np.linalg.lstsq(sh_basis(U, l), sh_basis(U @ np.asarray(R, np.float64), l), rcond=None)
    return D


def _rotate_sh(d: np.ndarray, R: np.ndarray) -> None:
    """Read f_rest (channel-major: f_rest_{c*K+k}) of structured array d by name and rotate by R (in place)."""
    K = _rest_count(d.dtype.names) // 3
    deg = int(round(np.sqrt(K + 1))) - 1
    start = 0                              # degree-l coefficients are k = l^2-1 .. (l+1)^2-2 within f_rest
    for l in range(1, deg + 1):
        m = 2 * l + 1
        D = sh_rotation(R, l)
        for c in range(3):
            keys = [f"f_rest_{c * K + start + j}" for j in range(m)]
            C = np.stack([d[k] for k in keys], 1).astype(np.float64)
            C = C @ D.T
            for j, k in enumerate(keys):
                d[k] = C[:, j]
        start += m


def transform(ply: GaussianPly, M, warn_sh: bool = True, inplace: bool = False) -> GaussianPly:
    """New PLY with similarity transform M (4x4) applied.
    Position p' = sR p + t, rotation q' = q_R * q, scale (log) + log s, normal n' = R n,
    SH higher order (f_rest, degree 1-3) rotated with sh_rotation (color seen from R d equals the original from d).
    (f_dc and opacity are unchanged by a similarity. warn_sh is a legacy argument, no longer used)
    inplace=True writes into ply.data (callers that own a fresh array: saves one copy of the file in memory)."""
    s, R, t = similarity_parts(M)
    d = ply.data if inplace else ply.data.copy()
    P = ply.xyz @ (s * R).T + t
    for i, k in enumerate("xyz"):
        d[k] = P[:, i]
    q = np.stack([d[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
    qn = quat_mul(mat_to_quat(R), q)
    for i in range(4):
        d[f"rot_{i}"] = qn[:, i]
    if s != 1.0:
        for i in range(3):
            d[f"scale_{i}"] = d[f"scale_{i}"].astype(np.float64) + np.log(s)
    if all(k in d.dtype.names for k in ("nx", "ny", "nz")):
        N = np.stack([d["nx"], d["ny"], d["nz"]], 1).astype(np.float64) @ R.T
        for i, k in enumerate(("nx", "ny", "nz")):
            d[k] = N[:, i]
    if ply.sh_degree > 0 and not np.allclose(R, np.eye(3), atol=1e-12):
        _rotate_sh(d, R)
    return GaussianPly(d, list(ply.comments))


# ---------------- statistics ----------------
def stats(ply: GaussianPly) -> dict:
    """stats.json values from CONTRACT.md section 4. Same definition as tools/ply_stats.py:
    translucent_ratio = fraction with sigmoid(opacity) < 0.5
    needle_ratio = fraction with longest axis / **middle axis** > 10 (per ply_stats.py code. CONTRACT says 'shortest axis',
    but recorded values (corridor 1 16.3% etc.) use the middle axis, so the code is followed)"""
    d = ply.data
    if len(d) == 0:
        return {"version": 1, "count": 0, "translucent_ratio": 0.0, "needle_ratio": 0.0}
    s = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1).astype(np.float64))
    s.sort(1)
    op = ply.opacity()
    ratio = s[:, 2] / np.maximum(s[:, 1], 1e-12)
    return {"version": 1, "count": int(len(d)),
            "translucent_ratio": round(float(np.mean(op < 0.5)), 4),
            "needle_ratio": round(float(np.mean(ratio > 10)), 4)}


# ---------------- merging large files ----------------
def _read_blocks(path, h: Header, rows: int):
    """(first row, fresh structured array) for each run of up to `rows` vertices of the PLY (32MB reads like read())."""
    need_all = h.count * h.dtype.itemsize
    with open(path, "rb") as f:
        f.seek(h.data_offset)
        got_all = 0
        for a in range(0, h.count, rows):
            arr = np.empty(min(rows, h.count - a), dtype=h.dtype)
            mv, need, got = memoryview(arr.view(np.uint8).reshape(-1)), arr.nbytes, 0
            while got < need:
                n = f.readinto(mv[got:min(got + (32 << 20), need)])
                if not n:
                    break
                got += n
            got_all += got
            if got < need:
                raise PlyError(f"{path}: not enough data ({got_all}/{need_all} bytes). Check that the file was fully "
                               "downloaded")
            yield a, arr


def merge_files(out: str | Path, items: list[tuple[str | Path, object]], comments: list[str] | None = None,
                warn_sh: bool = True, masks: list | None = None, chunk_rows: int = 1 << 20) -> dict:
    """Fit [(PLY path, 4x4 or None)] to common attributes, transform and write one out. Streams chunk_rows vertices at a
    time (read -> mask -> transform in place -> conform -> write; every step is per row, so the bytes equal a
    whole-file pass), so peak memory is a few chunks rather than ~3x the largest file.
    masks: per-file bool array of splats to keep, or None (all). Input files are untouched.
    Returns: {"count": total, "parts": [count each], "names": attributes}"""
    out = Path(out)
    heads = [read_header(p) for p, _ in items]
    masks = list(masks) if masks is not None else [None] * len(items)
    for (p, _), h, m in zip(items, heads, masks):
        if m is not None and (np.asarray(m).dtype != bool or len(m) != h.count):
            raise PlyError(f"{p}: mask must be a bool array of length {h.count}")
    dt = common_dtype([h.names for h in heads])
    total = sum(h.count if m is None else int(np.count_nonzero(m)) for h, m in zip(heads, masks))
    if comments is None:
        comments = heads[0].comments
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    parts = []
    try:
        with open(tmp, "wb") as f:
            f.write(_header_bytes(dt, total, comments))
            for (p, M), h, keep in zip(items, heads, masks):
                n_out = 0
                if M is not None:
                    similarity_parts(M)                  # a bad matrix fails even for an empty file (as before)
                for blk in _read_blocks(p, h, chunk_rows):
                    a, rows = blk
                    if keep is not None:
                        rows = rows[np.asarray(keep[a:a + len(rows)])]       # fancy index: a fresh array
                    ply = GaussianPly(rows, h.comments)
                    if M is not None:
                        ply = transform(ply, M, warn_sh=warn_sh, inplace=True)
                    f.write(np.ascontiguousarray(conform(ply.data, dt)).data)
                    n_out += ply.n
                    del ply, rows, blk
                parts.append(n_out)
        replace_retry(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"count": total, "parts": parts, "names": list(dt.names)}
