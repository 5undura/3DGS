"""Read a 3DGS PLY: plain (x, y, z, f_dc_*, opacity, scale_*, rot_*) or SuperSplat/PlayCanvas compressed
(elements chunk + vertex with packed_position / packed_rotation / packed_scale / packed_color, optional sh).

  load(path) -> plyio.GaussianPly with brush_names(0) fields (DC color only; higher SH is dropped)
  compress(ply, path)  writes the compressed layout (used by the tests to make a small scene)

Compressed layout (256 splats per chunk):
  position 11/10/11 bits and scale 11/10/11 bits, lerped between the chunk min/max (scale is log scale)
  rotation 2 bits for the index of the largest of rot_0..rot_3, then the other three in 10 bits each, in [-1/sqrt2, 1/sqrt2]
  color 8/8/8/8 bits r, g, b, opacity; r, g, b lerped between chunk min_r..max_r when the chunk has them, else 0..1
  f_dc = (color - 0.5) / SH_C0, opacity = logit(a)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from indoorgs import plyio

SH_C0 = 0.28209479177387814
CHUNK = 256
_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
      "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
      "double": "f8", "float64": "f8"}


def read_elements(path) -> dict[str, np.ndarray]:
    """All elements of a binary little endian PLY (no list properties) -> {element: structured array}."""
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if end < 0:
        raise plyio.PlyError(f"{path}: no end_header")
    head = raw[:end].decode("ascii", "replace").splitlines()
    pos = end + len(b"end_header")
    pos += 2 if raw[pos:pos + 2] == b"\r\n" else 1
    if not any(h.startswith("format binary_little_endian") for h in head):
        raise plyio.PlyError(f"{path}: only binary_little_endian PLY is supported")
    elems: list[tuple[str, int, list]] = []
    for h in head:
        p = h.split()
        if p[:1] == ["element"]:
            elems.append((p[1], int(p[2]), []))
        elif p[:1] == ["property"]:
            if p[1] == "list":
                raise plyio.PlyError(f"{path}: list property {p[-1]} is not supported")
            elems[-1][2].append((p[2], "<" + _T[p[1]]))
    out = {}
    for name, n, props in elems:
        dt = np.dtype(props)
        out[name] = np.frombuffer(raw, dt, n, pos).copy()
        pos += n * dt.itemsize
    return out


def _unorm(v, bits):
    return (v & ((1 << bits) - 1)).astype(np.float64) / ((1 << bits) - 1)


def _lerp(a, b, t):
    return a + (b - a) * t


def is_compressed(path) -> bool:
    with open(path, "rb") as f:
        head = f.read(4096)
    return b"element chunk" in head and b"packed_position" in head


def load(path) -> plyio.GaussianPly:
    if not is_compressed(path):
        src = plyio.read(path)
        out = plyio.make(src.n, plyio.brush_names(0))
        for k in out.names:
            out.data[k] = src.data[k]
        return out
    e = read_elements(path)
    ch, v = e["chunk"], e["vertex"]
    n = len(v)
    c = np.arange(n) // CHUNK
    if n and len(ch) < c[-1] + 1:
        raise plyio.PlyError(f"{path}: {len(ch)} chunks for {n} splats")
    out = plyio.make(n, plyio.brush_names(0))
    d = out.data
    p = v["packed_position"].astype(np.uint32)
    for ax, (sh, bits) in zip("xyz", ((21, 11), (11, 10), (0, 11))):
        d[ax] = _lerp(ch[f"min_{ax}"][c], ch[f"max_{ax}"][c], _unorm(p >> sh, bits))
    s = v["packed_scale"].astype(np.uint32)
    for i, (ax, (sh, bits)) in enumerate(zip("xyz", ((21, 11), (11, 10), (0, 11)))):
        d[f"scale_{i}"] = _lerp(ch[f"min_scale_{ax}"][c], ch[f"max_scale_{ax}"][c], _unorm(s >> sh, bits))
    r = v["packed_rotation"].astype(np.uint32)
    norm = np.sqrt(2.0)
    abc = np.stack([(_unorm(r >> sh, 10) - 0.5) * norm for sh in (20, 10, 0)], 1)
    m = np.sqrt(np.maximum(1.0 - (abc ** 2).sum(1), 0.0))
    big = (r >> 30).astype(np.int64)
    q = np.empty((n, 4))
    for k in range(4):
        sel = big == k
        others = [j for j in range(4) if j != k]
        q[sel, k] = m[sel]
        q[np.ix_(sel, others)] = abc[sel]
    for i in range(4):
        d[f"rot_{i}"] = q[:, i]
    col = v["packed_color"].astype(np.uint32)
    rgba = [_unorm(col >> sh, 8) for sh in (24, 16, 8, 0)]
    names = ch.dtype.names
    for i, ax in enumerate("rgb"):
        t = rgba[i]
        if f"min_{ax}" in names:
            t = _lerp(ch[f"min_{ax}"][c], ch[f"max_{ax}"][c], t)
        d[f"f_dc_{i}"] = (t - 0.5) / SH_C0
    a = np.clip(rgba[3], 1e-6, 1 - 1e-6)
    d["opacity"] = np.log(a / (1 - a))
    return out


def compress(ply: plyio.GaussianPly, path) -> Path:
    """Write ply in the compressed layout (with chunk color ranges)."""
    d = ply.data
    n = ply.n
    nc = (n + CHUNK - 1) // CHUNK
    c = np.arange(n) // CHUNK
    cf = ["min_x", "min_y", "min_z", "max_x", "max_y", "max_z", "min_scale_x", "min_scale_y", "min_scale_z",
          "max_scale_x", "max_scale_y", "max_scale_z", "min_r", "min_g", "min_b", "max_r", "max_g", "max_b"]
    ch = np.zeros(nc, np.dtype([(k, "<f4") for k in cf]))

    def ranges(vals, lo, hi):
        mn = np.full(nc, np.inf)
        mx = np.full(nc, -np.inf)
        np.minimum.at(mn, c, vals)
        np.maximum.at(mx, c, vals)
        ch[lo], ch[hi] = mn, mx
        span = np.maximum(ch[hi][c] - ch[lo][c], 1e-12)
        return np.clip((vals - ch[lo][c]) / span, 0, 1)

    def pack(t3, f=lambda t, b: np.round(t * ((1 << b) - 1)).astype(np.uint32)):
        return (f(t3[0], 11) << 21) | (f(t3[1], 10) << 11) | f(t3[2], 11)

    pos = pack([ranges(d[ax].astype(np.float64), f"min_{ax}", f"max_{ax}") for ax in "xyz"])
    sca = pack([ranges(d[f"scale_{i}"].astype(np.float64), f"min_scale_{ax}", f"max_scale_{ax}")
                for i, ax in enumerate("xyz")])
    q = np.stack([d[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    big = np.argmax(np.abs(q), 1)
    q *= np.sign(q[np.arange(n), big])[:, None]
    rot = big.astype(np.uint32) << 30
    for k in range(4):
        sel = big == k
        others = [j for j in range(4) if j != k]
        for slot, j in zip((20, 10, 0), others):
            u = np.clip(q[sel, j] / np.sqrt(2.0) + 0.5, 0, 1)
            rot[sel] |= np.round(u * 1023).astype(np.uint32) << slot
    rgb = [ranges(np.clip(0.5 + SH_C0 * d[f"f_dc_{i}"].astype(np.float64), 0, 1), f"min_{ax}", f"max_{ax}")
           for i, ax in enumerate("rgb")]
    a = 1.0 / (1.0 + np.exp(-d["opacity"].astype(np.float64)))
    u8 = [np.round(t * 255).astype(np.uint32) for t in (*rgb, a)]
    col = (u8[0] << 24) | (u8[1] << 16) | (u8[2] << 8) | u8[3]
    vt = np.zeros(n, np.dtype([("packed_position", "<u4"), ("packed_rotation", "<u4"), ("packed_scale", "<u4"),
                               ("packed_color", "<u4")]))
    vt["packed_position"], vt["packed_rotation"], vt["packed_scale"], vt["packed_color"] = pos, rot, sca, col
    head = ["ply", "format binary_little_endian 1.0", f"element chunk {nc}"]
    head += [f"property float {k}" for k in cf]
    head += [f"element vertex {n}"] + [f"property uint {k}" for k in vt.dtype.names] + ["end_header"]
    path = Path(path)
    path.write_bytes(("\n".join(head) + "\n").encode("ascii") + ch.tobytes() + vt.tobytes())
    return path
