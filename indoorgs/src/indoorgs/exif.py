"""Minimal JPEG EXIF reader (no Pillow): camera model and focal length, to spot photo folders that mix cameras or
lenses (P14-4: COLMAP gets one camera per section, so mixed intrinsics break registration)."""
from __future__ import annotations

import struct
from pathlib import Path

MODEL, MAKE, EXIF_IFD, FOCAL, FOCAL35 = 0x0110, 0x010F, 0x8769, 0x920A, 0xA405
HEAD = 256 * 1024          # EXIF sits in APP1 within the first 64 KB; read a little more for safety


def _app1(data: bytes) -> bytes | None:
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return None
        mk = data[i + 1]
        if mk in (0xD9, 0xDA):           # end / start of scan: no EXIF before the image data
            return None
        ln = struct.unpack(">H", data[i + 2:i + 4])[0]
        seg = data[i + 4:i + 2 + ln]
        if mk == 0xE1 and seg[:6] == b"Exif\0\0":
            return seg[6:]
        i += 2 + ln
    return None


def _ifd(t: bytes, off: int, bo: str) -> dict[int, object]:
    out: dict[int, object] = {}
    if off + 2 > len(t):
        return out
    n = struct.unpack(bo + "H", t[off:off + 2])[0]
    for k in range(min(n, 512)):
        e = off + 2 + 12 * k
        if e + 12 > len(t):
            break
        tag, typ, cnt = struct.unpack(bo + "HHI", t[e:e + 8])
        raw = t[e + 8:e + 12]
        try:
            if typ == 2:                                  # ASCII
                p = e + 8 if cnt <= 4 else struct.unpack(bo + "I", raw)[0]
                out[tag] = t[p:p + cnt].split(b"\0")[0].decode("ascii", "replace").strip()
            elif typ == 3:                                # SHORT
                out[tag] = struct.unpack(bo + "H", raw[:2])[0]
            elif typ == 4:                                # LONG
                out[tag] = struct.unpack(bo + "I", raw)[0]
            elif typ in (5, 10):                          # (S)RATIONAL
                p = struct.unpack(bo + "I", raw)[0]
                a, b = struct.unpack(bo + ("II" if typ == 5 else "ii"), t[p:p + 8])
                out[tag] = a / b if b else None
        except (struct.error, IndexError):
            continue
    return out


def camera_info(path: Path) -> dict:
    """{"make", "model", "focal" (mm), "focal35"} for a JPEG; missing fields (or a PNG / no EXIF) are left out."""
    try:
        with open(path, "rb") as f:
            t = _app1(f.read(HEAD))
    except OSError:
        return {}
    if not t or t[:2] not in (b"II", b"MM"):
        return {}
    bo = "<" if t[:2] == b"II" else ">"
    try:
        ifd0 = _ifd(t, struct.unpack(bo + "I", t[4:8])[0], bo)
        ex = _ifd(t, ifd0[EXIF_IFD], bo) if isinstance(ifd0.get(EXIF_IFD), int) else {}
    except struct.error:
        return {}
    out = {"make": ifd0.get(MAKE), "model": ifd0.get(MODEL), "focal": ex.get(FOCAL), "focal35": ex.get(FOCAL35)}
    want = {"make": str, "model": str, "focal": (int, float), "focal35": (int, float)}   # a tag of the wrong type = absent
    return {k: v for k, v in out.items()
            if isinstance(v, want[k]) and not isinstance(v, bool) and v not in ("", 0) and v == v}


def camera_key(info: dict) -> tuple | None:
    """Group key (model, focal mm to 0.1[, 35 mm-equivalent focal to 1 mm]) or None when the photo has neither model
    nor focal. The 35 mm equivalent tells a phone's digital zoom (2x crop: same lens and focal length, twice the
    equivalent) from its 1x shots, which need their own camera."""
    if not info.get("model") and not info.get("focal"):
        return None
    f = info.get("focal")
    k = (info.get("model") or "?", round(float(f), 1) if f else None)
    return (*k, round(float(info["focal35"]))) if info.get("focal35") else k
