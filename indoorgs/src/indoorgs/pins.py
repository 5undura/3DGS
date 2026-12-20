"""Pinned tool builds (docs/TOOLS_PIN.md) for `indoorgs check --verify` (P18-7): hash the configured programs and say
whether they are the exact builds IndoorGS was measured with. A mismatch is a warning, not an error (a newer or
self-built tool may work; a tampered one would also differ)."""
from __future__ import annotations

import hashlib
from pathlib import Path

# SHA256 of the program files inside the release zips (docs/TOOLS_PIN.md); keep both in sync
PINS = {
    "9418a14c93d4a5eec5eb33ebf48a917403b5faa7ab5d2232f23e50c206d9e427": ("colmap", "COLMAP 4.2.1 Windows CUDA colmap.exe"),
    "37e46cbf808b9983dd15a5f9a25328dbe43e7e06d53c4f59fbeaeb10e3a5b34a": ("brush", "Brush 0.3.0 Windows brush_app.exe"),
}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def program_file(tool: str, path: str | Path) -> Path:
    """The binary to hash: COLMAP.bat (release zip root) starts bin/colmap.exe next to it."""
    p = Path(path)
    if tool == "colmap" and p.suffix.lower() == ".bat":
        exe = p.parent / "bin" / "colmap.exe"
        if exe.is_file():
            return exe
    return p


def verify(tool: str, path: str | Path | None) -> tuple[str, str]:
    """(state, line): state "pinned" | "different" | "missing"."""
    if not path or not Path(path).is_file():
        return "missing", f"{tool}: not found, nothing to verify"
    f = program_file(tool, path)
    try:
        h = sha256(f)
    except OSError as e:
        return "missing", f"{tool}: cannot read {f} ({e})"
    hit = PINS.get(h)
    if hit and hit[0] == tool:
        return "pinned", f"{tool}: SHA256 matches the pinned build ({hit[1]})"
    return "different", (f"{tool}: SHA256 {h[:16]}… of {f.name} is not a pinned build (docs/TOOLS_PIN.md). Fine for "
                         "a newer or self-built tool (Linux builds are not pinned); otherwise download it again from "
                         "the release page")


def pinned_version(tool: str) -> str:
    """Version number of the pinned build of tool ("0.3.0" for brush), from the PINS descriptions; "" if not pinned.
    Train logs a warning when the detected version differs (the hash check stays in check --verify)."""
    import re
    for name, desc in PINS.values():
        if name == tool:
            m = re.search(r"\b(\d+\.\d+(?:\.\d+)*)\b", desc)
            if m:
                return m.group(1)
    return ""
