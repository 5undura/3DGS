"""GPU memory profiles: splat budgets per GPU size, and `gpu_profile: auto` detection.

Measured points (Brush 0.3.0, 1920 px): 8 GB (RTX 3060 Ti) section training 3M splats; 32 GB (RTX 5090) joint
training 15M splats over 7,192 images. The 12/16/24 GB joint budgets are interpolated, not measured: lower them in
project.yaml (joint.max_splats) if Brush runs out of memory, and please report what worked.
The 4gb / 6gb profiles (12-20) are guesses scaled down from the 8 GB measurement, NOT tested on real 4-6 GB cards:
fewer splats and a lower training resolution ("width", the longest image side the trainer is given). They are only
picked when the detected GPU has less than 8 GB (or set on purpose); 8 GB and up keep the measured settings.
"""
from __future__ import annotations

import os
import re
import subprocess

# section: cap for per-section training (min with the preset cap); joint: whole-building training budget
PROFILES: dict[str, dict[str, int]] = {
    "4gb": {"section": 1_000_000, "joint": 1_000_000, "width": 1280},     # untested guess (see above)
    "6gb": {"section": 2_000_000, "joint": 2_000_000, "width": 1600},     # untested guess (see above)
    "8gb": {"section": 3_000_000, "joint": 3_000_000},
    "12gb": {"section": 4_000_000, "joint": 5_000_000},
    "16gb": {"section": 4_000_000, "joint": 7_000_000},
    "24gb": {"section": 4_000_000, "joint": 10_000_000},
    "32gb": {"section": 4_000_000, "joint": 15_000_000},
}
NAMES = tuple(PROFILES) + ("auto",)
FALLBACK = "8gb"
SMALL = ("4gb", "6gb")          # below the measured 8 GB baseline (untested on real hardware)

_cache: dict[str, int | None] = {}


def detect_vram_gb(run=subprocess.run) -> int | None:
    """Total memory of the largest NVIDIA GPU in GB (nvidia-smi), None if unknown. Cached per process.
    INDOORGS_VRAM_GB=<n> overrides it (to try a smaller GPU's budgets on a big one)."""
    from . import legacy
    env = legacy.env("VRAM_GB")
    if env:
        try:
            return int(float(env))
        except ValueError:
            pass
    if "vram" in _cache:
        return _cache["vram"]
    gb = None
    from .colmap.runner import which_on_path
    exe = which_on_path("nvidia-smi")              # not shutil.which: Windows would try the current folder first
    if exe:
        try:
            r = run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=20)
            mib = [int(m) for m in re.findall(r"\d+", r.stdout or "")]
            if mib:
                gb = round(max(mib) / 1024)
        except (OSError, subprocess.SubprocessError, ValueError):
            gb = None
    _cache["vram"] = gb
    return gb


def profile_for(gb: int | None) -> str | None:
    if gb is None:
        return None
    if gb < 5:
        return "4gb"
    if gb < 8:
        return "6gb"
    if gb < 11:
        return "8gb"
    if gb < 15:
        return "12gb"
    if gb < 22:
        return "16gb"
    if gb < 30:
        return "24gb"
    return "32gb"


def resolve(profile: str, vram_gb: int | None = None, detect=detect_vram_gb) -> str:
    """Configured profile; "auto" -> from the detected GPU (8gb if none is found). INDOORGS_VRAM_GB wins over a
    configured profile too (it is set on purpose to try a smaller GPU)."""
    from . import legacy
    if legacy.env("VRAM_GB") and profile_for(detect()) is not None:
        return profile_for(detect())
    if profile != "auto":
        return profile if profile in PROFILES else FALLBACK
    return profile_for(vram_gb if vram_gb is not None else detect()) or FALLBACK


def joint_budget(profile: str, detect=detect_vram_gb) -> tuple[int, str]:
    """(splat budget, profile used) for whole-building training. The detected GPU wins when nvidia-smi answers, so an
    old project.yaml that says 8gb on a big GPU keeps the full budget; otherwise the configured profile."""
    found = profile_for(detect())
    used = found or resolve(profile, detect=lambda: None)
    return PROFILES[used]["joint"], used


def max_width(profile: str) -> int | None:
    """Training resolution limit of a (resolved) profile; None = no limit (8 GB and up: the preset's 1920)."""
    return PROFILES.get(profile, {}).get("width")
