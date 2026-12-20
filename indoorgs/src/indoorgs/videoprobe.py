"""Open a video once to see whether it can be read, without OpenCV / FFmpeg printing to the console.

A file named .mp4 that is not a video made FFmpeg print "moov atom not found" every time it was opened (check,
estimate, extract). OPENCV_FFMPEG_LOGLEVEL is read when a capture is opened, so setting it here (unless the user set
it) is enough, also after cv2 was imported.
"""
from __future__ import annotations

import os
from pathlib import Path


def quiet_opencv() -> None:
    """Hide FFmpeg's demuxer messages and OpenCV's info/warning lines (a user-set value is kept)."""
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")      # AV_LOG_QUIET
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")


def frame_count(path: str | Path) -> int:
    """Frames in the video (header count, or 1 if only a first frame could be read); 0 = not a readable video."""
    quiet_opencv()
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n > 0:
            return n
        ok, _ = cap.read()
        return 1 if ok else 0
    except Exception:  # noqa: BLE001 - a broken file must read as "not a video", not crash check
        return 0
    finally:
        cap.release()


NOT_A_VIDEO = "not a readable video (no frames could be read; check that the file plays)"


HDR_TRANSFERS = {"arib-std-b67": "HLG", "smpte2084": "PQ / HDR10"}
HDR_NOTE = ("warning: HDR video ({kind}): colors may look washed out in the frames and the splat (no tone mapping "
            "is done). Record in SDR, or convert to SDR first (e.g. ffmpeg with zscale/tonemap)")


def color_transfer(path: str | Path, ffprobe: str | None = None) -> str | None:
    """color_transfer of the first video stream via ffprobe (None if ffprobe is missing or says nothing)."""
    import shutil
    import subprocess
    exe = ffprobe or shutil.which("ffprobe")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
                            "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    v = (r.stdout or "").strip().splitlines()
    return v[0].strip() if r.returncode == 0 and v and v[0].strip() else None


def hdr_note(path: str | Path, ffprobe: str | None = None) -> str | None:
    """Warning line for HLG / PQ (HDR) video, else None."""
    kind = HDR_TRANSFERS.get((color_transfer(path, ffprobe) or "").lower())
    return HDR_NOTE.format(kind=kind) if kind else None
