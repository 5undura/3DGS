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
