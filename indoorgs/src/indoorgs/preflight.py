"""Before `indoorgs run`: rough time and disk estimate for the stages about to run, and a free-space check.

Rates are from the 5th scan on an RTX 5090 (5 sections, 7,192 4K images; docs/TECH_REPORT.md 4-4) and are only a
guide. Disk is scaled by frame megapixels (1080p ~1/4 of 4K), training time by a rough GPU class factor (gpu_factor). COLMAP registration grows faster than linearly with image count: below 1,000 images
per section it is scaled by (n / 1,000)^2 (12-16 PC check: 236 / 300 images took 7 / 9 min, the linear rate said 50 /
63 min). Disk rates were checked against final_v3 the same day (docs/PC_VALIDATION.md 3).
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

GB = 1024 ** 3
# per stage: hours and GB, per 1,000 images of the section (section stages) or of the whole project (link/joint)
RATES = {
    "extract": (0.1, 3.0),           # 4K frames (~2.5 MB each); 1080p frames are ~10x smaller
    "register": (3.5, 2.0),          # COLMAP two-pass; register.mode external (LingBot) ~1 h
    "register_external": (1.0, 2.0),
    "walls": (0.05, 0.2),
    "train": (0.25, 1.2),
    "fill": (0.05, 1.0),
    "finetune": (0.05, 1.0),
    "merge": (0.02, 0.3),
    "link": (1.1, 4.5),              # BA on the CPU; 29 GB for 7,200 images (46 GB with link.keep_work)
    "link_keep": (1.1, 6.5),
    "joint": (0.07, 1.2),            # 26 min / ~9 GB for 7,200 images on a 5090
}
MARGIN = 1.15                        # ask for 15% more than the estimate
REF_MP = 3840 * 2160 / 1e6           # rates were measured on 4K frames
PIX_MAX = 8.0                         # time scale cap for very large frames (48 MP photos = 5.8 x 4K)
GPU_STAGES = {"train", "finetune", "joint"}
DISK_BY_PIXELS = {"extract", "register", "register_external", "train", "fill", "finetune", "link", "link_keep", "joint"}


def gpu_factor(vram_gb: float | None) -> float:
    """Training time relative to the RTX 5090 (32 GB) the rates come from. VRAM is only a proxy for speed and the
    smaller-GPU factors are rough guesses (smaller splat budgets partly offset slower cards)."""
    if not vram_gb:
        return 1.5
    if vram_gb >= 24:
        return 1.0
    if vram_gb >= 12:
        return 1.6
    return 2.5


def frame_megapixels(sec, paths, root: Path = Path(".")) -> float | None:
    """Megapixels of the section's frames: an extracted frame, else the first photo, else the video size."""
    import cv2
    cand = []
    try:
        cand = sorted(f for f in paths.frames.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))[:1]
    except OSError:
        pass
    if not cand and getattr(sec, "images", None) and Path(sec.images).is_dir():
        from .stages.extract import list_photos
        cand = list_photos(Path(sec.images))[:1]
    for f in cand:
        try:
            import numpy as np
            im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            if im is not None:
                return im.shape[0] * im.shape[1] * 16 / 1e6
        except (OSError, ValueError):
            pass
    v = getattr(sec, "video", "") or ""
    if v:
        v = Path(v) if Path(v).is_absolute() else Path(root) / v
        if v.is_file():
            from .videoprobe import quiet_opencv
            quiet_opencv()
            cap = cv2.VideoCapture(str(v))
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cap.release()
            if w > 0 and h > 0:                  # -1 for a file that is not a video
                return w * h / 1e6
    return None


@dataclass
class Estimate:
    hours: float = 0.0
    gb: float = 0.0
    note: str = "RTX 5090 rates at 4K"
    free_gb: float | None = None
    lines: list[str] = field(default_factory=list)

    @property
    def disk_ok(self) -> bool:
        return self.free_gb is None or self.free_gb >= self.gb * MARGIN


def video_frames(video: str, root: Path) -> int | None:
    v = Path(video)
    if not v.is_absolute():
        v = Path(root) / v
    if not v.is_file():
        return None
    from .videoprobe import frame_count
    n = frame_count(v)                     # 0 for a file that is not a video (OpenCV reports -1 frames)
    return n if n > 0 else None


def section_images(sec, paths, max_frames: int, root: Path = Path("."), max_photos: int = 0) -> int:
    """Frames on disk if extracted, else min(video frames, extract limit), else the limit (1,100 by default)."""
    limit = max_frames or 1100
    try:
        n = sum(1 for f in paths.frames.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    except OSError:
        n = 0
    if n:
        return n
    imp = getattr(sec, "import_model", None)
    if imp:
        d = Path(str(imp).replace("{section}", sec.name))
        d = d if d.is_absolute() else Path(root) / d
        try:
            n = sum(1 for f in (d / "images").iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        except OSError:
            n = 0
        if n:
            return n
    if getattr(sec, "images", None):
        from .stages.extract import list_photos
        n = len(list_photos(Path(sec.images))) if Path(sec.images).is_dir() else 0
        if not n:
            return limit
        return min(n, max_photos) if max_photos else n       # all photos are kept by default (not max_frames)
    vf = video_frames(getattr(sec, "video", "") or "", root)
    return min(vf, limit) if vf else limit


def free_gb(path: Path) -> float | None:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / GB
    except OSError:
        return None


def estimate(project, todo: list[tuple[str, str]]) -> Estimate:
    """todo: (section or '*', stage) pairs that will run (cli._todo)."""
    cfg = project.cfg
    imgs = {s.name: section_images(s, sp, cfg.extract.max_frames, project.root,
                                         int(getattr(cfg.extract, "max_photos", 0) or 0)) for s, sp in project.sections()}
    total = sum(imgs.values())
    mp = {s.name: frame_megapixels(s, sp, project.root) for s, sp in project.sections()}
    pix = {k: min(PIX_MAX, max(0.05, (v or REF_MP) / REF_MP)) for k, v in mp.items()}
    pix_all = (sum(pix[k] * imgs[k] for k in imgs) / total) if total else 1.0
    from . import gpu
    vram = gpu.detect_vram_gb()
    gf = gpu_factor(vram)
    e = Estimate()
    known = [v for v in mp.values() if v]
    e.note = (f"scaled from RTX 5090 / 4K rates for {f'{vram} GB GPU' if vram else 'unknown GPU'}"
              + (f", ~{sum(known) / len(known):.1f} MP frames" if known else ""))
    per: dict[str, list[float]] = {}
    for sec, st in todo:
        key = st
        if st == "register" and cfg.register.mode in ("external", "self"):
            key = "register_external"
        if st == "link" and getattr(cfg.link, "keep_work", False):
            key = "link_keep"
        if key not in RATES:
            continue
        n = total if sec == "*" else imgs.get(sec, 0)
        h, g = RATES[key]
        if st == "joint" and getattr(cfg.joint, "holdout_frac", 0) > 0:
            h, g = 2 * h, 2 * g
        acc = per.setdefault(st, [0.0, 0.0])
        if key.startswith("register") and sec != "*" and n < 1000:
            h *= n / 1000                     # superlinear below 1,000 images (module docstring)
        if st in GPU_STAGES:
            h *= gf
        if key in DISK_BY_PIXELS:
            g *= pix_all if sec == "*" else pix.get(sec, 1.0)
        acc[0] += max(0.0, h * n / 1000)      # never a negative estimate ("~-0.0 h")
        acc[1] += max(0.0, g * n / 1000)
    for st, (h, g) in per.items():
        e.hours += h
        e.gb += g
        e.lines.append(f"  {st:9} ~{h:5.1f} h  ~{g:5.1f} GB")
    e.free_gb = free_gb(project.root)
    return e


def report(e: Estimate, out=print, forced: bool = False) -> None:
    if not e.lines:
        return
    out(f"rough estimate ({e.note}): ~{e.hours:.1f} h, ~{e.gb:.0f} GB new files")
    for ln in e.lines:
        out(ln)
    if e.free_gb is not None:
        out(f"  free disk where the project is: {e.free_gb:.0f} GB")
    if not e.disk_ok:
        need = f"need about {e.gb * MARGIN:.0f} GB (estimate + 15%), have {e.free_gb:.0f} GB"
        out(f"warning: disk may run out ({need}); continuing because of --no-disk-check" if forced else
            f"not enough disk: {need}. Free space or move the project; or run with --no-disk-check to try anyway.")
