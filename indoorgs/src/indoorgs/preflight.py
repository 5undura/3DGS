"""Before `indoorgs run`: rough time and disk estimate for the stages about to run, and a free-space check.

Rates are from the 5th scan on an RTX 5090 (5 sections, 7,192 images; docs/TECH_REPORT.md 4-4) and are only a
guide: smaller GPUs train slower. COLMAP registration grows faster than linearly with image count: below 1,000 images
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


@dataclass
class Estimate:
    hours: float = 0.0
    gb: float = 0.0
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
    try:
        import cv2
        cap = cv2.VideoCapture(str(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return n or None
    except Exception:  # noqa: BLE001
        return None


def section_images(sec, paths, max_frames: int, root: Path = Path(".")) -> int:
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
        return min(n, limit) if n else limit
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
    imgs = {s.name: section_images(s, sp, cfg.extract.max_frames, project.root) for s, sp in project.sections()}
    total = sum(imgs.values())
    e = Estimate()
    per: dict[str, list[float]] = {}
    for sec, st in todo:
        key = st
        if st == "register" and cfg.register.mode == "external":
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
        acc[0] += h * n / 1000
        acc[1] += g * n / 1000
    for st, (h, g) in per.items():
        e.hours += h
        e.gb += g
        e.lines.append(f"  {st:9} ~{h:5.1f} h  ~{g:5.1f} GB")
    e.free_gb = free_gb(project.root)
    return e


def report(e: Estimate, out=print, forced: bool = False) -> None:
    if not e.lines:
        return
    out(f"rough estimate (RTX 5090 rates; slower on smaller GPUs): ~{e.hours:.1f} h, ~{e.gb:.0f} GB new files")
    for ln in e.lines:
        out(ln)
    if e.free_gb is not None:
        out(f"  free disk where the project is: {e.free_gb:.0f} GB")
    if not e.disk_ok:
        need = f"need about {e.gb * MARGIN:.0f} GB (estimate + 15%), have {e.free_gb:.0f} GB"
        out(f"warning: disk may run out ({need}); continuing because of --no-disk-check" if forced else
            f"not enough disk: {need}. Free space or move the project; or run with --no-disk-check to try anyway.")
