"""Read external poses (camera poses produced by an external SLAM / learned model). numpy only (PIL or OpenCV to read
image size).

Two formats are read now (read_external picks automatically):
1) LingBot-Map 2.0 (Robbyant, github.com/Robbyant/lingbot-map-v2, weights robbyant/lingbot-map-v2-base-streaming)
   output folder of `infer.py --images <folder> --output <new folder>`. **CC BY-NC 4.0 (non-commercial)**:
   research/testing only. Output format (checked by reading lingbot_map2/utils/cli.py, load_fn.py, pose_enc.py, cloned
   2026-12-02):
   - manifest.json: status ("running" | "failed" | "complete"), image_paths (input order = natural file-name order),
     input_wh [w, h] (processing size, default 512x288), pose_convention "C2W", scene_scale "arbitrary",
     completed_outputs [npz names]
   - <start:06d>_<end:06d>.npz: poses_c2w [N,4,4], intrinsics [N,3,3] (processing size, principal point = center W/2,
     H/2), raw_indices [N] (image_paths indices), depth [N,h,w,1], depth_conf [N,h,w] (processing size, same arbitrary
     scale as pose translation, z depth = along the optical axis. Absent with --no-depth. Read separately by
     read_lingbot_depth), (frame_indices, pose_enc not read)
   - camera axes OpenCV (x right, y down, z forward) = same as COLMAP camera. First batch is scale_frames(8) images,
     then 1 at a time
   - images are "cover" resized + center cropped (cover_resize): s = max(w/W, h/H), shrink to round(W s) x round(H s),
     then center w x h. 4K 16:9 -> 512x288 has no crop. Intrinsics are converted back to the original size (rescale_K)
   - public weights are an online model without loop correction (GCR) -> drift may remain on revisits
   LingBot-Map 1.0 (github.com/Robbyant/lingbot-map, Apache-2.0 code and weights, docs/LINGBOT_V1.md) writes per-frame
   npz files instead; lingbot_v1.convert turns them into this same layout with manifest "lingbot_version": 1 and
   "resize": "width_crop14" (1.0 resizes to width 518, height rounded to a multiple of 14, then center-crops the
   height to 518 if taller: cover_crop handles both)
2) generic JSON (for other external poses, written by write_pose_json):
   {"version": 1, "source": "...", "frames": [{"image": "f_00001_000000.jpg", "c2w": 4x4, "K": 3x3 (optional, original
   size)}],
    "image_wh": [W, H] (optional)}

Returned poses are all c2w (camera -> world, OpenCV camera axes). Scale and origin are arbitrary per source (scene_scale
arbitrary).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LINGBOT_MANIFEST = "manifest.json"
# np.load of a truncated / damaged npz (zip): BadZipFile, EOFError, OSError, ValueError (bad header), KeyError,
# zlib.error (damaged compressed member)
NPZ_ERRORS = (zipfile.BadZipFile, EOFError, OSError, ValueError, KeyError, zlib.error)
POSE_JSON = "poses.json"
# depth digest written by the poses stage inside the LingBot output folder (every k images, float16)
DEPTH_STORE = "indoorgs_depth.npz"
_NPZ_RE = re.compile(r"^(\d{6})_(\d{6})\.npz$")
RESIZE_COVER = "cover"            # LingBot-Map 2.0 load_fn.cover_resize (default when a manifest names none)
RESIZE_V1 = "width_crop14"        # LingBot-Map 1.0 load_and_preprocess_images(mode="crop", patch_size=14)
RESIZES = (RESIZE_COVER, RESIZE_V1)
LICENSE_V2 = "CC BY-NC 4.0 (LingBot-Map 2.0, non-commercial)"
LICENSE_V1 = "Apache-2.0 (LingBot-Map 1.0 code and weights)"


class ExternalPoseError(ValueError):
    """Cannot read external poses."""


@dataclass
class ExternalPoses:
    source: str                                  # "lingbot" | "json"
    names: list[str]                             # input order
    c2w: dict[str, np.ndarray]                   # name -> 4x4
    K: dict[str, np.ndarray] = field(default_factory=dict)   # name -> 3x3 (original image size; empty dict if none)
    image_wh: tuple[int, int] | None = None      # original image size (reference for K)
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.c2w)

    def arrays(self, names: list[str] | None = None) -> tuple[list[str], np.ndarray, np.ndarray]:
        """(present names, R_wc (n,3,3), C (n,3)). If names is given, only those present, in that order."""
        nm = [n for n in (self.names if names is None else names) if n in self.c2w]
        if not nm:
            return [], np.zeros((0, 3, 3)), np.zeros((0, 3))
        T = np.array([self.c2w[n] for n in nm], float)
        return nm, T[:, :3, :3].copy(), T[:, :3, 3].copy()

    def focal(self) -> float | None:
        """Median focal length at original size (mean of fx, fy). None if no K."""
        if not self.K:
            return None
        f = np.array([0.5 * (k[0, 0] + k[1, 1]) for k in self.K.values()], float)
        f = f[np.isfinite(f) & (f > 0)]          # one diverged K (nan) must not turn the focal into nan
        return float(np.median(f)) if f.size else None

    def scale_K_to(self, wh: tuple[int, int]) -> None:
        """K relative to original image size wh (register calls it with the DB camera size). For processing-size K, undo
        cover/crop; for another reference size, scale by ratio. Generic JSON K with unknown reference size is left as is
        and only wh is recorded."""
        wh = (int(wh[0]), int(wh[1]))
        if self.K and self.image_wh != wh:
            in_wh = self.info.get("input_wh")
            if self.info.get("K_scaled") is False and in_wh and in_wh[0] > 0:
                rs = self.info.get("resize", RESIZE_COVER)
                self.K = {n: rescale_K(k, wh, tuple(in_wh), rs) for n, k in self.K.items()}
            elif self.image_wh:
                S = np.diag([wh[0] / self.image_wh[0], wh[1] / self.image_wh[1], 1.0])
                self.K = {n: S @ k for n, k in self.K.items()}
            self.info["K_scaled"] = True
        self.image_wh = wh
        self.info["image_wh"] = list(wh)

    def fingerprint(self) -> str:
        """Pose content fingerprint (for register's done marker: if external poses change, redo from pair
        candidates)."""
        h = hashlib.sha1(self.source.encode())
        v = (self.info or {}).get("lingbot_version")
        if v not in (None, 2):            # 1.0 vs 2.0 poses are different poses (2.0 fingerprints stay as before)
            h.update(f"|lingbot_version={v}".encode())
        for n in sorted(self.c2w):
            h.update(n.encode())
            h.update(np.round(self.c2w[n], 6).astype("<f8").tobytes())
        return h.hexdigest()


def basename(p: str) -> str:
    """File name only, for both Windows and Linux (WSL) paths."""
    return re.split(r"[\\/]", str(p))[-1]


def cover_crop(raw_wh: tuple[int, int], out_wh: tuple[int, int],
               resize: str = RESIZE_COVER) -> tuple[float, float, int, int]:
    """Same computation as LingBot load_fn.cover_resize: (sx, sy, left, top). sx = resized width / original width (sx,
    sy differ slightly due to rounding). resize RESIZE_V1: LingBot-Map 1.0 crop mode (lingbot_map/utils/load_fn.py
    load_and_preprocess_images): width -> w, height -> round(H w / W / 14) * 14, then the height center-cropped to w if
    taller (portrait). If the processing height does not match that rule (other --patch_size), plain ratio scaling."""
    W, H = map(int, raw_wh)
    w, h = map(int, out_wh)
    if resize == RESIZE_V1:
        rh = int(round(H * (w / W) / 14) * 14)
        if rh > w and h == w:
            return w / W, rh / H, 0, (rh - w) // 2
        if rh != h:
            rh = h
        return w / W, rh / H, 0, 0
    s = max(w / W, h / H)
    rw, rh = round(W * s), round(H * s)
    return rw / W, rh / H, (rw - w) // 2, (rh - h) // 2


def crop_kept(raw_wh: tuple[int, int], out_wh: tuple[int, int],
              resize: str = RESIZE_COVER) -> tuple[float, float]:
    """Share of the original width and height LingBot sees after its cover resize + center crop (1, 1 = all)."""
    sx, sy, _, _ = cover_crop(raw_wh, out_wh, resize)
    W, H = map(int, raw_wh)
    w, h = map(int, out_wh)
    return min(1.0, w / (W * sx)), min(1.0, h / (H * sy))


CROP_WARN = 0.6     # LingBot keeps less than this share of the width or height (portrait video into 512x288)


def crop_note(ep) -> str | None:
    """Warning when LingBot saw only a band of each image (portrait video: ~32% of the height). None if fine."""
    kept = (ep.info or {}).get("crop_kept")
    if not kept or min(kept) >= CROP_WARN:
        return None
    side = "height" if kept[1] < kept[0] else "width"
    return (f"warning: LingBot saw only {min(kept):.0%} of the image {side} (input {ep.info.get('image_wh')} cropped "
            f"to {ep.info.get('input_wh')}, e.g. portrait video): its poses rest on a narrow band of each frame. "
            "Prefer register.mode two_pass or self for this section")


def pose_notes(ep) -> list[str]:
    """Warnings worth logging after reading external poses: narrow crop, frames dropped for nan/inf poses."""
    out = []
    note = crop_note(ep)
    if note:
        out.append(note)
    nb = (ep.info or {}).get("nonfinite_dropped")
    if nb:
        out.append(f"warning: {nb} LingBot poses with nan/inf left out (e.g. {ep.info.get('nonfinite_examples')}); "
                   "those images get no external pose")
    ni = (ep.info or {}).get("invalid_dropped")
    if ni:
        out.append(f"warning: {ni} LingBot poses that are not rotations left out (e.g. {ep.info.get('invalid_examples')});"
                   " those images get no external pose")
    nk = (ep.info or {}).get("bad_K_dropped")
    if nk:
        out.append(f"warning: {nk} LingBot intrinsics with nan/inf or a focal <= 0 ignored (focal from the others)")
    return out


def rescale_K(K: np.ndarray, raw_wh: tuple[int, int], out_wh: tuple[int, int],
              resize: str = RESIZE_COVER) -> np.ndarray:
    """K at processing size (out_wh) -> K at original size (raw_wh). Pixel-corner coordinates (same as COLMAP, principal
    point W/2 = center): original x = (processing x + left) / sx."""
    sx, sy, left, top = cover_crop(raw_wh, out_wh, resize)
    K = np.asarray(K, float)
    out = np.eye(3)
    out[0, 0] = K[0, 0] / sx
    out[1, 1] = K[1, 1] / sy
    out[0, 1] = K[0, 1] / sx
    out[0, 2] = (K[0, 2] + left) / sx
    out[1, 2] = (K[1, 2] + top) / sy
    return out


def image_size(path: Path) -> tuple[int, int] | None:
    """Image size (w, h). None if unreadable."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:  # noqa: BLE001
        pass
    try:
        import cv2
        a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return None if a is None else (int(a.shape[1]), int(a.shape[0]))
    except Exception:  # noqa: BLE001
        return None


def _check_pose(T: np.ndarray, what: str) -> np.ndarray:
    """Check 4x4 c2w + project rotation to the nearest rotation matrix (SVD). ExternalPoseError if invalid."""
    T = np.asarray(T, float)
    if T.shape == (3, 4):
        T = np.vstack([T, [0, 0, 0, 1.0]])
    if T.shape != (4, 4):
        raise ExternalPoseError(f"{what}: pose shape is {T.shape} (must be 4x4)")
    if not np.all(np.isfinite(T)):
        raise ExternalPoseError(f"{what}: pose contains nan/inf")
    R = T[:3, :3]
    U, S, Vt = np.linalg.svd(R)
    if np.linalg.det(U @ Vt) < 0 or S.min() < 0.5 or S.max() > 2.0:
        raise ExternalPoseError(f"{what}: not a rotation matrix (singular values {np.round(S, 3).tolist()})")
    T = T.copy()
    T[:3, :3] = U @ Vt
    return T


def read_lingbot(out_dir: Path, image_wh: tuple[int, int] | None = None, frames_dir: Path | None = None,
                 allow_incomplete: bool = False) -> ExternalPoses:
    """LingBot-Map 2.0 output folder -> ExternalPoses (names = file names of manifest image_paths).
    image_wh: original image size. If missing, read from frames_dir/<name> or the first image at a manifest path (if
    unreadable, K stays at processing size, info["K_scaled"] = False). allow_incomplete: read available npz even if
    status is not complete (to inspect interrupted runs)."""
    d = Path(out_dir)
    mf = d / LINGBOT_MANIFEST
    if not d.is_dir():
        raise ExternalPoseError(f"LingBot output folder not found: {d}")
    if not mf.is_file():
        raise ExternalPoseError(f"{mf} missing: not a LingBot infer.py --output folder")
    try:
        man = json.loads(mf.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ExternalPoseError(f"Cannot read {mf} (JSON error {e})") from None
    status = man.get("status")
    if status != "complete" and not allow_incomplete:
        why = {"running": "still running or interrupted", "failed": f"failed ({man.get('error', '')})"}.get(
            status, f"status {status!r}")
        raise ExternalPoseError(f"LingBot run did not finish: {why}. Rerun and check that status is complete ({mf})")
    conv = man.get("pose_convention")
    if conv not in (None, "C2W"):
        raise ExternalPoseError(f"pose_convention {conv!r}: only C2W is supported")
    paths = man.get("image_paths") or []
    if not paths:
        raise ExternalPoseError(f"{mf}: image_paths is empty")
    names = [basename(p) for p in paths]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})[:5]
        raise ExternalPoseError(f"Duplicate input image names {dup} (check whether multiple folders were mixed)")
    in_wh = tuple(int(v) for v in (man.get("input_wh") or (0, 0)))
    version = man.get("lingbot_version", 2)
    resize = man.get("resize", RESIZE_COVER)
    if resize not in RESIZES:
        raise ExternalPoseError(f"{mf}: resize {resize!r} is not one IndoorGS knows ({', '.join(RESIZES)})")
    files = man.get("completed_outputs") or sorted(p.name for p in d.glob("*.npz") if _NPZ_RE.match(p.name))
    c2w: dict[str, np.ndarray] = {}
    Kp: dict[str, np.ndarray] = {}
    bad: list[str] = []                       # frames whose pose has nan/inf: dropped, not fatal
    invalid: list[str] = []                   # frames whose 3x3 block is not a rotation: dropped the same way
    bad_K = 0                                 # intrinsics with nan/inf or focal <= 0: ignored (pose kept)
    for fn in files:
        p = d / fn
        if not p.is_file():
            raise ExternalPoseError(f"{fn} listed in manifest is missing (lost when moving the output folder?)")
        try:
            with np.load(p, allow_pickle=False) as z:
                if "poses_c2w" not in z.files:
                    raise ExternalPoseError(
                        f"{fn}: no poses_c2w (keys {sorted(z.files)[:6]}). This is not LingBot-Map 2.0 infer.py "
                        "output as IndoorGS reads it (older lingbot-map or a changed format?): update the "
                        "lingbot-map-v2 clone (experiments/lingbot/README.md) and run LingBot again")
                P = np.asarray(z["poses_c2w"], float)
                Ks = np.asarray(z["intrinsics"], float) if "intrinsics" in z.files else None
                if "raw_indices" in z.files:
                    idx = np.asarray(z["raw_indices"], int).reshape(-1)
                else:
                    m = _NPZ_RE.match(fn)
                    if not m:
                        raise ExternalPoseError(f"{fn}: no raw_indices and name is not <start>_<end>.npz")
                    idx = np.arange(int(m.group(1)), int(m.group(2)))
        except ExternalPoseError:
            raise
        except NPZ_ERRORS as e:
            raise ExternalPoseError(f"{fn}: cannot read ({type(e).__name__}: {e}); the file is truncated or damaged "
                                    "(copy interrupted, disk full?). Run LingBot again") from None
        if P.ndim != 3 or len(P) != len(idx):
            raise ExternalPoseError(f"{fn}: poses_c2w {P.shape} does not match {len(idx)} indices")
        if Ks is not None and len(Ks) != len(P):
            raise ExternalPoseError(f"{fn}: intrinsics has {len(Ks)} entries but poses_c2w has {len(P)}; the file does "
                                    "not come from one LingBot run (wrong version or edited?). Run LingBot again")
        for k, i in enumerate(idx):
            if not 0 <= i < len(names):
                raise ExternalPoseError(f"{fn}: index {i} is outside input image count {len(names)}")
            nm = names[i]
            if P[k].shape in ((4, 4), (3, 4)) and not np.all(np.isfinite(P[k])):
                bad.append(nm)                 # one diverged frame must not throw away the whole run
                continue
            try:
                c2w[nm] = _check_pose(P[k], f"{fn} #{i} ({nm})")
            except ExternalPoseError:
                if P[k].shape not in ((4, 4), (3, 4)):
                    raise                      # wrong shape = wrong format, not one diverged frame
                invalid.append(nm)             # e.g. a zero / scaled rotation block: dropped like nan poses
                continue
            if Ks is not None:
                Kk = np.asarray(Ks[k], float).reshape(3, 3)
                if np.all(np.isfinite(Kk)) and Kk[0, 0] > 0 and Kk[1, 1] > 0:
                    Kp[nm] = Kk
                else:
                    bad_K += 1
    if not c2w:
        if bad or invalid:
            raise ExternalPoseError(f"{d}: every LingBot pose was invalid ({len(bad)} nan/inf, {len(invalid)} not a "
                                    "rotation): the run diverged. Check the images (dark, blurred, one wall), run "
                                    "LingBot again, or use register.mode two_pass / self for this section")
        raise ExternalPoseError(f"{d}: no npz containing poses")
    bad_set = set(bad) | set(invalid)
    missing = [n for n in names if n not in c2w and n not in bad_set]
    if missing and not allow_incomplete:
        raise ExternalPoseError(f"{len(missing)} images without poses (e.g. {missing[:3]}). Output is incomplete")
    # original image size
    wh = tuple(int(v) for v in image_wh) if image_wh else None
    if wh is None:
        for cand in ([Path(frames_dir) / names[0]] if frames_dir else []) + [Path(paths[0])]:
            wh = image_size(cand)
            if wh:
                break
    K: dict[str, np.ndarray] = {}
    scaled = False
    if Kp and wh and in_wh[0] > 0 and in_wh[1] > 0:
        K = {n: rescale_K(k, wh, in_wh, resize) for n, k in Kp.items()}
        scaled = True
    elif Kp:
        K = Kp
    sx, sy, left, top = cover_crop(wh, in_wh, resize) if (wh and in_wh[0] > 0) else (None, None, None, None)
    info = {"dir": str(d), "status": status, "frames": len(names), "poses": len(c2w), "missing": len(missing),
            "input_wh": list(in_wh), "image_wh": list(wh) if wh else None, "K_scaled": scaled,
            "crop_px": [left, top] if left is not None else None,
            "aspect_cropped": bool(left or top) if left is not None else None,
            "scene_scale": man.get("scene_scale"), "keyframe_interval": man.get("keyframe_interval"),
            "persistent": len(man.get("persistent_raw_ids") or []),
            "license": LICENSE_V1 if version == 1 else LICENSE_V2, "lingbot_version": version, "resize": resize}
    if bad:
        info["nonfinite_dropped"] = len(bad)
        info["nonfinite_examples"] = bad[:3]
    if invalid:
        info["invalid_dropped"] = len(invalid)
        info["invalid_examples"] = invalid[:3]
    if bad_K:
        info["bad_K_dropped"] = bad_K
    if wh and in_wh[0] > 0 and in_wh[1] > 0:
        kept = crop_kept(wh, in_wh, resize)
        info["crop_kept"] = [round(kept[0], 3), round(kept[1], 3)]
    if sx is not None and abs(sx - sy) > 1e-3:
        info["axis_scale_diff"] = round(abs(sx - sy), 5)
    return ExternalPoses("lingbot", names, c2w, K, wh, info)


def read_pose_json(path: Path) -> ExternalPoses:
    """Generic JSON (module docstring 2) -> ExternalPoses."""
    path = Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ExternalPoseError(f"External pose file not found: {path}") from None
    except ValueError as e:
        raise ExternalPoseError(f"Cannot read {path} (JSON error {e})") from None
    fr = d.get("frames") if isinstance(d, dict) else None
    if not fr:
        raise ExternalPoseError(f"{path}: frames is empty (format: {{\"frames\": [{{\"image\", \"c2w\"}}]}})")
    names, c2w, K = [], {}, {}
    for k, f in enumerate(fr):
        nm = basename(f.get("image", ""))
        if not nm or "c2w" not in f:
            raise ExternalPoseError(f"{path}: frames[{k}] is missing image or c2w")
        if nm in c2w:
            raise ExternalPoseError(f"{path}: duplicate image name {nm}")
        names.append(nm)
        c2w[nm] = _check_pose(np.asarray(f["c2w"], float), f"{path.name} {nm}")
        if f.get("K") is not None:
            K[nm] = np.asarray(f["K"], float).reshape(3, 3)
    wh = tuple(int(v) for v in d["image_wh"]) if d.get("image_wh") else None
    return ExternalPoses(d.get("source", "json"), names, c2w, K, wh,
                         {"file": str(path), "frames": len(names), "poses": len(names)})


def write_pose_json(ep: ExternalPoses, path: Path) -> None:
    fr = []
    for n in ep.names:
        if n not in ep.c2w:
            continue
        e = {"image": n, "c2w": np.round(ep.c2w[n], 9).tolist()}
        if n in ep.K:
            e["K"] = np.round(ep.K[n], 6).tolist()
        fr.append(e)
    d = {"version": 1, "source": ep.source, "frames": fr}
    if ep.image_wh:
        d["image_wh"] = list(ep.image_wh)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d), encoding="utf-8")


def read_external(path: Path, image_wh: tuple[int, int] | None = None, frames_dir: Path | None = None,
                  allow_incomplete: bool = False) -> ExternalPoses:
    """LingBot if the folder has manifest.json, generic JSON if it has poses.json or if it is a .json file."""
    p = Path(path)
    if p.is_dir() and (p / LINGBOT_MANIFEST).is_file():
        return read_lingbot(p, image_wh, frames_dir, allow_incomplete)
    if p.is_dir() and (p / POSE_JSON).is_file():
        return read_pose_json(p / POSE_JSON)
    if p.is_file() and p.suffix.lower() == ".json":
        return read_pose_json(p)
    if not p.exists():
        raise ExternalPoseError(f"External pose path not found: {p}")
    raise ExternalPoseError(f"{p}: no {LINGBOT_MANIFEST} (LingBot output) or {POSE_JSON}")


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Difference between two rotations (deg)."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


# ---------------------------------------------------------------- depth (12-05, register.lingbot_depth)
@dataclass
class DepthSet:
    """LingBot depth bundle. depth, conf (M, h, w) float16, processing-size (depth_wh) pixels. Values in LingBot units
    (same scale as pose translation)."""
    names: list[str]
    depth: np.ndarray
    conf: np.ndarray
    input_wh: tuple[int, int]                    # LingBot processing size (cover_resize result)
    image_wh: tuple[int, int] | None             # original image size
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.names)

    @property
    def depth_wh(self) -> tuple[int, int]:
        return int(self.depth.shape[2]), int(self.depth.shape[1])


def depth_order_pick(n: int, stride: int) -> list[int]:
    """Input-order indices whose depth to keep: 0, stride, 2 stride, ... (plus the last image)."""
    stride = max(1, int(stride))
    k = list(range(0, n, stride))
    if n and k[-1] != n - 1:
        k.append(n - 1)
    return k


def _depth_arrays(z, fn: str) -> tuple[np.ndarray, np.ndarray]:
    if "depth" not in z.files:
        raise ExternalPoseError(f"{fn}: no depth (LingBot ran with --no-depth; rerun with register.lingbot_depth: true)")
    D = np.asarray(z["depth"])
    if D.ndim == 4 and D.shape[-1] == 1:
        D = D[..., 0]
    if D.ndim != 3:
        raise ExternalPoseError(f"{fn}: depth shape {D.shape} (must be [N,h,w,1] or [N,h,w])")
    if "depth_conf" in z.files:
        Cf = np.asarray(z["depth_conf"])
        if Cf.ndim == 4 and Cf.shape[-1] == 1:
            Cf = Cf[..., 0]
        if Cf.shape != D.shape:
            raise ExternalPoseError(f"{fn}: depth_conf {Cf.shape} and depth {D.shape} shapes differ")
    else:
        Cf = np.ones_like(D)
    return D, Cf


def read_depth_store(path: Path) -> DepthSet:
    """DEPTH_STORE npz -> DepthSet. ExternalPoseError if it is truncated or damaged (NPZ_ERRORS)."""
    try:
        with np.load(Path(path), allow_pickle=False) as z:
            names = [str(v) for v in z["names"]]
            info = json.loads(str(z["info"])) if "info" in z.files else {}
            wh = tuple(int(v) for v in z["image_wh"]) if "image_wh" in z.files and int(z["image_wh"][0]) > 0 else None
            return DepthSet(names, np.asarray(z["depth"], np.float16), np.asarray(z["conf"], np.float16),
                            tuple(int(v) for v in z["input_wh"]), wh, info)
    except NPZ_ERRORS as e:
        raise ExternalPoseError(f"{Path(path).name}: cannot read ({type(e).__name__}: {e}); the depth digest is "
                                "truncated or damaged") from None


def write_depth_store(ds: DepthSet, path: Path) -> Path:
    """Depth digest npz (float16). 1,100 images, every 4th = 275 images x 512x288 x 2 x 2 B = about 160 MB."""
    path = Path(path)
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez(tmp, names=np.array(ds.names), depth=ds.depth.astype(np.float16), conf=ds.conf.astype(np.float16),
             input_wh=np.array(ds.input_wh, int), image_wh=np.array(ds.image_wh or (0, 0), int),
             info=np.array(json.dumps(ds.info, ensure_ascii=False)))
    tmp.replace(path)
    return path


def read_lingbot_depth(out_dir: Path, stride: int = 1, image_wh: tuple[int, int] | None = None,
                       frames_dir: Path | None = None, use_store: bool = True) -> DepthSet:
    """Depth from the LingBot output folder (every k = stride images, float16). If the folder has DEPTH_STORE and its
    spacing divides stride, use it. Otherwise open each npz and read depth, depth_conf (all as float32 would be 1.3 GB
    for 1,100 images, so only selected images)."""
    d = Path(out_dir)
    from .. import legacy
    store = legacy.existing(d, DEPTH_STORE)
    if use_store and store.is_file():
        ds = read_depth_store(store)
        s0 = int(ds.info.get("stride", 1))
        if stride % s0 == 0:
            if stride != s0:
                order = {n: i for i, n in enumerate(ds.info.get("order", ds.names))}
                keep = [i for i, n in enumerate(ds.names) if order.get(n, 0) % stride == 0]
                ds = DepthSet([ds.names[i] for i in keep], ds.depth[keep], ds.conf[keep], ds.input_wh, ds.image_wh,
                              {**ds.info, "stride": stride})
            if image_wh:
                ds.image_wh = tuple(int(v) for v in image_wh)
            return ds
    mf = d / LINGBOT_MANIFEST
    if not mf.is_file():
        raise ExternalPoseError(f"{mf} missing: not a LingBot output folder to read depth from")
    try:
        man = json.loads(mf.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ExternalPoseError(f"Cannot read {mf} (JSON error {e})") from None
    paths = man.get("image_paths") or []
    names = [basename(p) for p in paths]
    in_wh = tuple(int(v) for v in (man.get("input_wh") or (0, 0)))
    resize = man.get("resize", RESIZE_COVER)
    want = set(depth_order_pick(len(names), stride))
    files = man.get("completed_outputs") or sorted(p.name for p in d.glob("*.npz") if _NPZ_RE.match(p.name))
    got_n, got_d, got_c = [], [], []
    for fn in files:
        m = _NPZ_RE.match(fn)
        if m and not any(int(m.group(1)) <= i < int(m.group(2)) for i in want):
            continue                                   # do not open batches with no selected images
        p = d / fn
        if not p.is_file():
            raise ExternalPoseError(f"{fn} listed in manifest is missing")
        try:
            with np.load(p, allow_pickle=False) as z:
                if "raw_indices" in z.files:
                    idx = np.asarray(z["raw_indices"], int).reshape(-1)
                elif m:
                    idx = np.arange(int(m.group(1)), int(m.group(2)))
                else:
                    raise ExternalPoseError(f"{fn}: no raw_indices and name is not <start>_<end>.npz")
                sel = [k for k, i in enumerate(idx) if int(i) in want]
                if not sel:
                    continue
                D, Cf = _depth_arrays(z, fn)
                for k in sel:
                    if not 0 <= int(idx[k]) < len(names) or k >= len(D):
                        raise ExternalPoseError(f"{fn}: depth index {int(idx[k])} outside {len(names)} images / "
                                                f"{len(D)} depth maps")
                    got_n.append(names[int(idx[k])])
                    got_d.append(D[k].astype(np.float16))
                    got_c.append(Cf[k].astype(np.float16))
        except ExternalPoseError:
            raise
        except NPZ_ERRORS as e:
            raise ExternalPoseError(f"{fn}: cannot read depth ({type(e).__name__}: {e}); the file is truncated or "
                                    "damaged") from None
    if not got_n:
        raise ExternalPoseError(f"{d}: no npz containing depth")
    wh = tuple(int(v) for v in image_wh) if image_wh else None
    if wh is None:
        for cand in ([Path(frames_dir) / names[0]] if frames_dir else []) + [Path(paths[0])]:
            wh = image_size(cand)
            if wh:
                break
    order = sorted(range(len(got_n)), key=lambda i: names.index(got_n[i]))
    D = np.stack([got_d[i] for i in order])
    if not np.isfinite(D.astype(np.float32)).all():
        D = np.where(np.isfinite(D), D, np.float16(0))
    info = {"dir": str(d), "stride": int(stride), "frames": len(names), "kept": len(got_n),
            "order": names, "depth_wh": [int(D.shape[2]), int(D.shape[1])], "dtype": "float16", "resize": resize,
            "lingbot_version": man.get("lingbot_version", 2)}
    if in_wh[0] > 0 and (D.shape[2], D.shape[1]) != in_wh:
        info["note"] = f"depth size {D.shape[2]}x{D.shape[1]} != input_wh {in_wh[0]}x{in_wh[1]} (scaled by ratio)"
    return DepthSet([got_n[i] for i in order], D, np.stack([got_c[i] for i in order]),
                    in_wh if in_wh[0] > 0 else (int(D.shape[2]), int(D.shape[1])), wh, info)


def depth_to_image_px(u, v, image_wh: tuple[int, int], input_wh: tuple[int, int],
                      depth_wh: tuple[int, int] | None = None,
                      resize: str = RESIZE_COVER) -> tuple[np.ndarray, np.ndarray]:
    """Depth pixel index (u, v) (processing size, integer = pixel) -> original image coordinates (COLMAP: pixel-corner
    origin, pixel center = i + 0.5). Undo cover resize + center crop: original x = (processing x + left) / sx,
    processing x = u + 0.5. (LingBot's own back-projection uses u as is with cx = W/2: half a processing pixel off
    = about 3.75 px at 4K, under 0.1°). resize: DepthSet.info["resize"] (LingBot-Map 1.0: RESIZE_V1)"""
    sx, sy, left, top = cover_crop(image_wh, input_wh, resize)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    if depth_wh and tuple(depth_wh) != tuple(input_wh):
        u = (u + 0.5) * input_wh[0] / depth_wh[0] - 0.5
        v = (v + 0.5) * input_wh[1] / depth_wh[1] - 0.5
    return (u + 0.5 + left) / sx, (v + 0.5 + top) / sy


def image_to_depth_px(x, y, image_wh: tuple[int, int], input_wh: tuple[int, int],
                      depth_wh: tuple[int, int] | None = None,
                      resize: str = RESIZE_COVER) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of depth_to_image_px: original image coordinates -> depth pixel index (float, for bilinear
    interpolation)."""
    sx, sy, left, top = cover_crop(image_wh, input_wh, resize)
    u = np.asarray(x, float) * sx - left - 0.5
    v = np.asarray(y, float) * sy - top - 0.5
    if depth_wh and tuple(depth_wh) != tuple(input_wh):
        u = (u + 0.5) * depth_wh[0] / input_wh[0] - 0.5
        v = (v + 0.5) * depth_wh[1] / input_wh[1] - 0.5
    return u, v
