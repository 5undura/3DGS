"""LingBot-Map 1.0 (Robbyant, github.com/Robbyant/lingbot-map): the fallback learned-pose backend when LingBot-Map
2.0 is not installed (tools.lingbot_version auto) or when asked for (tools.lingbot_version: 1).

**Apache-2.0**: the 1.0 code (LICENSE.txt) and the weights (Hugging Face robbyant/lingbot-map, license tag
apache-2.0); 2.0 is CC BY-NC 4.0. Sources and caveats: docs/LINGBOT_V1.md. Not vendored: its own clone, venv and
weights, set with tools.lingbot1_python / lingbot1_repo / lingbot1_checkpoint (never shared with the 2.0 keys).

Run (read from demo_render/batch_demo.py and demo_render/demo.py of the clone, commit 238d9d7, 2026-12-10; untested on
a GPU by IndoorGS):
  <venv python> <clone>/demo_render/batch_demo.py --input_folder <frames> --output_folder <out>/raw
      --model_path <lingbot-map.pt> --image_extension .jpg --mode streaming --keyframe_interval <k>
      --no_render --save_predictions [--use_sdpa] [--compile]
  - --input_folder holding images directly = one scene named after the folder: <out>/raw/<folder name>/frame_%06d.npz
    (one per image in sorted path order: glob *.jpg + *.JPG, sorted(set(...)), no stride or first_k by default)
  - each frame npz: extrinsic [3,4] world-to-camera (OpenCV axes; demo.postprocess inverts the camera head's c2w),
    intrinsic [3,3] at processing size (principal point W/2, H/2), depth [h,w,1], depth_conf [h,w], plus pose_enc,
    world_points, images. Processing size: width 518, height round(H 518 / W / 14) * 14, center-cropped to 518 if taller
    (4K 16:9 -> 518x294, no crop)
  - batch_demo.py keyframe_interval defaults to 1 (demo.py picks ceil(n / 320) itself above 320 frames: trained with
    320 views): we pass the same rule. --use_sdpa when flashinfer is missing (always on Windows; 1.0 has its own SDPA
    path, no stub needed). --compile only when register.lingbot_compile is true (opt-in upstream)
  - needs the [vis] extras (batch_demo imports lingbot_map.vis -> viser); --no_render skips open3d / kaolin / CUDA ext
  - exit code = number of failed scenes; "No scenes to process." exits 0 (caught here: no frame npz)
convert() then writes <out>/manifest.json + <out>/000000_<n>.npz in the 2.0 layout (poses_c2w, intrinsics,
raw_indices, depth/depth_conf when asked) so external_poses.read_lingbot / read_lingbot_depth read both versions.
The raw per-frame files are kept (about 5 MB per frame: images and world points are saved too).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

LICENSE = "Apache-2.0 (LingBot-Map 1.0 code and weights)"
SCRIPT = "demo_render/batch_demo.py"
PKG = "lingbot_map"
WEIGHTS = ("lingbot-map.pt", "lingbot-map-long.pt")   # balanced checkpoint first (README model table)
NOT_WEIGHTS = "lingbot-map-stage1.pt"                 # stage-1 checkpoint for the VGGT model, not the streaming one
MIN_WEIGHTS_BYTES = 1 << 30                           # 4.6 GB on Hugging Face
RAW = "raw"                                           # <out>/raw = batch_demo.py --output_folder
TRAIN_VIEWS = 320                                     # README: trained with video RoPE on 320 views
EXTS = (".jpg",)                                      # frames/ holds f_*.jpg; batch_demo also globs the upper case
PROBE_EXTRA = r"""
try:
    import lingbot_map
    o["lingbot_map"] = True
except Exception as e:
    o["lingbot_map_error"] = repr(e)[:200]
try:
    import viser
    o["viser"] = str(getattr(viser, "__version__", "?"))
except Exception as e:
    o["viser_error"] = repr(e)[:200]
"""


def is_repo(d: Path) -> bool:
    """A lingbot-map (1.0) clone: demo_render/batch_demo.py + lingbot_map/, and not a 2.0 clone (infer.py)."""
    return (d / SCRIPT).is_file() and (d / PKG).is_dir() and not (d / "infer.py").is_file()


def weights_in(d: Path) -> Path | None:
    """1.0 weights in d or d/checkpoints (lingbot-map.pt first). None if none."""
    for w in (d, d / "checkpoints"):
        for n in WEIGHTS:
            if (w / n).is_file():
                return w / n
    return None


def resolve(tools, base: Path | None = None) -> dict:
    """tools.lingbot1_* -> {configured, python, repo, script, weights, problems}. Files only. Paths come back absolute
    (relative ones against base = the project folder, lingbot.abs_path)."""
    from .lingbot import abs_path
    py = abs_path(getattr(tools, "lingbot1_python", None), base)
    repo = abs_path(getattr(tools, "lingbot1_repo", None), base)
    ck = abs_path(getattr(tools, "lingbot1_checkpoint", None), base)
    if not (py or repo or ck):
        return {"configured": False, "version": 1,
                "problems": ["not configured (tools.lingbot1_python, lingbot1_repo, lingbot1_checkpoint)"]}
    probs: list[str] = []
    if not py or not Path(py).is_file():
        probs.append(f"python not found: {py} (tools.lingbot1_python)")
    script = Path(repo) / SCRIPT if repo else None
    if script is None or not script.is_file():
        probs.append(f"{SCRIPT} not found: {repo} (tools.lingbot1_repo = lingbot-map clone)")
    weights = None
    if ck:
        c = Path(ck)
        weights = weights_in(c) if c.is_dir() else c
    if weights is None or not Path(weights).is_file():
        probs.append(f"weights {' or '.join(WEIGHTS)} not found: {ck} (tools.lingbot1_checkpoint)")
    elif Path(weights).name == NOT_WEIGHTS:
        probs.append(f"{NOT_WEIGHTS} is the stage-1 checkpoint for the VGGT model, not the streaming model: use "
                     f"{WEIGHTS[0]} (tools.lingbot1_checkpoint)")
    return {"configured": True, "version": 1, "python": py, "repo": repo, "script": str(script) if script else None,
            "weights": str(weights) if weights else None, "config": None, "problems": probs}


def keyframe_interval(n: int) -> int:
    """demo.py's own rule (batch_demo.py has none): 1 up to 320 frames, else ceil(n / 320)."""
    return 1 if n <= TRAIN_VIEWS else math.ceil(n / TRAIN_VIEWS)


def command(r: dict, frames: Path, out: Path, n_frames: int, use_sdpa: bool, compile_: bool, extra=()) -> list[str]:
    cmd = [r["python"], r["script"], "--input_folder", str(frames), "--output_folder", str(Path(out) / RAW),
           "--model_path", r["weights"], "--image_extension", ",".join(EXTS), "--mode", "streaming",
           "--keyframe_interval", str(keyframe_interval(n_frames)), "--no_render", "--save_predictions"]
    if use_sdpa:
        cmd.append("--use_sdpa")
    if compile_:
        cmd.append("--compile")
    return cmd + [str(a) for a in extra]


def env_with(base: dict | None = None) -> dict:
    """Run env: batch_demo.py imports `demo` from its own folder (sys.path[0]) and lingbot_map from the venv
    (pip install -e). PYTHONUNBUFFERED for live logs; utf-8 for non-ASCII logs."""
    env = dict(os.environ if base is None else base)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def image_list(frames: Path) -> list[Path]:
    """The images batch_demo.py feeds the model, in its order (list_image_paths: glob *<ext> and *<EXT>, sorted(set))."""
    import glob
    paths: list[str] = []
    for ext in EXTS:
        paths += glob.glob(os.path.join(str(frames), f"*{ext}"))
        paths += glob.glob(os.path.join(str(frames), f"*{ext.upper()}"))
    return [Path(p) for p in sorted(set(paths))]


def raw_dir(out: Path, frames: Path) -> Path:
    """Where batch_demo.py writes the frame npz files: <out>/raw/<scene>, scene = basename of --input_folder."""
    return Path(out) / RAW / os.path.basename(os.path.abspath(str(frames)))


class ConvertError(ValueError):
    """LingBot-Map 1.0 output cannot be converted."""


def convert(out: Path, frames: Path, depth: bool = False) -> dict:
    """<out>/raw/<scene>/frame_*.npz (1.0) -> <out>/manifest.json + <out>/000000_<n>.npz (2.0 layout read by
    external_poses). Returns the manifest. ConvertError with the reason if the output is missing or does not match the
    images."""
    from .colmap.external_poses import NPZ_ERRORS, RESIZE_V1
    out = Path(out)
    src = raw_dir(out, frames)
    imgs = image_list(frames)
    files = sorted(src.glob("frame_*.npz")) if src.is_dir() else []
    if not files:
        raise ConvertError(f"no LingBot-Map 1.0 predictions in {src} (batch_demo.py printed 'No scenes to process' or "
                           "failed before saving: see the log)")
    if len(files) != len(imgs):
        raise ConvertError(f"LingBot-Map 1.0 wrote {len(files)} predictions for {len(imgs)} images in {frames} "
                           "(register.lingbot_args with --image_stride / --first_k / --image_range? IndoorGS needs "
                           "one prediction per image)")
    P, Ks, D, C = [], [], [], []
    in_wh = None
    for i, f in enumerate(files):
        if f.name != f"frame_{i:06d}.npz":
            raise ConvertError(f"{src}: expected frame_{i:06d}.npz, found {f.name} (frames missing?)")
        try:
            with np.load(f, allow_pickle=False) as z:
                if "extrinsic" not in z.files:
                    raise ConvertError(f"{f.name}: no extrinsic (keys {sorted(z.files)[:8]}): not LingBot-Map 1.0 "
                                       "batch_demo.py --save_predictions output as IndoorGS reads it (changed upstream?)")
                E = np.asarray(z["extrinsic"], np.float64).reshape(3, 4)
                Ks.append(np.asarray(z["intrinsic"], np.float64).reshape(3, 3) if "intrinsic" in z.files
                          else np.full((3, 3), np.nan))
                hw = None
                for k in ("depth", "images"):
                    if k in z.files:
                        a = z[k]
                        hw = a.shape[:2] if k == "depth" else a.shape[-2:]
                        break
                if hw is not None and in_wh is None:
                    in_wh = (int(hw[1]), int(hw[0]))
                if depth:
                    if "depth" not in z.files:
                        raise ConvertError(f"{f.name}: no depth (register.lingbot_depth needs it)")
                    d = np.asarray(z["depth"])
                    D.append((d[..., 0] if d.ndim == 3 else d).astype(np.float16))     # float16 as the depth digest
                    C.append(np.asarray(z["depth_conf"]).astype(np.float16) if "depth_conf" in z.files
                             else np.ones_like(D[-1]))
        except ConvertError:
            raise
        except NPZ_ERRORS as e:
            raise ConvertError(f"{f.name}: cannot read ({type(e).__name__}: {e}); truncated or damaged") from None
        T = np.eye(4)
        T[:3, :4] = E
        try:
            P.append(np.linalg.inv(T))           # world-to-camera -> camera-to-world (read_lingbot checks rotations)
        except np.linalg.LinAlgError:
            P.append(np.full((4, 4), np.nan))    # dropped by read_lingbot like a diverged frame
    if in_wh is None:
        raise ConvertError(f"{src}: no depth or images arrays to tell the processing size")
    n = len(P)
    fn = f"{0:06d}_{n:06d}.npz"
    arrays = {"poses_c2w": np.asarray(P, np.float32), "intrinsics": np.asarray(Ks, np.float32),
              "raw_indices": np.arange(n)}
    if depth:
        arrays["depth"] = np.asarray(D, np.float16)[..., None]
        arrays["depth_conf"] = np.asarray(C, np.float16)
    tmp = out / (fn[:-4] + "_tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out / fn)
    man = {"status": "complete", "image_paths": [str(p) for p in imgs], "input_wh": list(in_wh),
           "pose_convention": "C2W", "scene_scale": "arbitrary", "completed_outputs": [fn],
           "lingbot_version": 1, "resize": RESIZE_V1, "keyframe_interval": keyframe_interval(n),
           "converted_from": str(src), "license": LICENSE}
    (out / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return man
