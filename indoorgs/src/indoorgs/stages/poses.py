"""poses stage: generate external poses automatically with LingBot-Map 2.0, or 1.0 (register.mode external, 12-04).

Which one: tools.lingbot_version (lingbot.select). auto = 2.0 if its files are there, else 1.0 (Apache-2.0,
lingbot_v1.py: batch_demo.py run, then its per-frame output converted to the 2.0 layout read below), else fail. A 2.0
run that fails is never retried with 1.0: the message says 1.0 is installed and how to choose it.

Runs when register.mode == external and no user-supplied external poses exist (register.external_poses empty and
no manifest.json / poses.json in sections/<s>/external). Output sections/<s>/external/lingbot (always a new folder;
LingBot refuses existing folders) -> register reads this folder by default (register.external_path).

  1) check tools.lingbot_* (lingbot.resolve). Fail if missing (to run it yourself, use register.external_poses)
  2) if an output folder remains: no done marker, manifest complete + image names match -> accept as is; else move to
     _failed_<time>
  3) <venv python> infer.py ... --no-depth [--no-compile] (runner.run: time limit, logs/<s>_poses_lingbot.log, kills
     children on cancel) On Windows or without real flashinfer, prepend indoorgs/_vendor/flashinfer_shim to
     PYTHONPATH
  4) read output (external_poses.read_lingbot) + check input order = image name order (f_<5-digit index>_... natural
     order = name order)
  5) done marker indoorgs_poses.json (image fingerprint + settings). Rerun rules match base.py: skip if done,
     only notify if images/settings changed (redo with --rerun poses; previous folder becomes lingbot_prev_<time>)
  6) register.lingbot_depth (12-05): run without --no-depth, then store depth and confidence every lingbot_depth_stride
     images as float16 in indoorgs_depth.npz inside the output folder (read by register depth_planes and walls
     depth_seed). Original npz files are kept (with depth about 1.2 MB per image, 1.3 GB for 1,100 images). If depth
     cannot be read, warning only (poses still used)

LingBot-Map 2.0 is CC BY-NC 4.0 (non-commercial): do not use its outputs (PLY) commercially. 1.0 is Apache-2.0.
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
import time
from pathlib import Path

from .base import Stage, StageContext, StageResult
from .. import lingbot as lb
from .. import lingbot_v1 as lb1
from .. import schemas

OUT_NAME = "lingbot"                  # sections/<s>/external/<this name>
DONE = "indoorgs_poses.json"          # done marker (inside the LingBot output folder, written at the end)


def user_external(ctx: StageContext) -> Path | None:
    """User-supplied external poses (if present, the poses stage does not run): register.external_poses, or the old
    default location sections/<s>/external with manifest.json / poses.json."""
    from ..colmap import external_poses as xp
    rc = ctx.project.cfg.register
    if rc.external_poses:
        q = Path(str(rc.external_poses).replace("{section}", ctx.section.name))
        return q if q.is_absolute() else ctx.project.root / q
    legacy = ctx.paths.root / "external"
    if (legacy / xp.LINGBOT_MANIFEST).is_file() or (legacy / xp.POSE_JSON).is_file():
        return legacy
    return None


def out_dir(paths) -> Path:
    return paths.root / "external" / OUT_NAME


def frames_fingerprint(names_sizes: list[tuple[str, int]]) -> str:
    h = hashlib.sha1()
    for n, s in names_sizes:
        h.update(f"{n}:{s}\n".encode())
    return h.hexdigest()


def _frames(paths) -> list[Path]:
    return sorted(paths.frames.glob("f_*.jpg"))


def _fp(frames: list[Path]) -> str:
    return frames_fingerprint([(f.name, f.stat().st_size) for f in frames])


def _frames_fp_fast(paths) -> str | None:
    """_fp(_frames(paths)) (None when there are no frames) from one os.scandir pass: on Windows the directory listing
    already carries each file's size, so a GUI status poll no longer stats every frame. Same names, order (Path
    sort) and sizes as glob + stat."""
    try:
        with os.scandir(paths.frames) as it:
            ent = {Path(e.path): e for e in it if fnmatch.fnmatch(e.name, "f_*.jpg")}
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not ent:
        return None
    return frames_fingerprint([(f.name, ent[f].stat().st_size) for f in sorted(ent)])


def settings(ctx: StageContext, r: dict | None = None) -> dict:
    """Settings stored in the done marker (notify on change). The python path is excluded (moving the venv gives the
    same result)."""
    rc = ctx.project.cfg.register
    r = r or lb.select(ctx.project.cfg.tools, ctx.project.root)
    v1 = r.get("version") == 1
    d = {"weights": r.get("weights"), "config": r.get("config"),
         "compile": bool(rc.lingbot_compile) if v1 else lb.default_compile(rc.lingbot_compile),
         "args": [str(a) for a in rc.lingbot_args], "no_depth": not rc.lingbot_depth}
    if v1:
        d["version"] = 1                    # only for 1.0: done markers written by 2.0 runs stay equal
    return d


def check_order(man_names: list[str], frames: list[str]) -> str | None:
    """Whether LingBot input order matches image name order (streaming model, so time order matters). Reason if not."""
    fs = set(frames)
    missing = [n for n in frames if n not in set(man_names)]
    if missing:
        return f"{len(missing)} images missing from LingBot input (e.g. {missing[:3]})"
    seq = [n for n in man_names if n in fs]
    if seq != sorted(frames):
        i = next(k for k, (a, b) in enumerate(zip(seq, sorted(frames))) if a != b)
        return f"LingBot input order differs from image name order (#{i}: {seq[i]} != {sorted(frames)[i]})"
    return None


# exit codes of a process killed by SIGKILL without our timeout: -9 (Popen, POSIX: e.g. the Linux OOM killer) or 137
# (128 + 9, when a shell or wrapper passes it on)
KILLED_CODES = (-9, 137)


def failure_message(res, rc, section: str, n_frames: int, also: str = "") -> str:
    """Why LingBot failed, with the next step. The timeout hint only when runner.run stopped it for
    register.lingbot_timeout_min; a SIGKILL from anything else (most often the out-of-memory killer) says so."""
    last = " / ".join(x for x in res.tail[-3:] if x.strip())
    log = f"logs/{section}_poses_lingbot.log"
    oom_line = any("out of memory" in x.lower() for x in res.tail[-20:])
    if getattr(res, "timed_out", False):
        return (f"LingBot failed (timeout after register.lingbot_timeout_min {rc.lingbot_timeout_min:g} min): "
                f"{last[:400]} ({log}). Raise register.lingbot_timeout_min, or split the section{also}")
    if res.code in KILLED_CODES:
        return (f"LingBot failed (killed by the system, exit code {res.code}: most likely out of memory (RAM or GPU)): "
                f"{last[:400]} ({log}). Try fewer images in this section (extract.max_frames or split the section, "
                f"now {n_frames}), close other GPU programs"
                + (", or turn off register.lingbot_depth" if rc.lingbot_depth else "") + also)
    why = f"exit code {res.code}"
    hint = (". Out of GPU memory: try fewer images (extract.max_frames or split the section)"
            + (", or register.lingbot_depth: false" if rc.lingbot_depth else "")) if oom_line else ""
    return f"LingBot failed ({why}): {last[:400]} ({log}){hint}{also}"


ALSO_V1 = (". LingBot-Map 1.0 is installed too but was not tried after this 2.0 failure; to use it set "
           "tools.lingbot_version: 1")


class Poses(Stage):
    name = "poses"
    uses_gpu = True
    invalidate_when_skipped = True     # rerunning earlier stages makes old LingBot output stale

    def applies(self, ctx: StageContext) -> bool:
        from .register import import_spec
        return (ctx.project.cfg.register.mode == "external" and user_external(ctx) is None
                and not import_spec(ctx))                  # imported-registration sections already have poses

    def outputs(self, ctx: StageContext) -> list[Path]:
        from .. import legacy
        return [legacy.existing(out_dir(ctx.paths), DONE)]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [out_dir(ctx.paths)]

    def is_done(self, ctx: StageContext) -> bool:
        done = super().is_done(ctx)
        # changes only notify (same as extract: later stages would need rerunning too)
        if done and not ctx.rerun:
            try:
                d = schemas.read_json(self.outputs(ctx)[0])
                fp = _frames_fp_fast(ctx.paths) if d.get("frames_fp") else None
                if fp is not None and d["frames_fp"] != fp:
                    ctx.log("note: images changed since LingBot poses were made. To redo: --rerun poses")
                elif d.get("settings") and not d.get("adopted") and d["settings"] != settings(ctx):
                    ctx.log("note: LingBot settings changed (current result uses old settings). To redo: --rerun poses")
            except (OSError, ValueError):
                pass
        return done

    def run(self, ctx: StageContext) -> StageResult:
        from ..colmap import external_poses as xp
        from ..colmap import runner
        p = ctx.paths
        if not p.frames_done.exists():
            return StageResult(False, "no frames/done.json (run extract first)")
        frames = _frames(p)
        if not frames:
            return StageResult(False, "no images in frames/")
        names = [f.name for f in frames]
        rc = ctx.project.cfg.register
        from .register import multi_camera_message, photo_camera_groups
        ncam = photo_camera_groups(p)
        if ncam > 1:                   # register would refuse these poses after the LingBot run: say so first
            return StageResult(False, multi_camera_message(ncam, rc.mode))
        r = lb.select(ctx.project.cfg.tools, ctx.project.root)
        v1 = r.get("version") == 1
        if r.get("fallback"):
            ctx.log(r["fallback"])
        if r["problems"]:
            return StageResult(False, "LingBot unavailable: " + "; ".join(r["problems"])
                               + ". Check with `indoorgs check`. To use a manual run, set register.external_poses")
        out = out_dir(p)
        st = settings(ctx, r)
        if out.exists() and not self.outputs(ctx)[0].exists():
            # leftover folder: accept a completed manual run, else (interrupted / failed run) move aside
            try:
                if v1 and not (out / xp.LINGBOT_MANIFEST).is_file() and lb1.raw_dir(out, p.frames).is_dir():
                    lb1.convert(out, p.frames, depth=bool(rc.lingbot_depth))   # 1.0 run that stopped before converting
                ep = xp.read_lingbot(out, frames_dir=p.frames)
                why = check_order(ep.names, names)
                if why is None and (ep.info.get("lingbot_version", 2) == 1) != v1:
                    why = (f"made by LingBot-Map {ep.info.get('lingbot_version', 2)}.0, but "
                           f"{'1.0' if v1 else '2.0'} is selected now")
            except (xp.ExternalPoseError, lb1.ConvertError) as e:
                ep, why = None, str(e)
            if ep is not None and why is None:
                ctx.log(f"using existing LingBot output ({out}, {len(ep)} images)")
                for note in xp.pose_notes(ep):
                    ctx.log(note)
                self._depth_store(ctx, out)
                self._mark(out, frames, st, ep, 0.0, adopted=True)
                return StageResult(True, f"existing output, {len(ep)} images", [out])
            new = runner.move_aside(out, "failed")
            ctx.log(f"leftover LingBot output ({why}) -> {new.name if new else '?'}")
        elif out.exists():
            new = runner.move_aside(out, "prev")
            ctx.log(f"previous LingBot output -> {new.name if new else '?'}")
        out.parent.mkdir(parents=True, exist_ok=True)
        if v1:
            return self._run_v1(ctx, r, frames, names, out, st)
        shim = None
        if lb.needs_shim(r["python"]):
            shim = lb.shim_dir()
            if shim is None:
                return StageResult(False, "flashinfer missing and stub (indoorgs/_vendor/flashinfer_shim) not found "
                                          "(was IndoorGS installed with pip install -e?)")
            ctx.log(f"using flashinfer stub: {shim}")
        cmd = lb.command(r, p.frames, out, st["compile"], rc.lingbot_args, depth=bool(rc.lingbot_depth))  # 2.0
        ctx.log(f"LingBot-Map 2.0 ({lb.LICENSE}): {len(frames)} images -> {out}")
        t0 = time.time()
        res = runner.run(cmd, log_file=ctx.project.logs / f"{ctx.section.name}_poses_lingbot.log",
                         timeout=float(rc.lingbot_timeout_min) * 60, env=lb.env_with(shim), cwd=Path(r["repo"]))
        sec = time.time() - t0
        if res.cancelled:
            return StageResult(False, "cancelled")
        if not res.ok:
            also = ALSO_V1 if (lb.version_setting(ctx.project.cfg.tools) == "auto"
                               and lb.other_installed(ctx.project.cfg.tools, ctx.project.root, 2)) else ""
            return StageResult(False, failure_message(res, rc, ctx.section.name, len(frames), also))
        return self._finish(ctx, out, frames, names, st, sec)

    def _run_v1(self, ctx: StageContext, r: dict, frames: list[Path], names: list[str], out: Path,
                st: dict) -> StageResult:
        """LingBot-Map 1.0: batch_demo.py into out/raw, then lingbot_v1.convert to the 2.0 layout in out."""
        from ..colmap import runner
        p, rc = ctx.paths, ctx.project.cfg.register
        out.mkdir(parents=True, exist_ok=True)
        use_sdpa = lb.needs_shim(r["python"])          # no real flashinfer (always on Windows): 1.0's own SDPA path
        cmd = lb1.command(r, p.frames, out, len(lb1.image_list(p.frames)), use_sdpa, st["compile"], rc.lingbot_args)
        ctx.log(f"LingBot-Map 1.0 ({lb1.LICENSE}): {len(frames)} images -> {out}"
                + (" (SDPA attention, no flashinfer)" if use_sdpa else ""))
        t0 = time.time()
        res = runner.run(cmd, log_file=ctx.project.logs / f"{ctx.section.name}_poses_lingbot.log",
                         timeout=float(rc.lingbot_timeout_min) * 60, env=lb1.env_with(), cwd=Path(r["repo"]))
        sec = time.time() - t0
        if res.cancelled:
            return StageResult(False, "cancelled")
        if not res.ok:
            return StageResult(False, failure_message(res, rc, ctx.section.name, len(frames)))
        try:
            lb1.convert(out, p.frames, depth=bool(rc.lingbot_depth))
        except lb1.ConvertError as e:
            return StageResult(False, f"cannot read LingBot-Map 1.0 output: {e}")
        return self._finish(ctx, out, frames, names, st, sec)

    def _finish(self, ctx: StageContext, out: Path, frames: list[Path], names: list[str], st: dict,
                sec: float) -> StageResult:
        from ..colmap import external_poses as xp
        p = ctx.paths
        try:
            ep = xp.read_lingbot(out, frames_dir=p.frames)
        except xp.ExternalPoseError as e:
            return StageResult(False, f"cannot read LingBot output: {e}")
        why = check_order(ep.names, names)
        if why:
            return StageResult(False, why)
        for note in xp.pose_notes(ep):
            ctx.log(note)
        extra = len(ep.names) - len(names)
        if extra > 0:
            ctx.log(f"warning: {extra} images in frames/ other than f_*.jpg were included in LingBot input")
        dmsg = self._depth_store(ctx, out)
        self._mark(out, frames, st, ep, sec)
        return StageResult(True, f"{len(ep)} images, {sec / 60:.1f} min" + dmsg, [out])

    @staticmethod
    def _depth_store(ctx: StageContext, out: Path) -> str:
        """register.lingbot_depth: depth digest (every k images, float16) -> out/indoorgs_depth.npz. Failure is warning
        only."""
        from ..colmap import external_poses as xp
        rc = ctx.project.cfg.register
        if not rc.lingbot_depth:
            return ""
        try:
            ds = xp.read_lingbot_depth(out, stride=rc.lingbot_depth_stride, frames_dir=ctx.paths.frames, use_store=False)
            f = xp.write_depth_store(ds, out / xp.DEPTH_STORE)
        except (xp.ExternalPoseError, MemoryError, *xp.NPZ_ERRORS) as e:   # never fails the stage: poses still used
            ctx.log(f"warning: LingBot depth digest failed ({e}); poses kept, depth_planes / depth_seed unavailable")
            return ", no depth"
        mb = f.stat().st_size / 1e6
        ctx.log(f"LingBot depth: {len(ds)} images (every {rc.lingbot_depth_stride}, "
                f"{ds.depth_wh[0]}x{ds.depth_wh[1]}, float16) "
                f"-> {f.name} {mb:.0f} MB")
        return f", depth {len(ds)} images"

    @staticmethod
    def _mark(out: Path, frames: list[Path], st: dict, ep, sec: float, adopted: bool = False) -> None:
        d = {"version": 1, "source": "lingbot", "frames": len(frames), "frames_fp": _fp(frames), "settings": st,
             "poses": len(ep), "input_wh": ep.info.get("input_wh"), "seconds": round(sec, 1),
             "license": lb.license_of(ep.info.get("lingbot_version", 2))}
        if ep.info.get("lingbot_version", 2) != 2:
            d["lingbot_version"] = ep.info["lingbot_version"]
        if adopted:
            d["adopted"] = True
        schemas.write_json(out / DONE, d)
