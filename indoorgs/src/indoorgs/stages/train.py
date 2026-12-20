"""4. Training (owner A). data_clean/ (else data/) -> train/<trainer>_<preset>/splat.ply, eval.json, stats.json

- detect via trainers/ adapters (executable, --help options) -> command -> runner.run (output: run folder
  train_log.txt)
- result PLY -> splat.ply (hard link on the same drive, else copy; source export_*.ply untouched)
- eval.json: adapter evaluate (Brush: eval render comparison, LichtFeld: metrics.csv). eval_split recorded.
  train.eval_split (default true = hold out 1 in 8 images for evaluation, for experiment comparison).
  Final output uses false (train on all images, psnr null).
  train.eval_list (12-04 N5, default null = as before): "auto" or a list pins eval images by frame index -> trains
  on data_eval/ (image links with an index prefix + same poses) so the trainer's every-8 rule picks those images
  (trainers/evalsplit.py). eval.json eval_list
- stats.json: definitions from tools/ply_stats.py in the repo. translucent_ratio = share with opacity < 0.5
  (does not measure see-through itself),
  wall_seethrough (with plan coords and planes.json): 'wall see-through %' = area share of fitted-plane cells seen by
  training cameras with coverage < 0.5 (walls/repair.wall_seethrough, ray check = training views.
  stages/walls.seethrough_stats); within it novel = see-through % from new views (training cameras shifted
  sideways/up/down and rotated, repair.novel_seethrough, per surface type), vr = see-through % from VR views
  (eye-height grid, facing walls and below the floor, only ±5 cm of the plane blocks; walls/vrview.py,
  walls.vr_seethrough),
  needle_ratio = share with longest axis / middle axis > 10 (needle10 in ply_stats.py. CONTRACT says 'shortest
  axis', but it is stated to be the same definition, so the actual tool is followed)
- train.lichtfeld_overrides (12-05): previous run's training_config.json + changed keys -> run/lichtfeld_config.json,
  --config= (trainers/lichtfeld.py)
- on failure the run folder is moved aside to <name>_failed_<time> (never deleted; when more than FAILED_KEEP of
  them pile up, the log lists the older ones and their size for the user to remove)
- write order (12-20): train_run.json (launch record) -> training -> splat.ply -> eval.json -> stats.json last.
  stats.json marks a finished run (SectionPaths.latest_train_run). A run whose training finished (splat.ply + the
  trainer's export at the requested iteration) but whose eval.json / stats.json are missing (crash or a failing
  evaluation) is finished on the next run without retraining, if its record matches the current settings and input
- the trainer's export must reach the requested iteration count ("stopped early" otherwise, even with exit code 0)
- train.extra_args changing the iteration count also moves the export / eval intervals the command sets with it
- gpu_profile: the resolved profile, splat cap and resolution are logged and recorded (stats.json "gpu"); 4gb / 6gb
  (only below 8 GB) are untested guesses. Out-of-memory output gets a hint naming the settings to lower
- trainer version: a warning when it differs from the pinned (docs/TOOLS_PIN.md) or verified one (stats "trainer")
- rerun (--rerun train): a finished latest folder is not overwritten; new folder <trainer>_<preset>_2, _3 ...
  (SectionPaths.latest_train_run / new_train_run). fill, merge and report use the latest folder
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from .. import schemas
from ..colmap import runner
from ..colmap.runner import move_aside
from ..trainers import REGISTRY

FLAT_OPACITY_PLAN = 0.9      # train.flat_seed_opacity null: plan planes (RESULT_PREP P5)
FLAT_OPACITY_DETECT = 0.6    # walls.detect planes: less certain, 0.6 gave the same see-through at better PSNR (P12)
from .base import Stage, StageContext, StageResult, settings_diff, settings_record

_PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
              "char": "i1", "int8": "i1", "ushort": "u2", "uint16": "u2", "short": "i2", "int16": "i2",
              "uint": "u4", "uint32": "u4", "int": "i4", "int32": "i4"}


def read_ply_fields(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    """Read vertex attributes of a binary_little_endian PLY by name (Brush puts xyz last, LichtFeld first).
    memmap, so even 3 million splats only load the needed columns.
    Same definition as plyio.stats, but plyio.read loads everything, so this light reader is kept for stats"""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"not a PLY: {path}")
        fmt, n, props, in_vertex = None, 0, [], False
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"PLY header has no end: {path}")
            s = line.decode("ascii", "replace").strip()
            if s.startswith("format"):
                fmt = s.split()[1]
            elif s.startswith("element"):
                _, el, cnt = s.split()
                in_vertex = el == "vertex"
                if in_vertex:
                    n = int(cnt)
                elif not props:
                    raise ValueError("vertex is not the first element")
            elif s.startswith("property") and in_vertex:
                parts = s.split()
                if parts[1] == "list":
                    raise ValueError("list properties in vertex not supported")
                props.append((parts[2], "<" + _PLY_TYPES[parts[1]]))
            elif s == "end_header":
                break
        off = f.tell()
    if fmt != "binary_little_endian":
        raise ValueError(f"unsupported PLY format {fmt}")
    arr = np.memmap(path, dtype=np.dtype(props), mode="r", offset=off, shape=(n,))
    missing = [k for k in names if k not in arr.dtype.names]
    if missing:
        raise ValueError(f"PLY missing attributes: {missing}")
    out = {k: np.asarray(arr[k], np.float64) for k in names}
    del arr
    return out


def ply_stats(path: Path) -> dict:
    d = read_ply_fields(path, ["opacity", "scale_0", "scale_1", "scale_2"])
    s = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1))
    s.sort(1)
    op = 1 / (1 + np.exp(-d["opacity"]))
    ratio = s[:, 2] / np.maximum(s[:, 1], 1e-12)
    n = len(op)
    return {"version": schemas.VERSION, "count": int(n),
            "translucent_ratio": round(float(np.mean(op < 0.5)), 4) if n else 0.0,
            "needle_ratio": round(float(np.mean(ratio > 10)), 4) if n else 0.0}


def ad_every(ad) -> int:
    """Trainer evaluation interval (Brush/LichtFeld EVAL_EVERY = 8)."""
    import importlib
    return int(getattr(importlib.import_module(type(ad).__module__), "EVAL_EVERY", 8))


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard link, else a copy written to <dst>.tmp and moved into place (an interrupted copy never leaves a short
    file under the final name)."""
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    from ..fsutil import replace_retry
    tmp = Path(dst).with_name(Path(dst).name + ".tmp")
    try:
        shutil.copy2(src, tmp)
        replace_retry(tmp, dst)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


RUN_JSON = "train_run.json"      # launch record: settings, input, command (finishing a run without retraining)
FAILED_KEEP = 3                  # failed run folders per trainer/preset before the log suggests removing older ones


def cmd_value(cmd: list, flag: str) -> str | None:
    """Value of an option in a command line (`--x v` or `--x=v`; the last one counts), None if absent."""
    if not flag:
        return None
    val = None
    for i, c in enumerate(cmd):
        if not isinstance(c, str):
            continue
        if c == flag and i + 1 < len(cmd) and not _opt(cmd[i + 1]):
            val = str(cmd[i + 1])
        elif c.startswith(flag + "="):
            val = c.split("=", 1)[1]
    return val


def set_value(cmd: list, flag: str, value) -> list:
    """Command line with every value of flag replaced (same form as written)."""
    out = list(cmd)
    for i, c in enumerate(out):
        if not isinstance(c, str):
            continue
        if c == flag and i + 1 < len(out) and not _opt(out[i + 1]):
            out[i + 1] = str(value)
        elif c.startswith(flag + "="):
            out[i] = f"{flag}={value}"
    return out


def align_intervals(ad, cmd: list, extra: list, preset_iters: int, log=lambda m: None) -> list:
    """train.extra_args set another iteration count: the export / eval intervals the command sets to the iteration
    count (Brush --export-every / --eval-every) follow it, unless extra_args sets them too. Otherwise the export
    would come at the old count (never reached, or too early)."""
    n = cmd_value(cmd, ad.iters_option)
    if n is None or n == str(preset_iters):
        return cmd
    given = {str(a).partition("=")[0] for a in extra if _opt(a)}
    moved = [o for o in ad.interval_options if o not in given and cmd_value(cmd, o) is not None]
    for o in moved:
        cmd = set_value(cmd, o, n)
    if moved:
        log(f"train.extra_args {ad.iters_option} {n}: {' '.join(moved)} set to {n} as well")
    return cmd


def last_export(ad, cmd: list, iters: int) -> tuple[int, str | None]:
    """(iteration of the last export the command asks for, warning or None). With an export interval N that does not
    divide the step count (train.extra_args --export-every N), the last export is at floor(iters / N) * N: that is
    the finished result, not "stopped early" (upgrade review 12-20)."""
    raw = cmd_value(cmd, getattr(ad, "export_every_option", ""))
    try:
        every = int(raw) if raw is not None else 0
    except ValueError:
        return iters, None
    if every <= 0 or iters % every == 0:
        return iters, None
    last = (iters // every) * every
    opt = ad.export_every_option
    if last == 0:
        return iters, (f"{opt} {every} is more than the {iters} training steps: the trainer may write no export at "
                       f"all. Set {opt} to {iters} (or a divisor of it) in train.extra_args")
    return last, (f"{opt} {every} does not divide the {iters} training steps: the last export is at step {last}, so "
                  f"steps {last + 1}-{iters} are not in the result. Use a divisor of {iters} in train.extra_args")


def oom_hint(ad, lines, cap, width) -> str:
    """' - looks like the GPU ran out of memory ...' when the trainer output says so, else ''."""
    from ..trainers.base import looks_oom
    if not looks_oom(lines):
        return ""
    lower = []
    if ad.cap_option:
        try:
            lower.append(f"{ad.cap_option}={max(100_000, int(cap) // 2)}" if cap else ad.cap_option)
        except ValueError:
            lower.append(ad.cap_option)
    if ad.width_option:
        lower.append(f"{ad.width_option}={min(int(width), 1280) if str(width).isdigit() else 1280}")
    return (f" - looks like the GPU ran out of memory (splat cap {cap or '?'}, resolution {width or '?'} px). Lower it: "
            f"gpu_profile: 6gb or 4gb in project.yaml, or train.extra_args [{', '.join(lower)}]"
            " (joint training: joint.max_splats)")


def failed_folders_note(train_dir: Path, base: str, keep: int = FAILED_KEEP) -> str | None:
    """More than keep failed folders of one trainer/preset (<base>[_N]_failed_<time>): a line naming the older ones and
    their size, for the user to delete by hand (results are never deleted automatically)."""
    import re
    if not Path(train_dir).is_dir():
        return None
    pat = re.compile(re.escape(base) + r"(?:_\d+)?_failed_\d{8}_\d{6}(?:_\d+)?")
    fails = sorted((d for d in Path(train_dir).iterdir() if d.is_dir() and pat.fullmatch(d.name)),
                   key=lambda d: (d.stat().st_mtime, d.name))
    if len(fails) <= keep:
        return None
    older = fails[:-keep]
    size = 0
    for d in older:
        for dp, _, fs in os.walk(d):
            for fn in fs:
                try:
                    size += os.lstat(os.path.join(dp, fn)).st_size
                except OSError:
                    pass
    return (f"{len(fails)} failed {base} training folders in {train_dir}; the {len(older)} oldest "
            f"({', '.join(d.name for d in older)}) take {size / 1e9:.2f} GB. Delete them by hand if you no longer "
            f"need them (IndoorGS never deletes results)")


def _opt(c) -> bool:
    return isinstance(c, str) and c.startswith("--")


def override_args(cmd: list, extra: list) -> list:
    """cmd + extra, where an option named in extra replaces the default in cmd. Both forms count, `--x=v` and
    `--x v` (Brush defaults are written as `--x v`; review 13: the old filter only matched `--x=v`, so both values
    went on the command line). A default's value token goes with it only when extra gives the option a value."""
    keys = {}
    for i, a in enumerate(extra):
        if _opt(a):
            k, eq, _ = a.partition("=")
            keys[k] = keys.get(k, False) or bool(eq) or (i + 1 < len(extra) and not _opt(extra[i + 1]))
    out, i = [], 0
    while i < len(cmd):
        c = cmd[i]
        k = c.partition("=")[0] if _opt(c) else None
        if k in keys:
            i += 2 if (keys[k] and "=" not in c and i + 1 < len(cmd) and not _opt(cmd[i + 1])) else 1
            continue
        out.append(c)
        i += 1
    return out + list(extra)


def section_args(args, name: str, log) -> list[str]:
    """train.extra_args with {section} replaced by the section name (one project.yaml, a different noise-infill mesh
    per section). An --opt=<path> that held {section} and whose file does not exist is left out for that section
    (logged), so sections without their own file train as before."""
    out = []
    for a in args or []:
        a = str(a)
        if "{section}" not in a:
            out.append(a)
            continue
        a = a.replace("{section}", name)
        if a.startswith("--") and "=" in a:
            val = a.split("=", 1)[1]
            if ("/" in val or "\\" in val) and not Path(val).exists():
                log(f"train.extra_args: {a.split('=', 1)[0]} left out for {name} (no file {val})")
                continue
        out.append(a)
    return out


class Train(Stage):
    name = "train"
    uses_gpu = True

    def _run_dir(self, ctx: StageContext) -> Path:
        """Latest finished run; but a higher-numbered run whose training finished and only its eval.json /
        stats.json are missing is the one to finish (run then completes it without retraining)."""
        t = ctx.project.cfg.train
        run = ctx.paths.latest_train_run(t.trainer, t.preset)
        runs = ctx.paths.train_runs(t.trainer, t.preset)
        if runs and runs[-1][1] != run and self._half_done(runs[-1][1]):
            return runs[-1][1]
        return run

    @classmethod
    def _half_done(cls, run: Path) -> bool:
        """Trained (splat.ply) with a record (train_run.json, or an older version's stats.json) but not all files."""
        return ((run / "splat.ply").exists() and ((run / RUN_JSON).exists() or (run / "stats.json").exists())
                and not all(p.exists() for p in cls._files(run)))

    @staticmethod
    def _files(run: Path) -> list[Path]:
        return [run / "splat.ply", run / "eval.json", run / "stats.json"]

    def outputs(self, ctx: StageContext) -> list[Path]:
        return self._files(self._run_dir(ctx))

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return []          # previous training stays in place; train into a new numbered folder

    @staticmethod
    def input_identity(ctx: StageContext) -> dict | None:
        """Identity of the registration training reads (data_clean, else data). data_seed and data_prep are built
        from it."""
        from .walls import model_identity
        p = ctx.paths
        src = p.data_clean / "sparse" / "0"
        return model_identity(src if src.exists() else p.data_model)

    def stale_input(self, ctx: StageContext) -> bool:
        """The latest finished run was trained on another registration (e.g. --rerun register cut off, then a
        normal run). Runs without the record (older versions) count as current."""
        f = self._run_dir(ctx) / "stats.json"
        if not f.exists():
            return False
        try:
            old = json.loads(f.read_text(encoding="utf-8")).get("input_model")
        except (OSError, ValueError):
            return False
        return old is not None and old != self.input_identity(ctx)

    @staticmethod
    def settings(ctx: StageContext) -> dict:
        return {**settings_record(ctx.project.cfg.train, "train"), "gpu_profile": ctx.project.cfg.gpu_profile}

    def stale_settings(self, ctx: StageContext) -> str | None:
        f = self._run_dir(ctx) / "stats.json"
        try:
            old = json.loads(f.read_text(encoding="utf-8")).get("settings") if f.exists() else None
        except (OSError, ValueError):
            return None
        return settings_diff(old, self.settings(ctx))

    def is_done(self, ctx: StageContext) -> bool:
        if not super().is_done(ctx):
            return False
        return not self.stale_input(ctx)

    def _target(self, ctx: StageContext) -> Path:
        """Folder to train into now. New number if the latest is finished and this is a rerun (or the number of an
        unfinished higher-numbered folder); else the latest (an unfinished one is moved aside in run)."""
        run = self._run_dir(ctx)
        stale = all(p.exists() for p in self._files(run)) and not ctx.rerun and self.stale_input(ctx)
        if stale:
            ctx.log(f"{run.name} was trained on an older registration -> training again in a new folder")
        if all(p.exists() for p in self._files(run)) and (ctx.rerun or stale):
            t = ctx.project.cfg.train
            runs = ctx.paths.train_runs(t.trainer, t.preset)
            if runs and runs[-1][1] != run and not all(p.exists() for p in self._files(runs[-1][1])):
                # an interrupted earlier rerun (e.g. _2 without splat.ply): reuse its number, run moves it aside
                return runs[-1][1]
            return ctx.paths.new_train_run(t.trainer, t.preset)
        return run

    @staticmethod
    def _lichtfeld_config(ctx: StageContext, run: Path, cmd: list) -> tuple[list, dict]:
        """train.lichtfeld_overrides -> run/lichtfeld_config.json + --config=. Returns (command, record)."""
        from ..trainers import lichtfeld as lf
        t = ctx.project.cfg.train
        if any(isinstance(c, str) and (c == "--config" or c.startswith("--config=")) for c in cmd):
            raise ValueError("cannot combine with --config in train.extra_args (use one)")
        if t.lichtfeld_template:
            src = Path(t.lichtfeld_template)
            src = src if src.is_absolute() else ctx.project.root / src
            if src.is_dir():
                found = sorted(src.rglob("training_config.json"), key=lambda f: f.stat().st_mtime)
                if not found:
                    raise ValueError(f"no training_config.json in lichtfeld_template folder: {src}")
                src = found[-1]
            elif not src.is_file():
                raise ValueError(f"lichtfeld_template not found: {src}")
        else:
            dirs = [ctx.paths.train] + [sp.train for _, sp in ctx.project.sections() if sp.train != ctx.paths.train]
            src = lf.find_template(dirs, skip=run)
            if src is None:
                raise ValueError("no base config (training_config.json); LichtFeld cannot dump config only. "
                                 "first run LichtFeld training once without overrides with train.eval_split: true, "
                                 "or set train.lichtfeld_template to a training_config.json path")
        opt = lf.build_config(lf.read_optimization(src), dict(t.lichtfeld_overrides), cmd)
        out = run / lf.CONFIG_NAME
        out.write_text(json.dumps(opt, indent=2, ensure_ascii=False), encoding="utf-8")
        ctx.log(f"train.lichtfeld_overrides {t.lichtfeld_overrides} (base {src}, {len(opt)} keys) "
                f"-> --config={out.name}")
        rec = {"keys": dict(t.lichtfeld_overrides), "template": str(src), "config": lf.CONFIG_NAME}
        return [*cmd, f"--config={out}"], rec

    def run(self, ctx: StageContext) -> StageResult:
        cfg, p = ctx.project.cfg, ctx.paths
        ad = REGISTRY[cfg.train.trainer]
        exe = getattr(cfg.tools, cfg.train.trainer)
        info = ad.detect(exe)
        if not info.found:
            return StageResult(False, info.message)
        if info.missing_options:
            return StageResult(False, f"{info.message} - trainer version differs ({exe})")
        presets = ad.presets()
        if cfg.train.preset not in presets:
            return StageResult(False, f"unknown preset: {cfg.train.preset} (available: {list(presets)})")
        preset = presets[cfg.train.preset]
        # data_seed (seed points on wall planes, stages/walls.py) > data_clean > data
        # data_seed only if wall features are on in the current settings/coords and it was built from the current
        # data_clean (stages/walls.seed_usable)
        from .walls import seed_usable
        use_seed, why = seed_usable(ctx)
        if not use_seed and (p.data_seed / "sparse" / "0").exists():
            ctx.log(f"data_seed not used: {why} -> training on data_clean")
        cands = ((p.data_seed,) if use_seed else ()) + (p.data_clean,)
        data_dir = next((d for d in cands if (d / "sparse" / "0").exists()), p.data)
        if data_dir == p.data_seed:
            ctx.log("training on data_seed (with wall plane seed points)")
        if data_dir == p.data:
            ctx.log("note: no data_clean -> training on data")
        if not (data_dir / "sparse" / "0").exists():
            return StageResult(False, f"no training input: {data_dir}/sparse/0 (run register first)")

        tc = cfg.train
        from ..trainers import prep
        flat = tc.flat_seed and data_dir == p.data_seed
        if flat and tc.trainer != "brush":
            ctx.log(f"train.flat_seed: {tc.trainer} does not read init.ply (Brush only) -> off")
            flat = False
        fso = tc.flat_seed_opacity
        if flat and fso is None:
            from .walls import walls_mode
            fso = FLAT_OPACITY_DETECT if walls_mode(ctx) == "detect" else FLAT_OPACITY_PLAN
        popts = {"exposure": tc.exposure, "exposure_mode": tc.exposure_mode, "sor": tc.sor, "sor_k": tc.sor_k, "sor_beta": tc.sor_beta,
                 "flat_seed": flat, "seed_spacing": cfg.walls.seed_spacing,
                 "flat_seed_opacity": FLAT_OPACITY_PLAN if fso is None else fso}
        if popts["flat_seed"]:
            from .walls import seed_units
            u = seed_units(ctx)            # detected planes: seeds live in model units, not metres
            thin = prep.FLAT_THIN if tc.flat_seed_thin is None else float(tc.flat_seed_thin)
            if u != 1.0 or tc.flat_seed_thin is not None:
                popts["seed_spacing"] = cfg.walls.seed_spacing * u
                popts["seed_thin"] = thin * u
        if tc.flat_seed and data_dir != p.data_seed:
            ctx.log("train.flat_seed: not training on data_seed (no wall seeds) -> off for this section")
        prep_rec = None
        if prep.wanted(popts):
            try:
                prep_rec = prep.build(data_dir, p.root / "data_prep", popts, log=ctx.log)
            except (OSError, ValueError) as e:
                return StageResult(False, f"training input preparation (train.exposure/sor/flat_seed): {e}")
            data_dir = p.root / "data_prep"

        es = cfg.train.eval_split
        split = None
        if es and cfg.train.eval_list is not None:    # pinned eval images (evalsplit.py): train on renamed links
            from ..trainers import evalsplit
            try:
                split = evalsplit.build(data_dir, p.data_eval, cfg.train.eval_list, ad_every(ad),
                                        base=ctx.project.root, log=ctx.log)
            except (OSError, ValueError) as e:
                return StageResult(False, f"train.eval_list: cannot build eval split folder: {e}")
            data_dir = p.data_eval

        run = self._target(ctx)
        if run.exists() and not ctx.rerun:
            rec, why = self._finishable(ctx, run, ad)
            if rec is not None:
                ctx.log(f"{run.name}: training had finished but eval.json / stats.json were not written -> "
                        f"finishing them now (no retraining)")
                return self._finish(ctx, run, ad, data_dir, es, split, prep_rec, rec)
            if why:
                ctx.log(f"{run.name}: cannot be finished without retraining ({why})")
        if run.exists():
            ctx.log(f"unfinished {run.name} -> {self._aside(ctx, run)}")
        run.mkdir(parents=True)
        cmd = ad.command(exe, data_dir, run, preset, cfg.gpu_profile, eval_split=es)
        extra = section_args(cfg.train.extra_args, ctx.section.name, ctx.log)
        if extra:
            cmd = override_args(cmd, extra)
            ctx.log(f"train.extra_args: {' '.join(extra)}")
            cmd = align_intervals(ad, cmd, extra, preset.iters, ctx.log)
        lfo = None
        if cfg.train.lichtfeld_overrides:
            try:
                cmd, lfo = self._lichtfeld_config(ctx, run, cmd)
            except (OSError, ValueError) as e:
                msg = str(e) if str(e).startswith("train.lichtfeld_overrides") else f"train.lichtfeld_overrides: {e}"
                return StageResult(False, f"{msg} -> {self._aside(ctx, run)}")
        ctx.log(f"{ad.name} {info.version or ''} preset {cfg.train.preset}: {preset.note}")
        trainer = self._trainer_record(ctx, ad, info)
        ginfo = self._gpu_record(ctx, ad, cmd)
        if not es:
            ctx.log("train.eval_split: false -> training on all images (final). No eval images, so no PSNR")
        try:
            iters = int(cmd_value(cmd, ad.iters_option) or preset.iters)
        except ValueError:
            iters = preset.iters
        want, why = last_export(ad, cmd, iters)
        if why:
            ctx.log("warning: train.extra_args: " + why)
        rec = {"version": schemas.VERSION, "settings": self.settings(ctx), "input_model": self.input_identity(ctx),
               "eval_split": es, "iters": iters, "gpu": ginfo, "trainer": trainer, "lichtfeld_overrides": lfo,
               "command": [str(c) for c in cmd]}
        if want != iters:
            rec["last_export"] = want
        schemas.write_json(run / RUN_JSON, rec)
        r = runner.run(cmd, log_file=run / "train_log.txt")
        result = ad.find_result(run)
        from ..trainers.base import result_iteration
        n = result_iteration(result)
        early = r.ok and result is not None and n is not None and n < want
        if not r.ok or result is None or early:
            tail = " / ".join(r.tail[-3:])
            hint = oom_hint(ad, r.tail, ginfo.get("max_splats"), ginfo.get("max_resolution"))
            if early:
                head = (f"training stopped early at iteration {n} of {iters} (exit code 0, last export {result.name}"
                        + (f", expected {want}" if want != iters else "") + ")")
            else:
                head = f"training failed (code {r.code}, PLY {'present' if result else 'missing'}): {tail}"
            return StageResult(False, f"{head}{hint} -> {self._aside(ctx, run)}")
        link_or_copy(result, run / "splat.ply")
        return self._finish(ctx, run, ad, data_dir, es, split, prep_rec, rec)

    def _aside(self, ctx: StageContext, run: Path) -> str:
        """Move a failed run folder aside; mention older failed folders piling up. Returns the new name (or '-')."""
        old = move_aside(run)
        t = ctx.project.cfg.train
        note = failed_folders_note(run.parent, f"{t.trainer}_{t.preset}")
        if note:
            ctx.log(note)
        return old.name if old else "-"

    def _finishable(self, ctx: StageContext, run: Path, ad) -> tuple[dict | None, str]:
        """(launch record, "") if run's training finished and only eval.json / stats.json are missing and its record
        matches the current settings and input; else (None, reason) ("" = nothing to finish)."""
        from ..trainers.base import result_iteration
        if not (run / "splat.ply").exists() or all(p.exists() for p in self._files(run)):
            return None, ""
        rec = None
        for name in (RUN_JSON, "stats.json"):        # stats.json: an older version wrote it before evaluating
            try:
                rec = schemas.read_json(run / name) if (run / name).exists() else None
            except Exception:  # noqa: BLE001
                rec = None
            if isinstance(rec, dict):
                break
        if not isinstance(rec, dict):
            return None, "no launch record"
        result = ad.find_result(run)
        if result is None:
            return None, f"no {ad.name} export in the folder"
        it, want = result_iteration(result), rec.get("last_export", rec.get("iters"))
        if it is not None and isinstance(want, int) and it < want:
            return None, f"export stopped at iteration {it} of {want}"
        diff = settings_diff(rec.get("settings"), self.settings(ctx)) if "settings" in rec else "no settings record"
        if diff:
            return None, f"settings changed since: {diff}"
        if rec.get("input_model") is not None and rec.get("input_model") != self.input_identity(ctx):
            return None, "trained on another registration"
        return rec, ""

    @staticmethod
    def _trainer_record(ctx: StageContext, ad, info) -> dict:
        pin = ad.pinned_version()
        ver = info.version or ""
        if pin and ver != pin:
            ctx.log(f"warning: {ad.name} version {ver or 'unknown'} is not the pinned / verified {pin} "
                    f"(docs/TOOLS_PIN.md): option names were checked with --help, but results and output files may "
                    f"differ from the measurements")
        return {"name": ad.name, "version": ver or None, "pinned": pin or None,
                "matches_pin": (ver == pin) if pin else None}

    @staticmethod
    def _gpu_record(ctx: StageContext, ad, cmd: list) -> dict:
        """Resolved GPU profile and the splat cap / resolution actually on the command line (extra_args included)."""
        from .. import gpu
        conf = ctx.project.cfg.gpu_profile
        prof = gpu.resolve(conf)
        vram = gpu.detect_vram_gb()

        def num(v):
            return int(v) if v is not None and str(v).isdigit() else v
        cap, width = num(cmd_value(cmd, ad.cap_option)), num(cmd_value(cmd, ad.width_option))
        ctx.log(f"GPU profile {prof} (gpu_profile: {conf}, GPU {f'{vram} GB' if vram else 'not detected'}): splat cap "
                f"{cap if not isinstance(cap, int) else f'{cap:,}'}, max resolution {width} px"
                + (" - smaller than the measured 8 GB baseline, untested on real hardware" if prof in gpu.SMALL else ""))
        if vram and vram < 8 and prof not in gpu.SMALL:
            ctx.log(f"note: {vram} GB GPU with gpu_profile {conf} -> {prof} (measured on 8 GB); if training runs out "
                    f"of memory use gpu_profile: auto (picks {gpu.profile_for(vram)})")
        return {"configured": conf, "profile": prof, "vram_gb": vram, "max_splats": cap, "max_resolution": width}

    def _finish(self, ctx: StageContext, run: Path, ad, data_dir: Path, es: bool, split, prep_rec,
                rec: dict) -> StageResult:
        """splat.ply -> stats (PLY, see-through) -> evaluation -> eval.json -> stats.json (written last: it marks the
        run finished). A failing evaluation keeps the trained run in place (the next run only evaluates again)."""
        splat = run / "splat.ply"
        lfo = rec.get("lichtfeld_overrides")
        try:
            stats = ply_stats(splat)
        except Exception as e:  # noqa: BLE001
            return StageResult(False, f"PLY read failed: {e} -> {self._aside(ctx, run)}")
        from .walls import seethrough_stats
        see = seethrough_stats(ctx, splat)
        if see is not None:
            stats["wall_seethrough"] = see
            nv = see.get("novel") or {}
            ctx.log(f"wall see-through: training views {see['walls_pct']}% / new views wall {nv.get('walls_pct')}% "
                    f"floor {nv.get('floor_pct')}% (visible cells with coverage < {see['min_cover']:g}; "
                    f"coverage < {nv.get('strict_cover', 0.9):g}: wall {nv.get('walls_pct_strict')}% "
                    f"floor {nv.get('floor_pct_strict')}%)")
            vr = see.get("vr") or {}
            if vr:
                ctx.log(f"VR view see-through (plane ±{vr.get('band', 0) * 100:.0f} cm only): wall {vr.get('walls_pct_5')}% "
                        f"floor {vr.get('floor_pct_5')}% (coverage < 0.9: wall {vr.get('walls_pct_9')}% "
                        f"floor {vr.get('floor_pct_9')}%)")
        if lfo is not None:
            stats["lichtfeld_overrides"] = lfo
        if prep_rec is not None:
            from ..trainers import prep
            stats["prep"] = prep.summary(prep_rec)
        stats["input_model"] = self.input_identity(ctx)
        stats["settings"] = self.settings(ctx)
        for k in ("gpu", "trainer"):
            if rec.get(k) is not None:
                stats[k] = rec[k]
        only = None
        if split is not None:
            only = {Path(new).stem for new, old in split["rename"].items() if old in set(split["eval_stable"])}
        try:
            ev = ad.evaluate(run, data_dir, only=only) if es else None
        except Exception as e:  # noqa: BLE001
            return StageResult(False, f"evaluation failed ({type(e).__name__}: {e}); the trained PLY is kept in "
                                      f"{run.name}: run again to redo only the evaluation (no retraining)")
        if ev is None:
            if es:
                ctx.log("warning: no evaluation result (psnr=null in eval.json)")
            ev = {"psnr": None, "ssim": None, "n_eval": 0}
        if split is not None:       # restore original names + record pinned list (to compare runs on the same images)
            from ..trainers import evalsplit
            if ev.get("worst"):
                ev["worst"] = [evalsplit.original_name(split, w) or w for w in ev["worst"]]
            ev["eval_list"] = {"spec": split["spec"], "stable": split["eval_stable"], "extra": split["eval_extra"],
                               "dropped": split["eval_dropped"]}
        if lfo is not None:
            ev["lichtfeld_overrides"] = lfo
        schemas.write_json(run / "eval.json", {"version": schemas.VERSION, **ev, "eval_split": es})
        schemas.write_json(run / "stats.json", stats)
        msg = (f"{stats['count']:,} splats, semi-transparent {stats['translucent_ratio'] * 100:.1f}%, "
               f"PSNR {ev['psnr'] if ev['psnr'] is not None else '-'}")
        return StageResult(True, f"{run.name}: {msg}", self._files(run))
