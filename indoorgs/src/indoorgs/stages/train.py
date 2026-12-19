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
- on failure the run folder is moved aside to <name>_failed_<time>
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
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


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
        t = ctx.project.cfg.train
        return ctx.paths.latest_train_run(t.trainer, t.preset)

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
        if run.exists():
            ctx.log(f"unfinished {run.name} -> {move_aside(run).name}")
        run.mkdir(parents=True)
        cmd = ad.command(exe, data_dir, run, preset, cfg.gpu_profile, eval_split=es)
        extra = section_args(cfg.train.extra_args, ctx.section.name, ctx.log)
        if extra:
            cmd = override_args(cmd, extra)
            ctx.log(f"train.extra_args: {' '.join(extra)}")
        lfo = None
        if cfg.train.lichtfeld_overrides:
            try:
                cmd, lfo = self._lichtfeld_config(ctx, run, cmd)
            except (OSError, ValueError) as e:
                old = move_aside(run)
                msg = str(e) if str(e).startswith("train.lichtfeld_overrides") else f"train.lichtfeld_overrides: {e}"
                return StageResult(False, f"{msg} -> {old.name if old else '-'}")
        ctx.log(f"{ad.name} {info.version or ''} preset {cfg.train.preset}: {preset.note}")
        if not es:
            ctx.log("train.eval_split: false -> training on all images (final). No eval images, so no PSNR")
        r = runner.run(cmd, log_file=run / "train_log.txt")
        result = ad.find_result(run)
        if not r.ok or result is None:
            tail = " / ".join(r.tail[-3:])
            old = move_aside(run)
            return StageResult(False, f"training failed (code {r.code}, PLY {'present' if result else 'missing'}): {tail} "
                                      f"-> {old.name if old else '-'}")
        splat = run / "splat.ply"
        link_or_copy(result, splat)
        try:
            stats = ply_stats(splat)
        except Exception as e:  # noqa: BLE001
            old = move_aside(run)
            return StageResult(False, f"PLY read failed: {e} -> {old.name if old else '-'}")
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
            stats["prep"] = prep.summary(prep_rec)
        stats["input_model"] = self.input_identity(ctx)
        stats["settings"] = self.settings(ctx)
        schemas.write_json(run / "stats.json", stats)
        only = None
        if split is not None:
            only = {Path(new).stem for new, old in split["rename"].items() if old in set(split["eval_stable"])}
        ev = ad.evaluate(run, data_dir, only=only) if es else None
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
        msg = (f"{stats['count']:,} splats, semi-transparent {stats['translucent_ratio'] * 100:.1f}%, "
               f"PSNR {ev['psnr'] if ev['psnr'] is not None else '-'}")
        return StageResult(True, f"{run.name}: {msg}", self._files(run))
