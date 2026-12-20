"""5½. Short retraining after post-processing (after fill, before merge). Post-processed PLY ->
train/<run>/finetune/splat_ft.ply, finetune.json, eval.json, stats.json, train_log.txt

wall_ab RESULTS2 E: training 1000 more iterations from a PLY fixed by snap/floaters etc. beats raw + the same
retraining (the scene re-fits the fixed areas).
- Input = the PLY merge would use now (finetune_input): fill/holes_backdrop.ply if present, else the latest training
  folder's best_ply (repaired > clean > walls > splat.ply, settings/time checked. stages/snap.best_ply)
- Brush: build a view folder train/<run>/finetune/data/ linking the training data (data_clean, else data) and put the
  input PLY there as init.ply (hard link, else copy). Source data_clean/data_seed untouched. Continue finetune.iters
  iterations from the original iteration number (N of export_<N>.ply, else the preset iteration count):
  --start-iter N --total-steps N+iters, position/scale learning rates start=end (Brush restarts the learning rate
  schedule from the initial value even with --start-iter), --growth-stop-iter N (no growth), with refine=False
  --refine-every larger than total (no prune/resample either). Option names: trainers/brush.py OPT_*.
- LichtFeld: skipped, no verified way to disable densification (logged in applies). trainers/lichtfeld.py
- Input PLY is never overwritten. On rerun the previous finetune/ moves to finetune_prev_<time>; on failure to
  finetune_failed_<time>.
- merge uses splat_ft.ply only if finetune_valid: enabled (trainer supports it), finetune.json input path/input time/
  settings match the current ones, and splat_ft.ply is newer than the input. If an earlier stage is rerun and the
  input changes, the result is treated as stale and not used.
"""
from __future__ import annotations

import os
from pathlib import Path

from .. import schemas
from ..colmap import runner
from ..colmap.runner import move_aside
from ..config import FINETUNE_TRAINERS
from ..fsutil import is_dir_link
from ..trainers import REGISTRY
from .base import Stage, StageContext, StageResult

FT_DIR = "finetune"
FT_PLY = "splat_ft.ply"
FT_JSON = "finetune.json"
DATA_VIEW = "data"


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else -1.0


def _latest_run(project, paths) -> Path:
    t = project.cfg.train
    return paths.latest_train_run(t.trainer, t.preset)


def ft_dir(project, paths) -> Path:
    return _latest_run(project, paths) / FT_DIR


def ft_supported(project) -> tuple[bool, str]:
    """(finetune possible with this trainer, else reason)."""
    t = project.cfg.train.trainer
    ad = REGISTRY.get(t)
    if ad is None or t not in FINETUNE_TRAINERS or ad.finetune_unsupported:
        return False, (ad.finetune_unsupported if ad is not None and ad.finetune_unsupported
                       else f"{t}: finetune not supported")
    return True, ""


def ft_on(project) -> bool:
    return bool(project.cfg.finetune.enabled) and ft_supported(project)[0]


def finetune_input(project, paths) -> Path:
    """finetune input = the PLY merge uses when there is no finetune (fill > best_ply)."""
    from .fill import fill_valid
    if project.cfg.fill.enabled and fill_valid(project, paths):
        return paths.fill_ply
    from .snap import best_ply, chain_flags
    return best_ply(_latest_run(project, paths), *chain_flags(project, paths))


def _rel(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(p)


def pick_args(extra, keys) -> list[str]:
    """The options of extra named in keys (`--x=v`, or `--x v` with its value), in order."""
    out, extra, i = [], [str(a) for a in (extra or [])], 0
    while i < len(extra):
        a = extra[i]
        if a.startswith("--") and a.partition("=")[0] in keys:
            out.append(a)
            if "=" not in a and i + 1 < len(extra) and not extra[i + 1].startswith("--"):
                out.append(extra[i + 1])
                i += 1
        i += 1
    return out


def passthrough_args(project, extra=None) -> list[str]:
    """train.extra_args options the original training used that finetune_command also sets (Brush --sh-degree,
    --max-resolution): finetune must train at the same SH degree and resolution (12-20 review)."""
    ad = REGISTRY.get(project.cfg.train.trainer)
    keys = getattr(ad, "finetune_passthrough", []) if ad is not None else []
    return pick_args(project.cfg.train.extra_args if extra is None else extra, keys) if keys else []


def fingerprint(project) -> dict:
    """Settings that decide whether the result can be reused (retrain if they change)."""
    f, t = project.cfg.finetune, project.cfg.train
    fp = {"trainer": t.trainer, "preset": t.preset, "iters": int(f.iters), "lr_mean": float(f.lr_mean),
          "lr_scale": float(f.lr_scale), "refine": bool(f.refine)}
    fp["eval_split"] = bool(t.eval_split)    # recorded since 12-03 (default false); missing in old records = true
    ex = passthrough_args(project)
    if ex:                                   # 12-20; left out when empty so finished finetunes stay valid
        fp["extra_args"] = ex
    return fp


def eval_mismatch(run: Path, project, paths) -> str | None:
    """Why finetune must not report a PSNR, or None: the held-out images of the original training (its eval.json
    eval_split / eval_list) are not the ones the current settings would hold out, so finetune would score on images
    the trained PLY has already seen (12-20 review)."""
    t = project.cfg.train
    if not t.eval_split:
        return None
    try:
        ev = schemas.read_json(run / "eval.json")
    except Exception:  # noqa: BLE001
        ev = None
    if not isinstance(ev, dict) or "eval_split" not in ev:
        return f"{run.name}/eval.json is missing or has no eval_split (held-out images unknown)"
    if not ev.get("eval_split"):
        return f"{run.name} was trained on all images (eval_split false), so every eval image was trained on"
    rec = ev.get("eval_list")
    if (rec is None) != (t.eval_list is None):
        return (f"{run.name} used {'a pinned eval list' if rec else 'every 8th image'} but train.eval_list is now "
                f"{t.eval_list!r}")
    if rec is not None:
        try:
            sp = schemas.read_json(paths.data_eval / "split.json")
        except Exception:  # noqa: BLE001
            sp = None
        if not isinstance(sp, dict) or sorted(sp.get("eval_stable", [])) != sorted(rec.get("stable", [])):
            return f"data_eval/split.json eval images differ from those {run.name} held out"
    return None


def _same_config(rec_cfg, project) -> bool:
    """Whether finetune.json config matches current settings. Old records without eval_split = old default true."""
    if not isinstance(rec_cfg, dict):
        return False
    return {"eval_split": True, **rec_cfg} == fingerprint(project)


def finetune_valid(project, paths) -> Path | None:
    """Usable splat_ft.ply, else None (disabled, trainer unsupported, input changed, settings changed, stale)."""
    if not ft_on(project):
        return None
    d = ft_dir(project, paths)
    out, js = d / FT_PLY, d / FT_JSON
    src = finetune_input(project, paths)
    if not (out.exists() and js.exists() and src.exists()):
        return None
    try:
        rec = schemas.read_json(js)
    except Exception:  # noqa: BLE001
        return None
    if rec.get("input") != _rel(src, paths.root) or not _same_config(rec.get("config"), project):
        return None
    if _mtime(out) < _mtime(src):
        return None
    im = rec.get("input_mtime")
    if im is None or abs(float(im) - _mtime(src)) > 1e-3 or rec.get("input_size") != src.stat().st_size:
        return None                                   # input replaced by a different file (e.g. an old one restored)
    return out


def section_ply(project, paths) -> Path:
    """Section PLY for merge: valid splat_ft.ply > fill > best_ply."""
    return finetune_valid(project, paths) or finetune_input(project, paths)


def start_iter(run: Path, preset_iters: int) -> int:
    """Last iteration of the original training: largest N among export_<N>.ply in run, else preset iterations."""
    ns = [int(p.stem.split("_")[-1]) for p in run.glob("export_*.ply") if p.stem.split("_")[-1].isdigit()]
    return max(ns) if ns else int(preset_iters)


# ---------------- data view folder (so init.ply is never put in the source folder) ----------------
_is_dir_link = is_dir_link          # symlink or Windows junction (shared helper)


def _link_dir(src: Path, dst: Path) -> str:
    """Folder link: symlink > (Windows) junction > per-file hard links (else copies). Returns the method name."""
    try:
        os.symlink(src, dst, target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        try:
            import _winapi
            _winapi.CreateJunction(str(src), str(dst))
            return "junction"
        except (ImportError, OSError, AttributeError):
            pass
    from .train import link_or_copy
    for f in src.rglob("*"):
        t = dst / f.relative_to(src)
        if f.is_dir():
            t.mkdir(parents=True, exist_ok=True)
        else:
            t.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(f, t)
    return "copy"


def build_data_view(src_data: Path, view: Path, init_ply: Path) -> dict:
    """Link top-level entries of src_data into view/ and put init_ply as view/init.ply (hard link, else copy)."""
    from ..trainers.brush import INIT_PLY
    from .train import link_or_copy
    view.mkdir(parents=True)
    modes = {}
    for e in sorted(src_data.iterdir()):
        if e.name == INIT_PLY:
            continue
        if e.is_dir():
            modes[e.name] = _link_dir(e, view / e.name)
        else:
            link_or_copy(e, view / e.name)
            modes[e.name] = "file"
    link_or_copy(init_ply, view / INIT_PLY)
    return modes


def remove_data_view(view: Path) -> None:
    """Remove only folder links in the view folder (link targets = sources untouched). Hard-linked/copied files stay."""
    if not view.is_dir():
        return
    for e in view.iterdir():
        if _is_dir_link(e):
            if e.is_symlink():
                e.unlink()
            else:
                os.rmdir(e)                            # junction: only the link is removed


def _has_init_ply(d: Path) -> list[Path]:
    """init.ply below the top level (a top-level one, e.g. data_prep's flat_seed start, is left out of the view)."""
    from ..trainers.brush import INIT_PLY
    return [p for p in d.rglob(INIT_PLY) if p.parent != d]


def _trained_on_prep(project, paths) -> bool:
    """The latest training run used data_prep (stats.json prep, trainers/prep.py)."""
    try:
        st = schemas.read_json(_latest_run(project, paths) / "stats.json")
    except (OSError, ValueError, TypeError):
        return False
    return bool(isinstance(st, dict) and st.get("prep"))


class Finetune(Stage):
    name = "finetune"
    uses_gpu = True

    def applies(self, ctx: StageContext) -> bool:
        if not ctx.project.cfg.finetune.enabled:
            return False
        ok, why = ft_supported(ctx.project)
        if not ok:
            ctx.log(f"finetune: {why}")
        return ok

    def outputs(self, ctx: StageContext) -> list[Path]:
        d = ft_dir(ctx.project, ctx.paths)
        return [d / FT_PLY, d / FT_JSON, d / "eval.json", d / "stats.json"]

    def is_done(self, ctx: StageContext) -> bool:
        return super().is_done(ctx) and finetune_valid(ctx.project, ctx.paths) is not None

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ft_dir(ctx.project, ctx.paths)]

    def run(self, ctx: StageContext) -> StageResult:
        from .train import ply_stats, link_or_copy
        pr, p = ctx.project, ctx.paths
        cfg, fc = pr.cfg, pr.cfg.finetune
        ad = REGISTRY[cfg.train.trainer]
        run = _latest_run(pr, p)
        if not (run / "splat.ply").exists():
            return StageResult(False, f"{run / 'splat.ply'} not found (run train first)")
        src = finetune_input(pr, p)
        if not src.exists():
            return StageResult(False, f"input PLY not found: {src}")
        exe = getattr(cfg.tools, cfg.train.trainer)
        info = ad.detect(exe)
        if not info.found:
            return StageResult(False, info.message)
        if info.missing_options:
            return StageResult(False, f"{info.message} - trainer version differs ({exe})")
        try:
            help_text = ad.help_text(exe)
        except Exception as e:  # noqa: BLE001
            return StageResult(False, f"{ad.name}: --help failed {e}")
        from ..trainers.base import missing_options
        miss = missing_options(ad.finetune_options, help_text)
        if miss:
            return StageResult(False, f"{ad.name}: missing finetune options {miss} "
                                      f"(check version; to disable: finetune: {{enabled: false}})")
        presets = ad.presets()
        if cfg.train.preset not in presets:
            return StageResult(False, f"unknown preset: {cfg.train.preset} (available: {list(presets)})")
        import dataclasses
        preset = presets[cfg.train.preset]
        w = ad.clamp_width(preset, cfg.gpu_profile)     # 4gb / 6gb profiles only; same as the training command
        if w != preset.width:
            preset = dataclasses.replace(preset, width=w)
        # images/cameras only -> data_clean (data_seed = same images/cameras plus points; init.ply replaces start splats)
        data_src = next((d for d in (p.data_clean, p.data) if (d / "sparse" / "0").exists()), None)
        prep_dir = p.root / "data_prep"
        if _trained_on_prep(pr, p) and (prep_dir / "sparse" / "0").exists():
            data_src = prep_dir          # same corrected images (train.exposure) the PLY was trained on
        only = None
        if cfg.train.eval_split and cfg.train.eval_list is not None and (p.data_eval / "split.json").exists():
            # train.eval_list: same eval split as the original training (renamed link folder, trainers/evalsplit.py)
            data_src = p.data_eval
            sp = schemas.read_json(p.data_eval / "split.json")
            stable = set(sp.get("eval_stable", []))
            only = {Path(new).stem for new, old in sp.get("rename", {}).items() if old in stable}
        if data_src is None:
            return StageResult(False, "no training data: data_clean/sparse/0, data/sparse/0 (run register first)")
        dup = _has_init_ply(data_src)
        if dup:
            return StageResult(False, f"training data folder already has init.ply ({dup[0]}): unclear which one Brush would use")

        d = run / FT_DIR
        if d.exists():
            ctx.log(f"previous {d.name} -> {move_aside(d, 'prev').name}")
        d.mkdir(parents=True)
        view = d / DATA_VIEW
        try:
            modes = build_data_view(data_src, view, src)
        except OSError as e:
            remove_data_view(view)
            old = move_aside(d)
            return StageResult(False, f"data view folder failed: {e} -> {old.name if old else '-'}")
        s0 = start_iter(run, preset.iters)
        es = cfg.train.eval_split
        no_eval = eval_mismatch(run, pr, p)
        if no_eval:
            ctx.log(f"warning: finetune PSNR off: {no_eval}. Training on all images instead; to measure it, rerun "
                    f"train with the current train.eval_split / eval_list")
            es = False
        cmd = ad.finetune_command(exe, view, d, preset, s0, fc.iters, fc.lr_mean, fc.lr_scale, fc.refine, eval_split=es)
        from .train import override_args, section_args
        ex = passthrough_args(pr, extra=section_args(cfg.train.extra_args, ctx.section.name, lambda m: None))
        if ex:
            cmd = override_args(cmd, ex)
            ctx.log(f"train.extra_args passed to finetune: {' '.join(ex)}")
        ctx.log(f"input {_rel(src, p.root)} -> iter {s0} -> {s0 + fc.iters} (data {data_src.name}, "
                f"position lr {fc.lr_mean:g}, scale {fc.lr_scale:g} fixed, no growth"
                f"{'' if fc.refine else ', no prune/resample'})")
        try:
            r = runner.run(cmd, log_file=d / "train_log.txt")
        finally:                      # also on cancel / Ctrl+C: the view holds links into the training data
            remove_data_view(view)
        result = ad.find_result(d)
        from ..trainers.base import result_iteration
        n_it = result_iteration(result)
        early = r.ok and result is not None and n_it is not None and n_it < s0 + fc.iters
        if not r.ok or result is None or early:
            tail = " / ".join(r.tail[-3:])
            old = move_aside(d)
            from .train import cmd_value, oom_hint
            hint = oom_hint(ad, r.tail, None, cmd_value(cmd, ad.width_option))
            head = (f"finetune stopped early at iteration {n_it} of {s0 + fc.iters} (exit code 0)" if early else
                    f"finetune failed (code {r.code}, PLY {'present' if result else 'missing'}): {tail}")
            return StageResult(False, f"{head}{hint} -> {old.name if old else '-'}")
        out = d / FT_PLY
        link_or_copy(result, out)
        try:
            stats = ply_stats(out)
            stats_in = ply_stats(src)
        except Exception as e:  # noqa: BLE001
            old = move_aside(d)
            return StageResult(False, f"PLY read failed: {e} -> {old.name if old else '-'}")
        from .walls import seethrough_stats
        see = seethrough_stats(ctx, out)
        if see is not None:
            stats["wall_seethrough"] = see
        schemas.write_json(d / "stats.json", stats)
        ev = ad.evaluate(d, data_src, only=only) if es else None
        if ev is None:
            if es:
                ctx.log("warning: no evaluation result (psnr=null in eval.json)")
            ev = {"psnr": None, "ssim": None, "n_eval": 0}
        schemas.write_json(d / "eval.json", {"version": schemas.VERSION, **ev, "eval_split": es})
        ev0 = None
        try:
            ev0 = schemas.read_json(run / "eval.json").get("psnr")
        except Exception:  # noqa: BLE001
            pass
        schemas.write_json(d / FT_JSON, {
            "version": schemas.VERSION, "input": _rel(src, p.root), "input_mtime": _mtime(src),
            "input_size": src.stat().st_size, "config": fingerprint(pr), "data": _rel(data_src, p.root),
            "data_view": modes, "start_iter": s0, "end_iter": s0 + fc.iters, "result": result.name,
            "count_before": stats_in["count"], "translucent_before": stats_in["translucent_ratio"],
            "psnr_train": ev0, "command": cmd, **({"eval_off": no_eval} if no_eval else {})})
        msg = (f"{stats_in['count']:,} -> {stats['count']:,} splats, "
               f"semi-transparent {stats_in['translucent_ratio'] * 100:.1f} -> "
               f"{stats['translucent_ratio'] * 100:.1f}%, PSNR {ev0 if ev0 is not None else '-'} (train) -> "
               f"{ev['psnr'] if ev['psnr'] is not None else '-'}")
        return StageResult(True, msg, self.outputs(ctx))
