"""LichtFeld Studio v0.5.4.3 (GPLv3). High-quality option: a separately built exe, run only as a process
(no code included).

Option names verified from v0.5.4.3 source argument_parser.cpp / --help (2026-11-27, 3_train/lfs_eval.ps1, PROGRESS.md).
- --bg-modulation removed since v0.5.3 -> --bg-mode=modulation
- since v0.5.4, --export=ply is needed for <out>/splat_<iter>.ply
- MRNF is used with the default --exposure-correction (not compatible with --ppisp)
- mip filter and --gut off (mismatch with the Unity shader)
Corridor 1 best (L7): MRNF + --pose-opt + 80,000 iters -> PSNR 26.79, semi-transparent 49.4%, 91 min (3060 Ti).
See-through (12-04, checked in v0.5.4.3 source, not used yet - experiments/seethrough/RESULTS.md section 3,
PC_CHECKLIST 1⁹⁄₁₆):
- --bg-mode values: solidcolor | modulation | image | random. modulation (current) fades the background color weight
  from 25% of training to 0 at 75% (trainer.cpp inv_weight_piecewise) -> black background for the last 25%.
  random uses a random color per pixel throughout (get_random_background_for_camera).
- MRNF subtracts opacity_decay (0.004) x (1 - progress) from opacity at each refine (mrnf_kernels.cu,
  opacity_decay_rendered_only default true). No CLI option; only via "opacity_decay" in --config <json> (the 12
  required keys below must be present). opacity_reg is 0 by default for MRNF (L1; higher = more transparent).
--config json (train.lichtfeld_overrides, 12-05. Verified in v0.5.4.3 source argument_parser.cpp
parse_args_and_params, parameters.cpp):
- Reads the json "optimization" table (whole json if absent). Fails if any of the 12 required keys is missing
  (optimization_properties.cpp .json_required: iterations sh_degree means_lr shs_lr opacity_lr scaling_lr rotation_lr
  lambda_dssim refine_every start_refine stop_refine min_opacity) -> "key 'iterations' not found" on PC.
  Others default to the json strategy.
- Order: read json -> command-line value options (--iter --max-cap --sh-degree --bg-mode --strategy ...) override
  (apply_cmd_overrides). Enable-only flags (--pose-opt --eval --headless --enable-mip --gut --ppisp
  --bilateral-grid) can't turn off a true in json -> in the generated json those keys follow whether the flag is in
  the command. If --strategy differs from the json strategy it fails with "--strategy conflicts".
- The training schedule (start/stop_refine etc.) is fixed regardless of --iter, so a config from a run with a
  different iteration count works as a base (same strategy).
- training_config.json is written only by runs with evaluation on (--eval = train.eval_split: true)
  (trainer.cpp write_training_config). No dry-run option that only dumps the config (validate_only is internal)
  -> fails with guidance if there is no base config
"""
from __future__ import annotations

import json
from pathlib import Path

from .base import Preset, TrainerAdapter, long_options

EVAL_EVERY = 8
CONFIG_NAME = "lichtfeld_config.json"     # --config file built from train.lichtfeld_overrides (run folder)
# .json_required() keys from v0.5.4.3 optimization_properties.cpp
REQUIRED_KEYS = ("iterations", "sh_degree", "means_lr", "shs_lr", "opacity_lr", "scaling_lr", "rotation_lr",
                 "lambda_dssim", "refine_every", "start_refine", "stop_refine", "min_opacity")
# Keys set by the command line: value options (command line beats json) / enable-only flags (json matched to the
# command)
VALUE_KEYS = {"--iter": "iterations", "--max-cap": "max_cap", "--sh-degree": "sh_degree"}
FLAG_KEYS = {"--pose-opt": "pose_opt", "--eval": "enable_eval", "--headless": "headless", "--enable-mip": "mip_filter",
             "--gut": "gut", "--ppisp": "ppisp", "--bilateral-grid": "use_bilateral_grid"}
CLI_KEYS = set(VALUE_KEYS.values()) | set(FLAG_KEYS.values()) | {"strategy", "bg_mode"}


class LichtFeld(TrainerAdapter):
    name = "lichtfeld"
    # v0.5.4.3 source (src/core/argument_parser.cpp): --init <ply> can start from a modified PLY, but the schedule
    # (learning rate, densification) restarts from 0 and there is no CLI option to disable densification
    # (start_refine/stop_refine only in --config json; per-strategy behavior unverified).
    # --resume only takes its own checkpoints. -> no safe 'short finishing training' method, so finetune is skipped
    finetune_unsupported = ("LichtFeld has no verified option to continue training with densification off "
                            "and a fixed learning rate (--init restarts the schedule from 0) -> finetune skipped")
    # All long options used in commands/presets (tests/test_a_train.py checks). -d and -o are short, so no --help text
    # check. --eval appears in 3_train/lfs_eval.ps1 (a command that ran on v0.5.4.3)
    iters_option = "--iter"            # no export / eval interval options in the command
    cap_option = "--max-cap"
    width_option = "--max-width"
    verified_version = "0.5.4.3"       # not in docs/TOOLS_PIN.md; option names verified on this version
    required_options = ["--strategy", "--max-cap", "--iter", "--sh-degree", "--max-width",
                        "--bg-mode", "--export", "--pose-opt", "--eval", "--test-every", "--headless"]

    def presets(self) -> dict[str, Preset]:
        return {
            "default": Preset(1920, 3_000_000, 2, 80_000, ["--strategy=mrnf", "--pose-opt"],
                              note="corridor 1 best L7: 26.79 / semi-transparent 49.4%, 91 min"),
            "quick": Preset(1920, 3_000_000, 2, 30_000, ["--strategy=mrnf", "--pose-opt"],
                            note="L3 level: 26.52 / semi-transparent 60.9%, 42 min"),
            "fast": Preset(1920, 1_000_000, 2, 5_000, ["--strategy=mrnf"], note="pipeline check"),
        }

    def command(self, exe, data_dir: Path, out_dir: Path, preset: Preset, gpu: str,
                eval_split: bool = True) -> list[str]:
        ev = ["--eval", f"--test-every={EVAL_EVERY}"] if eval_split else []
        return [exe, "-d", str(data_dir), "-o", str(out_dir),
                f"--max-cap={self.clamp_cap(preset, gpu)}", f"--iter={preset.iters}",
                f"--sh-degree={preset.sh}", f"--max-width={self.clamp_width(preset, gpu)}",
                "--bg-mode=modulation", "--export=ply", *ev, "--headless",
                *preset.extra]

    def find_result(self, out_dir: Path) -> Path | None:
        plys = sorted((p for p in out_dir.rglob("splat_*.ply") if p.stem.split("_")[-1].isdigit()),
                      key=lambda p: int(p.stem.split("_")[-1]))
        return plys[-1] if plys else None

    def evaluate(self, run_dir: Path, data_dir: Path, only: set[str] | None = None) -> dict | None:
        """Last line (highest iteration) of <out>/metrics.csv.
        Column names verified in v0.5.4.3 source src/training/metrics/metrics.hpp EvalMetrics::to_csv_header:
        iteration,psnr,ssim,lpips,time_per_image,num_gaussians,... (eval image count not in the csv)"""
        import csv
        files = sorted(run_dir.rglob("metrics.csv"))
        best = None
        for f in files:
            with f.open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    try:
                        it, ps, ss = int(float(row["iteration"])), float(row["psnr"]), float(row["ssim"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if best is None or it >= best[0]:
                        best = (it, ps, ss)
        if best is None:
            return None
        out = {"psnr": round(best[1], 3), "ssim": round(best[2], 4), "n_eval": None,
               "eval_every": EVAL_EVERY, "iteration": best[0]}
        if only is not None:   # metrics.csv has only the mean -> a few eval_extra images mixed in (see train.eval_list)
            out["note"] = ("LichtFeld metrics.csv mean: includes eval images outside the pinned list "
                           "(split.json eval_extra)")
        return out


def read_optimization(path: Path) -> dict:
    """training_config.json (or json with only the optimization table) -> optimization table."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    opt = data.get("optimization", data) if isinstance(data, dict) else None
    if not isinstance(opt, dict):
        raise ValueError(f"{path}: no optimization table")
    miss = [k for k in REQUIRED_KEYS if k not in opt]
    if miss:
        raise ValueError(f"{path}: missing required LichtFeld keys {miss} (not a training_config.json)")
    return opt


def find_template(train_dirs: list[Path], skip: Path | None = None) -> Path | None:
    """Most recent lichtfeld_* run with training_config.json among train folders (earlier ones take priority). Runs
    made with lichtfeld_overrides (CONFIG_NAME in run) are excluded so overridden values don't leak into the base."""
    for td in train_dirs:
        if not td.is_dir():
            continue
        cands = []
        for run in td.iterdir():
            if not (run.is_dir() and run.name.startswith("lichtfeld_")) or (run / CONFIG_NAME).exists():
                continue
            if skip is not None and run.resolve() == Path(skip).resolve():
                continue
            cands += [f for f in run.rglob("training_config.json") if f.is_file()]
        if cands:
            return max(cands, key=lambda f: f.stat().st_mtime)
    return None


def _same_type(new, old) -> bool:
    if isinstance(old, bool) or isinstance(new, bool):
        return isinstance(old, bool) and isinstance(new, bool)
    if isinstance(old, float):
        return isinstance(new, (int, float))
    if isinstance(old, int):
        return isinstance(new, int)
    return isinstance(new, type(old))


def build_config(template_opt: dict, overrides: dict, cmd: list[str]) -> dict:
    """Base optimization table + overrides (known keys only) + match the command line -> table for --config.
    Keys set by the command line (CLI_KEYS) can't be changed by overrides (use the preset or train.extra_args)."""
    opt = dict(template_opt)
    for k, v in overrides.items():
        if k not in opt:
            raise ValueError(f"train.lichtfeld_overrides: unknown key '{k}' (not among {len(opt)} base config keys)")
        if k in CLI_KEYS:
            raise ValueError(f"train.lichtfeld_overrides: '{k}' is set by command options; "
                             "use a preset or train.extra_args")
        if not _same_type(v, opt[k]):
            raise ValueError(f"train.lichtfeld_overrides: '{k}' = {v!r} type differs from base value {opt[k]!r}")
        opt[k] = v
    vals = {c.split("=", 1)[0]: c.split("=", 1)[1] for c in cmd if isinstance(c, str) and c.startswith("--") and "=" in c}
    st = vals.get("--strategy")
    if st is not None:
        if str(opt.get("strategy", "")).lower() != st.lower():
            raise ValueError(f"base config strategy '{opt.get('strategy')}' differs from command --strategy={st} "
                             f"(LichtFeld stops with '--strategy conflicts with config file'); "
                             f"use a same-strategy run as base")
        opt["strategy"] = st
    for flag, key in VALUE_KEYS.items():   # command line wins, but keep json the same (for record/inspection)
        if flag in vals:
            opt[key] = int(vals[flag])
    used = set(long_options(cmd))
    for flag, key in FLAG_KEYS.items():
        if key in opt or flag in used:
            opt[key] = flag in used
    return opt
