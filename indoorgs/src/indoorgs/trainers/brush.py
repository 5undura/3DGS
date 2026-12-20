"""Brush 0.3.0 (Apache 2.0: LICENSE and Cargo.toml of github.com/ArthurBrussee/brush, checked 2026-12-15).
Default trainer. IndoorGS runs it as a separate program and ships none of its code.

Option names verified with brush_app.exe 0.3.0 --help (2026-11-27, 3_train/brush_eval.ps1).
main branch renamed --total-steps to --total-train-iters -> caught by detect.
No pose refinement. Corridor 1: PSNR 25.75, semi-transparent 86.9% (see-through warning in VR).
See-through (12-04, checked in v0.3.0 source): background fixed to black
(crates/brush-train/src/train.rs "random background ... results seem worse"),
no background option. TrainConfig.opac_loss_weight (default 1e-9) = penalty on raw opacity sum
(higher = more transparent).
No training option reduces see-through.
"""
from __future__ import annotations

from pathlib import Path

from .base import Preset, TrainerAdapter

EVAL_EVERY = 8   # evaluate 1 in every 8 images (same as the corridor 1 experiments)

# ---- finetune (retraining after post-processing) options ----
# Verified in Brush v0.3.0 source (clap turns field names into --kebab-case, 2026-11-28):
#   crates/brush-process/src/config.rs ProcessConfig.start_iter ("Iteration to resume from", default 0)
#   crates/brush-train/src/config.rs TrainConfig.lr_mean(2e-5)/lr_mean_end(1e-6)/lr_scale(1e-2)/lr_scale_end(6e-3)/
#     growth_stop_iter(15000)/refine_every(200)
#   crates/brush-dataset/src/formats/mod.rs: reads as initial splats the only .ply in the data folder (incl. subfolders)
#     or one named init.ply
#   crates/brush-train/src/train.rs: learning rate decays exponentially, decay = (end/start)^(1/total_steps),
#     restarting from the initial value at start_iter
#     -> start = end makes it fixed. refine_if_needed removes dead splats and resamples whenever
#     iter % refine_every == 0
#     (even after growth_stop_iter) -> refine_every larger than total_steps keeps the count unchanged.
# Option names below verified on PC with brush_app.exe --help (brush-cli 0.3.0, 2026-11-28).
# detect stops if any is missing from --help
OPT_START_ITER = "--start-iter"
OPT_LR_MEAN = "--lr-mean"
OPT_LR_MEAN_END = "--lr-mean-end"
OPT_LR_SCALE = "--lr-scale"
OPT_LR_SCALE_END = "--lr-scale-end"
OPT_GROWTH_STOP = "--growth-stop-iter"
OPT_REFINE_EVERY = "--refine-every"
INIT_PLY = "init.ply"            # PLY with this name in the data folder is used as initial splats (formats/mod.rs)


class Brush(TrainerAdapter):
    name = "brush"
    # All long options used in commands (tests/test_a_train.py checks they match command and finetune_command).
    # --eval-every and --eval-save-to-disk verified from 3_train/brush_eval.ps1 (a command that ran on 0.3.0)
    # and the source crates/brush-process/src/config.rs ProcessConfig.eval_every / eval_save_to_disk
    required_options = ["--max-splats", "--sh-degree", "--max-resolution", "--total-steps",
                        "--export-every", "--export-path", "--eval-split-every", "--eval-every",
                        "--eval-save-to-disk"]
    finetune_options = [OPT_START_ITER, OPT_LR_MEAN, OPT_LR_MEAN_END, OPT_LR_SCALE, OPT_LR_SCALE_END,
                        OPT_GROWTH_STOP, OPT_REFINE_EVERY]
    finetune_unsupported = ""
    iters_option = "--total-steps"
    interval_options = ["--export-every", "--eval-every"]   # both set to the iteration count in command()
    export_every_option = "--export-every"
    cap_option = "--max-splats"
    width_option = "--max-resolution"
    finetune_passthrough = ["--sh-degree", "--max-resolution"]   # finetune_command uses both

    def presets(self) -> dict[str, Preset]:
        return {
            "default": Preset(1920, 3_000_000, 2, 30_000, note="baseline (corridor 1: 25.75 / semi-transparent 86.9%, 36 min)"),
            "fast": Preset(1920, 1_000_000, 2, 5_000, note="pipeline check"),
        }

    @staticmethod
    def eval_args(total: int, eval_split: bool) -> list[str]:
        """Hold out 1 in 8 images for evaluation and save eval renders at the last iteration.
        None with eval_split=False (train on all)."""
        if not eval_split:
            return []
        return ["--eval-split-every", str(EVAL_EVERY), "--eval-every", str(total), "--eval-save-to-disk"]

    def command(self, exe, data_dir: Path, out_dir: Path, preset: Preset, gpu: str,
                eval_split: bool = True) -> list[str]:
        return [exe, str(data_dir),
                "--max-splats", str(self.clamp_cap(preset, gpu)), "--sh-degree", str(preset.sh),
                "--max-resolution", str(self.clamp_width(preset, gpu)), "--total-steps", str(preset.iters),
                "--export-every", str(preset.iters), "--export-path", str(out_dir),
                *self.eval_args(preset.iters, eval_split), *preset.extra]

    def finetune_command(self, exe, data_dir: Path, out_dir: Path, preset: Preset, start_iter: int,
                         iters: int, lr_mean: float, lr_scale: float, refine: bool, eval_split: bool = True,
                         growth: bool = False) -> list[str]:
        """Start from data_dir/init.ply. Iterations continue from start_iter -> export_<start+iters>.ply.
        Densification (growth) is disabled with growth_stop_iter = start_iter; refine=False also disables
        prune/resample (refine_every > total_steps). Position/scale learning rates start = end (fixed). No --max-splats
        (no growth; kept as is even if post-processing exceeded the preset cap). Resolution, SH and eval split same as
        the original training.
        growth=True: densification stays on to the end (growth_stop_iter = total) with Brush's default refine
        interval and splat cap (10M); refine is then implied."""
        total = start_iter + iters
        cmd = [exe, str(data_dir),
               "--sh-degree", str(preset.sh), "--max-resolution", str(preset.width),
               "--total-steps", str(total), OPT_START_ITER, str(start_iter),
               OPT_LR_MEAN, f"{lr_mean:g}", OPT_LR_MEAN_END, f"{lr_mean:g}",
               OPT_LR_SCALE, f"{lr_scale:g}", OPT_LR_SCALE_END, f"{lr_scale:g}",
               OPT_GROWTH_STOP, str(total if growth else start_iter)]
        if not refine and not growth:
            cmd += [OPT_REFINE_EVERY, str(total + 1)]
        cmd += ["--export-every", str(total), "--export-path", str(out_dir), *self.eval_args(total, eval_split)]
        return cmd

    def find_result(self, out_dir: Path) -> Path | None:
        plys = sorted((p for p in out_dir.glob("export_*.ply") if p.stem.split("_")[-1].isdigit()),
                      key=lambda p: int(p.stem.split("_")[-1]))
        return plys[-1] if plys else None

    def evaluate(self, run_dir: Path, data_dir: Path, only: set[str] | None = None) -> dict | None:
        """Brush CLI reports no scores -> compare eval_<iter>/*.png left by --eval-save-to-disk with the source images
        (as in the repo's tools/eval_renders.py). Folder names per 3_train/brush_eval.ps1.
        Folder names verified on real runs (final_v3 joint holdout, 12-13): eval_<iter>/<image name>.png"""
        from .metrics import compare_dir
        dirs = [d for d in run_dir.glob("eval_*") if d.is_dir() and d.name.split("_")[-1].isdigit()]
        if not dirs:
            return None
        last = max(dirs, key=lambda d: int(d.name.split("_")[-1]))
        rows = compare_dir(last, data_dir / "images")
        if not rows:
            return None
        out = {}
        if only is not None:              # train.eval_list: average only the pinned list; overall kept separately
            out = {"psnr_all": round(sum(r[1] for r in rows) / len(rows), 3), "n_eval_all": len(rows)}
            rows = [r for r in rows if r[0] in only]
            if not rows:
                return None
        return {"psnr": round(sum(r[1] for r in rows) / len(rows), 3),
                "ssim": round(sum(r[2] for r in rows) / len(rows), 4),
                "n_eval": len(rows), "eval_every": EVAL_EVERY, "iteration": int(last.name.split("_")[-1]),
                "worst": [r[0] for r in sorted(rows, key=lambda r: r[1])[:8]], **out}
