"""Trainer adapter spec (CONTRACT.md section 5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..colmap import runner


@dataclass
class Preset:
    width: int = 1920
    cap: int = 3_000_000
    sh: int = 2
    iters: int = 30_000
    extra: list[str] = field(default_factory=list)
    note: str = ""


# Caps per GPU memory (gpu.PROFILES "section"). Bigger GPUs also default to 1920: 2560 gave no gain in the corridor 1
# experiments (Brush and LichtFeld)
from .. import gpu as _gpu
GPU_LIMITS = {k: {"max_cap": v["section"]} for k, v in _gpu.PROFILES.items()}


@dataclass
class TrainerInfo:
    found: bool
    version: str = ""
    missing_options: list[str] = field(default_factory=list)
    message: str = ""


def has_option(text: str, opt: str) -> bool:
    """Whether an option appears in --help text. A different option sharing the prefix (--eval vs --eval-every) does
    not count. Verified on PC (11-29): brush_app.exe 0.3.0 --help lists all 9 required_options and 7
    finetune_options"""
    import re
    return re.search(re.escape(opt) + r"(?![\w-])", text) is not None


def missing_options(opts, text: str) -> list[str]:
    return [o for o in opts if not has_option(text, o)]


def long_options(cmd: list[str]) -> list[str]:
    """Long option names used in a command line (--x from --x or --x=v). For required_options tests."""
    return sorted({c.split("=", 1)[0] for c in cmd if isinstance(c, str) and c.startswith("--")})


class TrainerAdapter:
    name = "?"
    required_options: list[str] = []   # options that must appear in --help output
    # Short retraining after post-processing (stages/finetune.py). If supported, fill finetune_options (must be in
    # --help) and finetune_command
    finetune_options: list[str] = []
    finetune_unsupported: str = "finetune after post-processing not supported"   # "" if supported

    def presets(self) -> dict[str, Preset]:
        raise NotImplementedError

    def command(self, exe: str, data_dir: Path, out_dir: Path, preset: Preset, gpu: str,
                eval_split: bool = True) -> list[str]:
        """eval_split=False: no images held out for evaluation (train on all, for final output; train.eval_split)."""
        raise NotImplementedError

    def find_result(self, out_dir: Path) -> Path | None:
        raise NotImplementedError

    def finetune_command(self, exe: str, data_dir: Path, out_dir: Path, preset: Preset, start_iter: int,
                         iters: int, lr_mean: float, lr_scale: float, refine: bool, eval_split: bool = True,
                         growth: bool = False) -> list[str]:
        """Start from init.ply in data_dir and run start_iter -> start_iter + iters. No densification, fixed learning
        rate."""
        raise NotImplementedError(self.finetune_unsupported)

    def evaluate(self, run_dir: Path, data_dir: Path, only: set[str] | None = None) -> dict | None:
        """Evaluate training result -> eval.json content (psnr, ssim, n_eval, eval_every). None if no evaluation.
        only: average only these evaluation images (names without extension; train.eval_list pinned list; trainers
            with per-image scores only)."""
        return None

    def help_text(self, exe: str) -> str:
        r = runner.run([exe, "--help"], timeout=60)
        return r.text

    @staticmethod
    def parse_version(text: str) -> str:
        import re
        # 'brush-cli 0.3.0', 'LichtFeld Studio v0.5.4.3 (06c9a0406)': look for versions with 2+ dots first
        m = re.search(r"\bv?(\d+\.\d+\.\d+(?:\.\d+)?)\b", text) or re.search(r"\bv?(\d+\.\d+)\b", text)
        return m.group(1) if m else ""

    def detect(self, exe: str | None) -> TrainerInfo:
        if not exe or not Path(exe).exists():
            return TrainerInfo(False, message=f"{self.name}: executable not found ({exe})")
        try:
            text = self.help_text(exe)
        except Exception as e:  # noqa: BLE001
            return TrainerInfo(False, message=f"{self.name}: --help failed {e}")
        missing = missing_options(self.required_options, text)
        # Version from --version text (--help text has default numbers mixed in, e.g. Brush "20.0", LichtFeld "0.01").
        # Verified on PC (11-29): brush_app.exe --version -> "brush-cli 0.3.0", LichtFeld --version -> "LichtFeld
        # Studio v0.5.4.3 (06c9a0406)"
        try:
            version = self.parse_version(runner.run([exe, "--version"], timeout=60).text)
        except Exception:  # noqa: BLE001
            version = ""
        return TrainerInfo(True, version or self.parse_version(text), missing,
                           f"{self.name}: missing options {missing} (check version)" if missing else "")

    @staticmethod
    def clamp_cap(preset: Preset, gpu: str) -> int:
        return min(preset.cap, GPU_LIMITS[_gpu.resolve(gpu)]["max_cap"])
