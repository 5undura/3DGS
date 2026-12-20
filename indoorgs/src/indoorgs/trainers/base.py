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
# 4gb / 6gb also cap the resolution ("max_width"; None = the preset's width, unchanged for 8 GB and up)
GPU_LIMITS = {k: {"max_cap": v["section"], "max_width": v.get("width")} for k, v in _gpu.PROFILES.items()}

# Trainer output phrases meaning the GPU ran out of memory (CUDA "out of memory" / "CUDA error: out of memory",
# wgpu "Out of Memory" / "OutOfMemory", "out_of_memory"). Generic on purpose: no trainer-specific message is relied on
import re as _re
OOM_RE = _re.compile(r"out[\s_-]*of[\s_-]*memory", _re.I)


def looks_oom(lines) -> bool:
    return any(OOM_RE.search(str(ln)) for ln in lines or [])


def result_iteration(path: Path | None) -> int | None:
    """N of export_<N>.ply / splat_<N>.ply (the trainer's iteration count at export), None if no number."""
    if path is None:
        return None
    tail = Path(path).stem.split("_")[-1]
    return int(tail) if tail.isdigit() else None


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
    # Option names the command already uses (no new names): the iteration count, the intervals that must follow it
    # when train.extra_args changes it (export / eval at the last iteration), and the splat cap / resolution ones
    # named in the out-of-memory hint
    iters_option = ""
    interval_options: list[str] = []
    export_every_option = ""            # option for the export interval (Brush --export-every); "" = exports at the end
    cap_option = ""
    width_option = ""
    # options of train.extra_args that finetune_command also uses, passed through to finetune
    finetune_passthrough: list[str] = []
    verified_version = ""              # version the option names were verified on when docs/TOOLS_PIN.md has no pin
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

    # --help output can be long (clap lists every option with its doc): keep all of it, not the default last 400
    HELP_KEEP = 100_000

    def help_result(self, exe: str) -> runner.ToolResult:
        return runner.run([exe, "--help"], timeout=60, keep=self.HELP_KEEP)

    def help_text(self, exe: str) -> str:
        return self.help_result(exe).text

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
            hr = self.help_result(exe)
        except Exception as e:  # noqa: BLE001
            return TrainerInfo(False, message=f"{self.name}: --help failed {e}")
        text = hr.text
        missing = missing_options(self.required_options, text)
        if missing and hr.code != 0:
            # the program did not start or stopped with an error: not a version with other option names
            tail = " / ".join(ln for ln in hr.tail[-3:] if ln.strip()) or "no output"
            return TrainerInfo(False, message=f"{self.name}: could not run {exe} --help (exit code {hr.code}): {tail}")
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

    @staticmethod
    def clamp_width(preset: Preset, gpu: str) -> int:
        """Preset width, lowered only by the 4gb / 6gb profiles (8 GB and up: the preset's width as measured)."""
        lim = GPU_LIMITS[_gpu.resolve(gpu)]["max_width"]
        return min(preset.width, lim) if lim else preset.width

    def pinned_version(self) -> str:
        """Version of the pinned build (docs/TOOLS_PIN.md via pins.py, as check --verify uses), else the version the
        option names were verified on; "" if neither."""
        from .. import pins
        return pins.pinned_version(self.name) or self.verified_version
