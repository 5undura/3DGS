"""학습기 어댑터 규격 (CONTRACT.md 5절)."""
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


# GPU 메모리별 상한. 12gb 도 1920 을 기본으로 둠: 복도 1 실험에서 2560 은 이득 없음 (Brush·LichtFeld 둘 다)
GPU_LIMITS = {"8gb": {"max_cap": 3_000_000}, "12gb": {"max_cap": 4_000_000}}


@dataclass
class TrainerInfo:
    found: bool
    version: str = ""
    missing_options: list[str] = field(default_factory=list)
    message: str = ""


def has_option(text: str, opt: str) -> bool:
    """--help 글에 옵션이 있는지. 다른 옵션의 앞부분만 맞는 것(--eval 과 --eval-every)은 아님.
    PC 확인 (11-29): brush_app.exe 0.3.0 --help 로 required_options 9개·finetune_options 7개 모두 찾음"""
    import re
    return re.search(re.escape(opt) + r"(?![\w-])", text) is not None


def missing_options(opts, text: str) -> list[str]:
    return [o for o in opts if not has_option(text, o)]


def long_options(cmd: list[str]) -> list[str]:
    """명령 줄에서 쓴 긴 옵션 이름 (--x 또는 --x=v 의 --x). required_options 검사 테스트용."""
    return sorted({c.split("=", 1)[0] for c in cmd if isinstance(c, str) and c.startswith("--")})


class TrainerAdapter:
    name = "?"
    required_options: list[str] = []   # --help 출력에 있어야 하는 옵션
    # 후처리 뒤 짧은 재학습 (stages/finetune.py). 지원하면 finetune_options (--help 에 있어야 함) 와 finetune_command 를 채움
    finetune_options: list[str] = []
    finetune_unsupported: str = "후처리 뒤 재학습(finetune)을 지원하지 않음"   # 지원하면 ""

    def presets(self) -> dict[str, Preset]:
        raise NotImplementedError

    def command(self, exe: str, data_dir: Path, out_dir: Path, preset: Preset, gpu: str,
                eval_split: bool = True) -> list[str]:
        """eval_split=False: 평가용으로 사진을 빼지 않음 (모든 사진 학습, 최종 결과물용; train.eval_split)."""
        raise NotImplementedError

    def find_result(self, out_dir: Path) -> Path | None:
        raise NotImplementedError

    def finetune_command(self, exe: str, data_dir: Path, out_dir: Path, preset: Preset, start_iter: int,
                         iters: int, lr_mean: float, lr_scale: float, refine: bool, eval_split: bool = True) -> list[str]:
        """data_dir 안의 init.ply 에서 시작해 start_iter -> start_iter + iters 반복. 밀도 조절 없음, 학습률 고정."""
        raise NotImplementedError(self.finetune_unsupported)

    def evaluate(self, run_dir: Path, data_dir: Path, only: set[str] | None = None) -> dict | None:
        """학습 결과 평가 -> eval.json 내용 (psnr, ssim, n_eval, eval_every). 평가가 없으면 None.
        only: 이 이름(확장자 뺀 것)의 평가 사진만 평균 (train.eval_list 의 고정 목록, 사진별 점수를 아는 학습기만)."""
        return None

    def help_text(self, exe: str) -> str:
        r = runner.run([exe, "--help"], timeout=60)
        return r.text

    @staticmethod
    def parse_version(text: str) -> str:
        import re
        # 'brush-cli 0.3.0', 'LichtFeld Studio v0.5.4.3 (06c9a0406)': 점 2개 이상인 버전을 먼저 찾음
        m = re.search(r"\bv?(\d+\.\d+\.\d+(?:\.\d+)?)\b", text) or re.search(r"\bv?(\d+\.\d+)\b", text)
        return m.group(1) if m else ""

    def detect(self, exe: str | None) -> TrainerInfo:
        if not exe or not Path(exe).exists():
            return TrainerInfo(False, message=f"{self.name}: 실행 파일 없음 ({exe})")
        try:
            text = self.help_text(exe)
        except Exception as e:  # noqa: BLE001
            return TrainerInfo(False, message=f"{self.name}: --help 실행 실패 {e}")
        missing = missing_options(self.required_options, text)
        # 버전은 --version 글에서 (--help 글에는 기본값 숫자가 섞여 Brush "20.0", LichtFeld "0.01" 처럼 나옴).
        # PC 확인 (11-29): brush_app.exe --version -> "brush-cli 0.3.0", LichtFeld --version -> "LichtFeld Studio v0.5.4.3 (06c9a0406)"
        try:
            version = self.parse_version(runner.run([exe, "--version"], timeout=60).text)
        except Exception:  # noqa: BLE001
            version = ""
        return TrainerInfo(True, version or self.parse_version(text), missing,
                           f"{self.name}: 옵션 없음 {missing} (버전 확인)" if missing else "")

    @staticmethod
    def clamp_cap(preset: Preset, gpu: str) -> int:
        return min(preset.cap, GPU_LIMITS.get(gpu, GPU_LIMITS["8gb"])["max_cap"])
