"""LichtFeld Studio v0.5.4.3 (GPLv3). 고화질 옵션: 사용자가 따로 빌드한 exe 를 프로세스로만 실행 (코드 포함 안 함).

옵션 이름은 v0.5.4.3 소스 argument_parser.cpp / --help 로 확인 (2026-11-27, 3_train/lfs_eval.ps1, PROGRESS.md).
- --bg-modulation 은 v0.5.3 부터 없음 -> --bg-mode=modulation
- v0.5.4 부터 --export=ply 를 줘야 <out>/splat_<iter>.ply 가 생김
- MRNF 는 기본 --exposure-correction 과 함께 씀 (--ppisp 와는 같이 못 씀)
- mip 필터, --gut 는 끔 (Unity 셰이더와 어긋남)
복도 1 최고(L7): MRNF + --pose-opt + 80,000회 -> PSNR 26.79, 반투명 49.4%, 91분 (3060 Ti).
비침 관련 (12-04, v0.5.4.3 소스로 확인, 아직 안 씀 - experiments/seethrough/RESULTS.md 3절, PC_CHECKLIST 1⁹⁄₁₆):
- --bg-mode 값: solidcolor | modulation | image | random. modulation(지금)은 배경색 무게가 학습 25% 부터 줄어 75% 에서 0
  (trainer.cpp inv_weight_piecewise) -> 마지막 25% 는 검은 배경. random 은 픽셀마다 무작위 색을 끝까지 (get_random_background_for_camera).
- MRNF 는 refine 마다 불투명도를 opacity_decay(0.004) x (1 - 진행률) 만큼 뺌 (mrnf_kernels.cu, opacity_decay_rendered_only 기본 true).
  CLI 옵션 없음, --config <json> 의 "opacity_decay" 로만 (아래 필수 12키는 꼭 있어야 함). opacity_reg 는 MRNF 기본 0 (L1, 올리면 더 투명).
--config json (train.lichtfeld_overrides, 12-05. v0.5.4.3 소스 argument_parser.cpp parse_args_and_params, parameters.cpp 로 확인):
- json 의 "optimization" 표(없으면 json 전체)를 읽음. 필수 12키 (optimization_properties.cpp .json_required:
  iterations sh_degree means_lr shs_lr opacity_lr scaling_lr rotation_lr lambda_dssim refine_every start_refine
  stop_refine min_opacity) 가 없으면 실패 -> PC 의 "key 'iterations' not found". 나머지는 json 의 strategy 기본값
- 순서: json 읽기 -> 명령줄 값 옵션(--iter --max-cap --sh-degree --bg-mode --strategy ...) 이 덮어씀 (apply_cmd_overrides).
  단 켜기만 하는 옵션(--pose-opt --eval --headless --enable-mip --gut --ppisp --bilateral-grid)은 json 의 true 를 못 끔
  -> 만든 json 에서 그 키를 명령에 그 옵션이 있는지로 맞춤. --strategy 가 json strategy 와 다르면 "--strategy conflicts" 로 실패
- 학습 일정(start/stop_refine 등)은 --iter 와 무관한 고정값이라 다른 반복 수 실행의 설정을 바탕으로 써도 같음 (같은 전략이면)
- training_config.json 은 평가가 켜진 실행(--eval = train.eval_split: true)만 씀 (trainer.cpp write_training_config).
  설정만 뽑는 dry run 옵션은 없음 (validate_only 는 내부용) -> 바탕 설정이 없으면 실패 안내
"""
from __future__ import annotations

import json
from pathlib import Path

from .base import Preset, TrainerAdapter, long_options

EVAL_EVERY = 8
CONFIG_NAME = "lichtfeld_config.json"     # train.lichtfeld_overrides 로 만든 --config 파일 (run 폴더)
# v0.5.4.3 optimization_properties.cpp 의 .json_required() 키
REQUIRED_KEYS = ("iterations", "sh_degree", "means_lr", "shs_lr", "opacity_lr", "scaling_lr", "rotation_lr",
                 "lambda_dssim", "refine_every", "start_refine", "stop_refine", "min_opacity")
# 명령줄이 정하는 키: 값 옵션 (명령줄이 json 을 이김) / 켜기만 하는 옵션 (명령에 있는지로 json 을 맞춤)
VALUE_KEYS = {"--iter": "iterations", "--max-cap": "max_cap", "--sh-degree": "sh_degree"}
FLAG_KEYS = {"--pose-opt": "pose_opt", "--eval": "enable_eval", "--headless": "headless", "--enable-mip": "mip_filter",
             "--gut": "gut", "--ppisp": "ppisp", "--bilateral-grid": "use_bilateral_grid"}
CLI_KEYS = set(VALUE_KEYS.values()) | set(FLAG_KEYS.values()) | {"strategy", "bg_mode"}


class LichtFeld(TrainerAdapter):
    name = "lichtfeld"
    # v0.5.4.3 소스(src/core/argument_parser.cpp): --init <ply> 로 고친 PLY 에서 시작은 되지만 일정(학습률·밀도 조절)이
    # 0 부터 다시이고 밀도 조절을 끄는 CLI 옵션이 없음 (start_refine/stop_refine 는 --config json 에만, 전략별 동작 미확인).
    # --resume 은 자기 체크포인트만. -> 안전한 '짧은 마무리 학습' 방법이 없어 finetune 은 건너뜀
    finetune_unsupported = ("LichtFeld 는 밀도 조절을 끄고 고정 학습률로 이어 학습하는 확인된 옵션이 없음 "
                            "(--init 은 일정을 0 부터 다시 시작) -> finetune 건너뜀")
    # 명령·프리셋에 쓰는 긴 옵션 모두 (tests/test_a_train.py 가 맞는지 확인). -d·-o 는 짧은 이름이라 --help 글자 검사 안 함.
    # --eval 은 3_train/lfs_eval.ps1 (v0.5.4.3 에서 돌던 명령) 에 있음
    required_options = ["--strategy", "--max-cap", "--iter", "--sh-degree", "--max-width",
                        "--bg-mode", "--export", "--pose-opt", "--eval", "--test-every", "--headless"]

    def presets(self) -> dict[str, Preset]:
        return {
            "default": Preset(1920, 3_000_000, 2, 80_000, ["--strategy=mrnf", "--pose-opt"],
                              note="복도 1 최고 L7: 26.79 / 반투명 49.4%, 91분"),
            "quick": Preset(1920, 3_000_000, 2, 30_000, ["--strategy=mrnf", "--pose-opt"],
                            note="L3 수준: 26.52 / 반투명 60.9%, 42분"),
            "fast": Preset(1920, 1_000_000, 2, 5_000, ["--strategy=mrnf"], note="파이프라인 점검용"),
        }

    def command(self, exe, data_dir: Path, out_dir: Path, preset: Preset, gpu: str,
                eval_split: bool = True) -> list[str]:
        ev = ["--eval", f"--test-every={EVAL_EVERY}"] if eval_split else []
        return [exe, "-d", str(data_dir), "-o", str(out_dir),
                f"--max-cap={self.clamp_cap(preset, gpu)}", f"--iter={preset.iters}",
                f"--sh-degree={preset.sh}", f"--max-width={preset.width}",
                "--bg-mode=modulation", "--export=ply", *ev, "--headless",
                *preset.extra]

    def find_result(self, out_dir: Path) -> Path | None:
        plys = sorted((p for p in out_dir.rglob("splat_*.ply") if p.stem.split("_")[-1].isdigit()),
                      key=lambda p: int(p.stem.split("_")[-1]))
        return plys[-1] if plys else None

    def evaluate(self, run_dir: Path, data_dir: Path, only: set[str] | None = None) -> dict | None:
        """<out>/metrics.csv 의 마지막(가장 큰 iteration) 줄.
        열 이름은 v0.5.4.3 소스 src/training/metrics/metrics.hpp EvalMetrics::to_csv_header 로 확인:
        iteration,psnr,ssim,lpips,time_per_image,num_gaussians,... (평가 장수는 csv 에 없음)"""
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
        if only is not None:   # metrics.csv 는 평균만 -> 고정 목록 밖(eval_extra) 몇 장이 섞인 값 (train.eval_list 문서)
            out["note"] = "LichtFeld metrics.csv 평균: 고정 목록 밖 평가 사진(split.json eval_extra)도 섞임"
        return out


def read_optimization(path: Path) -> dict:
    """training_config.json (또는 optimization 표만 있는 json) -> optimization 표."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    opt = data.get("optimization", data) if isinstance(data, dict) else None
    if not isinstance(opt, dict):
        raise ValueError(f"{path}: optimization 표가 없음")
    miss = [k for k in REQUIRED_KEYS if k not in opt]
    if miss:
        raise ValueError(f"{path}: LichtFeld 필수 키 없음 {miss} (학습이 남긴 training_config.json 이 아님)")
    return opt


def find_template(train_dirs: list[Path], skip: Path | None = None) -> Path | None:
    """train 폴더들(앞이 우선) 의 lichtfeld_* 실행 중 training_config.json 이 있는 가장 최근 것.
    lichtfeld_overrides 로 돌린 실행(run 에 CONFIG_NAME)은 빼어 덮어쓴 값이 바탕에 섞이지 않게."""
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
    """바탕 optimization 표 + overrides (아는 키만) + 명령줄과 맞춤 -> --config 로 줄 표.
    명령줄이 정하는 키(CLI_KEYS)는 overrides 로 못 바꿈 (프리셋·train.extra_args 로)."""
    opt = dict(template_opt)
    for k, v in overrides.items():
        if k not in opt:
            raise ValueError(f"train.lichtfeld_overrides: 모르는 키 '{k}' (바탕 설정 {len(opt)}개 키에 없음)")
        if k in CLI_KEYS:
            raise ValueError(f"train.lichtfeld_overrides: '{k}' 는 학습 명령 옵션이 정함 -> 프리셋이나 train.extra_args 로")
        if not _same_type(v, opt[k]):
            raise ValueError(f"train.lichtfeld_overrides: '{k}' = {v!r} 형식이 바탕 값 {opt[k]!r} 과 다름")
        opt[k] = v
    vals = {c.split("=", 1)[0]: c.split("=", 1)[1] for c in cmd if isinstance(c, str) and c.startswith("--") and "=" in c}
    st = vals.get("--strategy")
    if st is not None:
        if str(opt.get("strategy", "")).lower() != st.lower():
            raise ValueError(f"바탕 설정 strategy '{opt.get('strategy')}' 와 명령 --strategy={st} 가 다름 "
                             f"(LichtFeld 가 '--strategy conflicts with config file' 로 멈춤) -> 같은 전략 실행을 바탕으로")
        opt["strategy"] = st
    for flag, key in VALUE_KEYS.items():   # 명령줄이 이기지만 json 도 같게 (기록·확인용)
        if flag in vals:
            opt[key] = int(vals[flag])
    used = set(long_options(cmd))
    for flag, key in FLAG_KEYS.items():
        if key in opt or flag in used:
            opt[key] = flag in used
    return opt
