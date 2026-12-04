"""LingBot-Map 2.0 (Robbyant) 도구: 찾기·점검·실행 명령. stages/poses.py, cli init/check, GUI 가 같이 씀.

**CC BY-NC 4.0 (비상업)**: 코드·가중치 모두. 저장소에는 LingBot 을 넣지 않고 따로 만든 venv·클론·가중치를 부름.
실제 실행 방식 (experiments/lingbot/README.md 3~4절, Windows 실습실 PC 12-03·12-04):
  <venv python> <클론>/infer.py --checkpoint <가중치>/model_weights.pt --config <가중치>/config.json
      --images <frames> --output <새 폴더> --no-depth [--no-compile]   (register.lingbot_depth 면 --no-depth 뺌)
  - Windows: flashinfer 가 Linux 전용 -> PYTHONPATH 앞에 experiments/lingbot/flashinfer_shim (원본 코드는 안 고침)
  - Windows 는 --no-compile (torch.compile 안 씀). 추론은 내려받기를 안 함 (학교망 truststore 는 설치·가중치 받을 때만)
  - 출력 폴더가 이미 있으면 LingBot 이 거부 -> 늘 새 폴더
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

LICENSE = "CC BY-NC 4.0 (LingBot-Map 2.0, 비상업)"
WEIGHTS = "model_weights.pt"
CONFIG = "config.json"
INFER = "infer.py"
MIN_WEIGHTS_BYTES = 1 << 30          # 실제 4.4 GB. 이보다 작으면 덜 받았을 수 있음 (경고만)
PROBE_TAG = "INDOORGS_PROBE "
PROBE_TIMEOUT = 180                  # torch import + CUDA 초기화 (Windows 첫 실행은 느림)
SHIM_VERSION = "0.0-shim"            # flashinfer_shim/flashinfer/__init__.py __version__

# 작은 점검 스크립트: python 버전, torch·CUDA, GPU, flashinfer (진짜 또는 대체 모듈)
PROBE_CODE = r"""
import json, sys
o = {"python": sys.version.split()[0]}
try:
    import torch
    o["torch"] = torch.__version__
    o["cuda"] = bool(torch.cuda.is_available())
    if o["cuda"]:
        p = torch.cuda.get_device_properties(0)
        o["gpu"] = p.name
        o["gpu_mem_gb"] = round(p.total_memory / 2 ** 30, 1)
        try:
            o["bf16"] = bool(torch.cuda.is_bf16_supported())
        except Exception:
            pass
except Exception as e:
    o["torch_error"] = repr(e)[:300]
try:
    import flashinfer
    o["flashinfer"] = str(getattr(flashinfer, "__version__", "?"))
except Exception as e:
    o["flashinfer_error"] = repr(e)[:200]
print("INDOORGS_PROBE " + json.dumps(o))
"""


def shim_dir() -> Path | None:
    """저장소의 experiments/lingbot/flashinfer_shim (pip install -e 일 때 이 파일에서 찾음). 없으면 None."""
    d = Path(__file__).resolve().parents[2] / "experiments" / "lingbot" / "flashinfer_shim"
    return d if (d / "flashinfer" / "__init__.py").is_file() else None


def resolve(tools) -> dict:
    """tools.lingbot_* -> {python, repo, infer, weights, config, problems}. problems 가 비면 실행 가능 (파일 기준)."""
    probs: list[str] = []
    py = getattr(tools, "lingbot_python", None)
    repo = getattr(tools, "lingbot_repo", None)
    ck = getattr(tools, "lingbot_checkpoint", None)
    cf = getattr(tools, "lingbot_config", None)
    if not (py or repo or ck):
        return {"configured": False, "problems": ["설정 안 됨 (tools.lingbot_python·lingbot_repo·lingbot_checkpoint)"]}
    if not py or not Path(py).is_file():
        probs.append(f"python 없음: {py} (tools.lingbot_python)")
    infer = Path(repo) / INFER if repo else None
    if infer is None or not infer.is_file():
        probs.append(f"{INFER} 없음: {repo} (tools.lingbot_repo = lingbot-map-v2 클론)")
    weights = None
    if ck:
        c = Path(ck)
        weights = c / WEIGHTS if c.is_dir() else c
    if weights is None or not weights.is_file():
        probs.append(f"가중치 {WEIGHTS} 없음: {ck} (tools.lingbot_checkpoint)")
    config = Path(cf) if cf else (weights.parent / CONFIG if weights is not None else None)
    if config is None or not config.is_file():
        probs.append(f"{CONFIG} 없음: {config} (tools.lingbot_config 또는 가중치 옆)")
    return {"configured": True, "python": py, "repo": repo, "infer": str(infer) if infer else None,
            "weights": str(weights) if weights else None, "config": str(config) if config else None,
            "problems": probs}


def default_compile(cfg_value: bool | None) -> bool:
    """torch.compile 쓸지. null = 자동: Windows 끔."""
    return (os.name != "nt") if cfg_value is None else bool(cfg_value)


def command(r: dict, frames: Path, out: Path, compile_: bool, extra=(), depth: bool = False) -> list[str]:
    """depth=False 면 --no-depth (예전 그대로). True 면 빼서 LingBot 기본(--depth, BooleanOptionalAction 기본 켬)으로 깊이도 받음
    (register.lingbot_depth, lingbot_map2/utils/cli.py 로 확인. 출력 npz 에 depth [N,h,w,1]·depth_conf [N,h,w] 가 더 붙음)."""
    cmd = [r["python"], r["infer"], "--checkpoint", r["weights"], "--config", r["config"],
           "--images", str(frames), "--output", str(out)]
    if not depth:
        cmd.append("--no-depth")
    if not compile_:
        cmd.append("--no-compile")
    return cmd + [str(a) for a in extra]


def env_with(shim: Path | None, base: dict | None = None) -> dict:
    """실행 환경: shim 이 있으면 PYTHONPATH 맨 앞에. 출력이 로그에 바로 보이게 PYTHONUNBUFFERED, 한글 로그용 utf-8."""
    env = dict(os.environ if base is None else base)
    if shim is not None:
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(shim) + (os.pathsep + old if old else "")
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def parse_probe(text: str) -> dict | None:
    """점검 출력에서 'INDOORGS_PROBE {json}' 줄 (마지막 것). 없거나 깨지면 None."""
    for line in reversed((text or "").splitlines()):
        i = line.find(PROBE_TAG)
        if i >= 0:
            try:
                d = json.loads(line[i + len(PROBE_TAG):])
            except ValueError:
                return None
            return d if isinstance(d, dict) else None
    return None


def probe(python: str, shim: Path | None = None, timeout: float = PROBE_TIMEOUT) -> dict:
    """LingBot python 으로 PROBE_CODE 실행 (runner.run, 테스트는 가짜로 바꿀 수 있음). 못 읽으면 {"error": ...}."""
    from .colmap import runner
    r = runner.run([python, "-c", PROBE_CODE], timeout=timeout, env=env_with(shim))
    d = parse_probe(r.text)
    if d is None:
        last = " / ".join(x for x in r.tail[-3:] if x.strip())
        return {"error": f"점검 실패 (종료 코드 {r.code}): {last[:300]}"}
    return d


def needs_shim(python: str) -> bool:
    """flashinfer 대체 모듈이 필요한지: Windows 는 늘, 아니면 그 python 에서 진짜 flashinfer 가 안 읽힐 때."""
    if os.name == "nt":
        return True
    d = probe(python, None)
    return not d.get("flashinfer") or d.get("flashinfer") == SHIM_VERSION


def check(tools, run_probe: bool = True) -> dict:
    """indoorgs check·GUI 용. 돌려줌 {ok, configured, problems, warnings, probe, summary, license, ...}.
    ok = 파일이 다 있고 (run_probe 면) torch+CUDA 가 되고 flashinfer(진짜 또는 대체)가 있음."""
    r = resolve(tools)
    out = {"ok": False, "configured": r["configured"], "problems": list(r["problems"]), "warnings": [],
           "probe": None, "license": LICENSE, "paths": {k: r.get(k) for k in ("python", "repo", "weights", "config")}}
    if not r["configured"]:
        out["summary"] = "설정 안 됨"
        return out
    w = r.get("weights")
    if w and Path(w).is_file():
        size = Path(w).stat().st_size
        out["weights_gb"] = round(size / 1e9, 2)
        if size < MIN_WEIGHTS_BYTES:
            out["warnings"].append(f"가중치가 {size / 1e9:.2f} GB (실제 약 4.4 GB): 덜 받았는지 확인")
    shim = shim_dir()
    out["shim"] = str(shim) if shim else None
    if run_probe and r.get("python") and Path(r["python"]).is_file():
        d = probe(r["python"], None)
        out["probe"] = d
        if d.get("error"):
            out["problems"].append(d["error"])
        else:
            if d.get("torch_error") or not d.get("torch"):
                out["problems"].append(f"torch 못 읽음: {d.get('torch_error', '')}")
            elif not d.get("cuda"):
                out["problems"].append(f"torch {d['torch']} 에서 CUDA 안 됨 (CUDA 빌드 torch 필요, 예: cu128)")
            real_fi = d.get("flashinfer") and d.get("flashinfer") != SHIM_VERSION
            if not real_fi and shim is None:
                out["problems"].append("flashinfer 도 대체 모듈(experiments/lingbot/flashinfer_shim)도 없음")
            out["flashinfer"] = "진짜" if real_fi and os.name != "nt" else "대체 모듈"
            if d.get("gpu_mem_gb") and d["gpu_mem_gb"] < 12:
                out["warnings"].append(f"GPU 메모리 {d['gpu_mem_gb']} GB: 1,100장은 모자랄 수 있음 (5090 에서 약 22 GB 씀, 학습 포함)")
    elif not run_probe:
        out["warnings"].append("torch·CUDA 는 확인 안 함")
    out["ok"] = not out["problems"]
    out["summary"] = _summary(out)
    return out


def _summary(c: dict) -> str:
    if not c["configured"]:
        return "설정 안 됨"
    if c["problems"]:
        return "못 씀: " + "; ".join(c["problems"])
    d = c.get("probe") or {}
    bits = []
    if d.get("torch"):
        bits.append(f"torch {d['torch']}")
    if d.get("gpu"):
        bits.append(f"{d['gpu']} {d.get('gpu_mem_gb', '?')} GB")
    if c.get("weights_gb") is not None:
        bits.append(f"가중치 {c['weights_gb']} GB")
    if c.get("flashinfer"):
        bits.append(f"flashinfer {c['flashinfer']}")
    return "있음" + (f" ({', '.join(bits)})" if bits else "")


# ---------------- 찾기 (indoorgs init, GUI 새 프로젝트) ----------------
def default_roots(env: dict | None = None) -> list[Path]:
    """흔한 위치: <시스템 드라이브>/3DGS/lingbot (실습실 PC 와 같음), ~/lingbot, ~/3DGS/lingbot."""
    env = os.environ if env is None else env
    out = []
    if os.name == "nt" or env.get("SystemDrive"):
        out.append(Path(env.get("SystemDrive", "C:") + "/3DGS/lingbot"))
    home = env.get("USERPROFILE") or env.get("HOME")
    if home:
        out += [Path(home) / "lingbot", Path(home) / "3DGS" / "lingbot"]
    return out


def _venv_python(root: Path) -> Path | None:
    for v in (".venv", "venv"):
        for rel in ("Scripts/python.exe", "bin/python"):
            p = root / v / rel
            if p.is_file():
                return p
    return None


def _is_repo(d: Path) -> bool:
    return (d / INFER).is_file() and ((d / "lingbot_map2").is_dir() or (d / "download_model.py").is_file())


def discover(roots=(), env: dict | None = None) -> dict[str, str | None]:
    """{lingbot_python, lingbot_repo, lingbot_checkpoint} 첫 후보 (없으면 None). roots 는 lingbot 폴더 또는
    그 위 폴더 (아래에 lingbot* 폴더가 있으면 그것도 봄). 가중치는 checkpoints/ 아래 model_weights.pt 가 든 폴더
    (base-streaming 먼저)."""
    found: dict[str, str | None] = {"lingbot_python": None, "lingbot_repo": None, "lingbot_checkpoint": None}
    cands: list[Path] = []
    for r in [*map(Path, roots), *default_roots(env)]:
        if not r.is_dir():
            continue
        cands.append(r)
        try:
            cands += sorted(d for d in r.iterdir() if d.is_dir() and re.match(r"(?i)lingbot", d.name))
        except OSError:
            pass
    for r in cands:
        if found["lingbot_python"] is None:
            p = _venv_python(r)
            if p:
                found["lingbot_python"] = str(p)
        if found["lingbot_repo"] is None:
            try:
                subs = [r] + sorted(d for d in r.iterdir() if d.is_dir())
            except OSError:
                subs = [r]
            for d in subs:
                if _is_repo(d):
                    found["lingbot_repo"] = str(d)
                    break
        if found["lingbot_checkpoint"] is None:
            ck = r / "checkpoints"
            if ck.is_dir():
                try:
                    dirs = sorted((d for d in ck.iterdir() if (d / WEIGHTS).is_file()),
                                  key=lambda d: (d.name != "base-streaming", d.name))
                except OSError:
                    dirs = []
                if dirs:
                    found["lingbot_checkpoint"] = str(dirs[0])
    return found


def add_to_yaml(text: str, found: dict, anchor: str = "  lichtfeld:") -> str:
    """project.yaml 글의 tools 블록(anchor 줄 다음)에 찾은 lingbot_* 줄을 넣음. 하나도 없으면 그대로."""
    from .tools_detect import yaml_path
    add = [f"  {k}: {yaml_path(v)}" for k, v in found.items() if v]
    if not add:
        return text
    add[0] += "   # LingBot-Map 2.0 (CC BY-NC 4.0 비상업). register.mode: external 일 때만 씀"
    lines = text.splitlines()
    i = next((k for k, ln in enumerate(lines) if ln.startswith(anchor)), None)
    if i is None:
        return text
    lines[i + 1:i + 1] = add
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
