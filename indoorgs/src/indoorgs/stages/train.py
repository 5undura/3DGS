"""4. 학습 (담당 A). data_clean/ (없으면 data/) -> train/<trainer>_<preset>/splat.ply, eval.json, stats.json

- trainers/ 어댑터로 detect(실행 파일·--help 옵션 확인) -> 명령 -> runner.run (출력은 run 폴더 train_log.txt)
- 결과 PLY -> splat.ply (같은 드라이브면 하드 링크, 아니면 복사. 원본 export_*.ply 는 그대로)
- eval.json: 어댑터 evaluate (Brush: 평가 렌더 비교, LichtFeld: metrics.csv). eval_split 기록.
  train.eval_split (기본 true = 8장마다 1장을 학습에서 빼고 평가, 실험 비교용). 최종 결과물은 false (모든 사진 학습, psnr null)
  train.eval_list (12-04 N5, 기본 null = 예전): "auto"·목록이면 평가 사진을 프레임 순번으로 고정 -> data_eval/ (이름 앞에 순번을
  붙인 사진 링크 + 같은 자세) 로 학습해 학습기의 8장마다 규칙이 그 사진들을 고르게 함 (trainers/evalsplit.py). eval.json eval_list
- stats.json: 저장소 tools/ply_stats.py 정의. translucent_ratio = 불투명도 0.5 미만 비율 (비침 자체는 못 잼),
  wall_seethrough (도면 좌표·planes.json 있을 때): '벽 비침 %' = 학습 카메라가 보는 맞춘 면 칸 중 덮임 < 0.5 넓이 비율
  (walls/repair.wall_seethrough, 광선 확인 = 학습 시점. stages/walls.seethrough_stats), 그 안 novel = 새 시점 비침 %
  (학습 카메라를 옆·위아래로 옮기고 돌린 시점, repair.novel_seethrough, 면 종류별), vr = VR 시점 비침 %
  (눈높이 격자에서 벽 정면·바닥 아래, 면 ±5 cm 만 막힘, walls/vrview.py, walls.vr_seethrough),
  needle_ratio = 가장 긴 축 / 중간 축 > 10 비율 (ply_stats.py 의 needle10. CONTRACT 문구는 '가장 짧은 축'이지만
  같은 정의라고 했으므로 실제 도구를 따름)
- train.lichtfeld_overrides (12-05): 이전 실행 training_config.json + 바꿀 키 -> run/lichtfeld_config.json, --config= (trainers/lichtfeld.py)
- 실패하면 run 폴더를 <이름>_failed_<시각> 으로 옆으로
- 다시 돌리기(--rerun train): 최신 폴더가 끝났으면 덮어쓰지 않고 <trainer>_<preset>_2, _3 ... 새 폴더
  (SectionPaths.latest_train_run / new_train_run). fill·merge·report 는 최신 폴더를 씀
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
from .base import Stage, StageContext, StageResult

_PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
              "char": "i1", "int8": "i1", "ushort": "u2", "uint16": "u2", "short": "i2", "int16": "i2",
              "uint": "u4", "uint32": "u4", "int": "i4", "int32": "i4"}


def read_ply_fields(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    """binary_little_endian PLY 의 vertex 속성을 이름으로 읽음 (Brush 는 xyz 가 맨 뒤, LichtFeld 는 맨 앞).
    memmap 이라 300만 개도 필요한 열만 메모리에 올림.
    plyio.stats 와 같은 정의지만, plyio.read 는 전체를 올리므로 통계용으로 이 가벼운 읽기를 따로 둠"""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"PLY 아님: {path}")
        fmt, n, props, in_vertex = None, 0, [], False
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"PLY 헤더 끝이 없음: {path}")
            s = line.decode("ascii", "replace").strip()
            if s.startswith("format"):
                fmt = s.split()[1]
            elif s.startswith("element"):
                _, el, cnt = s.split()
                in_vertex = el == "vertex"
                if in_vertex:
                    n = int(cnt)
                elif not props:
                    raise ValueError("vertex 가 첫 element 가 아님")
            elif s.startswith("property") and in_vertex:
                parts = s.split()
                if parts[1] == "list":
                    raise ValueError("vertex 에 list 속성은 지원 안 함")
                props.append((parts[2], "<" + _PLY_TYPES[parts[1]]))
            elif s == "end_header":
                break
        off = f.tell()
    if fmt != "binary_little_endian":
        raise ValueError(f"지원 안 하는 PLY 형식 {fmt}")
    arr = np.memmap(path, dtype=np.dtype(props), mode="r", offset=off, shape=(n,))
    missing = [k for k in names if k not in arr.dtype.names]
    if missing:
        raise ValueError(f"PLY 에 속성 없음: {missing}")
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
    """학습기의 평가 간격 (Brush·LichtFeld EVAL_EVERY = 8)."""
    import importlib
    return int(getattr(importlib.import_module(type(ad).__module__), "EVAL_EVERY", 8))


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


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
        return []          # 이전 학습은 그 자리에 두고 새 번호 폴더에 학습

    def _target(self, ctx: StageContext) -> Path:
        """이번에 학습할 폴더. 최신이 끝났고 다시 돌리는 중이면 새 번호, 아니면 최신(끝나지 않은 것은 run 에서 옆으로)."""
        run = self._run_dir(ctx)
        if ctx.rerun and all(p.exists() for p in self._files(run)):
            t = ctx.project.cfg.train
            return ctx.paths.new_train_run(t.trainer, t.preset)
        return run

    @staticmethod
    def _lichtfeld_config(ctx: StageContext, run: Path, cmd: list) -> tuple[list, dict]:
        """train.lichtfeld_overrides -> run/lichtfeld_config.json + --config=. (명령, 기록) 돌려줌."""
        from ..trainers import lichtfeld as lf
        t = ctx.project.cfg.train
        if any(isinstance(c, str) and (c == "--config" or c.startswith("--config=")) for c in cmd):
            raise ValueError("train.extra_args 의 --config 와 같이 못 씀 (하나만)")
        if t.lichtfeld_template:
            src = Path(t.lichtfeld_template)
            src = src if src.is_absolute() else ctx.project.root / src
            if src.is_dir():
                found = sorted(src.rglob("training_config.json"), key=lambda f: f.stat().st_mtime)
                if not found:
                    raise ValueError(f"lichtfeld_template 폴더에 training_config.json 없음: {src}")
                src = found[-1]
            elif not src.is_file():
                raise ValueError(f"lichtfeld_template 없음: {src}")
        else:
            dirs = [ctx.paths.train] + [sp.train for _, sp in ctx.project.sections() if sp.train != ctx.paths.train]
            src = lf.find_template(dirs, skip=run)
            if src is None:
                raise ValueError("바탕 설정(training_config.json)이 없음. LichtFeld 는 설정만 뽑는 옵션이 없어, "
                                 "먼저 overrides 없이 train.eval_split: true 로 LichtFeld 학습을 한 번 하거나 "
                                 "train.lichtfeld_template 에 training_config.json 경로를 적어 주세요")
        opt = lf.build_config(lf.read_optimization(src), dict(t.lichtfeld_overrides), cmd)
        out = run / lf.CONFIG_NAME
        out.write_text(json.dumps(opt, indent=2, ensure_ascii=False), encoding="utf-8")
        ctx.log(f"train.lichtfeld_overrides {t.lichtfeld_overrides} (바탕 {src}, 키 {len(opt)}개) -> --config={out.name}")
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
            return StageResult(False, f"{info.message} - 학습기 버전이 다름 ({exe})")
        presets = ad.presets()
        if cfg.train.preset not in presets:
            return StageResult(False, f"프리셋 없음: {cfg.train.preset} (가능: {list(presets)})")
        preset = presets[cfg.train.preset]
        # data_seed(벽 면에 초기 점을 심은 것, stages/walls.py) > data_clean > data
        # data_seed 는 지금 설정·좌표에서 벽 기능이 켜져 있고 지금 data_clean 에서 만든 것일 때만 (stages/walls.seed_usable)
        from .walls import seed_usable
        use_seed, why = seed_usable(ctx)
        if not use_seed and (p.data_seed / "sparse" / "0").exists():
            ctx.log(f"data_seed 안 씀: {why} -> data_clean 로 학습")
        cands = ((p.data_seed,) if use_seed else ()) + (p.data_clean,)
        data_dir = next((d for d in cands if (d / "sparse" / "0").exists()), p.data)
        if data_dir == p.data_seed:
            ctx.log("data_seed (벽 면 초기 점 포함) 로 학습")
        if data_dir == p.data:
            ctx.log("참고: data_clean 없음 -> data 로 학습")
        if not (data_dir / "sparse" / "0").exists():
            return StageResult(False, f"학습 입력 없음: {data_dir}/sparse/0 (register 먼저)")

        es = cfg.train.eval_split
        split = None
        if es and cfg.train.eval_list is not None:    # 평가 사진 고정 (trainers/evalsplit.py): 이름을 바꾼 링크 폴더로 학습
            from ..trainers import evalsplit
            try:
                split = evalsplit.build(data_dir, p.data_eval, cfg.train.eval_list, ad_every(ad),
                                        base=ctx.project.root, log=ctx.log)
            except (OSError, ValueError) as e:
                return StageResult(False, f"train.eval_list: 평가 나누기 폴더를 못 만듦: {e}")
            data_dir = p.data_eval

        run = self._target(ctx)
        if run.exists():
            ctx.log(f"끝나지 않은 {run.name} -> {move_aside(run).name}")
        run.mkdir(parents=True)
        cmd = ad.command(exe, data_dir, run, preset, cfg.gpu_profile, eval_split=es)
        extra = [str(a) for a in (cfg.train.extra_args or [])]
        if extra:
            keys = {a.split("=", 1)[0] for a in extra if a.startswith("--") and "=" in a}
            cmd = [c for c in cmd if not (isinstance(c, str) and c.startswith("--") and "=" in c
                                          and c.split("=", 1)[0] in keys)] + extra
            ctx.log(f"train.extra_args: {' '.join(extra)}")
        lfo = None
        if cfg.train.lichtfeld_overrides:
            try:
                cmd, lfo = self._lichtfeld_config(ctx, run, cmd)
            except (OSError, ValueError) as e:
                old = move_aside(run)
                return StageResult(False, f"train.lichtfeld_overrides: {e} -> {old.name if old else '-'}")
        ctx.log(f"{ad.name} {info.version or ''} 프리셋 {cfg.train.preset}: {preset.note}")
        if not es:
            ctx.log("train.eval_split: false -> 모든 사진으로 학습 (최종용). 평가 사진이 없어 PSNR 은 안 나옴")
        r = runner.run(cmd, log_file=run / "train_log.txt")
        result = ad.find_result(run)
        if not r.ok or result is None:
            tail = " / ".join(r.tail[-3:])
            old = move_aside(run)
            return StageResult(False, f"학습 실패 (코드 {r.code}, PLY {'있음' if result else '없음'}): {tail} "
                                      f"-> {old.name if old else '-'}")
        splat = run / "splat.ply"
        link_or_copy(result, splat)
        try:
            stats = ply_stats(splat)
        except Exception as e:  # noqa: BLE001
            old = move_aside(run)
            return StageResult(False, f"PLY 읽기 실패: {e} -> {old.name if old else '-'}")
        from .walls import seethrough_stats
        see = seethrough_stats(ctx, splat)
        if see is not None:
            stats["wall_seethrough"] = see
            nv = see.get("novel") or {}
            ctx.log(f"벽 비침 학습 시점 {see['walls_pct']}% / 새 시점 벽 {nv.get('walls_pct')}% 바닥 {nv.get('floor_pct')}% "
                    f"(보이는 면 중 덮임 < {see['min_cover']:g}; 덮임 < {nv.get('strict_cover', 0.9):g} 이면 벽 "
                    f"{nv.get('walls_pct_strict')}% 바닥 {nv.get('floor_pct_strict')}%)")
            vr = see.get("vr") or {}
            if vr:
                ctx.log(f"VR 시점 비침 (면 ±{vr.get('band', 0) * 100:.0f} cm 만): 벽 {vr.get('walls_pct_5')}% 바닥 "
                        f"{vr.get('floor_pct_5')}% (덮임 < 0.9: 벽 {vr.get('walls_pct_9')}% 바닥 {vr.get('floor_pct_9')}%)")
        if lfo is not None:
            stats["lichtfeld_overrides"] = lfo
        schemas.write_json(run / "stats.json", stats)
        only = None
        if split is not None:
            only = {Path(new).stem for new, old in split["rename"].items() if old in set(split["eval_stable"])}
        ev = ad.evaluate(run, data_dir, only=only) if es else None
        if ev is None:
            if es:
                ctx.log("경고: 평가 결과 없음 (eval.json 에 psnr=null)")
            ev = {"psnr": None, "ssim": None, "n_eval": 0}
        if split is not None:       # 이름을 원래대로 + 고정 목록 기록 (실행끼리 같은 사진인지 비교용)
            from ..trainers import evalsplit
            if ev.get("worst"):
                ev["worst"] = [evalsplit.original_name(split, w) or w for w in ev["worst"]]
            ev["eval_list"] = {"spec": split["spec"], "stable": split["eval_stable"], "extra": split["eval_extra"],
                               "dropped": split["eval_dropped"]}
        if lfo is not None:
            ev["lichtfeld_overrides"] = lfo
        schemas.write_json(run / "eval.json", {"version": schemas.VERSION, **ev, "eval_split": es})
        msg = (f"{stats['count']:,}개, 반투명 {stats['translucent_ratio'] * 100:.1f}%, "
               f"PSNR {ev['psnr'] if ev['psnr'] is not None else '-'}")
        return StageResult(True, f"{run.name}: {msg}", self._files(run))
