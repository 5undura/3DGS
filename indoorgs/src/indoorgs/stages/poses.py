"""poses 단계: LingBot-Map 2.0 으로 바깥 자세 자동 만들기 (register.mode external, 12-04).

돌 때: register.mode == external 이고, 사람이 준 바깥 자세가 없을 때 (register.external_poses 비었고
sections/<s>/external 에 manifest.json·poses.json 이 없음). 출력 sections/<s>/external/lingbot (늘 새 폴더, LingBot 이
있는 폴더를 거부함) -> register 가 기본으로 이 폴더를 읽음 (register.external_path).

  1) tools.lingbot_* 확인 (lingbot.resolve). 없으면 실패 (직접 돌리려면 register.external_poses)
  2) 출력 폴더가 남아 있으면: 완료 표시 없고 manifest complete + 사진 이름 맞음 -> 그대로 받음, 아니면 _failed_<시각> 으로
  3) <venv python> infer.py ... --no-depth [--no-compile] (runner.run: 시간 제한, logs/<s>_poses_lingbot.log, 취소 때 자식까지 끝냄)
     Windows 또는 진짜 flashinfer 가 없으면 PYTHONPATH 앞에 experiments/lingbot/flashinfer_shim
  4) 출력 읽기 (external_poses.read_lingbot) + 입력 순서 = 사진 이름 순서인지 확인 (f_<순번 5자리>_... 자연 순서 = 이름 순)
  5) 완료 표시 indoorgs_poses.json (사진 지문 + 설정). 다시 돌리는 규칙은 base.py 와 같음: 끝났으면 건너뜀,
     사진·설정이 바뀌었으면 알림만 (--rerun poses 로 다시, 이전 폴더는 lingbot_prev_<시각>)
  6) register.lingbot_depth (12-05): --no-depth 를 빼고 돌린 뒤 lingbot_depth_stride 장마다 깊이·신뢰도를 float16 으로
     출력 폴더 안 indoorgs_depth.npz 에 간추림 (register 의 depth_planes·walls depth_seed 가 읽음). 원래 npz 는 그대로 둠
     (깊이가 붙으면 장당 약 1.2 MB, 1,100장 1.3 GB). 깊이를 못 읽으면 경고만 (자세는 그대로 씀)

CC BY-NC 4.0 (비상업): 결과물(PLY)을 상업적으로 쓰지 말 것.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from .base import Stage, StageContext, StageResult
from .. import lingbot as lb
from .. import schemas

OUT_NAME = "lingbot"                  # sections/<s>/external/<이 이름>
DONE = "indoorgs_poses.json"          # 완료 표시 (LingBot 출력 폴더 안, 끝난 뒤에 씀)


def user_external(ctx: StageContext) -> Path | None:
    """사람이 준 바깥 자세 (있으면 poses 단계는 안 돎): register.external_poses, 또는 예전 기본 자리
    sections/<s>/external 에 manifest.json·poses.json."""
    from ..colmap import external_poses as xp
    rc = ctx.project.cfg.register
    if rc.external_poses:
        q = Path(str(rc.external_poses).replace("{section}", ctx.section.name))
        return q if q.is_absolute() else ctx.project.root / q
    legacy = ctx.paths.root / "external"
    if (legacy / xp.LINGBOT_MANIFEST).is_file() or (legacy / xp.POSE_JSON).is_file():
        return legacy
    return None


def out_dir(paths) -> Path:
    return paths.root / "external" / OUT_NAME


def frames_fingerprint(names_sizes: list[tuple[str, int]]) -> str:
    h = hashlib.sha1()
    for n, s in names_sizes:
        h.update(f"{n}:{s}\n".encode())
    return h.hexdigest()


def _frames(paths) -> list[Path]:
    return sorted(paths.frames.glob("f_*.jpg"))


def _fp(frames: list[Path]) -> str:
    return frames_fingerprint([(f.name, f.stat().st_size) for f in frames])


def settings(ctx: StageContext, r: dict | None = None) -> dict:
    """완료 표시에 남기는 설정 (바뀌면 알림). python 경로는 안 넣음 (venv 를 옮겨도 결과는 같음)."""
    rc = ctx.project.cfg.register
    r = r or lb.resolve(ctx.project.cfg.tools)
    return {"weights": r.get("weights"), "config": r.get("config"),
            "compile": lb.default_compile(rc.lingbot_compile), "args": [str(a) for a in rc.lingbot_args],
            "no_depth": not rc.lingbot_depth}


def check_order(man_names: list[str], frames: list[str]) -> str | None:
    """LingBot 입력 순서가 사진 이름 순서와 같은지 (스트리밍 모델이라 시간 순서가 중요). 틀리면 이유."""
    fs = set(frames)
    missing = [n for n in frames if n not in set(man_names)]
    if missing:
        return f"LingBot 입력에 없는 사진 {len(missing)}장 (예: {missing[:3]})"
    seq = [n for n in man_names if n in fs]
    if seq != sorted(frames):
        i = next(k for k, (a, b) in enumerate(zip(seq, sorted(frames))) if a != b)
        return f"LingBot 입력 순서가 사진 이름 순서와 다름 ({i}번째: {seq[i]} != {sorted(frames)[i]})"
    return None


class Poses(Stage):
    name = "poses"
    uses_gpu = True
    invalidate_when_skipped = True     # 앞 단계를 다시 돌리면 예전 LingBot 출력도 낡음

    def applies(self, ctx: StageContext) -> bool:
        from .register import import_spec
        return (ctx.project.cfg.register.mode == "external" and user_external(ctx) is None
                and not import_spec(ctx))                  # 예전 정합 가져오기 구간은 자세가 이미 있음

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [out_dir(ctx.paths) / DONE]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [out_dir(ctx.paths)]

    def is_done(self, ctx: StageContext) -> bool:
        done = super().is_done(ctx)
        if done and not ctx.rerun:            # 바뀐 것은 알림만 (extract 와 같음: 뒤 단계도 다시 돌아야 해서)
            try:
                d = schemas.read_json(self.outputs(ctx)[0])
                fr = _frames(ctx.paths)
                if fr and d.get("frames_fp") and d["frames_fp"] != _fp(fr):
                    ctx.log("참고: LingBot 자세를 만든 뒤 사진이 바뀜. 다시 하려면 --rerun poses")
                elif d.get("settings") and not d.get("adopted") and d["settings"] != settings(ctx):
                    ctx.log("참고: LingBot 설정이 바뀜 (지금 결과는 예전 설정). 다시 하려면 --rerun poses")
            except (OSError, ValueError):
                pass
        return done

    def run(self, ctx: StageContext) -> StageResult:
        from ..colmap import external_poses as xp
        from ..colmap import runner
        p = ctx.paths
        if not p.frames_done.exists():
            return StageResult(False, "frames/done.json 없음 (extract 먼저)")
        frames = _frames(p)
        if not frames:
            return StageResult(False, "frames/ 에 사진 없음")
        names = [f.name for f in frames]
        rc = ctx.project.cfg.register
        r = lb.resolve(ctx.project.cfg.tools)
        if r["problems"]:
            return StageResult(False, "LingBot 못 씀: " + "; ".join(r["problems"])
                               + ". `indoorgs check` 로 확인. 직접 돌린 결과를 쓰려면 register.external_poses")
        out = out_dir(p)
        st = settings(ctx, r)
        if out.exists() and not (out / DONE).exists():
            # 남은 폴더: 직접 돌려 둔 완료 결과면 받고, 아니면 (끊긴·실패한 실행) 옆으로
            try:
                ep = xp.read_lingbot(out, frames_dir=p.frames)
                why = check_order(ep.names, names)
            except xp.ExternalPoseError as e:
                ep, why = None, str(e)
            if ep is not None and why is None:
                ctx.log(f"이미 있는 LingBot 출력을 씀 ({out}, {len(ep)}장)")
                self._depth_store(ctx, out)
                self._mark(out, frames, st, ep, 0.0, adopted=True)
                return StageResult(True, f"있던 출력 {len(ep)}장", [out])
            new = runner.move_aside(out, "failed")
            ctx.log(f"남은 LingBot 출력 ({why}) -> {new.name if new else '?'}")
        elif out.exists():
            new = runner.move_aside(out, "prev")
            ctx.log(f"이전 LingBot 출력 -> {new.name if new else '?'}")
        out.parent.mkdir(parents=True, exist_ok=True)
        shim = None
        if lb.needs_shim(r["python"]):
            shim = lb.shim_dir()
            if shim is None:
                return StageResult(False, "flashinfer 가 없는데 대체 모듈(experiments/lingbot/flashinfer_shim)도 못 찾음 "
                                          "(IndoorGS 를 pip install -e 로 설치했는지)")
            ctx.log(f"flashinfer 대체 모듈 씀: {shim}")
        cmd = lb.command(r, p.frames, out, st["compile"], rc.lingbot_args, depth=bool(rc.lingbot_depth))
        ctx.log(f"LingBot-Map 2.0 ({lb.LICENSE}): {len(frames)}장 -> {out}")
        t0 = time.time()
        res = runner.run(cmd, log_file=ctx.project.logs / f"{ctx.section.name}_poses_lingbot.log",
                         timeout=float(rc.lingbot_timeout_min) * 60, env=lb.env_with(shim), cwd=Path(r["repo"]))
        sec = time.time() - t0
        if res.cancelled:
            return StageResult(False, "취소됨")
        if not res.ok:
            last = " / ".join(x for x in res.tail[-3:] if x.strip())
            why = "시간 초과 (register.lingbot_timeout_min)" if res.code == -9 else f"종료 코드 {res.code}"
            return StageResult(False, f"LingBot 실패 ({why}): {last[:400]} (logs/{ctx.section.name}_poses_lingbot.log)")
        try:
            ep = xp.read_lingbot(out, frames_dir=p.frames)
        except xp.ExternalPoseError as e:
            return StageResult(False, f"LingBot 출력 못 읽음: {e}")
        why = check_order(ep.names, names)
        if why:
            return StageResult(False, why)
        extra = len(ep.names) - len(names)
        if extra > 0:
            ctx.log(f"경고: frames/ 에 f_*.jpg 말고 사진 {extra}장이 더 있어 LingBot 입력에 들어감")
        dmsg = self._depth_store(ctx, out)
        self._mark(out, frames, st, ep, sec)
        return StageResult(True, f"{len(ep)}장, {sec / 60:.1f}분" + dmsg, [out])

    @staticmethod
    def _depth_store(ctx: StageContext, out: Path) -> str:
        """register.lingbot_depth: 깊이 간추림 (k 장마다 float16) -> out/indoorgs_depth.npz. 실패는 경고만."""
        from ..colmap import external_poses as xp
        rc = ctx.project.cfg.register
        if not rc.lingbot_depth:
            return ""
        try:
            ds = xp.read_lingbot_depth(out, stride=rc.lingbot_depth_stride, frames_dir=ctx.paths.frames, use_store=False)
            f = xp.write_depth_store(ds, out / xp.DEPTH_STORE)
        except (xp.ExternalPoseError, OSError, ValueError) as e:
            ctx.log(f"경고: LingBot 깊이 간추림 실패 ({e}). 자세는 그대로 씀, depth_planes·depth_seed 는 안 됨")
            return ", 깊이 없음"
        mb = f.stat().st_size / 1e6
        ctx.log(f"LingBot 깊이 {len(ds)}장 ({rc.lingbot_depth_stride}장마다, {ds.depth_wh[0]}x{ds.depth_wh[1]}, float16) "
                f"-> {f.name} {mb:.0f} MB")
        return f", 깊이 {len(ds)}장"

    @staticmethod
    def _mark(out: Path, frames: list[Path], st: dict, ep, sec: float, adopted: bool = False) -> None:
        d = {"version": 1, "source": "lingbot", "frames": len(frames), "frames_fp": _fp(frames), "settings": st,
             "poses": len(ep), "input_wh": ep.info.get("input_wh"), "seconds": round(sec, 1), "license": lb.LICENSE}
        if adopted:
            d["adopted"] = True
        schemas.write_json(out / DONE, d)
