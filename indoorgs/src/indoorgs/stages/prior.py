"""1.5 위치 제약 (담당 B). plan.json + path.json + frames -> colmap/priors.json

공간(floorplan/plan.json)과 동선(sections/<name>/path.json)이 둘 다 있을 때만 돈다.
"""
from pathlib import Path

from .. import schemas
from ..pathing import (BEND_ANGLE, build_priors, check_duration, fit_end_to_video, missing_bend_checkpoints,
                       outside_segments)
from .base import Stage, StageContext, StageResult


def video_duration(paths) -> float | None:
    """frames/done.json 의 영상 길이 (초). 없으면 None."""
    try:
        done = schemas.read_json(paths.frames_done)
        return float(done["total_frames"]) / float(done["fps"]) if done.get("total_frames") else None
    except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError):
        return None


def section_path(paths) -> tuple[schemas.CameraPath, list[str]]:
    """path.json + 자동 끝 체크포인트를 영상 길이로 맞춤 (prior 와 같은 동선). priors.json 을 만든 동선과 같은 시간이어야 하는
    곳(register anchored 동선 시간 검사·다시 나누기)도 이것을 씀. 돌려줌 (동선, 고친 알림)."""
    cam = schemas.load_path(paths.path_json)
    dur = video_duration(paths)
    if dur is None:
        return cam, []
    return fit_end_to_video(cam, dur)


class Prior(Stage):
    name = "prior"

    def applies(self, ctx: StageContext) -> bool:
        # 길 없이 진행 (12-05): 예전 정합 가져오기 구간, 또는 mode external 인데 동선 체크포인트가 없으면 안 돎
        from .register import route_free
        return (ctx.project.cfg.register.use_floorplan_prior
                and ctx.project.has_space and ctx.paths.path_json.exists() and route_free(ctx) is None)

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.priors]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.priors, ctx.paths.colmap / "priors_warnings.json"]

    def run(self, ctx: StageContext) -> StageResult:
        p = ctx.paths
        if not p.frames_done.exists():
            return StageResult(False, "frames/done.json 없음 (extract 먼저)")
        fps = float(schemas.read_json(p.frames_done)["fps"])
        frames = sorted(f.name for f in p.frames.glob("f_*.jpg"))
        if not frames:
            return StageResult(False, "frames/ 에 사진 없음")
        plan = schemas.load_plan(ctx.project.plan_json)
        duration = video_duration(p)
        cam, fixed = section_path(p)   # 자동 끝 체크포인트는 실제 영상 길이로 (짐작값 그대로 쓰면 위치가 다 밀림)
        missing = missing_bend_checkpoints(cam)
        if missing:
            for b in missing:
                ctx.log(f"꺾임점 체크포인트 없음: s={b['s']}m 위치 {b['point']} ({b['angle']}° 꺾임)")
            return StageResult(False, f"{BEND_ANGLE:.0f}° 넘게 꺾인 곳 {len(missing)}군데에 체크포인트 시간이 없음. "
                                      "GUI 동선 탭에서 꺾임점(빨간 표시)마다 영상 시간을 찍을 것")
        priors, warnings = build_priors(cam, frames, fps)
        warnings = fixed + list(cam.notes) + list(warnings)   # path.json 읽을 때 고친 것 (예: point·s 둘 다)
        outside = [f["image"] for f in priors["frames"] if plan.room_at(f["xyz"][0], f["xyz"][1]) is None]
        if outside:
            warnings.append(f"동선 위치가 어느 방에도 안 들어가는 프레임 {len(outside)}장 (예: {outside[0]}). 동선이나 방 크기 확인")
        segs = outside_segments(cam, plan, min_len=0.3)
        for seg in segs:
            warnings.append(f"동선이 방 밖으로 나감: s={seg['s0']}~{seg['s1']}m ({seg['start']} -> {seg['end']})")
        if duration is not None:
            warnings += check_duration(cam, duration)
        for w in warnings:
            ctx.log("경고: " + w)
        schemas.write_json(p.priors, priors)
        # GUI·report 가 읽는 경고 파일 (priors.json 옆)
        schemas.write_json(p.colmap / "priors_warnings.json",
                           {"version": schemas.VERSION, "warnings": warnings, "outside_frames": outside,
                            "outside_segments": segs, "video_duration": duration})
        return StageResult(True, f"{len(frames)}장 위치 생성, 경고 {len(warnings)}개", [p.priors])
