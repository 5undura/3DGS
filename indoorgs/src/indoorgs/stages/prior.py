"""1.5 Position priors (owner B). plan.json + path.json + frames -> colmap/priors.json

Runs only when both the space (floorplan/plan.json) and the route (sections/<name>/path.json) exist.
"""
from pathlib import Path

from .. import schemas
from ..pathing import (BEND_ANGLE, build_priors, check_duration, done_times, fit_end_to_video,
                       missing_bend_checkpoints, outside_segments)
from .base import Stage, StageContext, StageResult


def video_duration(paths) -> float | None:
    """Video length (s) from frames/done.json ("duration_s" from the video timestamps when recorded, else
    total_frames / fps). None if missing."""
    try:
        done = schemas.read_json(paths.frames_done)
        if done.get("duration_s"):
            return float(done["duration_s"])
        return float(done["total_frames"]) / float(done["fps"]) if done.get("total_frames") else None
    except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError):
        return None


def section_path(paths) -> tuple[schemas.CameraPath, list[str]]:
    """path.json + auto end checkpoint fitted to the video length (same route as prior). Also used where the time must
    match the route that built priors.json (register anchored route timing check / retiming). Returns (route,
    fix notes)."""
    cam = schemas.load_path(paths.path_json)
    dur = video_duration(paths)
    if dur is None:
        return cam, []
    return fit_end_to_video(cam, dur)


class Prior(Stage):
    name = "prior"

    def applies(self, ctx: StageContext) -> bool:
        # proceed without a route (12-05): imported-registration sections, or mode external without route checkpoints,
        # do not run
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
            return StageResult(False, "no frames/done.json (run extract first)")
        done = schemas.read_json(p.frames_done)
        fps, times = float(done["fps"]), done_times(done)
        frames = sorted(f.name for f in p.frames.glob("f_*.jpg"))
        if not frames:
            return StageResult(False, "no images in frames/")
        plan = schemas.load_plan(ctx.project.plan_json)
        duration = video_duration(p)
        # auto end checkpoint uses the real video length (a guessed value shifts all positions)
        cam, fixed = section_path(p)
        missing = missing_bend_checkpoints(cam)
        if missing:
            for b in missing:
                ctx.log(f"missing bend checkpoint: s={b['s']}m at {b['point']} ({b['angle']}° bend)")
            return StageResult(False, f"{len(missing)} bends over {BEND_ANGLE:.0f}° have no checkpoint time. "
                                      "In the GUI route tab, set a video time at each bend (red marker)")
        priors, warnings = build_priors(cam, frames, fps, times)
        # fixes made while reading path.json (e.g. both point and s)
        warnings = fixed + list(cam.notes) + list(warnings)
        outside = [f["image"] for f in priors["frames"] if plan.room_at(f["xyz"][0], f["xyz"][1]) is None]
        if outside:
            warnings.append(f"{len(outside)} frames with route position outside all rooms "
                            f"(e.g. {outside[0]}); check route/room size")
        segs = outside_segments(cam, plan, min_len=0.3)
        for seg in segs:
            warnings.append(f"route leaves rooms: s={seg['s0']}~{seg['s1']}m ({seg['start']} -> {seg['end']})")
        if duration is not None:
            warnings += check_duration(cam, duration)
        for w in warnings:
            ctx.log("warning: " + w)
        schemas.write_json(p.priors, priors)
        # warnings file read by GUI / report (next to priors.json)
        schemas.write_json(p.colmap / "priors_warnings.json",
                           {"version": schemas.VERSION, "warnings": warnings, "outside_frames": outside,
                            "outside_segments": segs, "video_duration": duration})
        return StageResult(True, f"{len(frames)} positions generated, {len(warnings)} warnings", [p.priors])
