"""qa (project scope, last before report): quality gates on the final PLY (joint/building.ply, else
merged/building.ply) -> qa.json. Warnings only (a capture that breaks a gate still gets its result).

Gates
  health       NaN / inf rows (joint7: saturated initial opacity made 11k NaN rows; clamped since joint9)
  budget       splat count <= qa.max_splats (VR frame rate; 15M ran on the 5090 desktop, headset unverified)
  translucent  fraction with opacity < 0.5 <= qa.max_translucent (joint10 from SfM points: 98.7% = see-through risk)
  door_fog     opacity < 0.5 splats within qa.door_fog_radius of each plan door (reported, compared by the user)
  holdout      held-out PSNR from joint/holdout.json (contiguous trajectory chunks), if joint.holdout_frac > 0
  link         link warnings (sections moved far from the start, weak ties)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import plyio, schemas
from .base import Stage, StageContext, StageResult


def ply_health(path: Path, chunk: int = 2_000_000) -> dict:
    """count, NaN / inf rows, opacity quantiles and translucent fraction (streamed, any float32 PLY)."""
    h = plyio.read_header(path)
    plyio.check_required(h.dtype.names, where=str(path))   # PlyError with the missing names (no bare KeyError)
    mm = np.memmap(path, dtype=h.dtype, mode="r", offset=h.data_offset, shape=(h.count,))
    names = [n for n in h.dtype.names if h.dtype.fields[n][0].kind == "f"]
    # all fields packed float32 (every trainer's PLY): rows are a plain (n, fields) float32 view, no per-chunk stack
    f4 = np.dtype("<f4")
    flat = (len(names) == len(h.dtype.names) and h.dtype.itemsize == 4 * len(names)
            and all(h.dtype.fields[n][0] == f4 and h.dtype.fields[n][1] == 4 * i for i, n in enumerate(names)))
    nan = inf = 0
    ops = []
    for k in range(0, h.count, chunk):
        blk = np.asarray(mm[k:k + chunk])
        F = blk.view(f4).reshape(len(blk), len(names)) if flat else np.stack([blk[n] for n in names], 1)
        bad = ~np.isfinite(F).all(1)                  # one pass; NaN / inf split only on the (rare) bad rows
        if bad.any():
            Fb = F[bad]
            nan += int(np.isnan(Fb).any(1).sum())
            inf += int(np.isinf(Fb).any(1).sum())
        op = blk["opacity"].astype(np.float64)
        op = op[np.isfinite(op)]
        ops.append(1 / (1 + np.exp(-np.clip(op, -60, 60))))
    o = np.concatenate(ops) if ops else np.zeros(0)
    q = np.quantile(o, [0.1, 0.5, 0.9]).round(4).tolist() if len(o) else [None] * 3
    return {"count": int(h.count), "nan_rows": nan, "inf_rows": inf,
            "translucent_ratio": round(float((o < 0.5).mean()), 4) if len(o) else 0.0,
            "opacity_q10_50_90": q}


def door_fog(path: Path, doors: list[tuple[str, float, float]], radius: float, chunk: int = 2_000_000) -> dict:
    """Per door id: splats with opacity < 0.5 within radius (horizontal) of the door centre, z any."""
    if not doors:
        return {}
    h = plyio.read_header(path)
    mm = np.memmap(path, dtype=h.dtype, mode="r", offset=h.data_offset, shape=(h.count,))
    out = {d[0]: 0 for d in doors}
    P = np.array([[d[1], d[2]] for d in doors])
    for k in range(0, h.count, chunk):
        blk = np.asarray(mm[k:k + chunk])
        low = blk["opacity"] < 0          # logit < 0 = opacity < 0.5
        x, y = blk["x"][low], blk["y"][low]
        for (did, _, _), (px, py) in zip(doors, P):
            out[did] += int(((x - px) ** 2 + (y - py) ** 2 <= radius * radius).sum())
    return out


def qa_settings(pr) -> dict:
    """qa settings recorded in qa.json (is_done reruns qa when they change)."""
    import dataclasses
    return {k: v for k, v in dataclasses.asdict(pr.cfg.qa).items() if k != "enabled"}


def qa_inputs(pr) -> list[Path]:
    """Files besides the final PLY that evaluate reads (a newer one makes qa.json stale)."""
    return [pr.link_json, pr.layout_json, pr.joint / "holdout.json", pr.plan_json]


def evaluate(pr, ply: Path) -> dict:
    qc = pr.cfg.qa
    res: dict = {"version": 1, "ply": str(ply), "settings": qa_settings(pr), "gates": {}, "warnings": []}
    H = ply_health(ply)
    res["health"] = H
    g = res["gates"]
    g["health"] = H["nan_rows"] == 0 and H["inf_rows"] == 0 and H["count"] > 0
    if not H["count"]:
        res["warnings"].append("no splats in the result")
    elif not g["health"]:
        res["warnings"].append(f"{H['nan_rows']:,} NaN / {H['inf_rows']:,} inf rows (viewer may crash; retrain)")
    g["budget"] = H["count"] <= qc.max_splats
    if not g["budget"]:
        res["warnings"].append(f"{H['count']:,} splats > VR budget {qc.max_splats:,}")
    g["translucent"] = H["translucent_ratio"] <= qc.max_translucent
    if not g["translucent"]:
        res["warnings"].append(f"semi-transparent {100 * H['translucent_ratio']:.1f}% > {100 * qc.max_translucent:.0f}% "
                               "(see-through / shimmer risk up close)")
    if pr.has_space:
        from .link import plan_doors
        try:
            plan = schemas.load_plan(pr.plan_json)
            lay = schemas.read_json(pr.layout_json) if pr.layout_json.exists() else {}
            xy = plan_doors(pr, lay)
            fog = door_fog(ply, [(d.id, *p) for d, p in zip(plan.doors, xy)], qc.door_fog_radius)
            res["door_fog"] = {"radius_m": qc.door_fog_radius, "per_door": fog, "total": int(sum(fog.values()))}
        except Exception as e:  # noqa: BLE001  (report only)
            res["door_fog"] = {"error": str(e)}
    hp = pr.joint / "holdout.json"
    if hp.exists():
        ho = json.loads(hp.read_text(encoding="utf-8"))
        res["holdout"] = ho
        if qc.min_holdout_psnr is not None and ho.get("psnr") is not None:
            g["holdout"] = ho["psnr"] >= qc.min_holdout_psnr
            if not g["holdout"]:
                res["warnings"].append(f"held-out PSNR {ho['psnr']} < {qc.min_holdout_psnr}")
    part = []
    for sec, paths in pr.sections():
        info_p = paths.colmap / "register.json"
        try:
            cov = (json.loads(info_p.read_text(encoding="utf-8")) if info_p.exists() else {}).get("registered")
        except (OSError, ValueError):
            cov = None
        from .register import partly_registered
        if partly_registered(cov, pr.cfg.register.min_registered_frac):
            part.append(sec.name)
            res["warnings"].append(f"{sec.name}: only {cov['images']}/{cov['frames']} images registered "
                                   f"({100 * cov['frac']:.0f}%, models {cov.get('pieces', [])[:5]}); the section is "
                                   "partly missing (register.matcher exhaustive, more overlap, --rerun register)")
    if part:
        g["registration"] = False
        res["partly_registered"] = part
    _placement(pr, res)
    if pr.link_json.exists():
        lw = json.loads(pr.link_json.read_text(encoding="utf-8")).get("warnings", [])
        res["link_warnings"] = lw
        g["link"] = not lw
        res["warnings"] += [f"link: {w}" for w in lw]
    res["ok"] = all(g.values())
    return res


def _placement(pr, res: dict) -> None:
    """Merge placements that are guesses (review 12-17: qa passed a building with a section merely put beside the
    others, and sizes from a frame-spacing guess). auto_beside fails the "placement" gate; a guessed size only warns,
    since plan-free data often has nothing better (scale.known_length fixes it)."""
    try:
        lay = schemas.read_json(pr.layout_json) if pr.layout_json.exists() else {}
    except Exception:  # noqa: BLE001
        return
    secs = lay.get("sections") if isinstance(lay.get("sections"), dict) else {}
    beside = sorted(n for n, e in secs.items() if isinstance(e, dict) and e.get("source") == "auto_beside")
    if beside:
        res["gates"]["placement"] = False
        res["warnings"].append(f"{', '.join(beside)}: only put beside the others (no overlapping images); place by hand "
                               "(with a floor plan: GUI 'Adjust position in the building'; without one: change its "
                               "matrix_4x4 in merged/layout.json, set \"source\" to \"manual\" and run "
                               "`indoorgs run <project> --rerun merge`) or film an overlap")
    scaled = bool((lay.get("scale") or {}).get("applied"))
    guess = sorted(n for n, e in secs.items() if isinstance(e, dict)
                   and str((e.get("frame") or {}).get("scale_from", "")).startswith(("camera step", "none")))
    if guess and not scaled:
        res["warnings"].append(f"{', '.join(guess)}: size is a guess (no floor found); add scale.known_length")


class Qa(Stage):
    name = "qa"
    scope = "project"

    def applies(self, ctx: StageContext) -> bool:
        return bool(ctx.project.cfg.qa.enabled)

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.qa_json]

    def is_done(self, ctx: StageContext) -> bool:
        pr = ctx.project
        ply = pr.final_ply()
        if not (pr.qa_json.exists() and ply.exists()):
            return False
        t = pr.qa_json.stat().st_mtime
        # review 12-19: link.json, layout.json, holdout.json (and the plan's doors) feed the gates too
        if any(t < f.stat().st_mtime for f in [ply, *qa_inputs(pr)] if f.exists()):
            return False
        try:
            rec = schemas.read_json(pr.qa_json)
        except Exception:  # noqa: BLE001
            return False
        return isinstance(rec, dict) and rec.get("settings") == qa_settings(pr)

    def run(self, ctx: StageContext) -> StageResult:
        pr = ctx.project
        ply = pr.final_ply()
        if not ply.exists():
            return StageResult(False, f"no final PLY ({pr.joint_ply} / {pr.building_ply})")
        try:
            res = evaluate(pr, ply)
        except plyio.PlyError as e:
            return StageResult(False, f"final PLY is not a 3DGS splat file: {e}")
        schemas.write_json(pr.qa_json, res)
        for w in res["warnings"]:
            ctx.log("qa warning: " + w)
        H = res["health"]
        return StageResult(True, f"{ply.parent.name}/{ply.name}: {H['count']:,} splats, semi-transparent "
                                 f"{100 * H['translucent_ratio']:.1f}%, {len(res['warnings'])} warnings",
                           [pr.qa_json])
