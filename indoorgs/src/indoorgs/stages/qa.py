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


# Plain name, one-line meaning and the fix for each gate (report, `indoorgs status`, GUI notices). The keys in
# qa.json "gates" stay the same; evaluate adds "gate_info" {key: {title, meaning, hint, value, limit}}.
GATES = {
    "health": ("File health", "Every splat has valid numbers. Broken rows (NaN / inf) can crash a viewer.",
               "Train again: `indoorgs run {f} --rerun {stage}`."),
    "budget": ("Splat count", "The final file fits the VR splat budget, so the headset keeps its frame rate.",
               "Lower joint.max_splats in project.yaml (or raise qa.max_splats if your headset handles more), "
               "then `indoorgs run {f} --rerun {stage}`."),
    "translucent": ("Solid surfaces", "Share of splats that are less than half opaque. A very high share makes "
                    "walls look see-through up close.",
                    "Brush results are often around 85%. Above the limit, train again "
                    "(`indoorgs run {f} --rerun {stage}`) or try train.trainer: lichtfeld in project.yaml."),
    "holdout": ("Held-out image score", "PSNR on stretches of video left out of training: how well the result "
                "holds up away from the training images.",
                "Film more overlap where it is low, or lower qa.min_holdout_psnr in project.yaml. "
                "Details: joint/holdout.json."),
    "registration": ("All images placed", "Every section's images ended up in one camera model. Otherwise part "
                     "of the section is missing.",
                     "Set register: {{matcher: exhaustive}} in project.yaml or film with more overlap, then "
                     "`indoorgs run {f} --section <name> --rerun register`."),
    "placement": ("Section placement", "Every section was placed from overlapping images or the floor plan, "
                  "not just put beside the others.",
                  "Place it by hand (GUI: Adjust position in the building) or film an overlap, then "
                  "`indoorgs run {f} --rerun merge`."),
    "link": ("Section links", "Sections tie together without large moves or weak ties.",
             "Read the link warnings below; docs/TROUBLESHOOTING.md lists the fixes."),
}


def rel_path(pr, p) -> str:
    """A path inside the project as project-relative posix text (a moved or zipped project keeps it valid);
    outside the project, the absolute path."""
    p = Path(p)
    try:
        return p.resolve().relative_to(Path(pr.root).resolve()).as_posix()
    except (ValueError, OSError):
        return str(p)


def same_ply(pr, recorded, ply: Path) -> bool:
    """qa.json "ply" names this file. Relative (new) = project-relative. Absolute (old qa.json): inside the project
    compare the relative path; outside (project moved / zipped) compare the trailing parts of the project-relative
    path, else the file name."""
    if not recorded:
        return True
    want = rel_path(pr, ply)
    r = str(recorded).replace("\\", "/")
    drive = len(r) > 2 and r[1] == ":" and r[2] == "/"        # a Windows path read on any OS
    posix_abs = r.startswith("/")                              # a POSIX path read on Windows (no drive there)
    if not (Path(r).is_absolute() or drive or posix_abs):
        return Path(r).as_posix() == want
    if not drive and Path(r).is_absolute():
        inside = rel_path(pr, r)
        if not Path(inside).is_absolute():
            return inside == want
    return r.endswith("/" + want) or r.rsplit("/", 1)[-1] == want


def gate_info(pr, rec: dict, folder: str | None = None) -> dict:
    """{gate key: {title, meaning, hint, value, limit}} for a qa.json record (also for one written before gate_info
    existed). Hints name the project as `folder` (default: its folder name, as run from the folder that holds it;
    qa.json and report.html travel with the project, so they carry no absolute path)."""
    from ..cli import shell_path
    qc = pr.cfg.qa
    f = folder or shell_path(Path(pr.root).name)
    try:
        stage = "joint" if Path(pr.final_ply()) == Path(pr.joint_ply) else "train"
    except Exception:  # noqa: BLE001
        stage = "train"
    H = rec.get("health") or {}
    ho = rec.get("holdout") or {}
    num = lambda v: f"{v:,}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "-"  # noqa: E731
    pct = lambda v: f"{100 * v:.1f}%" if isinstance(v, (int, float)) else "-"  # noqa: E731
    vals = {
        "health": (f"{num(H.get('nan_rows'))} NaN / {num(H.get('inf_rows'))} inf rows" if H else "-", "0 broken rows"),
        "budget": (f"{num(H.get('count'))} splats" if H else "-", f"at most {qc.max_splats:,}"),
        "translucent": (pct(H.get("translucent_ratio")), f"at most {100 * qc.max_translucent:.0f}%"),
        "holdout": (f"{ho['psnr']:.2f} dB" if isinstance(ho.get("psnr"), (int, float)) else "-",
                    f"at least {qc.min_holdout_psnr} dB" if qc.min_holdout_psnr is not None else "off"),
        "registration": (", ".join(rec.get("partly_registered") or []) or "-",
                         f"at least {100 * pr.cfg.register.min_registered_frac:.0f}% of each section's images"),
        "placement": (", ".join(rec.get("placed_beside") or []) or "-", "no section only put beside the others"),
        "link": (f"{len(rec.get('link_warnings') or [])} warning(s)", "no warnings"),
    }
    out = {}
    for k in (rec.get("gates") or {}):
        t, m, h = GATES.get(k, (k, "", "See qa.json warnings."))
        v, lim = vals.get(k, ("-", "-"))
        hint = h.format(f=f, stage=stage)
        if k == "registration" and rec.get("partly_registered"):
            hint = hint.replace("<name>", shell_path(rec["partly_registered"][0]))
        out[k] = {"title": t, "meaning": m, "hint": hint, "value": v, "limit": lim}
    return out


def evaluate(pr, ply: Path) -> dict:
    qc = pr.cfg.qa
    from ..cli import shell_path
    folder = shell_path(Path(pr.root).name)          # qa.json travels with the project: no absolute path
    res: dict = {"version": 1, "ply": rel_path(pr, ply), "settings": qa_settings(pr), "gates": {}, "warnings": []}
    H = ply_health(ply)
    res["health"] = H
    g = res["gates"]
    g["health"] = H["nan_rows"] == 0 and H["inf_rows"] == 0 and H["count"] > 0
    if not H["count"]:
        res["warnings"].append("no splats in the result")
    elif not g["health"]:
        res["warnings"].append(f"{H['nan_rows']:,} splats with NaN and {H['inf_rows']:,} with inf numbers: a viewer "
                               "may crash, train again")
    g["budget"] = H["count"] <= qc.max_splats
    if not g["budget"]:
        res["warnings"].append(f"{H['count']:,} splats, more than the VR budget of {qc.max_splats:,} "
                               "(qa.max_splats): the headset may drop frames")
    g["translucent"] = H["translucent_ratio"] <= qc.max_translucent
    if not g["translucent"]:
        res["warnings"].append(f"{100 * H['translucent_ratio']:.1f}% of splats are semi-transparent (limit "
                               f"{100 * qc.max_translucent:.0f}%, qa.max_translucent): walls may look see-through "
                               "or shimmer up close")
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
                res["warnings"].append(f"held-out image score {ho['psnr']} dB is below qa.min_holdout_psnr "
                                       f"{qc.min_holdout_psnr} dB")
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
            n_mod = len(cov.get("pieces") or [])
            res["warnings"].append(f"{sec.name}: only {cov['images']}/{cov['frames']} images registered "
                                   f"({100 * cov['frac']:.0f}%" + (f", split into {n_mod} pieces" if n_mod > 1 else "")
                                   + "), so part of the section is missing. Set register: {matcher: exhaustive} in "
                                   "project.yaml or film with more overlap, then "
                                   f"`indoorgs run {folder} --section {sec.name} --rerun register`")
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
    res["gate_info"] = gate_info(pr, res)
    return res


def qa_state(pr) -> dict:
    """What the report / status / GUI show about qa: {state, rec, ok, failed, matches}.
    state: off (qa.enabled false) | none (no qa.json) | stale (Qa.is_done is False: the final PLY, its inputs or
    the qa settings changed since) | current. legacy: stale only because an older version wrote qa.json
    (QA_OLD_VERSION)."""
    from .base import StageContext
    if not pr.cfg.qa.enabled:
        return {"state": "off", "rec": None, "failed": [], "ok": None, "matches": True}
    try:
        rec = schemas.read_json(pr.qa_json) if pr.qa_json.exists() else None
    except Exception:  # noqa: BLE001
        rec = None
    if not isinstance(rec, dict):
        return {"state": "none", "rec": None, "failed": [], "ok": None, "matches": True}
    fresh = Qa().is_done(StageContext(pr, None, None, lambda m: None))
    gates = rec.get("gates") if isinstance(rec.get("gates"), dict) else {}
    # qa.json from 0.2.0 has no "settings": stale only for that reason (upgrade review 12-20: it read as if the
    # final PLY had changed)
    legacy = not fresh and "settings" not in rec and Qa.files_fresh(pr)
    return {"state": "current" if fresh else "stale", "rec": rec, "ok": bool(rec.get("ok")),
            "failed": [k for k, v in gates.items() if not v], "matches": same_ply(pr, rec.get("ply"), pr.final_ply()),
            "legacy": legacy}


QA_OLD_VERSION = "QA was written by an older version; the next run re-checks it (only qa and report run)"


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
        from ..cli import shell_path
        res["gates"]["placement"] = False
        res["placed_beside"] = beside
        res["warnings"].append(f"{', '.join(beside)}: only put beside the others (no overlapping images); place by hand "
                               "(with a floor plan: GUI 'Adjust position in the building'; without one: change its "
                               "matrix_4x4 in merged/layout.json, set \"source\" to \"manual\" and run "
                               f"`indoorgs run {shell_path(Path(pr.root).name)} --rerun merge`) or film an overlap")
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

    @staticmethod
    def files_fresh(pr) -> bool:
        """qa.json is newer than the final PLY and the other files the gates read (the time half of is_done)."""
        ply = pr.final_ply()
        if not (pr.qa_json.exists() and ply.exists()):
            return False
        t = pr.qa_json.stat().st_mtime
        # review 12-19: link.json, layout.json, holdout.json (and the plan's doors) feed the gates too
        return not any(t < f.stat().st_mtime for f in [ply, *qa_inputs(pr)] if f.exists())

    def is_done(self, ctx: StageContext) -> bool:
        pr = ctx.project
        if not self.files_fresh(pr):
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
