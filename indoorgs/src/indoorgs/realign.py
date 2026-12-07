"""Re-register one section only (12-02, GUI "Re-align this section only"). After adding checkpoints to a
folded section, keep matching (db.db features and pairs), pass 1 and candidate pairs, and redo from
**pair verification + pass 2** (skips hours of matching).

Does not modify stages/register.py; only writes its done-marker files (CONTRACT section 4 "done markers"):
1. Redo prior (run_all rerun=prior; old priors.json -> priors_prev_<time>.json).
2. Write the new priors.json into the db.db position prior table (pose_priors), same
   colmap.database.write_pose_priors as register pass 1. Old priors stay in the priors_prev file from step 1.
3. Set pass1.done to the new priors fingerprint (otherwise register sees "priors changed" and redoes matching).
   Pass 1 (sparse_pass1), built with the old route, stays as the reference poses. Candidate pairs
   (candidates.done) stay too (strata candidates were picked from old route positions).
4. Delete verify.done, mapper.done, refine.done (and recover.done). Register then moves aside unfinished
   db_verified.db, sparse, sparse_aligned, sparse_floor and refine results and redoes from pair verification.
   data/ is moved to data_prev_<time> here (register treats an existing data/sparse/0 as done).
5. run_all(only_section, rerun=diagnose) = redo every stage after register (verify, pass 2, refine, undistort)
   (old results -> _prev_, training -> new numbered folder).
6. If all other sections are done, redo merge and report too (run_all rerun=merge).

Usable when: register.json mode is pair_verify (default flow), matching/pass1/candidates done markers, db.db and
sparse_pass1 exist, the prior applies to this section (floor plan + path.json), and path.json is newer than
priors.json (checkpoints changed).
To move into register.py, steps 2-4 would become one function such as `Register.invalidate_pass2(ctx)`.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from . import schemas

# register.py done-marker names (must match stages/register.py MATCH_DONE etc.; checked by tests/test_s_gui_fix.py)
MATCH_DONE, PASS1_DONE, CAND_DONE = "matching.done", "pass1.done", "candidates.done"
VERIFY_DONE, MAPPER_DONE, REFINE_DONE = "verify.done", "mapper.done", "refine.done"
RECOVER_DONE = "recover.done"      # neighbor-frame re-registration (12-02; deleted too; register also deletes it without mapper.done)
SPARSE_PASS1 = "sparse_pass1"

# Re-align registration time (min): pair verification + one pass 2 + revisit refinement.
# Real corridor 1 (RTX 5070, 1100 images): pass 2 ~3 h, refinement ~25 min (docs/RESULT_5070_CORRIDOR12.md).
# From scratch (incl. matching): 2.5-7 h
REGISTER_MINUTES = (60, 240)


class RealignError(ValueError):
    """Why re-align is not possible (shown to the user)."""


def check(project, section: str) -> dict:
    """Whether re-align is possible. {"ok": bool, "reason": user-facing text, "path_changed": bool}."""
    from .stages.base import StageContext
    from .stages.prior import Prior
    sec = next((s for s in project.cfg.sections if s.name == section), None)
    if sec is None:
        return {"ok": False, "reason": f"no section: {section}", "path_changed": False}
    sp = project.section(section)
    col = sp.colmap
    info = col / "register.json"
    path_changed = bool(sp.path_json.exists() and sp.priors.exists()
                        and sp.path_json.stat().st_mtime > sp.priors.stat().st_mtime)
    out = {"ok": False, "reason": "", "path_changed": path_changed}
    if not Prior().applies(StageContext(project, sec, sp, lambda m: None)):
        out["reason"] = "Needs a floor plan and a walking route"
        return out
    if not info.exists() or not sp.data_model.exists():
        out["reason"] = "Registration of this section is not finished yet (run Build ▶ from the start)"
        return out
    try:
        rj = schemas.read_json(info)
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"cannot read register.json: {e}"
        return out
    pv = rj.get("pair_verify")
    if not str(rj.get("mode", "")).startswith("pair_verify") or not isinstance(pv, dict) or pv.get("skipped"):
        out["reason"] = "This section was not built with two-pass registration (default flow); re-register from scratch"
        return out
    miss = [n for n in (MATCH_DONE, PASS1_DONE, CAND_DONE, "db.db", SPARSE_PASS1) if not (col / n).exists()]
    if miss:
        out["reason"] = f"Previous registration intermediates missing ({', '.join(miss)}); re-register from scratch"
        return out
    if not path_changed:
        out["reason"] = "Checkpoints not changed yet. Add a checkpoint to this section, then press again"
        return out
    out["ok"] = True
    return out


def prepare(project, section: str, log: Callable[[str], None] = print) -> dict:
    """Steps 2-4 (needs the new priors.json). Returns {"priors": count written, "moved": {name: new name}}."""
    from .colmap import database
    from .colmap.runner import move_aside
    from .stages import register as reg
    sp = project.section(section)
    col = sp.colmap
    priors = schemas.read_json(sp.priors)
    n, missing = database.write_pose_priors(sp.db, priors)
    log(f"realign: {n} db.db position priors set from new route" + (f" ({len(missing)} images not in DB)" if missing else ""))
    (col / PASS1_DONE).write_text(reg._pass1_tag(sp.priors, project.cfg.register), encoding="utf-8")
    for m in (VERIFY_DONE, MAPPER_DONE, REFINE_DONE, RECOVER_DONE):
        (col / m).unlink(missing_ok=True)
    moved = {}
    new = move_aside(sp.data, "prev")
    if new is not None:
        moved["data"] = new.name
        log(f"realign: old data -> {new.name}")
    log("realign: kept matching/pass 1/candidates; cleared verify/mapper/refine markers, redo from pair verification")
    return {"priors": n, "moved": moved}


def others_done(project, section: str) -> bool:
    """Whether all other sections have finished their section stages (required before re-merging)."""
    from .stages.base import status
    return all(st in ("done", "skip") for sec, _, st in status(project) if sec not in (section, "*"))


def run(project, section: str, echo: Callable[[str], None] | None = print,
        cancel: threading.Event | None = None) -> bool:
    """Steps 1-6. True on success."""
    from .stages.base import file_logger, run_all
    c = check(project, section)
    if not c["ok"]:
        raise RealignError(c["reason"])
    log = file_logger(project.logs / f"{section}_register.log", echo)
    log("realign (this section only, from pass 2): start")
    if not run_all(project, only_section=section, until="prior", rerun="prior", echo=echo, cancel=cancel):
        log("realign: path computation failed (see above)")
        return False
    if cancel is not None and cancel.is_set():
        return False
    prepare(project, section, log)
    ok = run_all(project, only_section=section, rerun="diagnose", echo=echo, cancel=cancel)
    if not ok:
        return False
    if others_done(project, section):
        return run_all(project, rerun="merge", echo=echo, cancel=cancel)
    log("realign: other sections not finished, merge skipped (continue with Build ▶)")
    return True


def plan(project, section: str) -> dict:
    """GUI confirm text (/api/run/plan?realign=1). Same shape as workspace.run_plan + ok, reason, realign."""
    from .gui.workspace import STAGE_KO, STAGE_MINUTES, _fmt_minutes
    from .stages.base import all_stages, status
    c = check(project, section)
    rows = [{"stage": "prior", "label": STAGE_KO["prior"], "again": True, "minutes": list(STAGE_MINUTES["prior"])},
            {"stage": "register", "label": "Re-align image positions (keep matching, from pass 2)", "again": True,
             "minutes": list(REGISTER_MINUTES)}]
    names = [s.name for s in all_stages()]
    st = {(sec, stg): v for sec, stg, v in status(project)}
    for n in names[names.index("diagnose"):]:
        if (section, n) in st and st[(section, n)] != "skip":
            rows.append({"stage": n, "label": STAGE_KO.get(n, n), "again": True, "minutes": list(STAGE_MINUTES.get(n, (1, 10)))})
    merge = others_done(project, section)
    if merge:
        rows += [{"stage": n, "label": STAGE_KO[n], "again": True, "minutes": list(STAGE_MINUTES[n])} for n in ("merge", "report")]
    lo, hi = sum(r["minutes"][0] for r in rows), sum(r["minutes"][1] for r in rows)
    long_ = [r for r in rows if r["stage"] in ("register", "train")]
    short = [r["label"] for r in rows if r["stage"] not in ("register", "train")]
    parts = [f"{r['label']} ({_fmt_minutes(*r['minutes'])})" for r in long_]
    if short:
        parts.append(", ".join(short) + " (a few min each)")
    text = f"{section}: " + "; ".join(parts)
    if not merge:
        text += "\n(other sections not finished, merge later)"
    return {"realign": True, "ok": c["ok"], "reason": c["reason"], "path_changed": c["path_changed"],
            "sections": [{"section": section, "stages": rows, "minutes": [lo, hi], "text": text}],
            "minutes": [lo, hi], "long": True, "text": text + f"\nabout {_fmt_minutes(lo, hi)}"}


def marker_names() -> dict:
    """For tests: register.py names used here."""
    return {"MATCH_DONE": MATCH_DONE, "PASS1_DONE": PASS1_DONE, "CAND_DONE": CAND_DONE, "VERIFY_DONE": VERIFY_DONE,
            "MAPPER_DONE": MAPPER_DONE, "REFINE_DONE": REFINE_DONE, "SPARSE_PASS1": SPARSE_PASS1}
    # RECOVER_DONE need not exist in register.py (other work in progress)
