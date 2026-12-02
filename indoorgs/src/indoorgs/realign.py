"""한 구간만 다시 맞추기 (12-02, GUI "이 구간만 다시 맞추기"). 접힌 구간에 체크포인트를 더 찍은 뒤
매칭(db.db 특징점·짝)·1차 정합·후보 짝은 그대로 두고 **짝 검증 + 2차 정합부터** 다시 한다 (몇 시간짜리 매칭 생략).

stages/register.py 는 고치지 않고 그 완료 표시 파일만 쓴다 (CONTRACT 4절 "완료 표시"):
1. prior 를 다시 (run_all rerun=prior, 예전 priors.json 은 priors_prev_<시각>.json 으로)
2. 새 priors.json 을 db.db 위치 제약 표(pose_priors)에 다시 씀 (register 1차 때와 같은 colmap.database.write_pose_priors.
   예전 제약은 1 의 priors_prev 파일에 그대로 있음)
3. pass1.done 내용을 새 priors 지문으로 바꿈 (안 바꾸면 register 가 "제약이 바뀜 -> 매칭부터 다시")
   = 1차 결과(sparse_pass1)는 예전 동선으로 만든 것을 기준 자세로 그대로 씀. 후보 짝(candidates.done)도 그대로
   (strata 후보는 예전 동선 위치로 고른 것)
4. verify.done·mapper.done·refine.done(·recover.done) 을 지움 -> register 가 끝나지 않은 db_verified.db·sparse·sparse_aligned·
   sparse_floor·refine 결과를 스스로 옆으로 치우고 짝 검증부터 다시 함. data/ 는 여기서 data_prev_<시각> 으로 옮김
   (register 는 data/sparse/0 이 있으면 끝난 것으로 봄)
5. run_all(only_section, rerun=diagnose) = register(검증·2차·보정·undistort) 다음 단계를 모두 다시 (예전 결과는 _prev_,
   학습은 새 번호 폴더)
6. 다른 구간이 모두 끝났으면 합치기·보고서도 다시 (run_all rerun=merge)

쓸 수 있는 때: register.json mode 가 pair_verify(기본 흐름)이고 matching·pass1·candidates 완료 표시와 db.db·sparse_pass1 이
있으며 prior 가 이 구간에 적용될 때(도면 + path.json), path.json 이 priors.json 보다 새것일 때 (체크포인트를 바꿨을 때).
register.py 에 넣는다면 `Register.invalidate_pass2(ctx)` 같은 함수 하나 (2~4) 로 옮기면 됨.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from . import schemas

# register.py 완료 표시 이름 (stages/register.py MATCH_DONE 등과 같아야 함, tests/test_s_gui_fix.py 가 확인)
MATCH_DONE, PASS1_DONE, CAND_DONE = "matching.done", "pass1.done", "candidates.done"
VERIFY_DONE, MAPPER_DONE, REFINE_DONE = "verify.done", "mapper.done", "refine.done"
RECOVER_DONE = "recover.done"      # 앞뒤 프레임 재정합 (12-02, 있으면 같이 지움. register 도 mapper.done 이 없으면 지움)
SPARSE_PASS1 = "sparse_pass1"

# 다시 맞추기 정합 시간 (분): 짝 검증 + 2차 정합 한 번 + 재방문 보정. 실제 복도 1 (RTX 5070, 1100장): 2차 약 3시간,
# 보정 약 25분 (docs/RESULT_5070_CORRIDOR12.md). 처음부터(매칭 포함) 2.5~7시간 보다 짧음
REGISTER_MINUTES = (60, 240)


class RealignError(ValueError):
    """다시 맞추기를 못 하는 이유 (사용자에게 보임)."""


def check(project, section: str) -> dict:
    """다시 맞추기를 할 수 있는지. {"ok": bool, "reason": 한국어, "path_changed": bool}."""
    from .stages.base import StageContext
    from .stages.prior import Prior
    sec = next((s for s in project.cfg.sections if s.name == section), None)
    if sec is None:
        return {"ok": False, "reason": f"구간 없음: {section}", "path_changed": False}
    sp = project.section(section)
    col = sp.colmap
    info = col / "register.json"
    path_changed = bool(sp.path_json.exists() and sp.priors.exists()
                        and sp.path_json.stat().st_mtime > sp.priors.stat().st_mtime)
    out = {"ok": False, "reason": "", "path_changed": path_changed}
    if not Prior().applies(StageContext(project, sec, sp, lambda m: None)):
        out["reason"] = "도면과 걸어간 길이 있어야 해요"
        return out
    if not info.exists() or not sp.data_model.exists():
        out["reason"] = "이 구간은 아직 위치 맞추기가 안 끝났어요 (만들기 ▶ 로 처음부터)"
        return out
    try:
        rj = schemas.read_json(info)
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"register.json 을 못 읽음: {e}"
        return out
    pv = rj.get("pair_verify")
    if not str(rj.get("mode", "")).startswith("pair_verify") or not isinstance(pv, dict) or pv.get("skipped"):
        out["reason"] = "이 구간은 두 번 맞추기(기본 흐름)로 만들지 않아 처음부터 다시 맞춰야 해요"
        return out
    miss = [n for n in (MATCH_DONE, PASS1_DONE, CAND_DONE, "db.db", SPARSE_PASS1) if not (col / n).exists()]
    if miss:
        out["reason"] = f"이전 맞추기 중간 결과가 없어요 ({', '.join(miss)}). 처음부터 다시 맞춰야 해요"
        return out
    if not path_changed:
        out["reason"] = "체크포인트를 아직 안 바꿨어요. 그 구간에 체크포인트를 하나 더 찍은 뒤 눌러 주세요"
        return out
    out["ok"] = True
    return out


def prepare(project, section: str, log: Callable[[str], None] = print) -> dict:
    """2~4 (새 priors.json 이 있어야 함). 돌려줌 {"priors": 쓴 수, "moved": {이름: 새 이름}}."""
    from .colmap import database
    from .colmap.runner import move_aside
    from .stages import register as reg
    sp = project.section(section)
    col = sp.colmap
    priors = schemas.read_json(sp.priors)
    n, missing = database.write_pose_priors(sp.db, priors)
    log(f"다시 맞추기: db.db 위치 제약 {n}장을 새 동선으로 바꿈" + (f" (DB 에 없는 사진 {len(missing)}장)" if missing else ""))
    (col / PASS1_DONE).write_text(reg._pass1_tag(sp.priors, project.cfg.register), encoding="utf-8")
    for m in (VERIFY_DONE, MAPPER_DONE, REFINE_DONE, RECOVER_DONE):
        (col / m).unlink(missing_ok=True)
    moved = {}
    new = move_aside(sp.data, "prev")
    if new is not None:
        moved["data"] = new.name
        log(f"다시 맞추기: 이전 data -> {new.name}")
    log("다시 맞추기: 매칭·1차·후보 짝은 그대로, 짝 검증부터 다시 (완료 표시 verify·mapper·refine 지움)")
    return {"priors": n, "moved": moved}


def others_done(project, section: str) -> bool:
    """다른 구간의 구간 단계가 모두 끝났는지 (그래야 합치기를 다시 함)."""
    from .stages.base import status
    return all(st in ("done", "skip") for sec, _, st in status(project) if sec not in (section, "*"))


def run(project, section: str, echo: Callable[[str], None] | None = print,
        cancel: threading.Event | None = None) -> bool:
    """1~6. 성공하면 True."""
    from .stages.base import file_logger, run_all
    c = check(project, section)
    if not c["ok"]:
        raise RealignError(c["reason"])
    log = file_logger(project.logs / f"{section}_register.log", echo)
    log("다시 맞추기 (이 구간만, 2차 정합부터): 시작")
    if not run_all(project, only_section=section, until="prior", rerun="prior", echo=echo, cancel=cancel):
        log("다시 맞추기: 길 계산 실패 (위 기록)")
        return False
    if cancel is not None and cancel.is_set():
        return False
    prepare(project, section, log)
    ok = run_all(project, only_section=section, rerun="diagnose", echo=echo, cancel=cancel)
    if not ok:
        return False
    if others_done(project, section):
        return run_all(project, rerun="merge", echo=echo, cancel=cancel)
    log("다시 맞추기: 다른 구간이 아직 안 끝나 합치기는 안 함 (만들기 ▶ 로 이어서)")
    return True


def plan(project, section: str) -> dict:
    """GUI 확인 글 (/api/run/plan?realign=1). workspace.run_plan 과 같은 모양 + ok, reason, realign."""
    from .gui.workspace import STAGE_KO, STAGE_MINUTES, _fmt_minutes
    from .stages.base import all_stages, status
    c = check(project, section)
    rows = [{"stage": "prior", "label": STAGE_KO["prior"], "again": True, "minutes": list(STAGE_MINUTES["prior"])},
            {"stage": "register", "label": "사진 위치 다시 맞추기 (매칭은 그대로, 2차 정합부터)", "again": True,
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
        parts.append(", ".join(short) + " (몇 분씩)")
    text = f"{section}: " + "; ".join(parts)
    if not merge:
        text += "\n(다른 구간이 아직 안 끝나 합치기는 나중에)"
    return {"realign": True, "ok": c["ok"], "reason": c["reason"], "path_changed": c["path_changed"],
            "sections": [{"section": section, "stages": rows, "minutes": [lo, hi], "text": text}],
            "minutes": [lo, hi], "long": True, "text": text + f"\n대략 {_fmt_minutes(lo, hi)}"}


def marker_names() -> dict:
    """테스트용: 여기서 쓰는 register.py 이름."""
    return {"MATCH_DONE": MATCH_DONE, "PASS1_DONE": PASS1_DONE, "CAND_DONE": CAND_DONE, "VERIFY_DONE": VERIFY_DONE,
            "MAPPER_DONE": MAPPER_DONE, "REFINE_DONE": REFINE_DONE, "SPARSE_PASS1": SPARSE_PASS1}
    # RECOVER_DONE 은 register.py 에 없어도 됨 (다른 작업 중)
