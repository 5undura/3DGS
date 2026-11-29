"""2차 정합 결과가 접혔는지(모델 일부가 엉뚱한 곳·방향에 놓임) 제약 맞춤 통계로 판정.

register 의 2차 정합 뒤, 수평·제약 맞춤(pair_verify.align_model_to_priors)까지 한 모델로 판정한다:
- far_frac: 제약 위치에서 1 m 넘게 떨어진 사진 비율 (align 통계 far_1m / 제약 있는 사진 수)
- resid_median_m: 제약 맞춤 잔차 중앙
- teleports: 촬영 순서로 이동 속도가 튄 곳 수 (diagnose.find_teleports 와 같은 판정)
- rot_frac: 1차 기준 자세(pass1, 도면 좌표)와 카메라 회전이 rot_tol_deg 넘게 다른 사진 비율.
  거울·좌우 뒤집힘·반대로 놓인 구간처럼 위치는 비슷해도 방향이 틀린 경우를 잡음

합성 복도 v4 (experiments/e2e_v4/SPEED.md 4절, 2차 seed 18번):
  맞은 실행   far 18/255 (7%), 잔차 0.28 m, 순간이동 0, 회전 0~8/157
  접힌 실행   far 97/255 (38%), 잔차 0.47 m, 순간이동 10       (s1 incremental seed 2, 정답 기준 97장 틀림)
  맞춤 실패   far 239/261, 잔차 5.5 m, 회전 212/212             (s3 global)
문턱은 config register.fold_* (TODO(PC): 실제 영상에서 맞은 실행의 값 확인).
"""
from __future__ import annotations

import math

import numpy as np

from . import model as cmodel

ROT_TOL_DEG = 30.0


def rot_diff_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (float(np.trace(Ra.T @ Rb)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def fold_metrics(model: cmodel.Model, align: dict, ref_poses: dict | None = None,
                 rot_tol_deg: float = ROT_TOL_DEG) -> dict:
    """model: 제약에 맞춘(도면 좌표) 모델. align: align_model_to_priors 통계. ref_poses: {이름: (R_world_from_cam, 중심)}."""
    from ..stages.diagnose import find_teleports          # 순간이동 판정은 diagnose 와 같은 것 하나만
    ims = list(model.images.values())
    n_pri = int(align.get("n_priors") or 0)
    far = int(align.get("far_1m") or 0)
    out = {"images": len(ims), "n_priors": n_pri, "far_1m": far,
           "far_frac": round(far / n_pri, 4) if n_pri else None,
           "resid_median_m": round(float(align.get("resid_median_m", float("nan"))), 4)}
    if ims:
        C = np.array([im.center for im in ims])
        out["teleports"] = len(find_teleports([im.name for im in ims], C))
    else:
        out["teleports"] = 0
    if ref_poses:
        diffs = [rot_diff_deg(ref_poses[im.name][0], im.R.T) for im in ims if im.name in ref_poses]
        bad = sum(d > rot_tol_deg for d in diffs)
        out.update({"rot_checked": len(diffs), "rot_bad": int(bad),
                    "rot_frac": round(bad / len(diffs), 4) if diffs else None})
    return out


def judge(m: dict, far_frac: float, resid_m: float, teleports: int, rot_frac: float) -> list[str]:
    """접힘 이유 목록 (비면 접히지 않음)."""
    why = []
    if m.get("far_frac") is not None and m["far_frac"] > far_frac:
        why.append(f"제약에서 1 m 넘는 사진 {m['far_frac']:.0%} > {far_frac:.0%}")
    r = m.get("resid_median_m")
    if r is not None and not math.isnan(r) and r > resid_m:
        why.append(f"제약 맞춤 잔차 중앙 {r:.2f} m > {resid_m:g} m")
    if teleports > 0 and m.get("teleports", 0) >= teleports:
        why.append(f"순간이동 {m['teleports']}곳 >= {teleports}")
    if m.get("rot_frac") is not None and m["rot_frac"] > rot_frac:
        why.append(f"1차 기준 자세와 회전이 {ROT_TOL_DEG:g}° 넘게 다른 사진 {m['rot_frac']:.0%} > {rot_frac:.0%}")
    return why


def score(att: dict) -> tuple:
    """시도 고르기: 접히지 않은 것 > 맞춤 잔차 작은 것 > 등록 사진 많은 것. 맞춤 못 한 시도는 맨 뒤."""
    m = att.get("fold") or {}
    r = m.get("resid_median_m")
    r = float("inf") if r is None or (isinstance(r, float) and math.isnan(r)) else r
    return (0 if att.get("aligned") else 1, 1 if att.get("folded") else 0, r, -int(m.get("images", 0)))
