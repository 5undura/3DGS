"""도면 축척 자동 추정 (실제 길이를 모를 때) + plan.json source.scale 기록 읽기.

사용자는 실제 치수를 모른다는 전제. 사진 도면에서 찾은 문·복도 폭을 흔한 크기에 맞춰 px/m 를 거칠게 추정하고,
정밀한 축척은 영상(카메라 높이, colmap/scale_cue.py)으로 나중에 고친다 (merge). 실측(두 점·실제 크기)은 선택.

추정 (보정 이미지 px, 도면 종이에서):
  문: plan_segment.find_doors 의 '반 밝기 폭'(door_widths_soft: 흐린 사진에서 벽 번짐을 덜 먹음). 중앙값의 1.5 배 넘는 것은
      양문으로 보고 /2. 기준 DOOR_M = 0.7 m (한국 실내문 900~1000 mm 인데 찾은 틈은 문 호·문짝 선에 먹혀 합성 1.0 m 문이
      0.6~0.8 m 로 나옴 = 합성 그림 방식에 맞춘 값. 실제 대피도는 문을 크게·작게 그리기도 함 -> 모델 불확실 DOOR_SIGMA 30%)
  복도: 복도 박스 중 긴 변/짧은 변 >= 3 인 것의 짧은 변. 기준 CORRIDOR_M = 2.2 m, 불확실 60% (넓은 홀 복도는 틀림: 합성 hall 에서 +40~100%)
  둘을 log 공간 역분산 가중. ppm 이 처음 짐작과 다르면 그 값으로 다시 분할 (문 틈 닫기·최소 넓이가 ppm 에 묶여 있어서),
  최대 MAX_ITERS 번. 처음 짐작은 그림 가로 = GUESS_SPAN_M.

plan.json source.scale (CONTRACT 4절):
  {"source": "estimated" | "measured" | "default", "basis": "doors" | "corridors+doors" | ... , "px_per_m": 추정값,
   "rel_sigma": 0.25, "range": [lo, hi] (실제/추정 배율 ±2σ), "n_doors": k, "n_corridors": k}
  없으면(예전 도면, 박스·DXF·SVG) 실측으로 봄 = 예전 그대로 (영상 축척 보정 안 함).
"""
from __future__ import annotations

import math

import numpy as np

DOOR_M = 0.7                 # 찾은 '문 틈'(반 밝기 폭) 기준. 문 호·문짝 선이 틈 끝을 먹어 합성 1.0 m 문 -> 0.6~0.8 m
DOOR_SIGMA = 0.30
CORRIDOR_M = 2.2             # 복도 안쪽 폭 기준
CORRIDOR_SIGMA = 0.60          # 넓은 홀 복도(5 m)가 흔해서 약하게: 문이 거의 없을 때만 의미
DEFAULT_SIGMA = 0.5          # 아무것도 못 찾으면 (그림 가로 짐작)
MIN_SIGMA = 0.4              # 추정 불확실 아래 한계: 실제 학생회관 대피도는 문을 크게 그려 거리 글자(20m·25m 화살표)보다
                             # 대략 1.7~2.1 배 작게 나옴 (합성 그림 ±10~30% 보다 훨씬 나쁨) -> 영상 단서가 거의 다 정하게
GUESS_SPAN_M = 60.0          # 처음 짐작: 그림 가로가 이만큼 (대피도 한 층)
MAX_ITERS = 4
CONVERGE = 0.06              # ppm 이 이 비율 안으로 바뀌면 멈춤
MIN_SEG_PPM = 18.0           # 이보다 거친 그림은 키워서 분할 (가는 선 끊김)
EST_MAX_PX = 1400            # 추정은 긴 변을 이만큼으로 줄여서 (속도)


def door_widths_px(doors) -> np.ndarray:
    return np.array([float(d[2]) for d in doors], float)


def from_doors(widths_px) -> dict | None:
    w = np.asarray(widths_px, float)
    w = w[w > 0]
    if len(w) == 0:
        return None
    base = float(np.median(w))
    single = np.where(w > 1.5 * base, w / 2.0, w)       # 양문
    med = float(np.median(single))
    spread = 1.4826 * float(np.median(np.abs(single - med))) / med if len(single) > 2 else 0.25
    rs = math.sqrt(DOOR_SIGMA ** 2 + (spread ** 2) / max(len(single), 1))
    return {"ppm": med / DOOR_M, "rel_sigma": rs, "n": int(len(w))}


def corridor_widths_px(items) -> np.ndarray:
    out = []
    for it in items:
        if getattr(it, "kind", None) != "corridor":
            continue
        for c0, r0, c1, r1 in it.boxes:
            a, b = c1 - c0, r1 - r0
            if max(a, b) >= 3 * min(a, b):
                out.append(float(min(a, b)))
    return np.array(out, float)


def from_corridors(widths_px) -> dict | None:
    w = np.asarray(widths_px, float)
    if len(w) == 0:
        return None
    return {"ppm": float(np.median(w)) / CORRIDOR_M, "rel_sigma": CORRIDOR_SIGMA, "n": int(len(w))}


def combine(cues: dict[str, dict | None]) -> dict | None:
    """log 공간 역분산 가중. 돌려줌 {ppm, rel_sigma, basis, range, n_doors, n_corridors}."""
    ok = {k: v for k, v in cues.items() if v}
    if not ok:
        return None
    wsum = sum(1 / v["rel_sigma"] ** 2 for v in ok.values())
    lg = sum(math.log(v["ppm"]) / v["rel_sigma"] ** 2 for v in ok.values()) / wsum
    rs = 1 / math.sqrt(wsum)
    ppm = math.exp(lg)
    return {"ppm": ppm, "rel_sigma": rs, "basis": "+".join(sorted(ok)),
            "range": [ppm * math.exp(-2 * rs), ppm * math.exp(2 * rs)],
            "n_doors": (ok.get("doors") or {}).get("n", 0), "n_corridors": (ok.get("corridors") or {}).get("n", 0)}


def estimate_from_segment(seg: dict) -> dict | None:
    w = seg.get("door_widths_soft")
    w = np.asarray(w, float) if w is not None and len(w) == len(seg["doors"]) else door_widths_px(seg["doors"])
    return combine({"doors": from_doors(w),
                    "corridors": from_corridors(corridor_widths_px(seg["items"]))})


def estimate_ppm(img: np.ndarray, seg_opts=None, ppm0: float | None = None) -> tuple[float, dict]:
    """그림(위에서 본 것) -> (ppm, 기록). 기록 = combine 결과 + iters. 못 찾으면 source "default".
    그림은 긴 변 EST_MAX_PX 로 줄이거나(속도) 2 배까지 키워서 추정, 돌려주는 ppm 은 원래 그림 기준."""
    import cv2
    from . import plan_segment as ps
    f = min(2.0, EST_MAX_PX / max(img.shape[:2]))        # 작은 그림은 2 배까지 키움 (가는 선이 1px 이면 끊김)
    small = img if abs(f - 1) < 0.05 else cv2.resize(img, None, fx=f, fy=f,
                                                      interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    W = img.shape[1]
    ppm = float(ppm0 or W / GUESS_SPAN_M) * f
    hist, outs = [], []
    est = None
    for _ in range(MAX_ITERS):
        seg = ps.segment(small, ppm, seg_opts)
        e = estimate_from_segment(seg)
        hist.append({"ppm_in": round(ppm / f, 3), "ppm_out": round(e["ppm"] / f, 3) if e else None,
                     "n_doors": len(seg["doors"]), "n_items": len(seg["items"])})
        if e is None:
            break
        est = e
        outs.append(e["ppm"])
        if abs(math.log(e["ppm"] / ppm)) < CONVERGE:
            ppm = e["ppm"]
            break
        # 두 번째부터는 앞뒤 결과의 기하 평균으로 (진동 막기)
        ppm = e["ppm"] if len(outs) < 2 else math.sqrt(outs[-1] * outs[-2])
    ppm /= f
    if est is None:
        ppm = float(ppm0 or W / GUESS_SPAN_M)
        rec = {"source": "default", "basis": "image_width", "px_per_m": ppm, "rel_sigma": DEFAULT_SIGMA,
               "range": [math.exp(-2 * DEFAULT_SIGMA), math.exp(2 * DEFAULT_SIGMA)],
               "n_doors": 0, "n_corridors": 0}
    else:
        rs = max(est["rel_sigma"], MIN_SIGMA)
        rec = {"source": "estimated", "basis": est["basis"], "px_per_m": ppm, "rel_sigma": rs,
               "range": [math.exp(-2 * rs), math.exp(2 * rs)],
               "n_doors": est["n_doors"], "n_corridors": est["n_corridors"]}
    rec["iters"] = hist
    return ppm, rec


def round_rec(rec: dict) -> dict:
    out = {}
    for k, v in rec.items():
        if isinstance(v, float):
            out[k] = round(v, 4)
        elif isinstance(v, list) and v and isinstance(v[0], float):
            out[k] = [round(x, 4) for x in v]
        else:
            out[k] = v
    return out


# ---------------- plan.json 기록 읽기 ----------------
def plan_scale_info(source: dict | None) -> dict:
    """plan.source -> {"source": "measured"|"estimated"|"default", "rel_sigma"}. 기록 없으면 measured (예전 그대로)."""
    sc = (source or {}).get("scale") or {}
    s = sc.get("source", "measured")
    if s not in ("measured", "estimated", "default"):
        s = "measured"
    rs = sc.get("rel_sigma")
    if not isinstance(rs, (int, float)) or rs <= 0:
        rs = {"measured": 0.02, "estimated": DOOR_SIGMA, "default": DEFAULT_SIGMA}[s]
    return {"source": s, "rel_sigma": float(rs), "basis": sc.get("basis")}


def is_estimated(source: dict | None) -> bool:
    return plan_scale_info(source)["source"] != "measured"


def human_message(rec: dict) -> str:
    """GUI 기본 화면용 쉬운 말 (축척·px 같은 말 없이)."""
    if rec.get("source") == "measured":
        return "넣어 주신 길이로 크기를 맞췄습니다."
    if rec.get("source") == "default":
        return "크기는 영상으로 자동으로 맞춥니다. (그림에서 문을 못 찾아 대충 잡아 둠)"
    return "크기는 자동으로 맞춥니다. (그림의 문 크기로 대충 잡고, 영상으로 다시 맞춤)"
