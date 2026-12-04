"""줄자 실측 길이로 최종 크기 맞추기 + 구간끼리 크기 일치 검사 (12-04 N5, docs/REVIEW_LINGBOT_FABLE.md 2-3).

scale.known_length (project.yaml, 선택. 없으면 merge 는 예전 그대로 = 카메라 높이 단서·도면 추정):
  - {kind: corridor_width, value_m: 2.41, section: corridor1 (선택), where: [x, y] (선택, 도면 좌표)}
      복도 폭 = where 를 사이에 둔 마주 보는 맞춘 벽 두 면 사이 거리 (where 가 없으면 그 구간 카메라 중심의 중앙값 자리).
  - {kind: ceiling_height, value_m: 2.65, section?, where?}
      천장 높이 = 맞춘 바닥 면과 천장 면 사이 거리 (where 를 덮는 것, 없으면 카메라 중앙 자리를 덮는 것).
  - {kind: door_height, value_m: 2.05, model_m: 1.93, building_factor: 1.0}
      재구성에서 자동으로 잴 방법이 없어 model_m (뷰어로 building.ply 에서 잰 길이) 이 있어야 씀.
  - {kind: points, value_m: 5.0, where: [[x1, y1, z1], [x2, y2, z2]], building_factor: 1.0}
      building.ply 에서 찍은 두 점 (2 또는 3 성분) 사이 거리.
  model_m·points 는 building.ply 좌표 = 그때의 scale.factor 가 곱해진 값 -> building_factor (그때 merged/layout.json
  scale.factor, 크기 보정을 안 했으면 1) 로 나눠 '보정 전' 길이로 바꿈. 없으면 지금 layout.json 값을 쓰고 기록 (경고).
  모든 kind 에 model_m 을 주면 자동 측정 대신 그 값.

크기: 항목마다 k_i = 보정 전 재구성 길이 / 실측 (도면 좌표 / 실제). k = exp(평균 log k_i), factor = 1/k.
줄자가 있으면 카메라 높이 단서·도면 추정보다 먼저 (scale.auto·도면 출처와 무관하게 적용). 남은 차이(residual) 를 항목마다 기록.

일치 검사 (줄자와 무관, 늘): 최종 배치에서 구간마다 천장 높이(바닥-천장 면)와 복도 폭(이름에 corr·복도 가 든 구간만)을 재
가장 큰 값 / 가장 작은 값 - 1 > tol (2%) 이면 경고 (구간끼리 축척이 다름 = 이음부·단서 문제).
면은 walls/planes.json 의 맞춘 면 (source fit·fit_scaled; 도면 치수에서 옮긴 infer 는 도면 크기라 안 씀) 에 구간 배치 행렬을 곱한 것.
"""
from __future__ import annotations

import math

import numpy as np

KINDS = ("corridor_width", "ceiling_height", "door_height", "points")
MEASURE_SOURCES = ("fit", "fit_scaled")
PARALLEL_COS = math.cos(math.radians(8.0))
MIN_GAP, MAX_GAP = 0.5, 12.0
CONSISTENCY_TOL = 0.02


def validate(entries, section_names) -> list[str]:
    """설정 검사 -> 오류 문장 목록 (비면 통과)."""
    errs = []
    if entries is None:
        return errs
    if not isinstance(entries, list):
        return [f"scale.known_length = {entries!r}: 목록이어야 함"]
    for i, e in enumerate(entries):
        w = f"scale.known_length[{i}]"
        if not isinstance(e, dict):
            errs.append(f"{w}: {{kind, value_m, ...}} 표여야 함")
            continue
        unknown = set(e) - {"kind", "value_m", "section", "where", "model_m", "building_factor", "note"}
        if unknown:
            errs.append(f"{w}: 모르는 항목 {sorted(unknown)}")
        if e.get("kind") not in KINDS:
            errs.append(f"{w}.kind = {e.get('kind')!r}: {list(KINDS)} 중 하나")
        v = e.get("value_m")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            errs.append(f"{w}.value_m = {v!r}: 0 보다 큰 수 (m)")
        for k in ("model_m", "building_factor"):
            x = e.get(k)
            if x is not None and (isinstance(x, bool) or not isinstance(x, (int, float)) or not x > 0):
                errs.append(f"{w}.{k} = {x!r}: 0 보다 큰 수")
        s = e.get("section")
        if s is not None and s not in section_names:
            errs.append(f"{w}.section = {s!r}: 모르는 구간")
        wh = e.get("where")
        if e.get("kind") == "points":
            if not (isinstance(wh, list) and len(wh) == 2 and all(_pt_ok(p) for p in wh)) and e.get("model_m") is None:
                errs.append(f"{w}: points 는 where: [[x1, y1(, z1)], [x2, y2(, z2)]] 또는 model_m")
        elif wh is not None and not (_pt_ok(wh) and len(wh) == 2):
            errs.append(f"{w}.where = {wh!r}: 도면 좌표 [x, y]")
        if e.get("kind") == "door_height" and e.get("model_m") is None:
            errs.append(f"{w}: door_height 는 재구성에서 자동으로 못 잼 -> model_m (뷰어로 building.ply 에서 잰 길이) 필요")
    return errs


def _pt_ok(p) -> bool:
    return (isinstance(p, (list, tuple)) and len(p) in (2, 3)
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p))


# ---------------- 면으로 재기 ----------------
def corridor_width(planes, xy, z: float | None = None) -> dict | None:
    """xy 를 사이에 둔 마주 보는 벽 두 면 (법선 반대 8도 안, 둘 다 xy 쪽이 방 안, 가로 범위가 xy 를 덮음) 중 가장 좁은 쌍.
    돌려줌 {"value", "ids"} 또는 None."""
    walls = [p for p in planes if p.kind == "wall"]
    if len(walls) < 2:
        return None
    zz = float(np.median([p.origin[2] + 0.5 * p.size[1] * p.V[2] for p in walls])) if z is None else float(z)
    P = np.array([xy[0], xy[1], zz], float)
    best = None
    for i, a in enumerate(walls):
        sa = float(a.signed_dist(P[None])[0])
        if sa <= 0 or not _covers_u(a, P):
            continue
        for b in walls[i + 1:]:
            if float(a.n @ b.n) > -PARALLEL_COS:
                continue
            sb = float(b.signed_dist(P[None])[0])
            if sb <= 0 or not _covers_u(b, P):
                continue
            gap = sa + sb
            if MIN_GAP <= gap <= MAX_GAP and (best is None or gap < best["value"]):
                best = {"value": gap, "ids": [a.id, b.id]}
    return best


def _covers_u(p, P, margin: float = 0.3) -> bool:
    u = float(p.uv((P - p.signed_dist(P[None])[0] * p.n)[None])[0, 0])
    return -margin <= u <= p.size[0] + margin


def ceiling_height(planes, xy) -> dict | None:
    """xy 를 덮는 바닥·천장 면 (법선 반대 8도 안) 사이 거리. 덮는 것이 없으면 가장 가까운 것끼리. {"value", "ids"} 또는 None."""
    fl = [p for p in planes if p.kind == "floor"]
    ce = [p for p in planes if p.kind == "ceiling"]
    if not fl or not ce:
        return None

    def pick(cands):
        best = None
        for p in cands:
            Q = np.array([xy[0], xy[1], float(p.origin[2])])
            Q = Q - p.signed_dist(Q[None])[0] * p.n
            inside = bool(p.contains_uv(p.uv(Q[None]), 0.0)[0])
            uv = p.uv(Q[None])[0]
            d = 0.0 if inside else float(np.hypot(max(0, -uv[0], uv[0] - p.size[0]), max(0, -uv[1], uv[1] - p.size[1])))
            if best is None or d < best[0]:
                best = (d, p)
        return best[1]
    f, c = pick(fl), pick(ce)
    if float(f.n @ c.n) > -PARALLEL_COS:
        return None
    Q = np.array([xy[0], xy[1], float(f.origin[2])])
    gap = float(f.signed_dist(Q[None])[0] + c.signed_dist(Q[None])[0])
    if not (MIN_GAP <= gap <= MAX_GAP):
        return None
    return {"value": gap, "ids": [f.id, c.id]}


def measure(entry: dict, sec_planes: dict, sec_ref: dict, current_factor: float) -> dict:
    """항목 하나를 '보정 전' 재구성 좌표로 잼. sec_planes {구간: [면 (보정 전 건물 좌표)]}, sec_ref {구간: (x, y) 카메라 중앙}.
    돌려줌 entry 사본 + {"model_m", "how", "k"} 또는 {"error"}."""
    out = {k: v for k, v in entry.items()}
    kind = entry["kind"]
    if entry.get("model_m") is not None or kind == "points":
        bf = entry.get("building_factor")
        if bf is None:
            bf = current_factor
            out["building_factor_used"] = round(float(bf), 6)
            out["warn"] = "building_factor 없음 -> 지금 layout.json scale.factor 를 씀 (그 building.ply 에서 쟀을 때만 맞음)"
        if entry.get("model_m") is not None:
            L = float(entry["model_m"])
            out["how"] = "model_m (뷰어)"
        else:
            a, b = (np.asarray(p, float) for p in entry["where"])
            n = min(len(a), len(b))
            L = float(np.linalg.norm(a[:n] - b[:n]))
            out["how"] = "두 점"
        out["model_m"] = round(L / float(bf), 5)
    else:
        secs = [entry["section"]] if entry.get("section") else list(sec_planes)
        vals = []
        for s in secs:
            pl = sec_planes.get(s) or []
            xy = entry.get("where") or sec_ref.get(s)
            if not pl or xy is None:
                continue
            r = corridor_width(pl, xy) if kind == "corridor_width" else ceiling_height(pl, xy)
            if r:
                vals.append((s, r))
        if not vals:
            out["error"] = ("맞춘 면에서 못 잼 (그 자리를 사이에 둔 맞춘 벽 쌍·바닥/천장 쌍이 없음, "
                            "walls/planes.json 확인 또는 model_m 으로)")
            return out
        if entry.get("where") is not None:
            s, r = min(vals, key=lambda x: x[1]["value"]) if kind == "corridor_width" else vals[0]
            out.update(model_m=round(r["value"], 5), how=f"{s}: {' / '.join(r['ids'])}")
        else:
            v = float(np.median([r["value"] for _, r in vals]))
            out.update(model_m=round(v, 5), how="; ".join(f"{s}: {r['value']:.3f} ({' / '.join(r['ids'])})"
                                                          for s, r in vals))
    out["k"] = round(out["model_m"] / float(entry["value_m"]), 6)
    return out


def combine(items: list[dict]) -> dict | None:
    """잰 항목들 -> {"k", "factor", "residuals", "max_resid_pct", "message"}. 쓸 항목이 없으면 None."""
    ok = [it for it in items if it.get("k")]
    if not ok:
        return None
    k = math.exp(float(np.mean([math.log(it["k"]) for it in ok])))
    f = 1.0 / k
    worst = 0.0
    for it in ok:
        pred = it["model_m"] * f
        it["after_m"] = round(pred, 4)
        it["resid_m"] = round(pred - it["value_m"], 4)
        it["resid_pct"] = round(100.0 * (pred / it["value_m"] - 1), 2)
        worst = max(worst, abs(it["resid_pct"]))
    msg = (f"줄자 실측 {len(ok)}개로 크기 맞춤: x{f:.4f}"
           + (f" (항목끼리 남은 차이 최대 {worst:.1f}%)" if len(ok) > 1 else ""))
    return {"k": round(k, 6), "factor": round(f, 6), "used": len(ok), "max_resid_pct": round(worst, 2), "message": msg}


# ---------------- 구간끼리 일치 검사 ----------------
def is_corridor(name: str) -> bool:
    n = name.lower()
    return "corr" in n or "복도" in name or n.startswith("hall")


def consistency(sec_planes: dict, sec_ref: dict, tol: float = CONSISTENCY_TOL) -> dict:
    """최종 배치 면으로 구간마다 천장 높이·복도 폭 -> {"ceiling_height": {구간: m}, "corridor_width": {구간: m},
    "spread_pct": {..}, "warn": 문장 또는 None}. 두 구간 이상에서 잰 것만 비교."""
    ch, cw = {}, {}
    for s, pl in sec_planes.items():
        xy = sec_ref.get(s)
        if not pl or xy is None:
            continue
        r = ceiling_height(pl, xy)
        if r:
            ch[s] = round(r["value"], 4)
        if is_corridor(s):
            r = corridor_width(pl, xy)
            if r:
                cw[s] = round(r["value"], 4)
    out = {"ceiling_height": ch, "corridor_width": cw, "spread_pct": {}, "tol_pct": round(100 * tol, 2), "warn": None}
    warns = []
    for name, label, d in (("ceiling_height", "천장 높이", ch), ("corridor_width", "복도 폭", cw)):
        if len(d) < 2:
            continue
        sp = max(d.values()) / min(d.values()) - 1
        out["spread_pct"][name] = round(100 * sp, 2)
        if sp > tol:
            warns.append(f"구간끼리 {label}가 {100 * sp:.1f}% 다름 ("
                         + ", ".join(f"{s} {v:.2f} m" for s, v in d.items())
                         + f"; 기준 {100 * tol:.0f}%): 구간마다 크기가 다를 수 있음 (이음부 맞춤·크기 단서 확인)")
    if warns:
        out["warn"] = " / ".join(warns)
    elif out["spread_pct"]:
        out["message"] = "구간끼리 " + ", ".join(
            f"{'천장 높이' if k == 'ceiling_height' else '복도 폭'} 차이 {v:.1f}%" for k, v in out["spread_pct"].items())
    return out
