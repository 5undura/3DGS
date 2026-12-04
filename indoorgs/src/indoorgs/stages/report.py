"""7. 보고서 (담당 D, 프로젝트 범위). 모든 json -> report.html (항상 다시 만듦)

- 구간별 표: 프레임 수, 등록/제외 장수, PSNR, 반투명 비율(0.8 이상이면 VR 비침 경고), 학습기
- 공간이 있으면 방 다각형 위에 priors 위치, 제외 사진은 빨간색 (인라인 SVG)
- 자체 완결 HTML (외부 리소스 없음). 없는 파일은 "아직 없음"
- 사진 수 (12-03): 구간별 추출 -> 정합됨 -> 앞뒤 프레임으로 되살림 (register.json recover) -> 진단이 뺀 것 (이유별)
  -> 학습에 쓴 사진, 평가로 뺀 사진 (최신 학습 eval_split). 동선에서 멀어 경고만 한 사진, 접힘 판정 구간, 재방문 검사 결과.
  PSNR 칸은 평가 나누기를 끈 최종 학습이면 "없음 (사진 전부 학습)"
"""
from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path

from .. import schemas
from .base import Stage, StageContext, StageResult

TRANSLUCENT_WARN = 0.8
NONE = '<span class="none">아직 없음</span>'


def _read(path: Path) -> dict | None:
    try:
        return schemas.read_json(path)
    except (OSError, json.JSONDecodeError):
        return None


def _e(v) -> str:
    return html.escape(str(v))


def _num(v, fmt="{:,}") -> str:
    if v is None:
        return NONE
    try:
        return fmt.format(v)
    except (ValueError, TypeError):
        return _e(v)


def _run_key(d: Path):
    """brush_default, brush_default_2, ..._10 순서 (글자순이면 _10 이 _2 앞)"""
    head, _, tail = d.name.rpartition("_")
    return (head, int(tail)) if head and tail.isdigit() else (d.name, 1)


def _train_runs(sp, train_cfg=None) -> list[dict]:
    """학습 폴더 목록. latest = fill·merge 가 쓰는 최신 폴더 (설정된 학습기·프리셋)."""
    latest = sp.latest_train_run(train_cfg.trainer, train_cfg.preset) if train_cfg else None
    runs = []
    if sp.train.is_dir():
        for d in sorted(sp.train.iterdir(), key=_run_key):
            if not d.is_dir() or "_failed_" in d.name:
                continue
            ev, stt = _read(d / "eval.json"), _read(d / "stats.json")
            if ev is None and stt is None and not (d / "splat.ply").exists():
                continue
            runs.append({"name": d.name, "trainer": d.name.split("_")[0], "eval": ev, "stats": stt,
                         "ply": (d / "splat.ply").exists(), "latest": d == latest,
                         "walls": _read(d / "walls.json"), "clean": _read(d / "clean.json"),
                         "finetune": _read(d / "finetune" / "finetune.json"),
                         "finetune_eval": _read(d / "finetune" / "eval.json"),
                         "finetune_stats": _read(d / "finetune" / "stats.json")})
    return runs


def collect(project) -> dict:
    """report 에 쓰는 값을 모음 (테스트·GUI 에서도 씀)."""
    secs = []
    for sec, sp in project.sections():
        done = _read(sp.frames_done)
        diag = _read(sp.diagnose)
        pri = _read(sp.priors)
        path = _read(sp.path_json)
        secs.append({"name": sec.name, "video": sec.video, "frames": done, "diagnose": diag,
                     "priors": pri, "path": path, "runs": _train_runs(sp, project.cfg.train),
                     "planes": _read(sp.planes_json), "register": _read(sp.colmap / "register.json")})
    plan = None
    if project.has_space:
        try:
            plan = schemas.load_plan(project.plan_json)
        except (schemas.SchemaError, OSError, json.JSONDecodeError, KeyError) as e:
            plan = e
    return {"sections": secs, "plan": plan, "layout": _read(project.layout_json),
            "building": project.building_ply.exists()}


# ---------------- SVG ----------------
PALETTE = ["#2563eb", "#0891b2", "#7c3aed", "#059669", "#d97706", "#db2777"]


def _svg(plan, secs) -> str:
    pts = [p for r in plan.rooms for p in r.floor]
    for s in secs:
        for f in (s["priors"] or {}).get("frames", []):
            pts.append(tuple(f["xyz"][:2]))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1
    k = min(720 / max(x1 - x0, 1e-6), 520 / max(y1 - y0, 1e-6))    # 최대 720 x 520 px
    W, H = max(160, int((x1 - x0) * k)), max(160, int((y1 - y0) * k))

    def X(x): return f"{(x - x0) * k:.1f}"
    def Y(y): return f"{(y1 - y) * k:.1f}"     # 도면 y 위쪽 -> SVG y 아래쪽

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" class="map">']
    for r in plan.rooms:
        d = " ".join(f"{X(x)},{Y(y)}" for x, y in r.floor)
        out.append(f'<polygon points="{d}" fill="#f4f4f5" stroke="#52525b" stroke-width="1.5"/>')
        cx = sum(p[0] for p in r.floor) / len(r.floor)
        cy = sum(p[1] for p in r.floor) / len(r.floor)
        out.append(f'<text x="{X(cx)}" y="{Y(cy)}" class="lbl">{_e(r.name or r.id)}</text>')
    for dr in plan.doors:
        out.append(f'<circle cx="{X(dr.center[0])}" cy="{Y(dr.center[1])}" r="{max(2, dr.width * k / 2):.1f}" '
                   f'fill="none" stroke="#a1a1aa" stroke-dasharray="3 2"/>')
    for i, s in enumerate(secs):
        color = PALETTE[i % len(PALETTE)]
        stroke = (s["path"] or {}).get("stroke")
        if stroke:
            d = " ".join(f"{X(x)},{Y(y)}" for x, y in stroke)
            out.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-opacity=".35" '
                       f'stroke-width="2" stroke-dasharray="6 4"/>')
        frames = (s["priors"] or {}).get("frames", [])
        excluded = set((s["diagnose"] or {}).get("excluded", []))
        for f in frames:
            bad = f.get("image") in excluded
            out.append(f'<circle cx="{X(f["xyz"][0])}" cy="{Y(f["xyz"][1])}" r="{3 if bad else 1.6}" '
                       f'fill="{"#dc2626" if bad else color}"><title>{_e(f.get("image"))} t={f.get("t")}</title></circle>')
    # 축척 1m
    out.append(f'<line x1="10" y1="{H - 12}" x2="{10 + k:.1f}" y2="{H - 12}" stroke="#18181b" stroke-width="2"/>'
               f'<text x="10" y="{H - 18}" class="lbl" text-anchor="start">1 m</text>')
    out.append("</svg>")
    legend = " ".join(f'<span class="dot" style="background:{PALETTE[i % len(PALETTE)]}"></span>{_e(s["name"])}'
                      for i, s in enumerate(secs) if s["priors"])
    legend += ' <span class="dot" style="background:#dc2626"></span>제외된 사진'
    return "\n".join(out) + f'<p class="legend">{legend}</p>'


# ---------------- HTML ----------------
CSS = """
body{font:14px/1.5 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif;color:#18181b;background:#fff;margin:0;padding:32px;max-width:960px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:32px 0 8px}
.sub{color:#71717a;font-size:12px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #e4e4e7;font-variant-numeric:tabular-nums}
th{font-weight:600;color:#52525b;font-size:12px}
.none{color:#a1a1aa}.warn{color:#dc2626;font-weight:600}
.lbl{font-size:11px;fill:#52525b;text-anchor:middle}
.map{border:1px solid #e4e4e7;max-width:100%;height:auto}
.legend{font-size:12px;color:#52525b}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 4px 0 10px}
"""


def _novel_cell(nv: dict | None, ft: dict | None = None) -> str:
    """새 시점 비침 칸: '벽 a% / 바닥 b% (0.9: c% / d%)', 재학습 값이 있으면 → 로."""
    def one(d):
        if not d:
            return None
        f = lambda v: "-" if v is None else f"{v:.1f}%"  # noqa: E731
        txt = f"{f(d.get('walls_pct'))} / {f(d.get('floor_pct'))}"
        if d.get("walls_pct_strict") is not None or d.get("floor_pct_strict") is not None:
            txt += f' <span class="sub">({f(d.get("walls_pct_strict"))} / {f(d.get("floor_pct_strict"))})</span>'
        return txt
    a, b = one(nv), one(ft)
    if a is None:
        return "-" if b is None else f"- → {b} (재학습)"
    return a + (f" → {b} (재학습)" if b else "")


def _vr_cell(vr: dict | None, ft: dict | None = None) -> str:
    """VR 시점 비침 칸 (12-04 N1): '벽 a% / 바닥 b% (0.9: c% / d%)', 최악 벽 면, 재학습 값이 있으면 → 로."""
    def one(d):
        if not d:
            return None
        f = lambda v: "-" if v is None else f"{v:.1f}%"  # noqa: E731
        txt = f"{f(d.get('walls_pct_5'))} / {f(d.get('floor_pct_5'))}"
        txt += f' <span class="sub">({f(d.get("walls_pct_9"))} / {f(d.get("floor_pct_9"))}'
        w = (d.get("worst") or {}).get("wall")
        if w and w.get("pct_9") is not None:
            txt += f", 최악 벽 {_e(w['id'])} {w['pct_9']:.0f}%"
        return txt + ")</span>"
    a, b = one(vr), one(ft)
    if a is None:
        return "-" if b is None else f"- → {b} (재학습)"
    return a + (f" → {b} (재학습)" if b else "")


def build_html(project) -> str:
    data = collect(project)
    secs = data["sections"]
    rows = []
    for s in secs:
        fr, dg = s["frames"], s["diagnose"]
        base = [f"<td>{_e(s['name'])}</td>",
                f"<td>{_num(fr.get('count')) if fr else NONE}</td>",
                f"<td>{_num(dg.get('registered')) if dg else NONE}</td>",
                f"<td>{_num(len(dg.get('excluded', []))) if dg else NONE}</td>"]
        runs = s["runs"] or [None]
        for r in runs:
            if r is None:
                tail = [f"<td>{NONE}</td>"] * 7
            else:
                ev, st = r["eval"] or {}, r["stats"] or {}
                tr = st.get("translucent_ratio")
                if tr is None:
                    trs = NONE
                elif tr >= TRANSLUCENT_WARN:
                    trs = f'<span class="warn">{tr:.1%} · VR에서 비칠 수 있음</span>'
                else:
                    trs = f"{tr:.1%}"
                mark = " (최신·합치기에 씀)" if r.get("latest") and len(s["runs"]) > 1 else ""
                see = (st.get("wall_seethrough") or {}).get("walls_pct")
                fts = (r.get("finetune_stats") or {}).get("wall_seethrough") or {}
                sees = ("-" if see is None else f"{see:.1f}%") + (
                    f" → {fts['walls_pct']:.1f}% (재학습)" if fts.get("walls_pct") is not None else "")
                nvs = _novel_cell((st.get("wall_seethrough") or {}).get("novel"), fts.get("novel"))
                vrs = _vr_cell((st.get("wall_seethrough") or {}).get("vr"), fts.get("vr"))
                if ev.get("psnr") is None and ev.get("eval_split") is False:
                    psnr = '<span class="none">없음 (사진 전부 학습)</span>'
                else:
                    psnr = _num(ev.get("psnr"), "{:.2f}")
                tail = [f"<td>{_e(r['name'])}{mark}</td>",
                        f"<td>{psnr}</td>",
                        f"<td>{_num(st.get('count'))}</td>", f"<td>{trs}</td>", f"<td>{sees}</td>", f"<td>{nvs}</td>",
                        f"<td>{vrs}</td>"]
            rows.append("<tr>" + "".join(base + tail) + "</tr>")
    table = ("<table><tr><th>구간</th><th>프레임</th><th>등록</th><th>제외</th><th>학습기_프리셋</th>"
             "<th>PSNR</th><th>스플랫 수</th><th>반투명 비율</th><th>벽 비침 (학습 시점)</th>"
             "<th>새 시점 비침 (벽 / 바닥)</th><th>VR 시점 비침 (벽 / 바닥)</th></tr>" + "".join(rows) + "</table>")

    plan = data["plan"]
    if plan is None:
        space = f"<p>{NONE} (floorplan/plan.json 없음)</p>"
    elif isinstance(plan, Exception):
        space = f'<p class="warn">plan.json 오류: {_e(plan)}</p>'
    else:
        space = _svg(plan, secs)
        if not any(s["priors"] for s in secs):
            space += f"<p>카메라 위치: {NONE} (colmap/priors.json)</p>"

    lay = data["layout"]
    lay_secs = (lay or {}).get("sections")
    lay_txt = (NONE if lay is None else
               f"구간 {len(lay_secs)}개" if isinstance(lay_secs, (list, dict)) else "있음")
    merged = f"building.ply: {'있음' if data['building'] else NONE} · layout.json: {lay_txt}"
    lsc = (lay or {}).get("scale") if isinstance(lay, dict) else None
    if isinstance(lsc, dict):      # 실제 크기 (merge.scale_correction): 쉬운 말 한 줄
        if lsc.get("applied"):
            merged += f" · 크기: {_e(lsc.get('message', ''))}"
        elif lsc.get("warn"):
            merged += f" · 크기 참고: {_e(lsc['warn'])}"
        elif lsc.get("reason"):
            merged += f" · 크기: {_e(lsc['reason'])}"
        if lsc.get("known_warn"):
            merged += f' · <span class="warn">{_e(lsc["known_warn"])}</span>'
        con = lsc.get("consistency") or {}
        if con.get("warn"):        # 12-04 N5: 구간끼리 천장 높이·복도 폭
            merged += f' · <span class="warn">{_e(con["warn"])}</span>'
        elif con.get("message"):
            merged += f" · {_e(con['message'])}"

    diag_notes = []
    for s in secs:
        dg = s["diagnose"]
        if dg:
            diag_notes.append(f"<li>{_e(s['name'])}: 재투영 오차 {_num(dg.get('reproj_error_px'), '{:.2f}')} px, "
                              f"순간이동 {len(dg.get('teleports', []))}, 공간 밖 {len(dg.get('outside_space', []))}, "
                              f"동선에서 멂 {len(dg.get('far_from_prior', []))}"
                              + (f", 회전 튐 {len((dg.get('rotation_jumps') or {}).get('spikes', [])) + len((dg.get('rotation_jumps') or {}).get('jumps', []))}"
                                 f", 관측 부족 {len(dg.get('low_observations') or [])}"
                                 f", 재투영 오차 큼 {len(dg.get('high_reproj_error') or [])}"
                                 if "rotation_jumps" in dg else "")
                              + f" → 뺀 사진 {len(dg.get('excluded', []))}"
                              + "".join(f'<br><span class="warn">경고</span>: {_e(w)}' for w in dg.get("warnings") or []
                                        if "동선 시간" not in str(w))
                              + (f" (문턱 {_num((dg.get('far_from_prior_threshold') or {}).get('m'), '{:.2f}')} m)"
                                 if dg.get("far_from_prior_threshold") else "")
                              + (f", <b>{_e(dg['failed'])}</b>" if dg.get("failed") else "")
                              + (f'<br><span class="warn">동선 시간 경고</span>: {_e(dg["route_timing"].get("message"))}'
                                 + (" (다시 나눈 동선으로 다시 정합함)" if dg["route_timing"].get("retimed") else "")
                                 if (dg.get("route_timing") or {}).get("warn") else "") + "</li>")
    diag = "<ul>" + "".join(diag_notes) + "</ul>" if diag_notes else f"<p>{NONE}</p>"
    photos = _photos_html(secs)

    wall_notes = []
    for s in secs:
        pj = s.get("planes")
        if pj:
            fit = pj.get("fit", [])
            nf = sum(1 for i in fit if i.get("source") in ("fit", "fit_scaled"))
            big = [i for i in fit if i.get("source") == "fit" and abs(i.get("shift_m") or 0) >= 0.05]
            txt = (f"{_e(s['name'])}: 면 {len(fit)}개 중 {nf}개를 정합 점으로 다시 맞춤"
                   + (f", 도면과 5cm 넘게 다른 면 " + ", ".join(f"{_e(i['id'])} {i['shift_m'] * 100:+.0f}cm" for i in big)
                      if big else "")
                   + (f", 초기 점 {_num((pj.get('seed') or {}).get('n_added'))}개" if pj.get("seed") else "")
                   + (f", <b>축척 경고</b>: {_e((pj.get('scale_check') or {}).get('message'))}"
                      if (pj.get("scale_check") or {}).get("warn") else "")
                   + (f"<br>{_e((pj.get('plan_align') or {}).get('message'))}"
                      + (" → merge 에서 씀" if (pj.get("plan_align") or {}).get("apply")
                         and (pj.get("plan_align") or {}).get("enabled", True) else " (merge 에서 안 씀)")
                      if pj.get("plan_align") else ""))
            wall_notes.append(f"<li>{txt}</li>")
        for r in s["runs"]:
            w = r.get("walls")
            if w:
                fb, fa = w.get("flatness_before") or {}, w.get("flatness_after") or {}
                wall_notes.append(
                    f"<li>{_e(s['name'])} / {_e(r['name'])}: 벽 평탄도(두께 포함 RMS) "
                    f"{_num((fb.get('thick_m') or 0) * 100, '{:.1f}')} → {_num((fa.get('thick_m') or 0) * 100, '{:.1f}')} cm, "
                    f"붙임 {_num(w.get('n_moved'))}, 부유물 지움 {_num(w.get('n_removed'))}</li>")
    walls_html = "<ul>" + "".join(wall_notes) + "</ul>" if wall_notes else f"<p>{NONE} (도면 좌표 정합일 때만)</p>"

    from .snap import clean_summary
    clean_notes = []
    for s in secs:
        for r in s["runs"]:
            c = r.get("clean")
            if c:
                where = "도면 좌표, 면 보호" if c.get("plan_coords") else "도면 좌표 아님, 일반 정리"
                clean_notes.append(f"<li>{_e(s['name'])} / {_e(r['name'])} ({_e(c.get('input'))} → splat_clean.ply, "
                                   f"{where}): {_e(clean_summary(c))}</li>")
    clean_html = ("<ul>" + "".join(clean_notes) + "</ul>" if clean_notes else f"<p>{NONE}</p>")

    ft_notes = []
    for s in secs:
        for r in s["runs"]:
            f = r.get("finetune")
            if f:
                fe, fs = r.get("finetune_eval") or {}, r.get("finetune_stats") or {}
                tr = fs.get("translucent_ratio")
                ft_notes.append(
                    f"<li>{_e(s['name'])} / {_e(r['name'])}: {_e(f.get('input'))} → finetune/splat_ft.ply, "
                    f"반복 {_num(f.get('start_iter'))} → {_num(f.get('end_iter'))}, 스플랫 {_num(f.get('count_before'))} → "
                    f"{_num(fs.get('count'))}, 반투명 {_num((f.get('translucent_before') or 0) * 100, '{:.1f}')} → "
                    f"{_num(tr * 100 if tr is not None else None, '{:.1f}')}%, PSNR {_num(f.get('psnr_train'), '{:.2f}')} (학습) → "
                    f"{_num(fe.get('psnr'), '{:.2f}')}</li>")
    ft_html = ("<ul>" + "".join(ft_notes) + "</ul>" if ft_notes else f"<p>{NONE}</p>")

    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>IndoorGS 보고서 · {_e(project.root.name)}</title>
<style>{CSS}</style></head><body>
<h1>IndoorGS 보고서</h1><div class="sub">{_e(project.root)} · {now}</div>
<h2>구간</h2>{table}
<p class="sub">반투명 비율 = 불투명도 0.5 미만 스플랫 비율 (개수일 뿐 비침을 재지는 않음). {TRANSLUCENT_WARN:.0%} 이상이면 VR 에서 벽이 비칠 수 있음.
벽 비침 (학습 시점) = 학습 카메라가 보는 맞춘 벽 칸 중 덮임 0.5 미만 넓이 비율 (광선 확인, 도면 좌표 구간만). 학습 시점에서는 겹친 반투명 스플랫이
불투명해 보여 낮게 나옴. 새 시점 비침 = 학습 카메라를 옆 ±0.5 m·위아래 ±0.3 m·좌우 ±30도·아래로 돌린 시점(VR 처럼 동선 밖)에서 본 맞춘 벽 / 바닥 넓이 중
덮임 0.5 미만 비율, 괄호 = 덮임 0.9 미만 (뒤가 10% 넘게 비침). 낮을수록 좋음.
VR 시점 비침 = 걸어 다닌 길 둘레 눈높이 1.6·1.2 m 에서 벽을 정면으로, 바닥을 아래로 본 광선 중 면 ±5 cm 안 스플랫만으로 덮임 0.5 미만 비율
(괄호 = 0.9 미만, 가장 비치는 벽 면). 면 뒤 안개·바닥 아래 거울상은 '막힘'으로 안 셈 (VR 에서는 깊이가 틀려 비쳐 보임).
새 시점 비침보다 높게 나오는 것이 정상.</p>
<h2>사진 수 (학습에 몇 장 들어갔나)</h2>{photos}
<h2>정합 검사</h2>{diag}
<h2>벽 평탄화</h2>{walls_html}
<h2>학습 후 정리</h2>{clean_html}
<p class="sub">지운 스플랫은 학습 폴더의 removed_clean.ply 로 열어 확인. 바늘 쪼개기로 스플랫 수가 늘어남.</p>
<h2>후처리 뒤 재학습</h2>{ft_html}
<p class="sub">merge 는 설정·입력이 지금과 같은 splat_ft.ply 만 씀 (입력이 바뀌면 다시 재학습).</p>
<h2>공간과 카메라 위치</h2>{space}
<h2>합치기</h2><p>{merged}</p>
</body></html>
"""


EXCL_LABEL = {"teleports": "순간이동", "rotation_jumps": "회전 튐", "low_observations": "3D 점 관측 부족",
              "high_reproj_error": "재투영 오차 큼", "outside_space": "방 밖", "far_from_prior": "동선에서 멂"}


def photo_counts(s: dict) -> dict:
    """구간 하나의 사진 수 흐름 (보고서·GUI 용). 모르는 값은 None."""
    fr, dg, rg = s.get("frames") or {}, s.get("diagnose") or {}, s.get("register") or {}
    rv = rg.get("recover") or {}
    latest = next((r for r in s.get("runs") or [] if r.get("latest")), None) or ((s.get("runs") or [None])[-1])
    ev = (latest or {}).get("eval") or {}
    reg = dg.get("registered")
    exc = len(dg.get("excluded") or []) if dg else None
    used = reg - exc if reg is not None and exc is not None else None
    es = ev.get("eval_split") if ev else None
    if es is None and ev.get("n_eval"):
        es = True
    n_eval = ev.get("n_eval") if es else 0
    if es and not n_eval and used:
        n_eval = -(-used // int(ev.get("eval_every") or 8))       # LichtFeld 는 장수를 안 냄 -> 8장마다 1장
    return {"frames": fr.get("count") if fr else (dg.get("total") if dg else None), "registered": reg,
            "before_recover": rv.get("registered_before"), "recovered": rv.get("recovered") if rv.get("applied") else 0,
            "recovered_unregistered": rv.get("recovered_unregistered"), "recovered_bad": rv.get("recovered_bad"),
            "removed_bad": rv.get("removed_bad"), "not_recovered": rv.get("rejected") or {},
            "recover_skipped": rv.get("skipped") or rv.get("failed") or rv.get("rejected_all"),
            "excluded": exc, "excluded_by": dg.get("excluded_by") or {}, "position_warnings": dg.get("position_warnings"),
            "used": used, "eval_split": es, "eval": n_eval, "train": (used - n_eval) if used is not None and n_eval is not None
            else None, "run": (latest or {}).get("name")}


def _photos_html(secs: list[dict]) -> str:
    from ..colmap import fold
    from ..colmap.recover import reason_text
    rows, notes = [], []
    for s in secs:
        c = photo_counts(s)
        if c["registered"] is None and not c["frames"]:
            continue
        rec = (f"+{c['recovered']}" if c["recovered"] else "0") if c["before_recover"] is not None else NONE
        evs = (NONE if c["eval_split"] is None else "0 (사진 전부 학습)" if not c["eval_split"]
               else f"{_num(c['eval'])} (8장마다 1장)")
        rows.append(f"<tr><td>{_e(s['name'])}</td><td>{_num(c['frames'])}</td><td>{_num(c['before_recover'])}</td>"
                    f"<td>{rec}</td><td>{_num(c['excluded'])}</td><td>{_num(c['used'])}</td><td>{evs}</td>"
                    f"<td><b>{_num(c['train'])}</b></td></tr>")
        li = []
        rg = s.get("register") or {}
        rv = rg.get("recover") or {}
        if rv.get("applied"):
            li.append(f"앞뒤 프레임으로 다시 붙임: 정합 안 됐던 사진 {_num(rv.get('recovered_unregistered'))}장 + 자세가 틀렸던 사진 "
                      f"{_num(rv.get('recovered_bad'))}장 되살림"
                      + (f" ({_e(rv.get('recovered_where'))})" if rv.get("recovered_where") else "")
                      + (f", 자세가 틀려 뺀 사진 {rv['removed_bad']}장" if rv.get("removed_bad") else ""))
        elif rv.get("skipped"):
            li.append(f"앞뒤 프레임 재정합: {_e(rv['skipped'])}")
        elif rv.get("failed") or rv.get("rejected_all"):
            li.append(f'<span class="warn">앞뒤 프레임 재정합 안 씀</span>: {_e(rv.get("failed") or rv.get("rejected_all"))}')
        if rv.get("rejected"):
            li.append(f"못 살린 사진 {sum(rv['rejected'].values())}장: {_e(reason_text(rv['rejected']))}"
                      + (f" ({_e(rv.get('rejected_where'))})" if rv.get("rejected_where") else "")
                      + " — 그 구간에 구멍이 있을 수 있음")
        if c["excluded_by"]:
            li.append("진단이 뺀 사진 (이유별, 겹치면 각각 셈): " + ", ".join(
                f"{EXCL_LABEL.get(k, k)} {v}" for k, v in c["excluded_by"].items()))
        if c["position_warnings"]:
            li.append(f"동선·도면에서 멀지만 빼지 않은 사진 {c['position_warnings']}장 (대충 그린 동선이면 정상일 수 있음. 3D 로 확인)")
        att = [a for a in (rg.get("pass2_attempts") or []) if a.get("chosen")]
        loc = fold.where((att[0].get("fold") if att else None) or {})
        if rg.get("folded"):
            li.append(f'<span class="warn">접힘 판정</span>: ' + _e("; ".join(att[0].get("why") or []) if att else "")
                      + (f" — 문제 구간 {_e(loc)}" if loc else "") + " → 그 구간을 3D 로 확인")
        elif loc:
            li.append(f"동선에서 먼 구간 (접힘 아님): {_e(loc)}")
        rvc = (s.get("diagnose") or {}).get("revisit") or {}
        if rvc.get("warn"):
            li.append(f'<span class="warn">재방문(두 번 지난 곳) 어긋남</span>: {_e(rvc.get("message"))}')
        elif rvc.get("message"):
            li.append(_e(rvc["message"]))
        if li:
            notes.append(f"<li>{_e(s['name'])}<ul>" + "".join(f"<li>{x}</li>" for x in li) + "</ul></li>")
    if not rows:
        return f"<p>{NONE}</p>"
    return ("<table><tr><th>구간</th><th>추출</th><th>정합됨</th><th>앞뒤 프레임으로 되살림</th><th>진단이 뺌</th>"
            "<th>최종 모델</th><th>평가로 뺌</th><th>학습에 씀</th></tr>" + "".join(rows) + "</table>"
            + ("<ul>" + "".join(notes) + "</ul>" if notes else "")
            + '<p class="sub">정합됨 = 앞뒤 프레임 재정합 전. 최종 모델 = 되살림 반영, 진단이 뺀 뒤. '
              "평가로 뺀 사진은 PSNR 을 재는 학습(train.eval_split: true)에서만 학습에 안 들어감 — 최종(합치기)용은 기본으로 사진 전부.</p>")


def write_report(project) -> Path:
    project.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = project.report.with_suffix(".html.tmp")
    tmp.write_text(build_html(project), encoding="utf-8")
    tmp.replace(project.report)
    return project.report


class Report(Stage):
    name = "report"
    scope = "project"

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.report]

    def is_done(self, ctx: StageContext) -> bool:
        return False

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return []          # 보고서는 매번 새로 만드는 화면 (원본 데이터 아님)

    def run(self, ctx: StageContext) -> StageResult:
        out = write_report(ctx.project)
        return StageResult(True, str(out), [out])
