"""7. Report (owner D, project scope). All json -> report.html (always rebuilt)

- Per-section table: frame count, registered/excluded images, PSNR, semi-transparent ratio
  (>= 0.8 warns of VR see-through), trainer
- If a space exists, priors positions over room polygons, excluded images in red (inline SVG)
- Self-contained HTML (no external resources). Missing files show "not yet"
- Image counts (12-03): per section extracted -> registered -> recovered from neighbor frames (register.json recover)
  -> excluded by diagnose (by reason) -> used for training, held out for eval (latest training eval_split).
  Also images only warned as far from the route, folded segments, revisit check. PSNR shows "none (all images trained)"
  for a final training with the eval split off.
"""
from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path

from .. import schemas
from ..fsutil import replace_retry
from .base import Stage, StageContext, StageResult

TRANSLUCENT_WARN = 0.8
NONE = '<span class="none">not yet</span>'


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
    """brush_default, brush_default_2, ..._10 order (in text order _10 would come before _2)"""
    head, _, tail = d.name.rpartition("_")
    return (head, int(tail)) if head and tail.isdigit() else (d.name, 1)


def _train_runs(sp, train_cfg=None) -> list[dict]:
    """Training folder list. latest = newest folder used by fill/merge (configured trainer and preset)."""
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
    """Collect values used by the report (also used by tests and the GUI)."""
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
            "building": project.building_ply.exists(),
            "final_ply": str(project.final_ply()) if project.final_ply().exists() else None,
            "link": _read(project.link_json), "qa": _read(project.qa_json)}


# ---------------- SVG ----------------
PALETTE = ["#2563eb", "#0891b2", "#7c3aed", "#059669", "#d97706", "#db2777"]


def _svg(plan, secs) -> str:
    pts = [p for r in plan.rooms for p in r.floor]
    for s in secs:
        for f in (s["priors"] or {}).get("frames", []):
            pts.append(tuple(f["xyz"][:2]))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1
    k = min(720 / max(x1 - x0, 1e-6), 520 / max(y1 - y0, 1e-6))    # at most 720 x 520 px
    W, H = max(160, int((x1 - x0) * k)), max(160, int((y1 - y0) * k))

    def X(x): return f"{(x - x0) * k:.1f}"
    def Y(y): return f"{(y1 - y) * k:.1f}"     # plan y up -> SVG y down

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
    # 1 m scale bar
    out.append(f'<line x1="10" y1="{H - 12}" x2="{10 + k:.1f}" y2="{H - 12}" stroke="#18181b" stroke-width="2"/>'
               f'<text x="10" y="{H - 18}" class="lbl" text-anchor="start">1 m</text>')
    out.append("</svg>")
    legend = " ".join(f'<span class="dot" style="background:{PALETTE[i % len(PALETTE)]}"></span>{_e(s["name"])}'
                      for i, s in enumerate(secs) if s["priors"])
    legend += ' <span class="dot" style="background:#dc2626"></span>excluded images'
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
    """Novel-view see-through cell: 'walls a% / floor b% (0.9: c% / d%)', with → to the fine-tune value if any."""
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
        return "-" if b is None else f"- → {b} (fine-tuned)"
    return a + (f" → {b} (fine-tuned)" if b else "")


def _vr_cell(vr: dict | None, ft: dict | None = None) -> str:
    """VR-view see-through cell (12-04 N1): 'walls a% / floor b% (0.9: c% / d%)', worst wall plane,
    with → to the fine-tune value if any."""
    def one(d):
        if not d:
            return None
        f = lambda v: "-" if v is None else f"{v:.1f}%"  # noqa: E731
        txt = f"{f(d.get('walls_pct_5'))} / {f(d.get('floor_pct_5'))}"
        txt += f' <span class="sub">({f(d.get("walls_pct_9"))} / {f(d.get("floor_pct_9"))}'
        w = (d.get("worst") or {}).get("wall")
        if w and w.get("pct_9") is not None:
            txt += f", worst wall {_e(w['id'])} {w['pct_9']:.0f}%"
        return txt + ")</span>"
    a, b = one(vr), one(ft)
    if a is None:
        return "-" if b is None else f"- → {b} (fine-tuned)"
    return a + (f" → {b} (fine-tuned)" if b else "")


def final_html(data: dict) -> str:
    """Final PLY (joint or merged), qa gates and warnings, link warnings (review 13: report never showed them)."""
    out = [f"<p>Final PLY: {_e(data['final_ply']) if data.get('final_ply') else NONE}</p>"]
    qa = data.get("qa")
    if isinstance(qa, dict):
        gates = qa.get("gates") or {}
        bad = [k for k, v in gates.items() if not v]
        out.append(f'<p class="{"warn" if bad else ""}">QA: {"passed" if qa.get("ok") else "failed"}'
                   + (f" (failed gates: {_e(', '.join(bad))})" if bad else "")
                   + (f" · checked {_e(qa['ply'])}" if qa.get("ply") else "") + "</p>")
        if qa.get("ply") and data.get("final_ply") and str(qa["ply"]) != str(data["final_ply"]):
            out.append('<p class="warn">QA was run on another PLY than the final one (run again to recheck)</p>')
        ws = qa.get("warnings") or []
        if ws:
            out.append("<ul>" + "".join(f'<li class="warn">{_e(w)}</li>' for w in ws) + "</ul>")
    else:
        out.append(f"<p>QA: {NONE}</p>")
    link = data.get("link")
    if isinstance(link, dict):
        lw = link.get("warnings") or []
        out.append(f"<p>Link: {len(lw)} warning(s)</p>" if lw else "<p>Link: done, no warnings</p>")
        if lw and not isinstance(qa, dict):
            out.append("<ul>" + "".join(f'<li class="warn">{_e(w)}</li>' for w in lw) + "</ul>")
    return "".join(out)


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
                    trs = f'<span class="warn">{tr:.1%} · may see through in VR</span>'
                else:
                    trs = f"{tr:.1%}"
                mark = " (latest, used by merge)" if r.get("latest") and len(s["runs"]) > 1 else ""
                see = (st.get("wall_seethrough") or {}).get("walls_pct")
                fts = (r.get("finetune_stats") or {}).get("wall_seethrough") or {}
                sees = ("-" if see is None else f"{see:.1f}%") + (
                    f" → {fts['walls_pct']:.1f}% (fine-tuned)" if fts.get("walls_pct") is not None else "")
                nvs = _novel_cell((st.get("wall_seethrough") or {}).get("novel"), fts.get("novel"))
                vrs = _vr_cell((st.get("wall_seethrough") or {}).get("vr"), fts.get("vr"))
                if ev.get("psnr") is None and ev.get("eval_split") is False:
                    psnr = '<span class="none">none (all images trained)</span>'
                else:
                    psnr = _num(ev.get("psnr"), "{:.2f}")
                tail = [f"<td>{_e(r['name'])}{mark}</td>",
                        f"<td>{psnr}</td>",
                        f"<td>{_num(st.get('count'))}</td>", f"<td>{trs}</td>", f"<td>{sees}</td>", f"<td>{nvs}</td>",
                        f"<td>{vrs}</td>"]
            rows.append("<tr>" + "".join(base + tail) + "</tr>")
    table = ("<table><tr><th>Section</th><th>Frames</th><th>Registered</th><th>Excluded</th><th>Trainer_preset</th>"
             "<th>PSNR</th><th>Splats</th><th>Semi-transparent</th><th>Wall see-through (train views)</th>"
             "<th>Novel-view see-through (walls / floor)</th><th>VR-view see-through (walls / floor)</th></tr>"
             + "".join(rows) + "</table>")

    plan = data["plan"]
    if plan is None:
        space = f"<p>{NONE} (no floorplan/plan.json)</p>"
    elif isinstance(plan, Exception):
        space = f'<p class="warn">plan.json error: {_e(plan)}</p>'
    else:
        space = _svg(plan, secs)
        if not any(s["priors"] for s in secs):
            space += f"<p>Camera positions: {NONE} (colmap/priors.json)</p>"

    lay = data["layout"]
    lay_secs = (lay or {}).get("sections")
    lay_txt = (NONE if lay is None else
               f"sections: {len(lay_secs)}" if isinstance(lay_secs, (list, dict)) else "present")
    merged = f"merged/building.ply: {'present' if data['building'] else NONE} · layout.json: {lay_txt}"
    lsc = (lay or {}).get("scale") if isinstance(lay, dict) else None
    if isinstance(lsc, dict):      # real scale (merge.scale_correction): one plain line
        if lsc.get("applied"):
            merged += f" · scale: {_e(lsc.get('message', ''))}"
        elif lsc.get("warn"):
            merged += f" · scale note: {_e(lsc['warn'])}"
        elif lsc.get("reason"):
            merged += f" · scale: {_e(lsc['reason'])}"
        if lsc.get("known_warn"):
            merged += f' · <span class="warn">{_e(lsc["known_warn"])}</span>'
        con = lsc.get("consistency") or {}
        if con.get("warn"):        # 12-04 N5: ceiling height / corridor width across sections
            merged += f' · <span class="warn">{_e(con["warn"])}</span>'
        elif con.get("message"):
            merged += f" · {_e(con['message'])}"

    diag_notes = []
    for s in secs:
        dg = s["diagnose"]
        if dg:
            diag_notes.append(f"<li>{_e(s['name'])}: reprojection error {_num(dg.get('reproj_error_px'), '{:.2f}')} px, "
                              f"teleports {len(dg.get('teleports', []))}, outside space {len(dg.get('outside_space', []))}, "
                              f"far from route {len(dg.get('far_from_prior', []))}"
                              + (f", rotation jumps {len((dg.get('rotation_jumps') or {}).get('spikes', [])) + len((dg.get('rotation_jumps') or {}).get('jumps', []))}"
                                 f", low observations {len(dg.get('low_observations') or [])}"
                                 f", high reprojection error {len(dg.get('high_reproj_error') or [])}"
                                 if "rotation_jumps" in dg else "")
                              + f" → excluded {len(dg.get('excluded', []))}"
                              + "".join(f'<br><span class="warn">warning</span>: {_e(w)}' for w in dg.get("warnings") or []
                                        if "route timing" not in str(w) and "동선 시간" not in str(w))  # route timing warnings shown elsewhere (동선 시간 = old runs)
                              + (f" (threshold {_num((dg.get('far_from_prior_threshold') or {}).get('m'), '{:.2f}')} m)"
                                 if dg.get("far_from_prior_threshold") else "")
                              + (f", <b>{_e(dg['failed'])}</b>" if dg.get("failed") else "")
                              + (f'<br><span class="warn">route timing warning</span>: {_e(dg["route_timing"].get("message"))}'
                                 + (" (re-registered with re-split route)" if dg["route_timing"].get("retimed") else "")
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
            txt = (f"{_e(s['name'])}: {nf} of {len(fit)} planes refit to registration points"
                   + (", planes off the floor plan by > 5 cm " + ", ".join(f"{_e(i['id'])} {i['shift_m'] * 100:+.0f}cm" for i in big)
                      if big else "")
                   + (f", {_num((pj.get('seed') or {}).get('n_added'))} seed points" if pj.get("seed") else "")
                   + (f", <b>scale warning</b>: {_e((pj.get('scale_check') or {}).get('message'))}"
                      if (pj.get("scale_check") or {}).get("warn") else "")
                   + (f"<br>{_e((pj.get('plan_align') or {}).get('message'))}"
                      + (" → used by merge" if (pj.get("plan_align") or {}).get("apply")
                         and (pj.get("plan_align") or {}).get("enabled", True) else " (not used by merge)")
                      if pj.get("plan_align") else ""))
            wall_notes.append(f"<li>{txt}</li>")
        for r in s["runs"]:
            w = r.get("walls")
            if w:
                fb, fa = w.get("flatness_before") or {}, w.get("flatness_after") or {}
                wall_notes.append(
                    f"<li>{_e(s['name'])} / {_e(r['name'])}: wall flatness (RMS incl. thickness) "
                    f"{_num((fb.get('thick_m') or 0) * 100, '{:.1f}')} → {_num((fa.get('thick_m') or 0) * 100, '{:.1f}')} cm, "
                    f"snapped {_num(w.get('n_moved'))}, floaters removed {_num(w.get('n_removed'))}</li>")
    walls_html = "<ul>" + "".join(wall_notes) + "</ul>" if wall_notes else f"<p>{NONE} (plan-coordinate registration only)</p>"

    from .snap import clean_summary
    clean_notes = []
    for s in secs:
        for r in s["runs"]:
            c = r.get("clean")
            if c:
                where = "plan coordinates, planes protected" if c.get("plan_coords") else "not plan coordinates, generic cleanup"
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
                    f"iterations {_num(f.get('start_iter'))} → {_num(f.get('end_iter'))}, splats {_num(f.get('count_before'))} → "
                    f"{_num(fs.get('count'))}, semi-transparent {_num((f.get('translucent_before') or 0) * 100, '{:.1f}')} → "
                    f"{_num(tr * 100 if tr is not None else None, '{:.1f}')}%, PSNR {_num(f.get('psnr_train'), '{:.2f}')} (train) → "
                    f"{_num(fe.get('psnr'), '{:.2f}')}</li>")
    ft_html = ("<ul>" + "".join(ft_notes) + "</ul>" if ft_notes else f"<p>{NONE}</p>")

    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>IndoorGS report · {_e(project.root.name)}</title>
<style>{CSS}</style></head><body>
<h1>IndoorGS report</h1><div class="sub">{_e(project.root)} · {now}</div>
<h2>Sections</h2>{table}
<p class="sub">Semi-transparent = fraction of splats with opacity below 0.5 (a count only, not a see-through measure).
At {TRANSLUCENT_WARN:.0%} or more, walls may show through in VR.
Wall see-through (train views) = area fraction of fitted wall cells seen by training cameras with coverage below 0.5
(ray-checked, plan-coordinate sections only). From training views, stacked semi-transparent splats look opaque,
so this reads low.
Novel-view see-through = area fraction of fitted walls / floor with coverage below 0.5, seen from training cameras
shifted ±0.5 m sideways, ±0.3 m up/down, turned ±30 deg and tilted down (off-route, like VR);
in parentheses: coverage below 0.9 (over 10% see-through). Lower is better.
VR-view see-through = fraction of rays with coverage below 0.5, counting only splats within ±5 cm of the plane,
looking at walls head-on and at the floor from eye heights 1.6 and 1.2 m around the walked route
(in parentheses: below 0.9, worst wall plane). Fog behind planes and mirror images below the floor do not count
as blocking (their depth is wrong in VR, so they look see-through).
Normally higher than novel-view see-through.</p>
<h2>Image counts (how many went into training)</h2>{photos}
<h2>Registration check</h2>{diag}
<h2>Wall flattening</h2>{walls_html}
<h2>Post-training cleanup</h2>{clean_html}
<p class="sub">Removed splats: open removed_clean.ply in the training folder. Needle splitting raises the splat count.</p>
<h2>Fine-tune after post-processing</h2>{ft_html}
<p class="sub">merge uses splat_ft.ply only if its settings and inputs match the current ones
(fine-tune again when inputs change).</p>
<h2>Space and camera positions</h2>{space}
<h2>Merge</h2><p>{merged}</p>
<h2>Final result and QA</h2>{final_html(data)}
</body></html>
"""


EXCL_LABEL = {"teleports": "teleport", "rotation_jumps": "rotation jump", "low_observations": "few 3D point observations",
              "high_reproj_error": "high reprojection error", "outside_space": "outside rooms", "far_from_prior": "far from route"}


def photo_counts(s: dict) -> dict:
    """Image count flow for one section (report and GUI). Unknown values are None."""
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
        n_eval = -(-used // int(ev.get("eval_every") or 8))       # LichtFeld does not report the count -> 1 in every 8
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
        rec = (f"+{_num(c['recovered'])}" if c["recovered"] else "0") if c["before_recover"] is not None else NONE
        evs = (NONE if c["eval_split"] is None else "0 (all images trained)" if not c["eval_split"]
               else f"{_num(c['eval'])} (1 in every 8)")
        rows.append(f"<tr><td>{_e(s['name'])}</td><td>{_num(c['frames'])}</td><td>{_num(c['before_recover'])}</td>"
                    f"<td>{rec}</td><td>{_num(c['excluded'])}</td><td>{_num(c['used'])}</td><td>{evs}</td>"
                    f"<td><b>{_num(c['train'])}</b></td></tr>")
        li = []
        rg = s.get("register") or {}
        rv = rg.get("recover") or {}
        if rv.get("applied"):
            li.append(f"Re-attached from neighbor frames: {_num(rv.get('recovered_unregistered'))} unregistered images + "
                      f"{_num(rv.get('recovered_bad'))} images with wrong poses recovered"
                      + (f" ({_e(rv.get('recovered_where'))})" if rv.get("recovered_where") else "")
                      + (f", {_num(rv['removed_bad'])} images removed for wrong poses" if rv.get("removed_bad") else ""))
        elif rv.get("skipped"):
            li.append(f"Neighbor-frame re-registration: {_e(rv['skipped'])}")
        elif rv.get("failed") or rv.get("rejected_all"):
            li.append(f'<span class="warn">Neighbor-frame re-registration not used</span>: '
                      f'{_e(rv.get("failed") or rv.get("rejected_all"))}')
        if rv.get("rejected"):
            li.append(f"{sum(rv['rejected'].values())} images not recovered: {_e(reason_text(rv['rejected']))}"
                      + (f" ({_e(rv.get('rejected_where'))})" if rv.get("rejected_where") else "")
                      + " — possible holes in that segment")
        if c["excluded_by"]:
            li.append("Excluded by diagnose (by reason, overlaps counted in each): " + ", ".join(
                f"{_e(EXCL_LABEL.get(k, k))} {_num(v)}" for k, v in c["excluded_by"].items()))
        if c["position_warnings"]:
            li.append(f"{_num(c['position_warnings'])} images far from route/plan but kept (normal for a rough route; check in 3D)")
        att = [a for a in (rg.get("pass2_attempts") or []) if a.get("chosen")]
        loc = fold.where((att[0].get("fold") if att else None) or {})
        if rg.get("folded"):
            li.append('<span class="warn">Folded</span>: ' + _e("; ".join(att[0].get("why") or []) if att else "")
                      + (f" — segment {_e(loc)}" if loc else "") + " → check that segment in 3D")
        elif loc:
            li.append(f"Segment far from route (not folded): {_e(loc)}")
        rvc = (s.get("diagnose") or {}).get("revisit") or {}
        if rvc.get("warn"):
            li.append(f'<span class="warn">Revisit (place passed twice) mismatch</span>: {_e(rvc.get("message"))}')
        elif rvc.get("message"):
            li.append(_e(rvc["message"]))
        if li:
            notes.append(f"<li>{_e(s['name'])}<ul>" + "".join(f"<li>{x}</li>" for x in li) + "</ul></li>")
    if not rows:
        return f"<p>{NONE}</p>"
    return ("<table><tr><th>Section</th><th>Extracted</th><th>Registered</th><th>Recovered from neighbor frames</th>"
            "<th>Excluded by diagnose</th>"
            "<th>Final model</th><th>Held out for eval</th><th>Used for training</th></tr>" + "".join(rows) + "</table>"
            + ("<ul>" + "".join(notes) + "</ul>" if notes else "")
            + '<p class="sub">Registered = before neighbor-frame re-registration. Final model = after recovery and diagnose exclusions. '
              "Eval images are left out of training only when measuring PSNR (train.eval_split: true); "
              "the final (merge) training uses all images by default.</p>")


def write_report(project) -> Path:
    project.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = project.report.with_suffix(".html.tmp")
    tmp.write_text(build_html(project), encoding="utf-8")
    replace_retry(tmp, project.report)
    return project.report


class Report(Stage):
    name = "report"
    scope = "project"

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.report]

    def is_done(self, ctx: StageContext) -> bool:
        return False

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return []          # report is a view rebuilt each time (not source data)

    def run(self, ctx: StageContext) -> StageResult:
        out = write_report(ctx.project)
        return StageResult(True, str(out), [out])
