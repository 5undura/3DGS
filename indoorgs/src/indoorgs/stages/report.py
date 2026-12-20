"""7. Report (owner D, project scope). All json -> report.html (always rebuilt)

- Summary card first: verdict (Good / Needs attention / Failed / Not finished / Not checked), the qa gates in plain
  words with value, limit, meaning and fix, final file (project-relative), size, splat count. qa freshness uses
  Qa.is_done, so a qa.json older than the final PLY shows "QA is out of date".
- Per-section table: frame count, registered/excluded images, PSNR, semi-transparent ratio
  (above 0.8 = a caution mark; the final-file gate is qa.max_translucent), trainer
- If a space exists, priors positions over room polygons, excluded images in red (inline SVG)
- Self-contained HTML (no external resources), light and dark (prefers-color-scheme), print. Missing files show
  "not yet"; a stage turned off shows "off (project.yaml <key>)"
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
from ..config import CLEANUP_AUTO_TRAINERS
from ..fsutil import replace_retry
from .base import Stage, StageContext, StageResult
from .qa import qa_state

TRANSLUCENT_WARN = 0.8          # per-section caution only; the final-file gate is qa.max_translucent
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
            "final_ply": _rel(project, project.final_ply()) if project.final_ply().exists() else None,
            "link": _read(project.link_json), "qa": _read(project.qa_json), "qa_state": qa_state(project)}


# ---------------- SVG ----------------
N_SECTION_COLORS = 6
MAX_DOTS = 300            # camera dots drawn per section (each has a tooltip; 1,000s of them made the file heavy)


def _pick_dots(frames: list, excluded: set) -> list:
    """At most MAX_DOTS frames, excluded ones first (they are what the map is for), the rest evenly spaced."""
    if len(frames) <= MAX_DOTS:
        return frames
    bad = [i for i, f in enumerate(frames) if f.get("image") in excluded]
    if len(bad) >= MAX_DOTS:
        keep = set(bad[:: -(-len(bad) // MAX_DOTS)])
    else:
        good = [i for i, f in enumerate(frames) if f.get("image") not in excluded]
        room = MAX_DOTS - len(bad)
        step = len(good) / room
        keep = set(bad) | {good[int(j * step)] for j in range(room)}
    return [frames[i] for i in sorted(keep)][:MAX_DOTS]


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

    n_bad = sum(len(set((s["diagnose"] or {}).get("excluded", []))) for s in secs)
    desc = (f"Floor plan with {len(plan.rooms)} rooms and camera positions of "
            f"{sum(1 for s in secs if s['priors'])} section(s); {n_bad} excluded images marked with larger dots.")
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" class="map" '
           f'role="img" aria-labelledby="map-t map-d"><title id="map-t">Space and camera positions</title>'
           f'<desc id="map-d">{_e(desc)}</desc>']
    for r in plan.rooms:
        d = " ".join(f"{X(x)},{Y(y)}" for x, y in r.floor)
        out.append(f'<polygon points="{d}" class="room"/>')
    for r in plan.rooms:            # labels after all rooms: never hidden under a neighbouring room
        cx = sum(p[0] for p in r.floor) / len(r.floor)
        cy = sum(p[1] for p in r.floor) / len(r.floor)
        name = str(r.name or r.id)
        wpx = (max(p[0] for p in r.floor) - min(p[0] for p in r.floor)) * k
        fit = max(3, int(wpx / 6.2))                         # ~6.2 px per 11 px character
        short = name if len(name) <= fit else name[:max(1, fit - 1)] + "…"
        half = len(short) * 3.1 + 2
        tx = min(max((cx - x0) * k, half), W - half)        # keep the label inside the picture
        out.append(f'<text x="{tx:.1f}" y="{Y(cy)}" class="lbl"><title>{_e(name)}</title>{_e(short)}</text>')
    for dr in plan.doors:
        out.append(f'<circle cx="{X(dr.center[0])}" cy="{Y(dr.center[1])}" r="{max(2, dr.width * k / 2):.1f}" '
                   f'class="door"/>')
    for i, s in enumerate(secs):
        c = f"c{i % N_SECTION_COLORS}"
        stroke = (s["path"] or {}).get("stroke")
        if stroke:
            d = " ".join(f"{X(x)},{Y(y)}" for x, y in stroke)
            out.append(f'<polyline points="{d}" class="route {c}"/>')
        frames = (s["priors"] or {}).get("frames", [])
        excluded = set((s["diagnose"] or {}).get("excluded", []))
        for f in _pick_dots(frames, excluded):
            bad = f.get("image") in excluded
            t = f.get("t")
            ts = f" t={t:.2f} s" if isinstance(t, (int, float)) and not isinstance(t, bool) else (
                f" t={_e(t)}" if t is not None else "")
            out.append(f'<circle cx="{X(f["xyz"][0])}" cy="{Y(f["xyz"][1])}" r="{3 if bad else 1.6}" '
                       f'class="{"bad" if bad else "cam " + c}"><title>{_e(f.get("image"))}{ts}'
                       f'{" (excluded)" if bad else ""}</title></circle>')
    # 1 m scale bar
    out.append(f'<line x1="10" y1="{H - 12}" x2="{10 + k:.1f}" y2="{H - 12}" class="scale"/>'
               f'<text x="10" y="{H - 18}" class="lbl" text-anchor="start">1 m</text>')
    out.append("</svg>")
    legend = " ".join(f'<span class="dot c{i % N_SECTION_COLORS}" aria-hidden="true"></span>{_e(s["name"])}'
                      for i, s in enumerate(secs) if s["priors"])
    legend += ' <span class="dot bad big" aria-hidden="true"></span>excluded images (larger dots)'
    many = [s["name"] for s in secs if len((s["priors"] or {}).get("frames", [])) > MAX_DOTS]
    if many:
        legend += (f'<br>Showing at most {MAX_DOTS} camera positions per section ({_e(", ".join(many))}); '
                   "excluded images are always shown first.")
    return '<div class="scroll">' + "\n".join(out) + f'</div><p class="legend">{legend}</p>'


# ---------------- HTML ----------------
CSS = """
:root{color-scheme:light dark;--bg:#ffffff;--fg:#18181b;--hi:#09090b;--mute:#52525b;--dim:#6b6b73;--line:#e4e4e7;
--panel:#f7f7f8;--bad:#b91c1c;--ok:#15803d;--caution:#a15c07;--room:#f4f4f5;--room-line:#71717a;--door:#a1a1aa;
--c0:#2563eb;--c1:#0e7490;--c2:#7c3aed;--c3:#047857;--c4:#b45309;--c5:#be185d}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#141416;--fg:#e4e4e7;--hi:#fafafa;--mute:#a1a1aa;--dim:#a1a1aa;
--line:#34343a;--panel:#1d1d21;--bad:#f87171;--ok:#4ade80;--caution:#fbbf24;--room:#232327;--room-line:#8b8b93;
--door:#6b6b73;--c0:#60a5fa;--c1:#22d3ee;--c2:#a78bfa;--c3:#34d399;--c4:#fbbf24;--c5:#f472b6}}
:root[data-theme=dark]{color-scheme:dark;--bg:#141416;--fg:#e4e4e7;--hi:#fafafa;--mute:#a1a1aa;--dim:#a1a1aa;
--line:#34343a;--panel:#1d1d21;--bad:#f87171;--ok:#4ade80;--caution:#fbbf24;--room:#232327;--room-line:#8b8b93;
--door:#6b6b73;--c0:#60a5fa;--c1:#22d3ee;--c2:#a78bfa;--c3:#34d399;--c4:#fbbf24;--c5:#f472b6}
*{box-sizing:border-box}
body{font:14px/1.55 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif;color:var(--fg);background:var(--bg);margin:0}
main{max-width:1040px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:22px;margin:0 0 2px;color:var(--hi)}
h2{font-size:16px;margin:40px 0 10px;color:var(--hi)}
h3{font-size:14px;margin:20px 0 6px;color:var(--hi)}
.sub,.legend,caption{color:var(--mute);font-size:12.5px}
p{margin:8px 0}ul{padding-left:20px}li{margin:3px 0}
code{font:12.5px ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--panel);padding:1px 4px;border-radius:3px;overflow-wrap:break-word}
.scroll{overflow-x:auto;max-width:100%}
table{border-collapse:collapse;width:100%}
caption{text-align:left;padding:0 0 6px;caption-side:top}
th,td{text-align:left;vertical-align:top;padding:6px 10px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
th{font-weight:600;color:var(--mute);font-size:12px}
thead th{white-space:nowrap}
td.num{text-align:right;white-space:nowrap}td.res{white-space:nowrap}.nw{white-space:nowrap}
.none{color:var(--dim)}.warn{color:var(--bad);font-weight:600}.caution{color:var(--caution);font-weight:600}
.okc{color:var(--ok);font-weight:600}
.summary{border:1px solid var(--line);border-radius:8px;padding:18px 20px;margin-top:20px;background:var(--panel)}
.summary h2{margin:0 0 6px;font-size:13px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}
.verdict{font-size:22px;font-weight:650;margin:0 0 4px}
.v-good{color:var(--ok)}.v-attn{color:var(--caution)}.v-bad{color:var(--bad)}.v-todo{color:var(--mute)}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px 20px;margin:16px 0}
.facts div{min-width:0}.facts dt{font-size:12px;color:var(--mute)}.facts dd{margin:0;font-weight:600;overflow-wrap:anywhere}
.banner{border-left:4px solid var(--caution);background:var(--bg);padding:10px 14px;margin:12px 0;font-weight:600}
.banner.bad{border-color:var(--bad)}
.summary table{background:var(--bg);min-width:900px}.summary td:nth-child(5){min-width:220px}.summary td:nth-child(6){min-width:250px}
tr.stale td{color:var(--dim)}tr.stale td .warn,tr.stale td .okc{color:var(--dim)}
.lbl{font-size:11px;fill:var(--mute);text-anchor:middle}
.map{display:block;border:1px solid var(--line);max-width:100%;height:auto;background:var(--bg)}
.map .room{fill:var(--room);stroke:var(--room-line);stroke-width:1.5}
.map .door{fill:none;stroke:var(--door);stroke-dasharray:3 2}
.map .route{fill:none;stroke-opacity:.4;stroke-width:2;stroke-dasharray:6 4}
.map .scale{stroke:var(--fg);stroke-width:2}
.map .bad{fill:var(--bad)}
.c0{fill:var(--c0);stroke:var(--c0);background:var(--c0)}.c1{fill:var(--c1);stroke:var(--c1);background:var(--c1)}
.c2{fill:var(--c2);stroke:var(--c2);background:var(--c2)}.c3{fill:var(--c3);stroke:var(--c3);background:var(--c3)}
.c4{fill:var(--c4);stroke:var(--c4);background:var(--c4)}.c5{fill:var(--c5);stroke:var(--c5);background:var(--c5)}
.map .cam{stroke:none}.map .route{fill:none}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 4px 0 10px}.dot.bad{background:var(--bad)}
.dot.big{width:12px;height:12px;vertical-align:-1px}
.notes{max-width:76ch}
@media (max-width:600px){main{padding:20px 16px 48px}.summary{padding:14px}h1{font-size:19px}}
@media print{:root{--bg:#ffffff;--fg:#000;--hi:#000;--mute:#333;--dim:#555;--line:#bbb;--panel:#fff}
body{font-size:11px}main{max-width:none;padding:0}.scroll{overflow:visible}
h2{break-after:avoid}tr,.summary,.map{break-inside:avoid}.summary{border-color:#999}}
"""


def _novel_cell(nv: dict | None, ft: dict | None = None) -> str:
    """Novel-view see-through cell: 'walls a% / floor b% (0.9: c% / d%)', with → to the fine-tune value if any."""
    def one(d):
        if not d:
            return None
        txt = f"{_pct(d.get('walls_pct'))} / {_pct(d.get('floor_pct'))}"
        if d.get("walls_pct_strict") is not None or d.get("floor_pct_strict") is not None:
            txt += f' <span class="sub">({_pct(d.get("walls_pct_strict"))} / {_pct(d.get("floor_pct_strict"))})</span>'
        return txt
    a, b = one(nv), one(ft)
    if a is None:
        return "-" if b is None else f"- → {b} (fine-tuned)"
    return a + (f" → {b} (fine-tuned)" if b else "")


def _isnum(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pct(v, d: int = 1) -> str:
    """'12.3%' for a number already in percent, '-' otherwise (a hand-edited json must not break the report)."""
    return f"{v:.{d}f}%" if _isnum(v) else "-"


def _vr_cell(vr: dict | None, ft: dict | None = None) -> str:
    """VR-view see-through cell (12-04 N1): 'walls a% / floor b% (0.9: c% / d%)', worst wall plane,
    with → to the fine-tune value if any."""
    def one(d):
        if not d:
            return None
        txt = f"{_pct(d.get('walls_pct_5'))} / {_pct(d.get('floor_pct_5'))}"
        txt += f' <span class="sub">({_pct(d.get("walls_pct_9"))} / {_pct(d.get("floor_pct_9"))}'
        w = (d.get("worst") or {}).get("wall")
        if isinstance(w, dict) and _isnum(w.get("pct_9")):
            txt += f", worst wall {_e(w.get('id'))} {w['pct_9']:.0f}%"
        return txt + ")</span>"
    a, b = one(vr), one(ft)
    if a is None:
        return "-" if b is None else f"- → {b} (fine-tuned)"
    return a + (f" → {b} (fine-tuned)" if b else "")


def _size(n: int | None) -> str:
    if n is None:
        return "-"
    for unit, f in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= f:
            return f"{n / f:.1f} {unit}"
    return f"{n} bytes"


def _rel(project, p) -> str:
    from .qa import rel_path
    return rel_path(project, p)


def summary(project, data: dict) -> dict:
    """Top-of-report verdict: {verdict: Good | Needs attention | Failed | Not finished | Not checked, cls, why,
    facts [(label, html)], gates [row dicts], stale, banner}. Freshness uses the qa stage's own rule (Qa.is_done)."""
    from .qa import gate_info
    qs = data.get("qa_state") or {"state": "none", "rec": None, "failed": [], "matches": True}
    final = project.final_ply()
    have = final.exists()
    rec = qs.get("rec") or {}
    st = qs["state"]
    from ..cli import shell_path
    folder = shell_path(project.root.name)       # the report travels with the project: folder name, no full path
    facts = []
    if have:
        try:
            nbytes = final.stat().st_size
        except OSError:
            nbytes = None
        facts.append(("Final file", f"<code>{_e(_rel(project, final))}</code>"))
        facts.append(("File size", _e(_size(nbytes))))
    else:
        facts.append(("Final file", f"{NONE} (<code>{_e(_rel(project, final))}</code>)"))
    H = rec.get("health") or {} if st in ("current", "stale") and qs.get("matches", True) else {}
    count = H.get("count")
    if count is None and have:
        try:
            from .. import plyio
            count = plyio.read_header(final).count
        except Exception:  # noqa: BLE001
            count = None
    if have:
        facts.append(("Splats", _num(count)))
    lim = project.cfg.qa.max_translucent
    tr = H.get("translucent_ratio")
    if have:
        old = " (last check, out of date)" if st == "stale" else ""
        facts.append((f"Semi-transparent (limit {lim:.0%})",
                      (f"{tr:.1%}{old}" if _isnum(tr) else '<span class="none">needs QA</span>')))
    ho = rec.get("holdout") or _read(project.joint / "holdout.json") or {}
    if _isnum(ho.get("psnr")):
        facts.append(("Held-out image score", f"{ho['psnr']:.2f} dB (PSNR)"))

    banner = ""
    gates = []
    info = gate_info(project, rec) if rec else {}
    for k, ok in (rec.get("gates") or {}).items():
        i = info.get(k) or {}
        gates.append({"key": k, "ok": bool(ok), **i})
    warns = rec.get("warnings") or []
    if not have:
        v, cls, why = "Not finished", "v-todo", (f"No final file yet. Run <code>indoorgs run {_e(folder)}</code> "
                                                 "to build it.")
    elif st == "off":
        v, cls, why = "Not checked", "v-todo", "Quality checks are off (project.yaml <code>qa.enabled: false</code>)."
    elif st == "none":
        v, cls, why = "Not finished", "v-todo", (f"The final file was not checked yet. Run <code>indoorgs run "
                                                 f"{_e(folder)}</code> to finish (the quality check runs last).")
    elif st == "stale" or not qs.get("matches", True):
        v, cls = "Needs attention", "v-attn"
        why = "The quality check below is from an older result."
        what = ("checked another file than the final one" if not qs.get("matches", True)
                else "the final file, its inputs or the qa settings changed since")
        banner = (f'<p class="banner" role="status">⚠ QA is out of date ({what}) — run '
                  f"<code>indoorgs run {_e(folder)}</code> to re-check.</p>")
        if qs.get("legacy") and qs.get("matches", True):
            from .qa import QA_OLD_VERSION
            banner = (f'<p class="banner" role="status">⚠ {_e(QA_OLD_VERSION)} — <code>indoorgs run '
                      f"{_e(folder)}</code>.</p>")
    elif qs.get("failed"):
        n = len(qs["failed"])
        v, cls, why = "Failed", "v-bad", f"{n} of {len(gates)} checks failed. See how to fix each below."
    elif warns:
        v, cls, why = "Needs attention", "v-attn", (f"All {len(gates)} checks passed, with {len(warns)} "
                                                    f"warning{'s' if len(warns) > 1 else ''} (listed at the end).")
    else:
        v, cls, why = "Good", "v-good", f"All {len(gates)} quality checks passed."
    return {"verdict": v, "cls": cls, "why": why, "facts": facts, "gates": gates,
            "stale": st == "stale" or not qs.get("matches", True), "banner": banner}


def summary_html(project, data: dict) -> str:
    sm = summary(project, data)
    sym = {"Good": "✓", "Failed": "✗", "Needs attention": "⚠"}.get(sm["verdict"], "…")
    out = ['<section class="summary" aria-labelledby="sum-h"><h2 id="sum-h">Result</h2>',
           f'<p class="verdict {sm["cls"]}">{sym} {_e(sm["verdict"])}</p><p>{sm["why"]}</p>', sm["banner"]]
    out.append('<dl class="facts">' + "".join(f"<div><dt>{_e(a)}</dt><dd>{b}</dd></div>" for a, b in sm["facts"])
               + "</dl>")
    if sm["gates"]:
        rows = []
        for g in sm["gates"]:
            res = ('<span class="okc">✓ pass</span>' if g["ok"] else '<span class="warn">✗ fail</span>')
            if sm["stale"]:
                res = "was " + res
            fix = _code(g.get("hint", "")) if not g["ok"] else '<span class="none">—</span>'
            rows.append(f'<tr class="{"stale" if sm["stale"] else ""}"><th scope="row">{_e(g.get("title", g["key"]))}'
                        f'<br><span class="sub">{_e(g["key"])}</span></th><td class="res">{res}</td>'
                        f'<td>{_e(g.get("value", "-"))}</td><td>{_e(g.get("limit", "-"))}</td>'
                        f'<td>{_e(g.get("meaning", ""))}</td><td>{fix}</td></tr>')
        cap = "Quality checks on the final file" + (" (out of date)" if sm["stale"] else "")
        out.append(f'<div class="scroll"><table><caption>{cap}</caption><thead><tr><th scope="col">Check</th>'
                   '<th scope="col">Result</th><th scope="col">Value</th><th scope="col">Limit</th>'
                   '<th scope="col">What it means</th><th scope="col">How to fix</th></tr></thead><tbody>'
                   + "".join(rows) + "</tbody></table></div>")
    out.append("</section>")
    return "".join(out)


def _code(text: str) -> str:
    """Escape text and show `backticked` parts as code."""
    parts = str(text).split("`")
    # a command wraps only between words (never after the first '-' of '--rerun')
    cmd = lambda p: "<code>" + " ".join(f'<span class="nw">{_e(w)}</span>' for w in p.split(" ")) + "</code>"  # noqa: E731
    return "".join(cmd(p) if i % 2 else _e(p) for i, p in enumerate(parts))


def final_html(data: dict) -> str:
    """qa warnings and link warnings (review 13: report never showed them). The verdict and the gate table are in the
    summary at the top."""
    qs = data.get("qa_state") or {}
    st = qs.get("state")
    out = []
    qa = data.get("qa")
    if st == "off":
        out.append(f'<p>QA: {_off("qa.enabled")}</p>')
    elif isinstance(qa, dict):
        gates = qa.get("gates") or {}
        bad = [k for k, v in gates.items() if not v]
        old = st == "stale" or not qs.get("matches", True)
        lead = "QA (out of date): " if old else "QA: "
        verdict = "✓ passed" if qa.get("ok") else "✗ failed"
        out.append(f'<p class="{"warn" if bad and not old else ""}">{lead}{verdict}'
                   + (f" (failed gates: {_e(', '.join(bad))})" if bad else "")
                   + (f" · checked <code>{_e(qa['ply'])}</code>" if qa.get("ply") else "") + "</p>")
        if not qs.get("matches", True):
            out.append('<p class="warn">⚠ QA was run on another PLY than the final one (run again to recheck)</p>')
        ws = qa.get("warnings") or []
        if ws:
            out.append('<ul class="notes">' + "".join(f'<li><span class="warn">⚠</span> {_code(w)}</li>' for w in ws)
                       + "</ul>")
    else:
        out.append(f"<p>QA: {NONE}</p>")
    link = data.get("link")
    if isinstance(link, dict):
        lw = link.get("warnings") or []
        out.append(f"<p>Link: {len(lw)} warning(s)</p>" if lw else "<p>Link: done, no warnings</p>")
        if lw and not isinstance(qa, dict):
            out.append('<ul class="notes">' + "".join(f'<li><span class="warn">⚠</span> {_e(w)}</li>' for w in lw)
                       + "</ul>")
    return "".join(out)


def _off(key: str) -> str:
    return f'<span class="none">off (project.yaml <code>{_e(key)}</code>)</span>'


def _table(caption: str, head: list[str], rows: list[str]) -> str:
    return ('<div class="scroll"><table><caption>' + caption + "</caption><thead><tr>"
            + "".join(f'<th scope="col">{h}</th>' for h in head) + "</tr></thead><tbody>" + "".join(rows)
            + "</tbody></table></div>")


def build_html(project) -> str:
    data = collect(project)
    secs = data["sections"]
    cfg = project.cfg
    rows = []
    for s in secs:
        fr, dg = s["frames"], s["diagnose"]
        base = [f'<th scope="row">{_e(s["name"])}</th>',
                f'<td class="num">{_num(fr.get("count")) if fr else NONE}</td>',
                f'<td class="num">{_num(dg.get("registered")) if dg else NONE}</td>',
                f'<td class="num">{_num(len(dg.get("excluded", []))) if dg else NONE}</td>']
        runs = s["runs"] or [None]
        for r in runs:
            if r is None:
                tail = [f"<td>{NONE}</td>"] * 7
            else:
                ev, st = r["eval"] or {}, r["stats"] or {}
                tr = st.get("translucent_ratio")
                if not _isnum(tr):
                    trs = NONE
                elif tr > TRANSLUCENT_WARN:
                    trs = f'<span class="caution">⚠ {tr:.1%}</span> <span class="sub">above {TRANSLUCENT_WARN:.0%}</span>'
                else:
                    trs = f"{tr:.1%}"
                mark = ' <span class="sub">(latest, used by merge)</span>' if r.get("latest") and len(s["runs"]) > 1 else ""
                see = (st.get("wall_seethrough") or {}).get("walls_pct")
                fts = (r.get("finetune_stats") or {}).get("wall_seethrough") or {}
                sees = _pct(see) + (f" → {_pct(fts['walls_pct'])} (fine-tuned)" if _isnum(fts.get("walls_pct")) else "")
                nvs = _novel_cell((st.get("wall_seethrough") or {}).get("novel"), fts.get("novel"))
                vrs = _vr_cell((st.get("wall_seethrough") or {}).get("vr"), fts.get("vr"))
                if ev.get("psnr") is None and ev.get("eval_split") is False:
                    psnr = '<span class="none">none (all images trained)</span>'
                else:
                    psnr = _num(ev.get("psnr"), "{:.2f}")
                tail = [f"<td>{_e(r['name'])}{mark}</td>",
                        f'<td class="num">{psnr}</td>',
                        f'<td class="num">{_num(st.get("count"))}</td>', f"<td>{trs}</td>", f"<td>{sees}</td>",
                        f"<td>{nvs}</td>", f"<td>{vrs}</td>"]
            rows.append("<tr>" + "".join(base + tail) + "</tr>")
    table = _table("Per section: images, training run and quality",
                   ["Section", "Frames", "Registered (final)", "Excluded", "Training run", "PSNR (dB)", "Splats",
                    f"Semi-transparent (caution above {TRANSLUCENT_WARN:.0%})", "Wall see-through (train views)",
                    "Novel-view see-through (walls / floor)", "VR-view see-through (walls / floor)"], rows)

    plan = data["plan"]
    if plan is None:
        space = f"<p>{NONE} (no floorplan/plan.json)</p>"
    elif isinstance(plan, Exception):
        space = f'<p class="warn">⚠ plan.json error: {_e(plan)}</p>'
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
            merged += f' · <span class="warn">⚠ {_e(lsc["known_warn"])}</span>'
        con = lsc.get("consistency") or {}
        if con.get("warn"):        # 12-04 N5: ceiling height / corridor width across sections
            merged += f' · <span class="warn">⚠ {_e(con["warn"])}</span>'
        elif con.get("message"):
            merged += f" · {_e(con['message'])}"
    if cfg.joint.enabled and len(cfg.sections) > 1:
        merged += (f" · joint/building.ply: {'present' if project.joint_ply.exists() else NONE}")
    elif len(cfg.sections) > 1:
        merged += f" · joint training: {_off('joint.enabled')}"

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
                              + "".join(f'<br><span class="warn">⚠ warning</span>: {_e(w)}' for w in dg.get("warnings") or []
                                        if "route timing" not in str(w) and "동선 시간" not in str(w))  # route timing warnings shown elsewhere (동선 시간 = old runs)
                              + (f" (threshold {_num((dg.get('far_from_prior_threshold') or {}).get('m'), '{:.2f}')} m)"
                                 if dg.get("far_from_prior_threshold") else "")
                              + (f", <b>{_e(dg['failed'])}</b>" if dg.get("failed") else "")
                              + (f'<br><span class="warn">⚠ route timing warning</span>: {_e(dg["route_timing"].get("message"))}'
                                 + (" (re-registered with re-split route)" if dg["route_timing"].get("retimed") else "")
                                 if (dg.get("route_timing") or {}).get("warn") else "") + "</li>")
    diag = ('<ul class="notes">' + "".join(diag_notes) + "</ul>" if diag_notes else f"<p>{NONE}</p>")
    photos = _photos_html(secs)

    wall_notes = []
    for s in secs:
        pj = s.get("planes")
        if pj:
            fit = pj.get("fit", [])
            nf = sum(1 for i in fit if i.get("source") in ("fit", "fit_scaled"))
            big = [i for i in fit if i.get("source") == "fit" and _isnum(i.get("shift_m")) and abs(i["shift_m"]) >= 0.05]
            txt = (f"{_e(s['name'])}: {nf} of {len(fit)} planes refit to registration points"
                   + (", planes off the floor plan by > 5 cm " + ", ".join(f"{_e(i['id'])} {i['shift_m'] * 100:+.0f}cm" for i in big)
                      if big else "")
                   + (f", {_num((pj.get('seed') or {}).get('n_added'))} seed points" if pj.get("seed") else "")
                   + (f', <b class="warn">⚠ scale warning</b>: {_e((pj.get("scale_check") or {}).get("message"))}'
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
    if wall_notes:
        walls_html = '<ul class="notes">' + "".join(wall_notes) + "</ul>"
    elif not cfg.walls.enabled:
        walls_html = f"<p>{_off('walls.enabled')}</p>"
    else:
        walls_html = f"<p>{NONE} (plan-coordinate registration only)</p>"

    from .snap import clean_summary
    clean_notes = []
    for s in secs:
        for r in s["runs"]:
            c = r.get("clean")
            if c:
                where = "plan coordinates, planes protected" if c.get("plan_coords") else "not plan coordinates, generic cleanup"
                clean_notes.append(f"<li>{_e(s['name'])} / {_e(r['name'])} ({_e(c.get('input'))} → splat_clean.ply, "
                                   f"{where}): {_e(clean_summary(c))}</li>")
    ce = cfg.cleanup.enabled
    if clean_notes:
        clean_html = '<ul class="notes">' + "".join(clean_notes) + "</ul>"
    elif ce is False or (ce == "auto" and cfg.train.trainer not in CLEANUP_AUTO_TRAINERS):
        clean_html = (f"<p>{_off('cleanup.enabled')}"
                      + (f' <span class="sub">(auto: off for {_e(cfg.train.trainer)})</span>' if ce == "auto" else "")
                      + "</p>")
    else:
        clean_html = f"<p>{NONE}</p>"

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
                    f"{_num(tr * 100 if _isnum(tr) else None, '{:.1f}')}%, PSNR {_num(f.get('psnr_train'), '{:.2f}')} dB (train) → "
                    f"{_num(fe.get('psnr'), '{:.2f}')} dB</li>")
    if ft_notes:
        ft_html = '<ul class="notes">' + "".join(ft_notes) + "</ul>"
    elif not cfg.finetune.enabled:
        ft_html = f"<p>{_off('finetune.enabled')}</p>"
    else:
        ft_html = f"<p>{NONE}</p>"

    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    qlim = cfg.qa.max_translucent
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark"><title>IndoorGS report · {_e(project.root.name)}</title>
<style>{CSS}</style></head><body><main>
<header><h1>IndoorGS report</h1><p class="sub">Project <b>{_e(project.root.name)}</b> · generated {now}. Paths are inside the project folder; commands run from the folder that
holds it.</p></header>
{summary_html(project, data)}
<h2>Sections</h2>{table}
<div class="sub notes">
<p><b>PSNR</b> (dB): how closely renders match images held out from training; higher is better. Real captures in
this project's tests scored about 23–29 dB (docs/TECH_REPORT.md). Shown only when a training ran with
<code>train.eval_split: true</code>.</p>
<p><b>Semi-transparent</b> = share of splats with opacity below 0.5 (a count only, not a see-through measure).
Per section, values above {TRANSLUCENT_WARN:.0%} are marked ⚠ as a caution: check walls up close in a viewer.
The quality check on the final file allows up to {qlim:.0%} (project.yaml <code>qa.max_translucent</code>);
Brush results are often around 85%.</p>
<p><b>Wall see-through (train views)</b> = area share of fitted wall cells seen by training cameras with coverage below 0.5
(ray-checked, plan-coordinate sections only). From training views, stacked semi-transparent splats look opaque,
so this reads low.</p>
<p><b>Novel-view see-through</b> = area share of fitted walls / floor with coverage below 0.5, seen from training cameras
shifted ±0.5 m sideways, ±0.3 m up/down, turned ±30° and tilted down (off-route, like VR);
in parentheses: coverage below 0.9 (over 10% see-through). Lower is better.</p>
<p><b>VR-view see-through</b> = share of rays with coverage below 0.5, counting only splats within ±5 cm of the plane,
looking at walls head-on and at the floor from eye heights 1.6 and 1.2 m around the walked route
(in parentheses: below 0.9, worst wall plane). Fog behind planes and mirror images below the floor do not count
as blocking (their depth is wrong in VR, so they look see-through). Normally higher than novel-view see-through.</p>
</div>
<h2>Image counts (how many went into training)</h2>{photos}
<h2>Registration check</h2>{diag}
<p class="sub">Reprojection error (px) = average distance in pixels between where a 3D point was seen and where the
camera pose projects it; lower is better.</p>
<h2>Wall flattening</h2>{walls_html}
<h2>Post-training cleanup</h2>{clean_html}
<p class="sub">Removed splats: open removed_clean.ply in the training folder. Needle splitting raises the splat count.</p>
<h2>Fine-tune after post-processing</h2>{ft_html}
<p class="sub">merge uses splat_ft.ply only if its settings and inputs match the current ones
(fine-tune again when inputs change).</p>
<h2>Space and camera positions</h2>{space}
<h2>Merge</h2><p>{merged}</p>
<h2>Final result and QA</h2>{final_html(data)}
</main></body></html>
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
    try:
        every = max(1, int(ev.get("eval_every") or 8))              # trainers hold out 1 in every 8 by default
    except (TypeError, ValueError):
        every = 8
    if es and not n_eval and used:
        n_eval = -(-used // every)       # LichtFeld does not report the count -> 1 in every N
    return {"frames": fr.get("count") if fr else (dg.get("total") if dg else None), "registered": reg,
            "before_recover": rv.get("registered_before"), "recovered": rv.get("recovered") if rv.get("applied") else 0,
            "recovered_unregistered": rv.get("recovered_unregistered"), "recovered_bad": rv.get("recovered_bad"),
            "removed_bad": rv.get("removed_bad"), "not_recovered": rv.get("rejected") or {},
            "recover_skipped": rv.get("skipped") or rv.get("failed") or rv.get("rejected_all"),
            "excluded": exc, "excluded_by": dg.get("excluded_by") or {}, "position_warnings": dg.get("position_warnings"),
            "used": used, "eval_split": es, "eval": n_eval, "train": (used - n_eval) if used is not None and n_eval is not None
            else None, "run": (latest or {}).get("name"), "eval_every": every}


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
               else f"{_num(c['eval'])} (1 in every {c['eval_every']})")
        rows.append(f'<tr><th scope="row">{_e(s["name"])}</th><td class="num">{_num(c["frames"])}</td>'
                    f'<td class="num">{_num(c["before_recover"])}</td><td class="num">{rec}</td>'
                    f'<td class="num">{_num(c["excluded"])}</td><td class="num">{_num(c["used"])}</td>'
                    f'<td class="num">{evs}</td><td class="num"><b>{_num(c["train"])}</b></td></tr>')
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
            li.append(f'<span class="warn">⚠ Neighbor-frame re-registration not used</span>: '
                      f'{_e(rv.get("failed") or rv.get("rejected_all"))}')
        if rv.get("rejected"):
            li.append(f"{sum(rv['rejected'].values())} images not recovered: {_e(reason_text(rv['rejected']))}"
                      + (f" ({_e(rv.get('rejected_where'))})" if rv.get("rejected_where") else "")
                      + " — possible holes in that segment")
        xin = ((rg.get("external") or {}).get("input") or {}) if isinstance(rg.get("external"), dict) else {}
        ndrop = int(xin.get("nonfinite_dropped") or 0) + int(xin.get("invalid_dropped") or 0)
        if ndrop:
            li.append(f'<span class="warn">⚠ External poses left out</span>: {_num(ndrop)} '
                      f'({_num(xin.get("nonfinite_dropped") or 0)} nan/inf, {_num(xin.get("invalid_dropped") or 0)} '
                      "not a rotation) — those images got no external pose")
        if c["excluded_by"]:
            li.append("Excluded by diagnose (by reason, overlaps counted in each): " + ", ".join(
                f"{_e(EXCL_LABEL.get(k, k))} {_num(v)}" for k, v in c["excluded_by"].items()))
        if c["position_warnings"]:
            li.append(f"{_num(c['position_warnings'])} images far from route/plan but kept (normal for a rough route; check in 3D)")
        att = [a for a in (rg.get("pass2_attempts") or []) if a.get("chosen")]
        loc = fold.where((att[0].get("fold") if att else None) or {})
        if rg.get("folded"):
            li.append('<span class="warn">⚠ Folded</span>: ' + _e("; ".join(att[0].get("why") or []) if att else "")
                      + (f" — segment {_e(loc)}" if loc else "") + " → check that segment in 3D")
        elif loc:
            li.append(f"Segment far from route (not folded): {_e(loc)}")
        rvc = (s.get("diagnose") or {}).get("revisit") or {}
        if rvc.get("warn"):
            li.append(f'<span class="warn">⚠ Revisit (place passed twice) mismatch</span>: {_e(rvc.get("message"))}')
        elif rvc.get("message"):
            li.append(_e(rvc["message"]))
        if li:
            notes.append(f"<li>{_e(s['name'])}<ul>" + "".join(f"<li>{x}</li>" for x in li) + "</ul></li>")
    if not rows:
        return f"<p>{NONE}</p>"
    return (_table("Image counts per section, from extraction to training",
                   ["Section", "Extracted", "Registered (first pass)", "Recovered from neighbor frames",
                    "Excluded by diagnose", "Final model", "Held out for eval", "Used for training"], rows)
            + ('<ul class="notes">' + "".join(notes) + "</ul>" if notes else "")
            + '<p class="sub">Registered (first pass) = before neighbor-frame re-registration; the Sections table shows '
              "Registered (final), after it. Final model = after recovery and diagnose exclusions. "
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
