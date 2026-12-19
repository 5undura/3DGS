// Results view: report / walls & cleanup (planes.json, walls.json, clean.json, repair.json) / face textures
import { api, toast, $, esc, T } from './util.js';

const BIG = 0.05;                  // highlight when off from the floor plan by more than this (m)
const rgb = h => { const m = /^#?([0-9a-f]{6})$/i.exec(String(h).trim()); const n = m ? parseInt(m[1], 16) : 0x888888; return [n >> 16, (n >> 8) & 255, n & 255]; };
let SRC_COLOR = null;            // photo / filled in / painted, from the --tex-* theme colours
const REASON = { camera: 'Near camera', detached: 'Detached', through: 'See-through', air: 'Floating', faint: 'Faint & large', big: 'Large', huge: 'Huge' };

const n0 = v => v == null ? '-' : Number(v).toLocaleString();
const f = (v, d = 1) => v == null || !isFinite(v) ? '-' : Number(v).toFixed(d);
const cm = v => v == null || !isFinite(v) ? '-' : (v * 100).toFixed(1);
const pct = v => v == null || !isFinite(v) ? '-' : (v * 100).toFixed(0) + '%';
const none = '<span class="muted">Not made yet: it appears after a build</span>';

export function initResults(state) {
  const R = { view: 'report', sec: null, run: null, data: null, tex: null, imgs: null };

  document.querySelectorAll('#result-views button').forEach(b => b.onclick = () => setView(b.dataset.view));
  // the report file stays light; a dark theme is overlaid only inside the GUI
  $('#report-frame').addEventListener('load', e => {
    const d = e.target.contentDocument; if (!d?.head) return;
    const st = d.createElement('style');
    st.textContent = `body{background:${T.bg};color:${T.text};font-size:13px}a{color:${T.acc}}
      h1,h2{color:${T.textHi}}.sub,th,.legend{color:${T.mute}}.none{color:${T.dim}}.warn{color:${T.bad}}
      th,td{border-bottom-color:${T.line}}th{background:${T.panel}}.lbl{fill:${T.label}}
      .map{border-color:${T.line};background:${T.bg}}.map polygon{fill:${T.roomFill};stroke:${T.room}}.map line{stroke:${T.scale}}`;
    d.head.appendChild(st);
  });
  $('#report-rebuild').onclick = () => { $('#report-frame').src = '/api/report?rebuild=1&_=' + Date.now(); };
  // the section list follows the project (sections added, renamed, removed since the page loaded); placeholders have no results
  function syncSections() {
    const secs = state.sectionNames ? state.sectionNames() : state.project.sections.filter(s => !s.placeholder).map(s => s.name);
    if (!secs.includes(R.sec)) { R.sec = secs[0] || null; R.run = null; R.tex = null; }
    const html = secs.map(s => `<option ${s === R.sec ? 'selected' : ''}>${esc(s)}</option>`).join('');
    const sel = $('#walls-section');
    if (sel.dataset.h !== html) { sel.innerHTML = html; sel.dataset.h = html; }
    if (R.sec) sel.value = R.sec;
  }
  syncSections();
  $('#walls-section').onchange = e => { R.sec = e.target.value; R.run = null; R.tex = null; load(); };
  $('#walls-run').onchange = e => { R.run = e.target.value; load(); };
  $('#walls-reload').onclick = () => load();
  $('#tex-overlay').onchange = drawTex;
  $('#tex-alpha').oninput = drawTex;

  function setView(v) {
    R.view = v;
    document.querySelectorAll('#result-views button').forEach(b => b.classList.toggle('on', b.dataset.view === v));
    $('#report-frame').classList.toggle('hidden', v !== 'report');
    $('#walls-panel').classList.toggle('hidden', v !== 'walls');
    $('#tex-panel').classList.toggle('hidden', v !== 'tex');
    $('#result-report-tools').classList.toggle('hidden', v !== 'report');
    $('#result-sec-tools').classList.toggle('hidden', v === 'report');
    $('#walls-run').classList.toggle('hidden', v !== 'walls');
    if (v === 'report' && !$('#report-frame').src) $('#report-frame').src = '/api/report?rebuild=1';
    if (v !== 'report') load();
  }

  async function load() {
    if (!R.sec) { $('#walls-panel').innerHTML = '<p class="muted">No sections yet</p>'; return; }
    try {
      R.data = await api(`/api/walls/${encodeURIComponent(R.sec)}` + (R.run ? `?run=${encodeURIComponent(R.run)}` : ''));
    } catch (e) { $('#walls-panel').innerHTML = `<p class="warn">${esc(e.message)}</p>`; return; }
    const d = R.data;
    $('#walls-run').innerHTML = d.runs.length ? d.runs.map(r => `<option ${r === d.run ? 'selected' : ''}>${esc(r)}</option>`).join('')
      : '<option value="">Not trained yet</option>';
    renderWalls(d);
    renderTexList(d);
  }

  // ---------- walls & cleanup ----------
  function renderWalls(d) {
    const errs = Object.values(d.errors || {});
    const files = d.files || {};
    const fileTags = [['walls', 'splat_walls'], ['clean', 'splat_clean'], ['repaired', 'splat_repaired'], ['removed', 'removed_clean']]
      .map(([k, n]) => `<span class="tag ${files[k] ? 'fit' : 'plan'}" title="${n}.ply">${{ walls: 'Wall snap', clean: 'Cleanup', repaired: 'Repair', removed: 'Removed splats' }[k]}: ${files[k] ? 'made' : 'not made'}</span>`).join(' ');
    $('#walls-panel').innerHTML = `
      ${errs.map(e => `<p class="warn small">${esc(e)}</p>`).join('')}
      <p class="small">${d.run ? `Training run <b>${esc(d.run)}</b> · ${fileTags}` : '<span class="muted">Not trained yet</span>'}</p>
      <h3 title="walls/planes.json">Walls fitted to the scan</h3>
      ${facesHtml(d.planes)}
      ${mapHtml(d.planes)}
      <div class="cards">
        ${snapHtml(d.snap, d.planes)}
        ${cleanHtml(d.clean, d.clean_summary)}
        ${repairHtml(d.repair)}
      </div>`;
  }

  function facesHtml(pj) {
    if (!pj) return `<p>${none}. <span class="muted small">Needs a floor plan, and Refit walls on in Build settings.</span></p>`;
    const fit = pj.fit || [];
    const FITTED = new Set(['fit', 'fit_scaled']);
    const nf = fit.filter(i => FITTED.has(i.source)).length;
    const sc = pj.scale_check && pj.scale_check.warn ? `<p class="small warn">Scale warning: ${esc(pj.scale_check.message || '')}</p>` : '';
    const rows = fit.map(i => {
      const big = Math.abs(i.shift_m || 0) >= BIG;
      return `<tr class="${big ? 'big' : ''}" title="${esc(i.reason || '')}"><td>${esc(i.id)}</td><td>${esc(i.kind || '')}</td>
        <td><span class="tag ${FITTED.has(i.source) ? 'fit' : 'plan'}">${i.source === 'fit' ? 'Scan' : i.source === 'fit_scaled' ? 'Scan (rescaled)' : 'Plan'}</span></td>
        <td class="num ${big ? 'warn' : ''}">${i.shift_m == null ? '-' : (i.shift_m * 100 >= 0 ? '+' : '') + (i.shift_m * 100).toFixed(1)}</td>
        <td class="num">${f(i.tilt_deg, 2)}${i.clamped ? ' <span class="muted small">clamped</span>' : ''}</td>
        <td class="num">${n0(i.n_points)}</td><td class="num">${pct(i.coverage)}</td>
        <td class="small muted">${esc(i.reason || '')}</td></tr>`;
    }).join('');
    return `${sc}<p class="small"><b>${nf}</b>/${fit.length} walls fitted to the scan${pj.seed ? ` · ${n0(pj.seed.n_added)} seed points` : ''}
      · <span class="warn">red rows</span> moved ${BIG * 100} cm or more from the plan</p>
      <table class="grid small"><tr><th>Wall</th><th>Type</th><th>From</th><th class="num">Moved (cm)</th><th class="num">Tilt (°)</th>
      <th class="num">Points</th><th class="num">Coverage</th><th>Note</th></tr>${rows || '<tr><td colspan="8" class="muted">None</td></tr>'}</table>`;
  }

  // plan walls (gray dashed) vs fitted planes (colored) + shift arrows (10x exaggerated)
  function mapHtml(pj) {
    if (!pj) return '';
    const seg = p => {
      if (p.kind !== 'wall' || !p.origin || !p.U || !p.size) return null;
      const a = [p.origin[0], p.origin[1]], b = [p.origin[0] + p.U[0] * p.size[0], p.origin[1] + p.U[1] * p.size[0]];
      return { id: p.id, a, b, m: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], n: p.n };
    };
    const plan = (pj.plan_planes || []).map(seg).filter(Boolean);
    const fitInfo = Object.fromEntries((pj.fit || []).map(i => [i.id, i]));
    const fitted = (pj.planes || []).map(seg).filter(s => s && ['fit', 'fit_scaled'].includes(fitInfo[s.id]?.source));
    if (!plan.length && !fitted.length) return '';
    const pts = [...plan, ...fitted].flatMap(s => [s.a, s.b]);
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const x0 = Math.min(...xs) - 1, x1 = Math.max(...xs) + 1, y0 = Math.min(...ys) - 1, y1 = Math.max(...ys) + 1;
    const k = Math.min(760 / Math.max(x1 - x0, 1e-6), 420 / Math.max(y1 - y0, 1e-6));
    const W = Math.max(200, (x1 - x0) * k), H = Math.max(140, (y1 - y0) * k);
    const X = x => ((x - x0) * k).toFixed(1), Y = y => ((y1 - y) * k).toFixed(1);
    const EX = 10;
    const color = s => { const v = Math.abs(s || 0); return v >= BIG ? T.bad : v >= 0.02 ? T.warn : T.ok; };
    const planById = Object.fromEntries(plan.map(s => [s.id, s]));
    let out = plan.map(s => `<line x1="${X(s.a[0])}" y1="${Y(s.a[1])}" x2="${X(s.b[0])}" y2="${Y(s.b[1])}" stroke="${T.mute}" stroke-width="1.5" stroke-dasharray="5 3"><title>${esc(s.id)} plan</title></line>`).join('');
    for (const s of fitted) {
      const i = fitInfo[s.id], c = color(i.shift_m);
      out += `<line x1="${X(s.a[0])}" y1="${Y(s.a[1])}" x2="${X(s.b[0])}" y2="${Y(s.b[1])}" stroke="${c}" stroke-width="2.5"><title>${esc(s.id)} ${(i.shift_m * 100).toFixed(1)} cm, ${f(i.tilt_deg, 2)}°</title></line>`;
      const p = planById[s.id];
      if (p && Math.abs(i.shift_m || 0) >= 0.005) {
        const dx = (s.m[0] - p.m[0]) * EX, dy = (s.m[1] - p.m[1]) * EX;
        const ax = p.m[0] + dx, ay = p.m[1] + dy;
        out += `<line x1="${X(p.m[0])}" y1="${Y(p.m[1])}" x2="${X(ax)}" y2="${Y(ay)}" stroke="${c}" stroke-width="1.5" marker-end="url(#arr-${c.slice(1)})"/>`;
        out += `<text x="${X(ax)}" y="${Y(ay)}" dx="4" dy="-3" font-size="10" fill="${c}">${(i.shift_m * 100).toFixed(0)}cm</text>`;
      }
    }
    const marks = [T.bad, T.warn, T.ok].map(c => c.slice(1)).map(c => `<marker id="arr-${c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="#${c}"/></marker>`).join('');
    const sc = `<line x1="10" y1="${H - 10}" x2="${(10 + k).toFixed(1)}" y2="${H - 10}" stroke="${T.text}" stroke-width="2"/><text x="10" y="${H - 15}" font-size="10">1 m</text>`;
    return `<svg class="wallmap" viewBox="0 0 ${W.toFixed(0)} ${H.toFixed(0)}" width="${W.toFixed(0)}" height="${H.toFixed(0)}"><defs>${marks}</defs>${out}${sc}</svg>
      <p class="small muted">Dashed grey: walls in the plan. Coloured: walls in the scan (green under 2 cm off, amber under 5 cm, red 5 cm or more). Arrows drawn ${EX}× longer.</p>`;
  }

  function snapHtml(w, pj) {
    const unfitted = ((pj || {}).fit || []).filter(i => i.source !== 'fit');
    const unf = unfitted.length ? `<p class="small">Walls kept from the plan (not used for snapping or repair):</p>
      <ul class="warnlist">${unfitted.map(i => `<li>${esc(i.id)}${i.reason ? ' · ' + esc(i.reason) : ''}</li>`).join('')}</ul>` : '';
    if (!w) return `<div class="card"><h4 title="walls.json">Wall snap</h4><p>${none}</p>${unf}</div>`;
    if (w.skipped) return `<div class="card"><h4 title="walls.json">Wall snap</h4><p class="warn small">Skipped: ${esc(w.skipped)}</p>${unf}</div>`;
    const fb = w.flatness_before || {}, fa = w.flatness_after || {};
    const skippedFaces = Object.entries((w.remove || {}).skipped_faces || {});
    const warns = w.warnings || [];
    return `<div class="card"><h4 title="walls.json">Wall snap</h4><dl class="kv">
      <dt title="RMS thickness of the splats on a wall">Wall thickness</dt><dd>${cm(fb.thick_m)} → <b>${cm(fa.thick_m)}</b> cm</dd>
      <dt>Snapped</dt><dd>${n0(w.n_moved)}</dd>
      <dt>Removed behind walls</dt><dd>${n0(w.n_removed)}</dd>
      <dt>Walls used</dt><dd>${(w.planes_used || []).length}</dd>
      <dt>Walls left alone</dt><dd>${skippedFaces.length ? skippedFaces.map(([k, v]) => `${esc(k)} <span class="muted">(${esc(v)})</span>`).join('<br>') : 'None'}</dd></dl>
      ${warns.length ? `<ul class="warnlist">${warns.map(x => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}${unf}</div>`;
  }

  function cleanHtml(c, summary) {
    if (!c) return `<div class="card"><h4 title="clean.json">Cleanup</h4><p>${none}</p></div>`;
    const rb = { ...((c.floaters || {}).removed_by || {}) };
    if ((c.huge || {}).n_removed) rb.huge = c.huge.n_removed;
    const rows = Object.entries(rb).filter(([, v]) => v).map(([k, v]) => `<dt>${esc(REASON[k] || k)}</dt><dd>${n0(v)}</dd>`).join('');
    const q0 = (c.quality_before || {}).count, q1 = (c.quality_after || {}).count;
    const nd = c.needles || {}, sh = c.sh || {};
    return `<div class="card"><h4 title="clean.json">Cleanup</h4>
      <p class="small muted" title="${esc(c.input || '')} → splat_clean.ply">${c.plan_coords ? 'In the plan frame: walls protected' : 'Not in the plan frame'}</p>
      <dl class="kv"><dt><b>Removed</b></dt><dd>${n0(Object.values(rb).reduce((a, b) => a + (b || 0), 0))}</dd>${rows}
      <dt>Thin splats split</dt><dd>${c.needles ? `${n0(nd.n_needles)} → ${n0(nd.n_pieces)} pieces` : 'off'}</dd>
      ${(c.huge || {}).n_split ? `<dt>Huge splats split</dt><dd>${n0(c.huge.n_split)}</dd>` : ''}
      <dt title="view-dependent colour (SH) toned down">Colour shimmer reduced</dt><dd>${c.sh ? n0(sh.n_damped) : 'off'}</dd>
      <dt>Splats</dt><dd>${n0(q0)} → <b>${n0(q1)}</b>${q0 ? ` (${((q1 / q0 - 1) * 100).toFixed(1)}%)` : ''}</dd></dl>
      ${summary ? `<p class="small muted">${esc(summary)}</p>` : ''}</div>`;
  }

  function repairHtml(r) {
    if (!r) return `<div class="card"><h4 title="repair.json">Hole repair</h4><p>${none}</p></div>`;
    const faces = Object.entries(r.faces || {});
    const nTexFaces = faces.filter(([, v]) => v.n_textured != null).length;
    const nTex = faces.reduce((a, [, v]) => a + (v.n_textured || 0), 0);
    const rows = faces.filter(([, v]) => v.hole_m2_before > 0 || v.n_added).map(([id, v]) => `<tr><td>${esc(id)}</td>
      <td class="num">${f(v.hole_m2_before, 2)} → ${f(v.hole_m2_after, 2)}</td><td class="num">${n0(v.n_added)}</td>
      <td class="num">${v.n_textured == null ? '-' : n0(v.n_textured)}</td></tr>`).join('');
    return `<div class="card"><h4 title="repair.json">Hole repair</h4>
      <dl class="kv"><dt>Holes (m²)</dt><dd>${f(r.hole_m2_before, 2)} → <b>${f(r.hole_m2_after, 2)}</b></dd>
      <dt>Splats added</dt><dd>${n0(r.n_added)}</dd>
      <dt>Colours from photos</dt><dd>${nTexFaces ? `${n0(nTex)} (${nTexFaces} walls)` : 'off'}</dd></dl>
      ${rows ? `<table class="grid small"><tr><th>Wall</th><th class="num">Holes (m²)</th><th class="num">Added</th><th class="num">From photos</th></tr>${rows}</table>` : '<p class="small muted">No holes to fill</p>'}</div>`;
  }

  // ---------- face textures ----------
  function renderTexList(d) {
    const list = d.textures || [];
    if (!list.some(t => t.name === R.tex)) R.tex = list[0]?.name || null;
    $('#tex-list').innerHTML = list.length ? list.map(t => {
      const s = t.stats || {};
      return `<button data-tex="${esc(t.name)}" class="${t.name === R.tex ? 'on' : ''}"><b>${esc(t.plane_id)}</b><br>
        <span class="muted">photo ${f(s.photo_m2, 2)} · filled in ${f(s.inpaint_m2, 2)} · painted ${f(s.manual_m2, 2)} m²</span></button>`;
    }).join('') : '<p class="muted small">No wall textures. Turn on Colours from photos in Build settings, then build.</p>';
    $('#tex-list').querySelectorAll('[data-tex]').forEach(b => b.onclick = () => { R.tex = b.dataset.tex; renderTexList(d); });
    loadTex(list.find(t => t.name === R.tex));
  }

  function loadImg(url) {
    return new Promise((ok, bad) => { const im = new Image(); im.onload = () => ok(im); im.onerror = () => bad(new Error('Could not load the image')); im.src = url; });
  }

  async function loadTex(t) {
    R.imgs = null;
    if (!t) { drawTex(); return; }
    const base = `/api/walls/${encodeURIComponent(R.sec)}/tex/`, bust = `?_=${Date.now()}`;
    try {
      const [img, src] = await Promise.all([loadImg(base + encodeURIComponent(t.name) + bust),
        t.src ? loadImg(base + encodeURIComponent(t.src) + bust) : Promise.resolve(null)]);
      R.imgs = { img, src, t, mask: src ? maskCanvas(src) : null };
    } catch (e) { toast(e.message, true); }
    $('#tex-overlay').disabled = !R.imgs?.mask;
    drawTex();
  }

  function maskCanvas(src) {
    SRC_COLOR ||= { 85: rgb(T.texPhoto), 170: rgb(T.texFill), 255: rgb(T.texPaint) };
    const c = document.createElement('canvas'); c.width = src.naturalWidth; c.height = src.naturalHeight;
    const g = c.getContext('2d'); g.drawImage(src, 0, 0);
    const im = g.getImageData(0, 0, c.width, c.height), p = im.data;
    for (let i = 0; i < p.length; i += 4) {
      const v = p[i], key = v > 212 ? 255 : v > 127 ? 170 : v > 42 ? 85 : 0, col = SRC_COLOR[key];
      if (col) { p[i] = col[0]; p[i + 1] = col[1]; p[i + 2] = col[2]; p[i + 3] = 255; } else p[i + 3] = 0;
    }
    g.putImageData(im, 0, 0);
    return c;
  }

  function drawTex() {
    const cv = $('#tex-canvas'), g = cv.getContext('2d');
    if (!R.imgs) { cv.width = 1; cv.height = 1; $('#tex-info').textContent = ''; return; }
    const { img, mask, t } = R.imgs;
    const k = Math.max(1, Math.floor(900 / Math.max(img.naturalWidth, 1)));        // small textures are upscaled by an integer factor
    cv.width = img.naturalWidth * k; cv.height = img.naturalHeight * k;
    g.imageSmoothingEnabled = false;
    g.drawImage(img, 0, 0, cv.width, cv.height);
    if (mask && $('#tex-overlay').checked) {
      g.globalAlpha = +$('#tex-alpha').value; g.drawImage(mask, 0, 0, cv.width, cv.height); g.globalAlpha = 1;
    }
    const size = t.size ? ` · ${f(t.size[0], 2)} × ${f(t.size[1], 2)} m` : '';
    $('#tex-info').textContent = `${t.name} · ${img.naturalWidth}×${img.naturalHeight}px${t.res ? ` · ${(t.res * 100).toFixed(1)} cm/px` : ''}${size}`;
  }

  return { show: sub => { syncSections(); setView(['report', 'walls', 'tex'].includes(sub) ? sub : R.view); } };
}
