// Single-screen (Photoshop-style) shell: top bar (file, build, result), left tools, center canvas, right layers/properties, bottom video timeline.
// Drag-and-drop handling, next-step guide, notices. Advanced features (stages & logs, post-processing settings, report/walls) live in dialogs.
import { api, toast, $, esc } from './util.js';
import { createEditor } from './editor.js';
import { createTimeline } from './timeline.js';
import { createImporter, planKind } from './importer.js';
import { initResults } from './results.js';
import { initSettings } from './settings.js';
import { roomPoly } from './model.js';

const VIDEO_EXT = ['mp4', 'mov', 'm4v', 'avi', 'mkv', 'mts', 'm2ts', 'webm'];
const STAGE_TXT = {
  extract: 'Extracting frames', prior: 'Computing route prior', poses: 'Estimating poses (LingBot)', register: 'Registering', diagnose: 'Dropping bad frames',
  walls: 'Fitting walls', train: 'Training', snap: 'Snapping to walls', cleanup: 'Cleaning up',
  repair: 'Filling holes', fill: 'Filling gaps', finetune: 'Finetuning', merge: 'Merging sections', report: 'Building report',
};
const STATE_TXT = { done: 'Done', todo: 'Pending', skip: 'Skipped', fail: 'Failed', running: 'Running' };
const EYE = '<svg viewBox="0 0 24 24"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
const EYE_OFF = '<svg viewBox="0 0 24 24"><path d="M3 3l18 18M10.6 5.1A10 10 0 0112 5c6.4 0 10 7 10 7a17 17 0 01-3.2 4M6.1 6.1C3.6 7.9 2 12 2 12s3.6 7 10 7a9.6 9.6 0 004.9-1.3"/></svg>';

const app = {
  project: null, status: null, runState: null, notices: [], view: 'plan', bgCfg: { opacity: 0.5 }, guideMini: null,
  toast,
};
window.indoorgs = app;          // for tests/debugging

app.sectionNames = () => (app.project?.sections || []).filter(s => !s.placeholder).map(s => s.name);
app.saveState = (msg, bad) => { const el = $('#save-state'); el.textContent = msg; el.style.color = bad ? 'var(--warn)' : ''; };
app.busy = msg => { $('#busy').classList.toggle('hidden', !msg); if (msg) $('#busy-msg').textContent = msg; };

async function main() {
  try { app.project = await api('/api/project'); }
  catch (e) { document.body.innerHTML = `<p class="warn" style="padding:24px">Failed to load project: ${esc(e.message)}</p>`; return; }
  try { Object.assign(app.bgCfg, JSON.parse(localStorage.getItem('indoorgs.bg.' + app.project.root) || '{}')); } catch { /* none */ }
  $('#proj-name').textContent = app.project.name;
  $('#proj-name').title = app.project.root;
  document.title = `${app.project.name} · IndoorGS`;
  app.timeline = createTimeline(app);
  app.editor = createEditor(app);
  app.importer = createImporter(app);
  initSettings();
  app.results = initResults(app);
  renderSummary(); renderTrustBar();   // first load too, not only after a project switch (P18-2)
  await app.editor.loadPlan();
  await app.editor.loadAllPaths();
  const first = (app.project.sections.find(s => !s.placeholder && s.has_path) || app.project.sections.find(s => !s.placeholder))?.name || null;
  await app.selectSection(first);
  app.loadBg();
  app.editor.setTool('select');
  app.editor.fit();
  bindUi();
  initRunDialog();
  pollStatus();
  loadNotices();
  api('/api/results/plys').then(j => { app.plys = j.plys; app.refreshGuide(); }).catch(() => {});
  app.saveState(app.editor.planExists ? 'Saved' : '');
}

// ---------- sections ----------
app.selectSection = async name => {
  const nd = app.editor.overlay;
  if (nd?.kind === 'nudge' && nd.section !== name) { app.editor.stopNudge(); if (app.editor.overlay) return; }
  await app.editor.loadSection(name);
  app.timeline.load(name);
  app.renderLayers();
};
async function reloadProject(selectName) {
  app.project = await api('/api/project');
  renderSummary(); renderTrustBar();
  await app.editor.loadAllPaths();
  if (selectName) await app.selectSection(selectName);
  app.renderLayers(); app.refreshGuide(); loadNotices(); pollStatus();
}

// ---------- program paths of a project made elsewhere (P18-2) ----------
// a run/probe refused because project.yaml's program paths changed since this page loaded: show the bar again
app.runError = async e => {
  toast(e.message, true);
  if (e.status !== 403 || !/not confirmed/.test(e.message)) return;
  try { app.project = await api('/api/project'); renderTrustBar(); } catch { /* the toast already says why */ }
};
function renderTrustBar() {
  const p = app.project, bar = $('#trust-bar');
  bar.classList.toggle('hidden', !p || p.trusted !== false);
  if (!p || p.trusted !== false) { bar.innerHTML = ''; return; }
  const rows = Object.entries(p.programs || {}).map(([k, v]) => `<code>${esc(k)}: ${esc(v)}</code>`).join('');
  bar.innerHTML = `<div class="fx"><span><b>This project runs these programs.</b> Builds and checks stay off until you
    confirm them. Trust only folders you made or got from someone you trust.${rows}</span>
    <button class="primary" id="trust-ok">Trust</button></div>`;
  $('#trust-ok').onclick = async () => {
    try { await api('/api/project/trust', { method: 'POST', body: { root: p.root, fingerprint: p.trust_fp } }); app.project.trusted = true; renderTrustBar(); toast('Program paths confirmed'); }
    catch (e) { toast(e.message, true); }
  };
}

// ---------- layers ----------
function secBadge(name) {
  const rows = (app.status?.rows || []).filter(r => r.section === name);
  if (!rows.length) return '';
  if (rows.some(r => r.state === 'running')) return '<span class="badge run">Running</span>';
  if (rows.some(r => r.state === 'fail')) return '<span class="badge fail">Failed</span>';
  const act = rows.filter(r => r.state !== 'skip'), done = act.filter(r => r.state === 'done').length;
  if (act.length && done === act.length) return '<span class="badge done">Done</span>';
  return done ? `<span class="badge todo">${done}/${act.length}</span>` : '<span class="badge todo">Pending</span>';
}
app.renderLayers = () => {
  const E = app.editor; if (!E) return;
  const secs = app.project.sections.filter(s => !s.placeholder);
  const selPlan = E.sel?.type === 'plan';
  let h = `<div class="layer ${selPlan ? 'sel' : ''}" data-layer="plan">
      <button class="eye ${E.vis.photo && E.vis.rooms ? '' : 'off'}" data-eye="plan" title="Show/hide floor plan">${E.vis.photo && E.vis.rooms ? EYE : EYE_OFF}</button>
      <span class="sw" style="background:#9a9a9a"></span>
      <span class="nm">Floor Plan<small>${E.model.rooms.length} rooms · ${E.model.doors.length} doors${app.project.has_plan_image ? ' · image underlay' : ''}</small></span>
    </div>`;
  h += secs.map(s => {
    const vis = E.vis.secs[s.name] !== false, sel = E.sec === s.name && !selPlan, d = E.paths[s.name];
    const sub = s.images ? 'Photo folder' : s.import_model ? 'Imported registration'
      : !s.video_exists ? '<span class="warn">No video</span>' : d?.stroke ? 'Route set' : 'No route';
    return `<div class="layer ${sel ? 'sel' : ''}" data-layer="${esc(s.name)}">
      <button class="eye ${vis ? '' : 'off'}" data-eye="${esc(s.name)}" title="Show/hide route">${vis ? EYE : EYE_OFF}</button>
      <span class="sw" style="background:${E.secColor(s.name)}"></span>
      <span class="nm">${esc(s.name)}<small>${sub}</small></span>${secBadge(s.name)}
    </div>`;
  }).join('');
  if (!secs.length) h += '<p class="small muted" style="padding:6px 10px">No videos. Drop a video file here.</p>';
  $('#layers').innerHTML = h;
  $('#layers').querySelectorAll('.layer').forEach(el => el.onclick = e => {
    if (e.target.closest('.eye')) return;
    const n = el.dataset.layer;
    if (n === 'plan') { E.select('plan', null); }
    else { E.sel = null; app.selectSection(n); }
  });
  $('#layers').querySelectorAll('[data-eye]').forEach(b => b.onclick = () => {
    const n = b.dataset.eye;
    if (n === 'plan') { const v = !(E.vis.photo && E.vis.rooms); E.vis.photo = v; E.vis.rooms = v; app.applyBg(); }
    else E.vis.secs[n] = E.vis.secs[n] === false;
    E.view.redraw(); app.renderLayers();
  });
};

// ---------- next-step guide ----------
app.refreshGuide = () => {
  const E = app.editor, el = $('#guide'); if (!E) return;
  const secs = app.project.sections.filter(s => !s.placeholder);
  const hasPlan = E.model.rooms.length > 0, hasVideo = secs.length > 0;
  // route-free sections (imported registration, LingBot without walking route) pick a captured room instead of drawing a route (merge places them there)
  const free = s => s.route_free && !E.paths[s.name]?.stroke;
  const routes = secs.filter(s => E.paths[s.name]?.stroke || free(s)).length;
  const needBends = secs.reduce((n, s) => n + (free(s) ? 0 : E.missingBends(s.name).length), 0);
  const st = app.status?.rows || [];
  const made = app.project.has_building || (st.length && st.filter(r => r.section !== '*').every(r => r.state === 'done' || r.state === 'skip'));
  const running = !!app.runState?.running;
  const steps = [
    { done: hasPlan, t: 'Import floor plan', sub: app.importer?.active() ? 'Review the draft, then Accept' : 'Drop a floor plan image. Rooms are detected automatically.', btn: ['Choose Image', () => $('#file-plan').click()] },
    { done: hasVideo, t: 'Add videos', sub: 'Each video becomes a section.', btn: ['Choose Video', () => $('#file-video').click()] },
    { done: hasVideo && routes === secs.length && !needBends, t: secs.length && secs.every(free) ? 'Set captured room per section' : 'Draw routes and checkpoints', sub: !hasVideo ? '' : routes < secs.length ? `${routes}/${secs.length} sections. Route tool (P)`
      : `${needBends} turns over 45° need a time. Set a checkpoint (M) at each red marker.`,
      btn: !hasVideo ? null : routes < secs.length ? ['Draw Route', () => E.setTool('path')] : ['Add Checkpoint', () => E.setTool('mark')], opt: true },
    { done: made, t: 'Build', sub: running ? 'Running…' : 'About 30-60 min per section', btn: !running && hasVideo ? ['Build', () => startMake()] : null },
  ];
  const now = steps.findIndex(s => !s.done);
  const mini = app.importer?.active() || (app.guideMini ?? now < 0);
  el.classList.toggle('mini', mini);
  el.innerHTML = `<h4>${now < 0 ? 'All done. Open the result above.' : `Step ${now + 1}/4`}<button id="guide-x" title="Collapse/expand">${mini ? 'Expand' : 'Collapse'}</button></h4>
    <ol>${steps.map((s, i) => `<li class="${s.done ? 'done' : i === now ? 'now' : ''}"><span class="ck">${s.done ? '✓' : i + 1}</span>
      <span>${s.t}${s.opt ? ' <span class="muted small">(recommended)</span>' : ''}${i === now && s.sub ? `<span class="sub">${s.sub}</span>` : ''}
      ${i === now && s.btn ? `<br><button data-g="${i}">${s.btn[0]}</button>` : ''}</span></li>`).join('')}</ol>`;
  $('#guide-x').onclick = () => { app.guideMini = !mini; app.refreshGuide(); };
  el.querySelectorAll('[data-g]').forEach(b => b.onclick = () => steps[+b.dataset.g].btn[1]());
  const hasRes = !!(app.project.has_building || app.plys?.length);
  $('#btn-result').classList.toggle('hidden', !hasRes);
  $('#v-result').classList.toggle('hidden', !hasRes);
  $('#timeline').classList.toggle('none', !app.sectionNames().length);
};

// ---------- notices ----------
async function loadNotices() {
  try { app.notices = (await api('/api/notices')).notices; } catch { app.notices = []; }
  app.renderNotices();
}
app.renderNotices = () => {
  const E = app.editor;
  const list = [...app.notices];
  for (const x of E?.issues || []) list.push({ level: x.level === 'error' ? 'error' : 'warn', text: `Floor plan: ${x.message}` });
  const rs = app.runState;
  if (rs && rs.finished && rs.ok === false && !app.notices.some(x => x.text.includes(' failed: '))) list.unshift({ level: 'error', text: `Build failed${rs.error ? ': ' + rs.error : ''}. See Advanced > Stages & Logs.` });
  const n = list.filter(x => x.level !== 'info').length;
  $('#notes-n').textContent = list.length;
  $('#notes').classList.toggle('empty', !list.length);
  $('#notes-btn').className = `notesbtn ${list.some(x => x.level === 'error') ? 'err' : n ? 'has' : ''}`;
  $('#notes-list').innerHTML = list.length ? list.map(x => `<p class="${x.level}">${esc(x.text)}</p>`).join('') : '<p class="info">No notices</p>';
  renderFixBar();
};

// ---------- manual fixes: folded frame range -> add checkpoint -> re-align this section; seam -> adjust position ----------
function renderFixBar() {
  const fx = app.notices.filter(x => x.fix && !app.fixHidden?.has(x.text)).slice(0, 3), bar = $('#fix-bar');
  bar.classList.toggle('hidden', !fx.length || app.view !== 'plan');
  const busy = !!app.runState?.running;
  bar.innerHTML = fx.map((x, i) => {
    const f = x.fix, seg = f.kind !== 'seam';
    const btns = seg ? `<button data-fx="${i}" data-a="show">Show Range</button>${f.path_changed ? `<button class="primary" data-fx="${i}" data-a="realign" ${busy ? 'disabled' : ''}>Re-align Section</button>` : ''}`
      : `<button data-fx="${i}" data-a="nudge">Adjust Position</button>`;
    return `<div class="fx"><span>${esc(x.text)}</span>${btns}<button data-fx="${i}" data-a="hide" title="Hide">×</button></div>`;
  }).join('');
  bar.querySelectorAll('[data-fx]').forEach(b => b.onclick = () => {
    const x = fx[+b.dataset.fx], f = x.fix;
    if (b.dataset.a === 'show') app.showFix(f);
    else if (b.dataset.a === 'realign') app.realign(f.section);
    else if (b.dataset.a === 'nudge') app.editor.startNudge(f.section);
    else { (app.fixHidden ||= new Set()).add(x.text); renderFixBar(); }
  });
}
app.showFix = async f => {
  const E = app.editor;
  if (E.overlay?.kind === 'nudge') E.stopNudge();
  if (E.sec !== f.section) await app.selectSection(f.section);
  E.vis.secs[f.section] = true;
  app.timeline.setRange(f.t0 != null ? [f.t0, f.t1 ?? f.t0] : null);
  if (f.t0 != null) app.timeline.seek(f.t0);
  E.setTool('mark');
  E.setFocus({ section: f.section, t0: f.t0, t1: f.t1, range: f.range });
  toast(f.t0 != null ? `Frames ${f.range} = ${app.timeline.fmt(f.t0)}~${app.timeline.fmt(f.t1 ?? f.t0)}. Click your position on the route.`
    : 'Video time not found for this range. Check frames/done.json.', f.t0 == null);
};
app.pathSaved = name => { if (app.notices.some(x => x.fix?.section === name)) loadNotices(); };
app.offsetSaved = () => { loadNotices(); pollStatus(); };
app.realign = async section => {
  const E = app.editor;
  if (E.hasUnsaved()) await E.saveNow();
  let plan;
  try { plan = await api(`/api/run/plan?section=${encodeURIComponent(section)}&realign=1`); } catch (e) { toast(e.message, true); return; }
  if (!plan.ok) { toast(plan.reason, true); return; }
  if (!confirm(`Re-align this section (keeps features and matches):\n\n${plan.text}\n\nStart?`)) return;
  try {
    await api('/api/run/realign', { method: 'POST', body: { section } });
    toast('Re-align started. Keep this window open.');
    E.setFocus(null); app.timeline.setRange(null);
    pollStatus();
  } catch (e) { app.runError(e); }
};

// ---------- underlay (floor plan image) ----------
// position/scale in plan.json source.image_align; opacity stored in this browser only
let bgImg = null;
function bgAlign() {
  const a = app.editor.model.source?.image_align, h = bgImg?.naturalHeight || 0;
  if (a?.px_per_m > 0 && Array.isArray(a.origin_px)) return { pxPerM: a.px_per_m, x: -a.origin_px[0] / a.px_per_m, y: (a.origin_px[1] - h) / a.px_per_m };
  return { pxPerM: app.bgCfg.pxPerM || 50, x: app.bgCfg.x || 0, y: app.bgCfg.y || 0 };
}
app.saveBgCfg = () => { try { localStorage.setItem('indoorgs.bg.' + app.project.root, JSON.stringify(app.bgCfg)); } catch { /* ignore */ } };
app.applyBg = () => {
  const E = app.editor;
  if (E.overlay) return;
  E.view.bg = bgImg && E.vis.photo ? { img: bgImg, opacity: app.bgCfg.opacity, ...bgAlign() } : null;
  E.view.redraw();
};
app.loadBg = () => {
  if (!app.project.has_plan_image) { bgImg = null; app.applyBg(); return; }
  const img = new Image();
  img.onload = () => { bgImg = img; app.applyBg(); if (!app.editor.model.rooms.length) app.editor.fit(); };
  img.src = '/api/plan/image?t=' + Date.now();
};
app.bgAlignForm = el => {
  if (!el) return;
  if (!bgImg) { el.innerHTML = '<span class="small muted">No underlay</span>'; return; }
  const al = bgAlign(), r3 = v => Math.round(v * 1000) / 1000;
  el.innerHTML = `<label>px / m</label><input type="number" step="1" data-b="pxPerM" value="${r3(al.pxPerM)}">
    <label>Origin X</label><input type="number" step="0.1" data-b="x" value="${r3(al.x)}">
    <label>Origin Y</label><input type="number" step="0.1" data-b="y" value="${r3(al.y)}">`;
  el.querySelectorAll('input').forEach(i => i.onchange = () => {
    const n = parseFloat(i.value); if (isNaN(n) || (i.dataset.b === 'pxPerM' && n <= 0)) return;
    const a = bgAlign(); a[i.dataset.b] = n;
    const h = bgImg.naturalHeight;
    app.editor.model.source = { ...app.editor.model.source, image_align: { px_per_m: a.pxPerM, origin_px: [r3(-a.x * a.pxPerM), r3(h + a.y * a.pxPerM)], flip_y: true } };
    app.editor.saveNow(); app.applyBg();
  });
};

// ---------- center view: plan / 3D / result ----------
let three = null;
async function ensure3d() {
  if (three) return three;
  $('#view3d-msg').textContent = 'Loading 3D…';
  try {
    const mod = await import('./preview3d.js');
    three = await mod.createPreview($('#view3d'));
    $('#view3d-msg').textContent = '';
  } catch (e) {
    console.warn(e);
    $('#view3d-msg').textContent = '3D view unavailable (three.js needs internet). Plan editing still works.';
    three = null;
  }
  return three;
}
app.update3d = () => { if (three && app.view === '3d') three.update(app.editor.model); };
async function setView(v) {
  app.view = v;
  document.querySelectorAll('#viewseg button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  $('#view3d').classList.toggle('hidden', v === 'plan');
  $('#view3d-bar').classList.toggle('hidden', v !== 'result');
  $('#hint').classList.toggle('hidden', v !== 'plan');
  $('#guide').classList.toggle('hidden', v !== 'plan');
  renderFixBar();
  if (v === 'plan') return;
  const t = await ensure3d(); if (!t) return;
  if (v === '3d') { t.showPoints(null); t.update(app.editor.model); $('#view3d-msg').textContent = app.editor.model.rooms.length ? '' : 'No rooms'; }
  else await showResult();
}
async function showResult() {
  try { app.plys = (await api('/api/results/plys')).plys; } catch { app.plys = []; }
  const pick = $('#ply-pick');
  if (!app.plys.length) { $('#view3d-msg').textContent = 'No result yet. Click Build.'; pick.innerHTML = ''; three?.showPoints(null); three?.update({ rooms: [], doors: [] }); return; }
  const prev = pick.value;
  pick.innerHTML = app.plys.map(p => `<option value="${esc(p.path)}">${esc(p.label)}</option>`).join('');
  if (app.plys.some(p => p.path === prev)) pick.value = prev;
  await loadPly(pick.value);
}
async function loadPly(path) {
  $('#view3d-msg').textContent = 'Loading result…'; $('#ply-info').textContent = '';
  try {
    const res = await fetch(`/api/results/points?path=${encodeURIComponent(path)}&n=200000`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.status);
    const buf = await res.arrayBuffer();
    const n = three.showPoints(buf);
    three.update(app.editor.model, { wire: true });
    $('#ply-info').textContent = `${n.toLocaleString()} points (downsampled) · ${path}`;
    $('#view3d-msg').textContent = '';
  } catch (e) { $('#view3d-msg').textContent = `Load failed: ${e.message}`; }
}

// ---------- add video ----------
function uploadVideo(file) {
  return new Promise((ok, bad) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `/api/videos/upload?filename=${encodeURIComponent(file.name)}`);
    xhr.upload.onprogress = e => { if (e.lengthComputable) app.busy(`Copying video… ${file.name} ${Math.round(e.loaded / e.total * 100)}%`); };
    xhr.onload = () => { let j = {}; try { j = JSON.parse(xhr.responseText); } catch { /* none */ } xhr.status < 300 ? ok(j) : bad(new Error(j.detail || xhr.status)); };
    // the server may refuse a big upload early (507 low disk / 413) and the browser then sees only a reset connection
    xhr.onerror = () => bad(new Error('Upload failed (connection closed: check free disk space on the project drive)'));
    xhr.send(file);
  });
}
async function addVideos(files) {
  let last = null;
  for (const f of files) {
    app.busy(`Copying video… ${f.name}`);
    try { const j = await uploadVideo(f); last = j.name; toast(`Section "${j.name}" added`); }
    catch (e) { toast(`${f.name}: ${e.message}`, true); }
  }
  app.busy(null);
  if (last) { await reloadProject(last); app.editor.setTool('path'); }
}
async function handleFiles(files) {
  const vids = [], plans = [];
  for (const f of files) {
    const ext = f.name.split('.').pop().toLowerCase();
    if (VIDEO_EXT.includes(ext)) vids.push(f); else if (planKind(f.name)) plans.push(f);
    else toast(`Unsupported file: ${f.name}`, true);
  }
  if (plans.length) await app.importer.importFile(plans[0]);
  if (vids.length) await addVideos(vids);
}

// ---------- build (run) ----------
async function startMake(section = null, until = null) {
  const E = app.editor;
  if (!app.sectionNames().length) { toast('Add a video first', true); return; }
  if (E.hasUnsaved()) await E.saveNow();
  const noRoute = app.project.sections.filter(s => !s.placeholder && !E.paths[s.name]?.stroke).map(s => s.name);
  const needT = app.project.sections.filter(s => !s.placeholder && (!section || s.name === section))
    .map(s => [s.name, E.missingBends(s.name).length]).filter(x => x[1] > 0);
  if (needT.length) {
    toast(`Turns missing checkpoint times: ${needT.map(([n, k]) => `${n} (${k})`).join(', ')}. Set checkpoints (M) at the red markers.`, true);
    if (needT.some(x => x[0] === E.sec) || !E.sec) E.setTool('mark'); else app.selectSection(needT[0][0]);
    return;
  }
  if (noRoute.length && E.model.rooms.length && !confirm(`Sections without a route: ${noRoute.join(', ')}\nRoutes improve results. Build anyway?`)) return;
  // pre-run check: stages and rough time (an interrupted registration restarts from scratch and takes hours)
  let plan = null;
  try {
    const q = new URLSearchParams();
    if (section) q.set('section', section);
    if (until) q.set('until', until);
    plan = await api('/api/run/plan?' + q.toString());
  } catch (e) { toast(e.message, true); return; }
  if (!plan.sections.length) { toast('Nothing to do'); return; }
  const warn = plan.long ? '\n\nRegistration restarts from scratch and may take hours.' : '';
  if (!confirm(`Run plan:\n\n${plan.text}${warn}\n\nStart?`)) return;
  try {
    await api('/api/run', { method: 'POST', body: { section, until } });
    toast('Build started. Keep this window open.');
    pollStatus();
  } catch (e) { app.runError(e); }
}
let pollT = 0;
async function pollStatus() {
  clearTimeout(pollT);
  try {
    const [st, rs] = await Promise.all([api('/api/status'), api('/api/run/state')]);
    const was = app.runState?.running;
    app.status = st; app.runState = rs;
    renderRun();
    if (was && !rs.running) { toast(rs.ok ? 'Build complete' : 'Build stopped. See notices.', !rs.ok); await reloadProject(app.editor.sec); }
    app.renderLayers();
    if ($('#dlg-run').open) refreshRunDialog(st, rs);
  } catch { $('#run-msg').textContent = 'Server disconnected'; }
  pollT = setTimeout(pollStatus, app.runState?.running ? 2000 : 8000);
}
function renderRun() {
  const st = app.status, rs = app.runState;
  const rows = st.rows.filter(r => r.state !== 'skip'), done = rows.filter(r => r.state === 'done').length;
  const pct = rows.length ? Math.round(done / rows.length * 100) : 0;
  const bar = $('#run-bar');
  bar.style.width = `${pct}%`;
  bar.className = rs.running ? 'run' : st.rows.some(r => r.state === 'fail') ? 'fail' : '';
  let msg;
  if (rs.running) {
    const lastStart = [...(rs.lines || [])].reverse().map(l => l.match(/\] (\w+): (start|rerun|시작|다시 돌림)/)).find(Boolean);  // stage start lines from stages/base.py (Korean = old logs)
    const runRow = st.rows.find(r => r.state === 'running');
    const stage = runRow?.stage || lastStart?.[1];
    const k = done + 1;
    msg = `${STAGE_TXT[stage] || 'Preparing'}${runRow && runRow.section !== '*' ? ` (${runRow.section})` : ''}… ${Math.min(k, rows.length)}/${rows.length}`;
    if (rs.cancel_requested) msg = 'Stopping…';
  } else if (!app.sectionNames().length) msg = 'Add a video to start';
  else if (rows.length && done === rows.length) msg = 'Done';
  else if (st.rows.some(r => r.state === 'fail')) msg = `Failed (${done}/${rows.length}) · Build to resume`;
  else msg = done ? `${done}/${rows.length} done · Build to resume` : 'Ready';
  $('#run-msg').textContent = msg;
  document.querySelector('.runtxt').classList.toggle('idle', !rs.running && !done && !st.rows.some(r => r.state === 'fail'));
  $('#btn-make').classList.toggle('hidden', !!rs.running);
  $('#btn-stop').classList.toggle('hidden', !rs.running);
  $('#btn-make').disabled = !app.sectionNames().length;
  app.renderNotices(); app.refreshGuide();
}

// ---------- advanced: stages & logs ----------
let curLog = '';
function initRunDialog() {
  $('#run-until').innerHTML += app.project.stages.map(s => `<option value="${s}">${s} · ${STAGE_TXT[s] || ''}</option>`).join('');
  $('#run-all').onclick = () => startMake(null, $('#run-until').value || null);
  $('#run-log').onchange = e => { curLog = e.target.value; refreshLog(); };
}
async function refreshRunDialog(st, rs) {
  const secs = [...new Set(st.rows.map(r => r.section))];
  const cell = Object.fromEntries(st.rows.map(r => [`${r.section}|${r.stage}`, r]));
  $('#run-grid').innerHTML = `<tr><th>Section</th>${st.stages.map(s => `<th style="text-align:center" title="${STAGE_TXT[s] || ''}">${s}</th>`).join('')}<th></th></tr>` +
    secs.map(sec => `<tr><td>${sec === '*' ? '<span class="muted">All</span>' : esc(sec)}</td>${st.stages.map(s => {
      const r = cell[`${sec}|${s}`];
      if (!r) return '<td class="cell"></td>';
      const tip = r.stale ? `Settings changed since: ${r.stale}. Run from here again to redo it` : r.log ? 'View log' : '';
      return `<td class="cell s-${r.state}" ${r.log ? `data-log="${esc(r.log)}"` : ''} ${tip ? `title="${esc(tip)}"` : ''}>${STATE_TXT[r.state] || r.state}${r.stale ? '*' : ''}</td>`;
    }).join('')}<td>${sec === '*' ? '' : `<button data-run="${esc(sec)}" ${st.running ? 'disabled' : ''}>Run Section</button>`}</td></tr>`).join('');
  $('#run-grid').querySelectorAll('[data-run]').forEach(b => b.onclick = () => startMake(b.dataset.run, $('#run-until').value || null));
  $('#run-grid').querySelectorAll('[data-log]').forEach(td => td.onclick = () => { curLog = td.dataset.log; refreshLog(); });
  $('#run-all').disabled = st.running;
  $('#run-state').textContent = rs.running ? `Running (${rs.section || 'all'}${rs.until ? ` · until ${rs.until}` : ''}, started ${rs.started})`
    : rs.finished ? `Last run: ${rs.ok ? 'OK' : 'Failed'} · ${rs.finished}${rs.error ? ' · ' + rs.error : ''}` : '';
  let logs = [];
  try { logs = await api('/api/logs'); } catch { /* none */ }
  const names = logs.map(l => l.name);
  if (!curLog || (!names.includes(curLog) && names.length)) curLog = names[0] || '';
  $('#run-log').innerHTML = names.length ? names.map(n => `<option ${n === curLog ? 'selected' : ''}>${esc(n)}</option>`).join('') : '<option value="">No logs</option>';
  if ($('#run-follow').checked) await refreshLog(rs);
}
async function refreshLog(rs) {
  const pre = $('#run-log-text');
  let lines = [];
  if (curLog) { try { lines = (await api(`/api/logs/${encodeURIComponent(curLog)}?n=300`)).lines; } catch (e) { lines = [e.message]; } }
  else if (rs?.lines?.length) lines = rs.lines;
  const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 4;
  pre.textContent = lines.join('\n') || 'Empty log';
  if (atEnd) pre.scrollTop = pre.scrollHeight;
}

function renderSummary() {
  const p = app.project, tool = v => v ? esc(v) : '<span class="muted">none</span>';
  const rows = [
    ['Folder', esc(p.root)], ['GPU', esc(p.gpu_profile)], ['Training', `${esc(p.train.trainer)} · ${esc(p.train.preset)}`],
    ['Registration', `${esc(p.register.matcher)} · ${esc(p.register.mapper)} · floor plan prior ${p.register.use_floorplan_prior ? 'on' : 'off'}`],
    ['Extraction', `max frames ${p.extract.max_frames > 0 ? p.extract.max_frames : 'unlimited'} · min_diff ${p.extract.min_diff} · sharp_ratio ${p.extract.sharp_ratio}`],
    ['COLMAP', tool(p.tools.colmap)], ['Brush', tool(p.tools.brush)], ['LichtFeld', tool(p.tools.lichtfeld)],
    ['Sections', p.sections.filter(s => !s.placeholder).map(s => (s.images || s.import_model) ? `${esc(s.name)} <span class="muted">${s.images ? 'photos ' + esc(s.images) : 'imported ' + esc(s.import_model)}</span>` : `${esc(s.name)} <span class="${s.video_exists ? 'muted' : 'warn'}">${esc(s.video)}${s.video_exists ? '' : ' (missing)'}</span>`).join('<br>') || '-'],
  ];
  $('#proj-summary').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
}

// ---------- menu, shortcuts, drag and drop ----------
function act(a) {
  const E = app.editor;
  ({
    open: () => { $('#open-cur').textContent = app.project.root; $('#dlg-open').showModal(); },
    'import-plan': () => $('#file-plan').click(),
    'add-video': () => $('#file-video').click(),
    'add-video-path': () => $('#dlg-vpath').showModal(),
    save: async () => { await E.saveNow(); toast('Saved'); },
    settings: () => $('#dlg-settings').showModal(),
    'run-detail': () => { $('#dlg-run').showModal(); refreshRunDialog(app.status, app.runState); },
    results: () => { $('#dlg-results').showModal(); app.results.show(); },
    undo: E.undoAct, redo: E.redoAct, delete: E.del, fit: E.fit,
  })[a]?.();
}
function bindUi() {
  const E = app.editor;
  document.querySelectorAll('.menu').forEach(m => {
    m.querySelector('.menubtn').onclick = e => { e.stopPropagation(); const o = m.classList.contains('open'); document.querySelectorAll('.menu').forEach(x => x.classList.remove('open')); m.classList.toggle('open', !o); };
    m.querySelectorAll('[data-act]').forEach(b => b.onclick = () => { m.classList.remove('open'); act(b.dataset.act); });
  });
  document.addEventListener('click', () => document.querySelectorAll('.menu').forEach(x => x.classList.remove('open')));
  document.querySelectorAll('dialog [data-close]').forEach(b => b.onclick = () => b.closest('dialog').close());
  $('#btn-make').onclick = () => startMake();
  $('#btn-stop').onclick = async () => {
    if (!confirm('Stop? The current stage restarts next time; finished stages are kept.')) return;
    try { await api('/api/run/cancel', { method: 'POST' }); toast('Stopping…'); pollStatus(); } catch (e) { toast(e.message, true); }
  };
  $('#btn-result').onclick = () => setView('result');
  $('#btn-add-video').onclick = () => $('#file-video').click();
  $('#file-plan').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) app.importer.importFile(f); };
  $('#file-video').onchange = e => { const fs = [...e.target.files]; e.target.value = ''; if (fs.length) addVideos(fs); };
  document.querySelectorAll('#viewseg button').forEach(b => b.onclick = () => setView(b.dataset.v));
  $('#ply-pick').onchange = e => loadPly(e.target.value);
  $('#notes-btn').onclick = () => $('#notes-list').classList.toggle('hidden');
  // open / new
  const sw = async create => {
    const path = $('#open-path').value.trim(); if (!path) { toast('Enter a folder path', true); return; }
    if (E.hasUnsaved()) await E.saveNow();
    try { await api('/api/project/switch', { method: 'POST', body: { path, create } }); location.reload(); }
    catch (e) { toast(e.message, true); }
  };
  $('#open-new').onclick = () => sw(true);
  $('#open-go').onclick = () => sw(false);
  $('#vpath-go').onclick = async () => {
    try {
      const j = await api('/api/sections/add', { method: 'POST', body: { video: $('#vpath').value, name: $('#vpath-name').value.trim() || null } });
      $('#dlg-vpath').close(); toast(`Section "${j.name}" added` + (j.note ? `. ${j.note}` : '')); await reloadProject(j.name); E.setTool('path');
    } catch (e) { toast(e.message, true); }
  };
  // drag and drop: anywhere on the window
  let dragN = 0;
  const hasFiles = e => [...(e.dataTransfer?.types || [])].includes('Files');
  window.addEventListener('dragenter', e => { if (!hasFiles(e)) return; e.preventDefault(); dragN++; $('#drop').classList.remove('hidden'); });
  window.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('dragleave', () => { if (--dragN <= 0) { dragN = 0; $('#drop').classList.add('hidden'); } });
  window.addEventListener('drop', e => { if (!hasFiles(e)) return; e.preventDefault(); dragN = 0; $('#drop').classList.add('hidden'); handleFiles([...e.dataTransfer.files]); });
  // shortcuts (Photoshop-like)
  const keyTool = Object.fromEntries([['v', 'select'], ['r', 'room'], ['d', 'door'], ['w', 'wand'], ['p', 'path'], ['m', 'mark'], ['s', 'scope'], ['h', 'hand'], ['z', 'zoom']]);
  document.addEventListener('keydown', e => {
    if (document.querySelector('dialog[open]')) return;
    const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName);
    const k = e.key.toLowerCase(), mod = e.ctrlKey || e.metaKey;
    if (mod && k === 's') { e.preventDefault(); act('save'); return; }
    if (mod && k === 'o') { e.preventDefault(); act('import-plan'); return; }
    if (typing) return;
    if (mod && k === 'z') { e.preventDefault(); e.shiftKey ? E.redoAct() : E.undoAct(); return; }
    if (mod && k === 'y') { e.preventDefault(); E.redoAct(); return; }
    if (mod && (k === '0')) { e.preventDefault(); E.fit(); return; }
    if (mod && (k === '=' || k === '+')) { e.preventDefault(); E.view.zoom(1.25); return; }
    if (mod && k === '-') { e.preventDefault(); E.view.zoom(0.8); return; }
    if (mod) return;
    if (e.key === ' ') {
      e.preventDefault();
      if (!E.space) { E.space = true; E.view.c.style.cursor = 'grab'; }
      return;
    }
    if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); E.del(); return; }
    if (e.key === 'Escape') { if (E.overlay?.kind === 'nudge') { E.stopNudge(); return; } if (app.importer.active()) app.importer.cancel(); E.select(null); E.setTool('select'); return; }
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { app.timeline.seek(app.timeline.time() + (e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 5 : 0.5)); return; }
    if (k === 'k') { app.timeline.togglePlay(); return; }
    if (keyTool[k]) E.setTool(keyTool[k]);
  });
  document.addEventListener('keyup', e => {
    if (e.key === ' ' && E.space) {
      E.space = false; E.view.c.style.cursor = E.view.cursor || '';
      if (!E.spaceDragged) { /* short press toggles play/pause */ app.timeline.togglePlay(); }
      E.spaceDragged = false;
    }
  });
  E.view.c.addEventListener('pointerdown', () => { if (E.space) E.spaceDragged = true; });
  window.addEventListener('beforeunload', e => { if (E.hasUnsaved()) { E.saveNow(); e.preventDefault(); e.returnValue = ''; } });
  window.addEventListener('resize', () => app.refreshGuide());
}

main();
