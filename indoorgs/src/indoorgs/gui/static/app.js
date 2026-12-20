// Single-screen shell: top bar (menu, build, result), left tools, centre canvas, right panel (next step, layers,
// properties), bottom video timeline. Drag and drop, notices, build progress. Advanced views live in dialogs.
import { api, apiFetch, toast, ask, askText, icon, $, esc, sentence, fmtBytes, fmtMinutes, setRoot, rootHeader } from './util.js';
import { createEditor } from './editor.js';
import { createTimeline } from './timeline.js';
import { createImporter, planKind } from './importer.js';
import { initResults } from './results.js';
import { initSettings } from './settings.js';

const VIDEO_EXT = ['mp4', 'mov', 'm4v', 'avi', 'mkv', 'mts', 'm2ts', 'webm'];
const STAGE_TXT = {
  extract: 'Extracting frames', prior: 'Reading the route', poses: 'Fast poses (LingBot)', register: 'Registering frames', diagnose: 'Dropping bad frames',
  walls: 'Fitting walls', train: 'Training', snap: 'Snapping to walls', cleanup: 'Cleaning up',
  repair: 'Filling holes', fill: 'Filling gaps', finetune: 'Finetuning', merge: 'Merging sections', link: 'Linking sections',
  joint: 'Joint training', qa: 'Quality check', report: 'Writing the report',
};
const STAGE_SHORT = {
  extract: 'Frames', prior: 'Route', poses: 'Fast poses', register: 'Register', diagnose: 'Bad frames', walls: 'Walls', train: 'Train',
  snap: 'Snap', cleanup: 'Cleanup', repair: 'Holes', fill: 'Gaps', finetune: 'Finetune', merge: 'Merge', link: 'Link', joint: 'Joint', qa: 'Check', report: 'Report',
};
const STATE_TXT = { done: 'Done', todo: 'To do', skip: 'Skipped', fail: 'Failed', running: 'Running' };
const EYE = '<svg viewBox="0 0 24 24"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
const EYE_OFF = '<svg viewBox="0 0 24 24"><path d="M3 3l18 18M10.6 5.1A10 10 0 0112 5c6.4 0 10 7 10 7a17 17 0 01-3.2 4M6.1 6.1C3.6 7.9 2 12 2 12s3.6 7 10 7a9.6 9.6 0 004.9-1.3"/></svg>';
const LS = { recent: 'indoorgs.recent', skipPlan: 'indoorgs.skipPlan.', guide: 'indoorgs.guideHidden' };
const lsGet = (k, d = null) => { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } };

const app = {
  project: null, status: null, runState: null, notices: [], view: 'plan', bgCfg: { opacity: 0.5 }, plys: [],
  toast,
};
window.indoorgs = app;          // for tests/debugging

app.sectionNames = () => (app.project?.sections || []).filter(s => !s.placeholder).map(s => s.name);
const realSections = () => (app.project?.sections || []).filter(s => !s.placeholder);
const inputOk = s => !!(s.images || s.import_model || s.video_exists);
const demoGap = s => !!(app.project?.demo && !inputOk(s));     // example project: the video is absent on purpose
// narrow windows hide #save-state: a failed save is then also a toast (once per distinct message)
let lastSaveErr = '';
app.saveState = (msg, bad) => {
  const el = $('#save-state'); el.textContent = msg; el.style.color = bad ? 'var(--warn)' : '';
  if (!bad) { lastSaveErr = ''; return; }
  if (msg !== lastSaveErr && !el.offsetParent) toast(msg, true);
  lastSaveErr = msg;
};
// save before an action that reads the saved files; false (and a toast) when that failed
async function savedFirst(why) {
  if (!app.editor.hasUnsaved()) return true;
  const m = await app.editor.saveNow();
  if (m?.length) { toast(`Not saved: ${m.join(' · ')}. ${why}`, true); return false; }
  return true;
}
app.busy = msg => { $('#busy').classList.toggle('hidden', !msg); if (msg) $('#busy-msg').textContent = msg; };

async function main() {
  try { app.project = await api('/api/project'); setRoot(app.project.root); }
  catch (e) { document.body.innerHTML = `<p class="warn" style="padding:24px">Could not load the project: ${esc(e.message)}</p>`; return; }
  try { Object.assign(app.bgCfg, JSON.parse(localStorage.getItem('indoorgs.bg.' + app.project.root) || '{}')); } catch { /* none */ }
  $('#proj-name').textContent = app.project.name;
  $('#proj-name').title = app.project.root;
  document.title = `${app.project.name} · IndoorGS`;
  rememberRecent(app.project.root);
  app.timeline = createTimeline(app);
  app.editor = createEditor(app);
  app.importer = createImporter(app);
  initSettings(app);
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
  loadPlys();
  app.saveState(app.editor.planExists ? 'Saved' : '');
}
async function loadPlys() {
  try { app.plys = (await api('/api/results/plys')).plys; } catch { app.plys = []; }
  app.renderLayers(); app.refreshGuide();
}

// ---------- sections ----------
app.selectSection = async name => {
  const nd = app.editor.overlay;
  if (nd?.kind === 'nudge' && nd.section !== name) { await app.editor.stopNudge(); if (app.editor.overlay) return; }
  await app.editor.loadSection(name);
  app.timeline.load(name);
  app.renderLayers();
};
async function reloadProject(selectName) {
  app.project = await api('/api/project'); setRoot(app.project.root);
  renderSummary(); renderTrustBar();
  await app.editor.loadAllPaths();
  if (selectName !== undefined) await app.selectSection(selectName);
  app.renderLayers(); app.refreshGuide(); loadNotices(); pollStatus(); loadPlys();
}

// ---------- program paths of a project made elsewhere (P18-2) ----------
// a run/probe refused because project.yaml's program paths changed since this page loaded: show the bar again
app.runError = async e => {
  toast(e.message, true);
  if (e.status !== 403 || !/not confirmed/.test(e.message)) return;
  try { app.project = await api('/api/project'); renderTrustBar(); } catch { /* the toast already says why */ }
};
// example project (examples/demo has a DEMO file): say once, at the top, that its videos are missing on purpose
let demoHidden = false;
function renderDemoBar() {
  const p = app.project, bar = $('#demo-bar'), on = !!(p && p.demo && p.trusted !== false && !demoHidden);
  bar.classList.toggle('hidden', !on);
  bar.innerHTML = on ? `<div class="fx"><span><b>Example project.</b> The videos are intentionally absent: explore the
    editor. To build, add your own video.</span><button class="ghost" id="demo-x" title="Hide this" aria-label="Hide this notice">${icon('x')}</button></div>` : '';
  if (on) $('#demo-x').onclick = () => { demoHidden = true; renderDemoBar(); };
}
function renderTrustBar() {
  const p = app.project, bar = $('#trust-bar');
  renderDemoBar();
  bar.classList.toggle('hidden', !p || p.trusted !== false);
  if (!p || p.trusted !== false) { bar.innerHTML = ''; return; }
  const rows = Object.entries(p.programs || {}).map(([k, v]) => `<code title="${esc(k)}">${esc(v)}</code>`).join('');
  // programs inside the project folder (or on a share) came with the folder: a separate, explicit confirmation
  const shipped = Object.values(p.shipped || {});
  const ship = shipped.length ? `<label class="trust-shipped"><input type="checkbox" id="trust-shipped">
    <span><b>This program is inside the project folder you received.</b> Whoever made the folder chose what it does.
    Run it anyway.${shipped.map(w => `<code>${esc(w)}</code>`).join('')}</span></label>` : '';
  bar.innerHTML = `<div class="fx"><span><b>This project runs these programs.</b> Building stays off until you
    confirm them. Trust only folders you made or got from someone you trust.${rows}${ship}</span>
    <button class="primary" id="trust-ok"${shipped.length ? ' disabled' : ''}>Trust these programs</button></div>`;
  const box = $('#trust-shipped');
  if (box) box.onchange = () => { $('#trust-ok').disabled = !box.checked; };
  $('#trust-ok').onclick = async () => {
    try { await api('/api/project/trust', { method: 'POST', body: { root: p.root, fingerprint: p.trust_fp, shipped_ok: !!box?.checked } }); app.project.trusted = true; renderTrustBar(); toast('Programs confirmed', 'ok'); }
    catch (e) { toast(e.message, true); }
  };
}

// ---------- layers ----------
let focusRow = null;            // section whose menu button gets focus at the next rebuild of the list
const plyOf = name => (app.plys || []).find(p => p.id.startsWith(name + ':'));
function secBadge(name) {
  const rows = (app.status?.rows || []).filter(r => r.section === name);
  if (rows.some(r => r.state === 'running')) return '<span class="badge run">Building</span>';
  if (rows.some(r => r.state === 'fail')) return '<span class="badge fail">Failed</span>';
  const act = rows.filter(r => r.state !== 'skip'), done = act.filter(r => r.state === 'done').length;
  if (act.length && done === act.length) return '<span class="badge done">Built</span>';
  if (done) return `<span class="badge todo" title="${done} of this section's ${act.length} stages done">${done} of ${act.length} section stages</span>`;
  if (plyOf(name)) return '<span class="badge done" title="A result exists for this section">Built</span>';
  return '';
}
app.renderLayers = () => {
  const E = app.editor; if (!E) return;
  const secs = realSections();
  const selPlan = E.sel?.type === 'plan';
  const planOn = E.vis.photo && E.vis.rooms;
  let h = `<div class="layer ${selPlan ? 'sel' : ''}" data-layer="plan" role="button" tabindex="0" aria-pressed="${selPlan}" aria-label="Floor plan">
      <button class="eye ${planOn ? '' : 'off'}" data-eye="plan" title="${planOn ? 'Hide' : 'Show'} the floor plan" aria-label="${planOn ? 'Hide' : 'Show'} the floor plan">${planOn ? EYE : EYE_OFF}</button>
      <span class="sw" style="background:var(--cv-room)"></span>
      <span class="nm">Floor plan<small>${E.model.rooms.length ? `${E.model.rooms.length} rooms · ${E.model.doors.length} doors` : 'None yet (optional)'}${app.project.has_plan_image ? ' · image' : ''}</small></span>
    </div>`;
  // rooms and doors as rows: Tab reaches them, Enter selects, then arrows move and Delete removes (review 12-20)
  const objRows = [...E.model.rooms.map(r => ['room', r]), ...E.model.doors.map(d => ['door', d])];
  if (objRows.length) {
    h += `<div class="objrows" role="group" aria-label="Rooms and doors">${objRows.map(([t, o]) => {
      const on = E.sel?.obj === o, key = `${t}:${o.id}`;
      const label = t === 'room' ? (o.name ? `${o.name} (${o.id})` : o.id) : `${o.id} · ${o.rooms.join(' / ') || 'no rooms'}`;
      return `<div class="layer obj ${on ? 'sel' : ''}" data-obj="${esc(key)}" role="button" tabindex="0" aria-pressed="${on}" aria-label="${t === 'room' ? 'Room' : 'Door'} ${esc(label)}">
        <span class="sw ${t}"></span><span class="nm">${esc(label)}</span></div>`;
    }).join('')}</div>`;
  }
  h += secs.map(s => {
    const vis = E.vis.secs[s.name] !== false, sel = E.sec === s.name && !selPlan, d = E.paths[s.name];
    const sub = demoGap(s) ? '<small>Example: no video</small>'
      : !inputOk(s) ? `<small class="miss">${s.images ? 'Photo folder missing' : 'Video missing'}</small>`
      : `<small>${s.images ? 'Photo folder' : s.import_model ? 'Imported registration' : d?.stroke ? 'Route drawn' : s.route_free ? 'No route needed' : 'No route yet'}</small>`;
    return `<div class="layer ${sel ? 'sel' : ''}" data-layer="${esc(s.name)}" role="button" tabindex="0" aria-pressed="${sel}" aria-label="Section ${esc(s.name)}">
      <button class="eye ${vis ? '' : 'off'}" data-eye="${esc(s.name)}" title="${vis ? 'Hide' : 'Show'} this route" aria-label="${vis ? 'Hide' : 'Show'} route of ${esc(s.name)}">${vis ? EYE : EYE_OFF}</button>
      <span class="sw" style="background:${E.secColor(s.name)}"></span>
      <span class="nm">${esc(s.name)}${sub}</span>${secBadge(s.name)}
      <button class="rowmenu" data-row="${esc(s.name)}" title="Section actions" aria-label="Actions for ${esc(s.name)}" aria-haspopup="menu">${icon('more', '')}</button>
    </div>`;
  }).join('');
  if (!secs.length) h += '<p class="small muted" style="padding:8px 12px">No videos yet. Drop a video on the window, or use the buttons below.</p>';
  // the list is rebuilt often (polls, saves): keep keyboard focus on the same row control, or on a row asked for (rename)
  const fa = document.activeElement, box = $('#layers');
  let want = null;
  if (focusRow != null) { want = ['row', focusRow]; focusRow = null; }
  else if (box.contains(fa)) want = ['row', 'eye', 'layer', 'obj'].map(k => [k, fa.dataset[k]]).find(([, v]) => v != null) || null;
  box.innerHTML = h;
  if (want) [...box.querySelectorAll(`[data-${want[0]}]`)].find(x => x.dataset[want[0]] === want[1])?.focus();
  const pick = n => { if (n === 'plan') E.select('plan', null); else { E.sel = null; app.selectSection(n); } };
  $('#layers').querySelectorAll('.layer').forEach(el => {
    el.onclick = e => { if (!e.target.closest('.eye, .rowmenu')) pick(el.dataset.layer); };
    el.onkeydown = e => {
      if (e.target !== el || (e.key !== 'Enter' && e.key !== ' ')) return;
      e.preventDefault(); e.stopPropagation();
      const n = el.dataset.layer; pick(n);
      requestAnimationFrame(() => [...$('#layers').querySelectorAll('.layer')].find(x => x.dataset.layer === n)?.focus());
    };
  });
  const objOf = key => { const i = key.indexOf(':'), t = key.slice(0, i), id = key.slice(i + 1); return [t, (t === 'room' ? E.model.rooms : E.model.doors).find(o => o.id === id)]; };
  $('#layers').querySelectorAll('[data-obj]').forEach(el => {
    const pickObj = () => { const [t, o] = objOf(el.dataset.obj); if (o) { if (app.view !== 'plan') setView('plan'); E.select(t, o); } };
    el.onclick = pickObj;
    el.onkeydown = e => {
      if (e.target !== el || (e.key !== 'Enter' && e.key !== ' ')) return;
      e.preventDefault(); e.stopPropagation();
      const k = el.dataset.obj; pickObj();
      requestAnimationFrame(() => [...$('#layers').querySelectorAll('[data-obj]')].find(x => x.dataset.obj === k)?.focus());
    };
  });
  $('#layers').querySelectorAll('[data-eye]').forEach(b => b.onclick = () => {
    const n = b.dataset.eye;
    if (n === 'plan') { const v = !(E.vis.photo && E.vis.rooms); E.vis.photo = v; E.vis.rooms = v; app.applyBg(); }
    else E.vis.secs[n] = E.vis.secs[n] === false;
    E.view.redraw(); app.renderLayers();
  });
  $('#layers').querySelectorAll('[data-row]').forEach(b => b.onclick = e => { e.stopPropagation(); rowMenu(b, b.dataset.row); });
};

// small pop-up menu next to a button: items = [[label, fn, {danger, disabled}]]
function popMenu(anchor, items) {
  document.querySelector('.popmenu')?.remove();
  const m = document.createElement('div');
  m.className = 'popmenu'; m.setAttribute('role', 'menu');
  m.innerHTML = items.map(([t, , o], i) => `<button role="menuitem" data-i="${i}" class="${o?.danger ? 'danger' : ''}" ${o?.disabled ? 'disabled' : ''}>${esc(t)}</button>`).join('');
  document.body.appendChild(m);
  const r = anchor.getBoundingClientRect();
  m.style.top = `${Math.min(r.bottom + 4, innerHeight - m.offsetHeight - 8)}px`;
  m.style.left = `${Math.max(8, Math.min(r.right - m.offsetWidth, innerWidth - m.offsetWidth - 8))}px`;
  const close = () => { m.remove(); document.removeEventListener('pointerdown', out, true); anchor.focus(); };
  const out = e => { if (!m.contains(e.target)) close(); };
  setTimeout(() => document.addEventListener('pointerdown', out, true));
  m.querySelectorAll('button').forEach(b => b.onclick = () => { close(); items[+b.dataset.i][1](); });
  menuKeys(m, close);
  m.querySelector('button:not(:disabled)')?.focus();
}
function menuKeys(m, close) {
  m.onkeydown = e => {
    const bs = [...m.querySelectorAll('button:not(:disabled)')], i = bs.indexOf(document.activeElement);
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); }
    else if (e.key === 'ArrowDown') { e.preventDefault(); bs[(i + 1) % bs.length]?.focus(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); bs[(i - 1 + bs.length) % bs.length]?.focus(); }
  };
}
function rowMenu(btn, name) {
  const running = !!app.runState?.running, s = realSections().find(x => x.name === name);
  popMenu(btn, [
    ['Build this section', () => startMake(name), { disabled: running || !inputOk(s) || app.project.trusted === false }],
    ['Show stages and logs', () => act('run-detail')],
    ...(app.project.has_space ? [['Adjust position in the building', () => app.editor.startNudge(name)]] : []),
    ['Rename…', () => renameSection(name), { disabled: running }],
    ['Remove from project…', () => removeSection(name), { danger: true, disabled: running }],
  ]);
}
async function renameSection(name) {
  const taken = new Set(app.sectionNames());
  const v = await askText({ title: 'Rename section', label: 'New name', value: name,
    help: 'English letters, digits, _ and - only. The section folder is renamed too; the merge runs again on the next build.',
    check: x => !x ? 'Enter a name' : !/^[A-Za-z0-9_-]+$/.test(x) ? 'Use English letters, digits, _ and - only' : x !== name && taken.has(x) ? 'That name is taken' : '' });
  if (!v || v === name) return;
  if (!await savedFirst('Rename after fixing this.')) return;
  try { const j = await api(`/api/sections/${encodeURIComponent(name)}/rename`, { method: 'POST', body: { name: v } });
    app.editor.renamed?.(name, j.name); toast(`Renamed to ${j.name}`, 'ok');
    focusRow = j.name; await reloadProject(j.name); }      // focus goes back to the renamed row's menu button
  catch (e) { toast(e.message, true); }
}
async function removeSection(name) {
  const s = realSections().find(x => x.name === name);
  const ok = await ask({ title: `Remove ${name}?`, ok: 'Remove section', danger: true,
    html: `<p>The section leaves this project. Nothing is deleted:</p>
      <ul class="small"><li>the ${s?.images ? 'photo folder' : 'video'} stays where it is${s?.video ? ` (<code>${esc(s.video)}</code>)` : ''};</li>
      <li>its work folder moves to <code>sections/${esc(name)}_skip</code>, so you can bring it back by hand.</li></ul>
      <p class="small muted">The merged result is rebuilt on the next build.</p>` });
  if (!ok) return;
  if (!await savedFirst('Remove after fixing this.')) return;
  try { await api(`/api/sections/${encodeURIComponent(name)}/remove`, { method: 'POST' });
    app.editor.removed?.(name);
    toast(`${name} removed`, 'ok'); const next = app.sectionNames().find(n => n !== name) ?? null; await reloadProject(next); }
  catch (e) { toast(e.message, true); }
}

// ---------- next step (docked guide) ----------
const skipKey = () => LS.skipPlan + app.project.root;
app.refreshGuide = () => {
  const E = app.editor, el = $('#guide'); if (!E) return;
  const secs = realSections();
  const hasPlan = E.model.rooms.length > 0;
  const routesAny = secs.some(s => E.paths[s.name]?.stroke) || (app.status?.rows || []).some(r => r.state === 'done');
  // a plan is optional: once the work has moved on without one (a route drawn, a stage built) it counts as skipped,
  // also in another browser (newcomer test 12-19: Skip came back after a reload)
  const skipPlan = !hasPlan && (!!lsGet(skipKey(), false) || routesAny);
  const missing = secs.filter(s => !inputOk(s));
  const hasVideo = secs.length > 0 && !missing.length;
  // route-free sections (imported registration, LingBot without walking route) pick a captured room instead of drawing a route (merge places them there)
  const free = s => s.route_free && !E.paths[s.name]?.stroke;
  const routes = secs.filter(s => E.paths[s.name]?.stroke || free(s)).length;
  const needBends = secs.reduce((n, s) => n + (free(s) ? 0 : E.missingBends(s.name).length), 0);
  const made = isMade();
  const running = !!app.runState?.running;
  const steps = [
    { done: hasPlan || skipPlan, skipped: skipPlan, t: 'Floor plan', opt: true,
      sub: app.importer?.active() ? 'Check the draft on the plan, then press Accept.' : 'Drop a plan image, or draw rooms with the Room tool (R). It places your videos in one building.',
      acts: [['Choose image…', () => $('#file-plan').click(), true], ['Skip, no plan', () => { lsSet(skipKey(), true); app.refreshGuide(); }]] },
    { done: hasVideo, t: 'Add videos',
      sub: missing.length && missing.every(demoGap) ? 'Example project: the videos are intentionally absent. Add your own video to build.'
        : missing.length ? `${missing.map(s => s.name).join(', ')}: the ${missing.length > 1 ? 'files are' : 'file is'} missing. Re-add, or remove the section from its row menu.` : 'One video per walk. Each becomes a section.',
      acts: [['Add video…', () => $('#file-video').click(), true], ['Use in place…', () => act('add-video-path')]] },
    { done: hasVideo && (skipPlan || (routes === secs.length && !needBends)), opt: true,
      t: secs.length && secs.every(free) ? 'Captured room per section' : 'Route and checkpoints',
      sub: !secs.length ? '' : routes < secs.length ? `${routes} of ${secs.length} sections have a route. Drag along the path you walked.`
        : `${needBends} sharp ${needBends === 1 ? 'turn needs' : 'turns need'} a time: pick the frame, then click the dashed ring.`,
      acts: !secs.length ? [] : routes < secs.length ? [['Draw route', () => E.setTool('path'), true]] : [['Place checkpoint', () => E.setTool('mark'), true]] },
    { done: made, t: 'Build',
      sub: running ? 'Building. You can close this tab; keep the terminal open.' : buildBlock() || 'Time grows with the image count (one 199-photo room: about 12 min on an RTX 5090). Finished stages are skipped.',
      acts: running ? [] : !buildBlock() ? [['Build', () => startMake(), true]]
        : /not found/.test(app.project.run_block || '') ? [['Set program paths…', () => openPrograms(), true]] : [] },
  ];
  const now = steps.findIndex(s => !s.done);
  const hidden = !!lsGet(LS.guide, false);
  el.classList.toggle('mini', hidden);
  $('#guide-x').textContent = hidden ? 'Show' : 'Hide';
  $('#guide-x').setAttribute('aria-expanded', String(!hidden));
  $('#guide-title').textContent = now < 0 ? 'Done' : `Next step · ${now + 1} of ${steps.length}`;
  el.innerHTML = now < 0
    ? `<ol><li class="now"><span class="ck">${icon('check', '')}</span><span><span class="t">The building is built.</span><span class="sub">${qaLine()}</span>
        <span class="acts"><button class="primary" data-res>View result</button></span></span></li></ol>`
    : `<ol>${steps.map((s, i) => `<li class="${s.done ? 'done' : i === now ? 'now' : ''}"><span class="ck">${s.done ? icon('check', '') : i + 1}</span>
      <span><span class="t">${s.t}${s.skipped ? ' · skipped' : s.opt ? ' <span class="muted small">(optional)</span>' : ''}</span>${i === now && s.sub ? `<span class="sub">${esc(s.sub)}</span>` : ''}
      ${i === now && s.acts?.length ? `<span class="acts">${s.acts.map(([t, , p], k) => `<button data-g="${i}:${k}" class="${p ? 'primary' : ''}">${t}</button>`).join('')}</span>` : ''}
      ${s.skipped ? '<span class="acts"><button data-unskip>Add a plan after all</button></span>' : ''}</span></li>`).join('')}</ol>`;
  el.querySelectorAll('[data-g]').forEach(b => b.onclick = () => { const [i, k] = b.dataset.g.split(':').map(Number); steps[i].acts[k][1](); });
  el.querySelector('[data-unskip]')?.addEventListener('click', () => { lsSet(skipKey(), false); $('#file-plan').click(); });
  el.querySelector('[data-res]')?.addEventListener('click', () => setView('result'));
  const hasRes = !!(app.project.has_building || app.plys?.length);
  $('#btn-result').classList.toggle('hidden', !hasRes);
  $('#v-result').classList.toggle('hidden', !hasRes);
  $('#timeline').classList.toggle('none', !app.sectionNames().length);
  renderBuildButtons(made, hasRes);
};
// quality check of the final file, in plain words (notices of kind 'qa' from /api/notices)
function qaLine() {
  const q = (app.notices || []).filter(x => x.kind === 'qa');
  if (!q.length) return 'Open it with View result, or rebuild after changes.';
  if (!q.some(x => x.gate)) return esc(q[0].text);
  return `${q.length} quality ${q.length === 1 ? 'check' : 'checks'} failed: ${q.map(x => esc(x.text.replace(/^Quality check failed: /, ''))).join(' ')} Details: Results and report.`;
}
function isMade() {
  const st = app.status?.rows || [];
  return !!(app.project.has_building || (st.length && st.filter(r => r.section !== '*').every(r => r.state === 'done' || r.state === 'skip')));
}
// after adding a video: the Route tool only when there is a plan to draw on (newcomer test 12-19)
function routeToolIfPlan() { if (app.editor.model.rooms.length) app.editor.setTool('path'); }
function openPrograms() { $('#dlg-settings').showModal(); setTimeout(() => $('#pt-colmap')?.focus(), 50); }
app.projectChanged = () => reloadProject();
// why Build cannot start now ('' = it can)
function buildBlock() {
  const secs = realSections();
  if (!secs.length) return 'Add a video first.';
  const miss = secs.filter(s => !inputOk(s));
  if (miss.length && miss.every(demoGap)) return 'Example project: add your own video to build.';
  if (miss.length) return `Missing input for ${miss.map(s => s.name).join(', ')}.`;
  if (app.project.trusted === false) return 'Confirm the program paths in the bar on the plan first.';
  if (app.project.run_block) return sentence(app.project.run_block) + '.';
  return '';
}
function renderBuildButtons(made, hasRes) {
  const b = $('#btn-make'), why = buildBlock();
  b.disabled = !!why;
  b.title = why || 'Build the 3D scene from the videos. Finished stages are skipped.';
  // the next useful action leads: Build until there is a result, then View result
  b.classList.toggle('primary', !why && !(made && hasRes));
  $('#btn-result').classList.toggle('primary', made && hasRes);
}

// ---------- notices ----------
async function loadNotices() {
  try { app.notices = (await api('/api/notices')).notices; } catch { app.notices = []; }
  app.renderNotices();
}
app.renderNotices = () => {
  const E = app.editor;
  const list = [...app.notices];
  for (const x of E?.issues || []) list.push({ level: x.level === 'error' ? 'error' : 'warn', text: `Floor plan: ${x.message}` });
  const rb = app.project?.run_block;
  // example project without its videos: the demo banner and the Build button already say what to do
  const demoOnly = app.project?.demo && realSections().some(demoGap);
  if (rb && !demoOnly && !list.some(x => x.text === rb)) list.unshift({ level: 'warn', text: rb });
  const rs = app.runState;
  if (rs && rs.finished && rs.ok === false && !app.notices.some(x => x.text.includes(' failed: '))) list.unshift({ level: 'error', text: `Build stopped${rs.error ? ': ' + rs.error : ''}.` });
  const n = list.filter(x => x.level !== 'info').length;
  $('#notes-n').textContent = list.length;
  $('#notes').classList.toggle('empty', !list.length);
  $('#notes-btn').className = `notesbtn ${list.some(x => x.level === 'error') ? 'err' : n ? 'has' : ''}`;
  $('#notes-list').innerHTML = list.length ? list.map((x, i) => `<div class="n ${esc(x.level)}"><i class="dot ${esc(x.level)}"></i><span>${esc(sentence(x.text))}</span>
      ${x.level === 'error' && !x.text.startsWith('Floor plan:') ? `<button data-log="${i}">Show log</button>` : ''}</div>`).join('') : '<div class="n">No notices</div>';
  $('#notes-list').querySelectorAll('[data-log]').forEach(b => b.onclick = () => openLogFor(list[+b.dataset.log].text));
  renderFixBar();
  app.refreshGuide?.();
};
// a failure notice names the section and stage ("hall: Registration failed: ..."): open that log
function openLogFor(text) {
  const st = app.status?.rows || [];
  const fail = st.find(r => r.state === 'fail' && r.log && text.includes(r.section)) || st.find(r => r.state === 'fail' && r.log);
  if (fail) curLog = fail.log;
  act('run-detail');
}

// ---------- manual fixes: folded frame range -> add checkpoint -> re-align this section; seam -> adjust position ----------
function renderFixBar() {
  const fx = app.notices.filter(x => x.fix && !app.fixHidden?.has(x.text)).slice(0, 3), bar = $('#fix-bar');
  bar.classList.toggle('hidden', !fx.length || app.view !== 'plan');
  const busy = !!app.runState?.running;
  bar.innerHTML = fx.map((x, i) => {
    const f = x.fix, seg = f.kind !== 'seam';
    const btns = seg ? `<button data-fx="${i}" data-a="show">Show the range</button>${f.path_changed ? `<button class="primary" data-fx="${i}" data-a="realign" ${busy ? 'disabled' : ''}>Re-align section</button>` : ''}`
      : `<button data-fx="${i}" data-a="nudge">Adjust position</button>`;
    return `<div class="fx"><span>${esc(sentence(x.text))}</span>${btns}<button class="ghost" data-fx="${i}" data-a="hide" title="Hide this" aria-label="Hide this notice">${icon('x')}</button></div>`;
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
  if (E.overlay?.kind === 'nudge') await E.stopNudge();
  if (E.sec !== f.section) await app.selectSection(f.section);
  E.vis.secs[f.section] = true;
  app.timeline.setRange(f.t0 != null ? [f.t0, f.t1 ?? f.t0] : null);
  if (f.t0 != null) app.timeline.seek(f.t0);
  E.setTool('mark');
  E.setFocus({ section: f.section, t0: f.t0, t1: f.t1, range: f.range });
  toast(f.t0 != null ? `Frames ${f.range} are ${app.timeline.fmt(f.t0)}–${app.timeline.fmt(f.t1 ?? f.t0)} in the video. Click where you stood on the route.`
    : 'The video time of this frame range is unknown (frames/done.json is missing).', f.t0 == null);
};
app.pathSaved = name => { if (app.notices.some(x => x.fix?.section === name)) loadNotices(); };
app.offsetSaved = () => { loadNotices(); pollStatus(); };
app.realign = async section => {
  const E = app.editor;
  if (!await savedFirst('Re-align would use the last saved route.')) return;
  let plan;
  try { plan = await api(`/api/run/plan?section=${encodeURIComponent(section)}&realign=1`); } catch (e) { toast(e.message, true); return; }
  if (!plan.ok) { toast(plan.reason, true); return; }
  const ok = await ask({ title: `Re-align ${section}?`, ok: 'Re-align',
    html: `<p>Registration runs again with your new checkpoints. Features and matches are kept, so it is faster than a full run.</p><pre class="log" style="min-height:0">${esc(plan.text)}</pre>` });
  if (!ok) return;
  try {
    await api('/api/run/realign', { method: 'POST', body: { section } });
    toast('Re-align started. You can close this tab; keep the terminal open.', 'ok');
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
  if (!bgImg) { el.innerHTML = '<span class="small muted">No plan image</span>'; return; }
  const al = bgAlign(), r3 = v => Math.round(v * 1000) / 1000;
  el.innerHTML = `<label>Pixels per metre</label><input type="number" step="1" data-b="pxPerM" value="${r3(al.pxPerM)}">
    <label>Origin X (m)</label><input type="number" step="0.1" data-b="x" value="${r3(al.x)}">
    <label>Origin Y (m)</label><input type="number" step="0.1" data-b="y" value="${r3(al.y)}">`;
  el.querySelectorAll('input').forEach(i => i.onchange = () => {
    const n = parseFloat(i.value); if (isNaN(n) || (i.dataset.b === 'pxPerM' && n <= 0)) return;
    const a = bgAlign(); a[i.dataset.b] = n;
    const h = bgImg.naturalHeight;
    app.editor.model.source = { ...app.editor.model.source, image_align: { px_per_m: a.pxPerM, origin_px: [r3(-a.x * a.pxPerM), r3(h + a.y * a.pxPerM)], flip_y: true } };
    app.editor.saveNow(); app.applyBg();
  });
};

// ---------- centre view: plan / 3D / result ----------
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
    $('#view3d-msg').textContent = 'The 3D view could not start in this browser. Plan editing still works.';
    three = null;
  }
  return three;
}
app.update3d = () => { if (three && app.view === '3d') three.update(app.editor.model); };
async function setView(v) {
  app.view = v;
  document.body.className = `view-${v}`;
  document.querySelectorAll('#viewseg button').forEach(b => { b.classList.toggle('on', b.dataset.v === v); b.setAttribute('aria-selected', String(b.dataset.v === v)); });
  $('#view3d').classList.toggle('hidden', v === 'plan');
  $('#view3d-bar').classList.toggle('hidden', v !== 'result');
  $('#hint').classList.toggle('hidden', v !== 'plan');
  renderFixBar();
  if (v === 'plan') { three?.setActive(false); requestAnimationFrame(() => app.editor.view.resize?.() ?? app.editor.view.redraw()); return; }
  const t = await ensure3d(); if (!t) return;
  if (app.view !== v) { if (app.view === 'plan') t.setActive(false); return; }     // the user moved on while three.js loaded
  t.setActive(true);
  if (v === '3d') { t.showPoints(null); t.update(app.editor.model); $('#view3d-msg').textContent = app.editor.model.rooms.length ? '' : 'No rooms yet. Draw or import a floor plan.'; }
  else await showResult();
}
async function showResult() {
  try { app.plys = (await api('/api/results/plys')).plys; } catch { app.plys = []; }
  const pick = $('#ply-pick');
  if (!app.plys.length) { $('#view3d-msg').textContent = 'No result yet. Press Build.'; pick.innerHTML = ''; $('#view3d-bar').classList.add('hidden'); three?.showPoints(null); three?.update({ rooms: [], doors: [] }); return; }
  $('#view3d-bar').classList.remove('hidden');
  const prev = pick.value;
  pick.innerHTML = app.plys.map(p => `<option value="${esc(p.path)}">${esc(p.label)}</option>`).join('');
  if (app.plys.some(p => p.path === prev)) pick.value = prev;
  await loadPly(pick.value);
}
const curPly = () => app.plys.find(p => p.path === $('#ply-pick').value);
async function loadPly(path) {
  const p = curPly();
  $('#ply-path').textContent = p?.abs || path; $('#ply-path').title = p?.abs || path;
  $('#view3d-msg').textContent = 'Loading the result…'; $('#ply-info').textContent = '';
  try {
    const res = await apiFetch(`/api/results/points?path=${encodeURIComponent(path)}&n=200000`);
    const buf = await res.arrayBuffer();
    const n = three.showPoints(buf);
    three.update(app.editor.model, { wire: true });
    $('#ply-info').textContent = `${p?.bytes ? fmtBytes(p.bytes) + ' · ' : ''}${n.toLocaleString()} splat centres shown as points. This is a preview: open the .ply in a Gaussian splat viewer or in Unity to see it as built.`;
    $('#view3d-msg').textContent = '';
  } catch (e) { $('#view3d-msg').textContent = `Could not load the result: ${sentence(e.message)}`; }
}

// ---------- add video ----------
function uploadVideo(file) {
  return new Promise((ok, bad) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `/api/videos/upload?filename=${encodeURIComponent(file.name)}`);
    for (const [k, v] of Object.entries(rootHeader())) xhr.setRequestHeader(k, v);
    xhr.upload.onprogress = e => { if (e.lengthComputable) app.busy(`Copying ${file.name} into the project… ${Math.round(e.loaded / e.total * 100)}%`); };
    xhr.onload = () => { let j = {}; try { j = JSON.parse(xhr.responseText); } catch { /* none */ } xhr.status < 300 ? ok(j) : bad(new Error(j.detail || xhr.status)); };
    // the server may refuse a big upload early (507 low disk / 413) and the browser then sees only a reset connection
    xhr.onerror = () => bad(new Error('the copy stopped (connection closed). Check free disk space on the project drive, or use the video in place'));
    xhr.send(file);
  });
}
async function addVideos(files) {
  let last = null;
  for (const f of files) {
    app.busy(`Copying ${f.name} into the project…`);
    try { const j = await uploadVideo(f); last = j.name; toast(`Section ${j.name} added`, 'ok'); }
    catch (e) { toast(`${f.name}: ${e.message}`, true); }
  }
  app.busy(null);
  if (last) { await reloadProject(last); routeToolIfPlan(); }
}
async function handleFiles(files) {
  const vids = [], plans = [];
  for (const f of files) {
    const ext = f.name.split('.').pop().toLowerCase();
    if (VIDEO_EXT.includes(ext)) vids.push(f); else if (planKind(f.name)) plans.push(f);
    else toast(`${f.name} is not a video or a floor plan (.jpg .png .dxf .svg)`, true);
  }
  if (plans.length) await app.importer.importFile(plans[0]);
  if (vids.length) await addVideos(vids);
}

// ---------- build (run) ----------
async function startMake(section = null, until = null) {
  const E = app.editor;
  const why = buildBlock(); if (why) { toast(why, true); return; }
  if (E.hasUnsaved()) {
    const m = await E.saveNow();
    if (m?.length) { toast(`Not saved: ${m.join(' · ')}. The build would use the last saved version; fix this first.`, true); return; }
  }
  const scope = realSections().filter(s => !section || s.name === section);
  const noRoute = scope.filter(s => !E.paths[s.name]?.stroke && !s.route_free).map(s => s.name);
  const needT = scope.map(s => [s.name, E.missingBends(s.name).length]).filter(x => x[1] > 0);
  if (needT.length) {
    toast(`Sharp turns without a checkpoint: ${needT.map(([n, k]) => `${n} (${k})`).join(', ')}. Place one at each dashed ring.`, true);
    if (needT.some(x => x[0] === E.sec) || !E.sec) E.setTool('mark'); else app.selectSection(needT[0][0]);
    return;
  }
  // pre-run check: stages and rough time (an interrupted registration restarts from scratch and takes hours)
  let plan = null;
  try {
    const q = new URLSearchParams();
    if (section) q.set('section', section);
    if (until) q.set('until', until);
    plan = await api('/api/run/plan?' + q.toString());
  } catch (e) { toast(e.message, true); return; }
  if (!plan.sections.length) { toast('Nothing to build: every stage is done. Change something, or rerun a stage from Stages and logs.'); return; }
  const rows = plan.sections.map(s => `<li><b>${s.section === '*' ? 'Whole building' : esc(s.section)}</b>
      <span>${s.stages.map(x => esc(STAGE_SHORT[x.stage] || x.label) + (x.again ? ' (restart)' : '')).join(' · ')}</span>
      <em>${fmtMinutes(s.minutes[0])}–${fmtMinutes(s.minutes[1])}</em></li>`).join('');
  const ok = await ask({ title: section ? `Build ${section}?` : 'Build the building?', ok: 'Start build',
    html: `<ul class="ask-list">${rows}</ul>
      <p class="ask-total">About ${fmtMinutes(plan.minutes[0])}–${fmtMinutes(plan.minutes[1])}</p>
      ${plan.long ? '<p class="callout"><i class="dot warn"></i><span>Registration runs from the start. It is the slow part and cannot resume if stopped.</span></p>' : ''}
      ${noRoute.length && E.model.rooms.length ? `<p class="callout"><i class="dot warn"></i><span>No route for ${esc(noRoute.join(', '))}. A route places the section in the plan and makes registration more reliable.</span></p>` : ''}
      <p class="small muted">You can close this tab while it builds; keep the terminal window open.</p>` });
  if (!ok) return;
  try {
    await api('/api/run', { method: 'POST', body: { section, until } });
    toast('Build started', 'ok');
    pollStatus();
  } catch (e) { app.runError(e); }
}
let pollT = 0, etaT = 0, eta = null;
let staleTab = false;
// another tab switched the server to a different project: this tab stops polling and writing, and says so
function showStaleTab() {
  if (staleTab) return;
  staleTab = true; clearTimeout(pollT);
  const bar = $('#trust-bar');
  bar.innerHTML = `<div class="fx"><span><b>This project was changed in another tab.</b> Reload to see the project that is open now.</span>
    <button class="primary" id="stale-reload">Reload</button></div>`;
  bar.classList.remove('hidden');
  $('#stale-reload').onclick = () => location.reload();
  $('#run-msg').textContent = 'Project changed in another tab'; document.querySelector('.runtxt').classList.remove('idle');
}
async function pollStatus() {
  clearTimeout(pollT);
  if (staleTab) return;
  let st, rs;
  try { [st, rs] = await Promise.all([api('/api/status'), api('/api/run/state')]); }
  catch (e) {
    if (e.status === 0) { $('#run-msg').textContent = 'The GUI server is not answering'; document.querySelector('.runtxt').classList.remove('idle'); }
    else console.error('status poll failed', e);
    pollT = setTimeout(pollStatus, app.runState?.running ? 2000 : 8000);
    return;
  }
  if (st.root && app.project && st.root !== app.project.root) { showStaleTab(); return; }
  try {
    const was = app.runState?.running, wasBusy = app.runState?.busy;
    app.status = st; app.runState = rs;
    if (rs.running && Date.now() - etaT > 30000) { etaT = Date.now(); api('/api/run/plan' + (rs.section ? `?section=${encodeURIComponent(rs.section)}` : '')).then(p => { eta = p.minutes; renderRun(); }).catch(() => {}); }
    if (!rs.running) { eta = null; etaT = 0; }
    renderRun();
    if (was && !rs.running) { toast(rs.ok ? 'Build finished' : 'The build stopped. See Notices.', rs.ok ? 'ok' : true); app.editor.resetCams?.(); await reloadProject(app.editor.sec); }
    // edits refused while a build ran (here or `indoorgs run` in a terminal) are saved once it ends (review 12-20)
    if (!rs.busy && (was || wasBusy || app.editor.retryAfterRun)) app.editor.runEnded();
    app.renderLayers();
    if ($('#dlg-run').open) refreshRunDialog(st, rs);
  } catch (e) { console.error('could not show the build status', e); }      // a bug in this page, not the server
  pollT = setTimeout(pollStatus, app.runState?.running ? 2000 : 8000);
}
const ago = iso => { const t = Date.parse(iso); if (!t) return ''; const m = (Date.now() - t) / 60000; return m < 1 ? 'just started' : `${fmtMinutes(m)} elapsed`; };
// ' (8 in sections + 3 building-wide)': the header counts every section's stages and the project ones (section '*'),
// while a section row counts only its own, so say what the total is made of
function stageSplit(rows) {
  const b = rows.filter(r => r.section === '*').length, s = rows.length - b;
  return s && b ? ` (${s} in sections + ${b} building-wide)` : '';
}
function renderRun() {
  const st = app.status, rs = app.runState;
  const rows = st.rows.filter(r => r.state !== 'skip'), done = rows.filter(r => r.state === 'done').length;
  const pct = rows.length ? Math.round(done / rows.length * 100) : 0;
  const bar = $('#run-bar');
  bar.style.width = `${pct}%`;
  bar.parentElement.setAttribute('aria-valuenow', String(pct));
  bar.className = !rs.running && st.rows.some(r => r.state === 'fail') ? 'fail' : '';
  let msg, time = '';
  if (rs.running) {
    const lastStart = [...(rs.lines || [])].reverse().map(l => l.match(/\] (\w+): (start|rerun|시작|다시 돌림)/)).find(Boolean);  // stage start lines from stages/base.py (Korean = old logs)
    const runRow = st.rows.find(r => r.state === 'running');
    const stage = runRow?.stage || lastStart?.[1];
    msg = `${STAGE_TXT[stage] || 'Preparing'}${runRow && runRow.section !== '*' ? ` · ${runRow.section}` : ''} (${Math.min(done + 1, rows.length)} of ${rows.length})`;
    time = [ago(rs.started), eta ? `about ${fmtMinutes(eta[0])}–${fmtMinutes(eta[1])} left` : ''].filter(Boolean).join(' · ');
    if (rs.cancel_requested) { msg = 'Stopping after this step…'; time = ''; }
    document.title = `${Math.min(done + 1, rows.length)}/${rows.length} ${STAGE_SHORT[stage] || 'Build'} · ${app.project.name}`;
  } else {
    if (!app.sectionNames().length) msg = '';
    else if (rows.length && done === rows.length) msg = 'Built';
    else if (st.rows.some(r => r.state === 'fail')) msg = `Stopped at ${done} of ${rows.length} stages${stageSplit(rows)} · Build resumes`;
    else msg = done ? `${done} of ${rows.length} stages done${stageSplit(rows)} · Build resumes` : 'Ready';
    document.title = `${app.project.name} · IndoorGS`;
  }
  $('#run-msg').textContent = msg;
  $('#run-time').textContent = time;
  document.querySelector('.runtxt').title = [msg, time].filter(Boolean).join(' · ');     // narrow windows cut the text
  document.querySelector('.runtxt').classList.toggle('idle', !rs.running && !done && !st.rows.some(r => r.state === 'fail'));
  $('#btn-make').classList.toggle('hidden', !!rs.running);
  $('#btn-stop').classList.toggle('hidden', !rs.running);
  app.renderNotices(); app.refreshGuide();
}

// ---------- advanced: stages & logs ----------
let curLog = '';
function initRunDialog() {
  $('#run-until').innerHTML += app.project.stages.map(s => `<option value="${esc(s)}">${esc(STAGE_TXT[s] || s)}</option>`).join('');
  $('#run-all').onclick = () => startMake(null, $('#run-until').value || null);
  $('#run-log').onchange = e => { curLog = e.target.value; refreshLog(); };
}
// rebuilt only when its content changed: a poll used to rebuild it every 2 s, closing an open dropdown under the user
let runGridHtml = '', runLogHtml = '';
async function refreshRunDialog(st, rs) {
  const secs = [...new Set(st.rows.map(r => r.section))];
  const cell = Object.fromEntries(st.rows.map(r => [`${r.section}|${r.stage}`, r]));
  const grid = `<tr><th>Section</th>${st.stages.map(s => `<th style="text-align:center" title="${esc(STAGE_TXT[s] || s)}">${esc(STAGE_SHORT[s] || s)}</th>`).join('')}<th></th></tr>` +
    secs.map(sec => `<tr><td>${sec === '*' ? '<span class="muted">Whole building</span>' : esc(sec)}</td>${st.stages.map(s => {
      const r = cell[`${sec}|${s}`];
      if (!r) return '<td class="cell"></td>';
      const tip = r.stale ? `Settings changed since: ${r.stale}. Build from here again to redo it` : r.log ? 'Show log' : '';
      return `<td class="cell s-${esc(r.state)}" ${r.log ? `data-log="${esc(r.log)}"` : ''} ${tip ? `title="${esc(tip)}"` : ''}>${esc(STATE_TXT[r.state] || r.state)}${r.stale ? '*' : ''}</td>`;
    }).join('')}<td>${sec === '*' ? '' : `<button data-run="${esc(sec)}" ${st.running ? 'disabled' : ''}>Build section</button>`}</td></tr>`).join('');
  if (grid !== runGridHtml || !$('#run-grid').firstChild) {
    runGridHtml = grid; $('#run-grid').innerHTML = grid;
    $('#run-grid').querySelectorAll('[data-run]').forEach(b => b.onclick = () => startMake(b.dataset.run, $('#run-until').value || null));
    $('#run-grid').querySelectorAll('[data-log]').forEach(td => td.onclick = () => { curLog = td.dataset.log; refreshLog(); });
  }
  $('#run-all').disabled = st.running;
  $('#run-state').textContent = rs.running ? `Building ${rs.section || 'everything'}${rs.until ? ` up to ${STAGE_TXT[rs.until] || rs.until}` : ''} · ${ago(rs.started)}`
    : rs.finished ? `Last build ${rs.ok ? 'finished' : 'stopped'} ${rs.finished.replace('T', ' ')}${rs.error ? ' · ' + sentence(rs.error) : ''}` : '';
  let logs = [];
  try { logs = await api('/api/logs'); } catch { /* none */ }
  const names = logs.map(l => l.name);
  if (!curLog || (!names.includes(curLog) && names.length)) curLog = names[0] || '';
  const logHtml = names.length ? names.map(n => `<option ${n === curLog ? 'selected' : ''}>${esc(n)}</option>`).join('') : '<option value="">No logs yet</option>';
  if (logHtml !== runLogHtml) { runLogHtml = logHtml; $('#run-log').innerHTML = logHtml; }
  else if (names.includes(curLog) && $('#run-log').value !== curLog && document.activeElement !== $('#run-log')) $('#run-log').value = curLog;
  if ($('#run-follow').checked) await refreshLog(rs);
}
async function refreshLog(rs) {
  const pre = $('#run-log-text');
  let lines = [];
  if (curLog) { try { lines = (await api(`/api/logs/${encodeURIComponent(curLog)}?n=300`)).lines; } catch (e) { lines = [e.message]; } }
  else if (rs?.lines?.length) lines = rs.lines;
  const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 4;
  pre.textContent = lines.join('\n') || 'This log is empty.';
  if (atEnd) pre.scrollTop = pre.scrollHeight;
}

function renderSummary() {
  const p = app.project, tool = v => v ? esc(v) : '<span class="miss">not found</span>';
  const rows = [
    ['Folder', esc(p.root)], ['GPU profile', esc(p.gpu_profile)], ['Training', `${esc(p.train.trainer)} · preset ${esc(p.train.preset)}`],
    ['Registration', `${esc(p.register.matcher)} matching · ${esc(p.register.mapper)} mapper · floor plan guide ${p.register.use_floorplan_prior ? 'on' : 'off'}`],
    ['Frames', `${p.extract.max_frames > 0 ? `up to ${esc(p.extract.max_frames)}` : 'no limit'} per section`],
    ['COLMAP', tool(p.tools.colmap)], ['Brush', tool(p.tools.brush)], ['LichtFeld', tool(p.tools.lichtfeld)],
    ['Sections', realSections().map(s => (s.images || s.import_model) ? `${esc(s.name)} <span class="muted">${s.images ? 'photos ' + esc(s.images) : 'imported ' + esc(s.import_model)}</span>` : `${esc(s.name)} <span class="${s.video_exists ? 'muted' : 'miss'}">${esc(s.video)}${s.video_exists ? '' : ' (missing)'}</span>`).join('<br>') || '-'],
  ];
  $('#proj-summary').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
}

// ---------- open / new project: folder picker and recent projects ----------
function rememberRecent(root) { const r = lsGet(LS.recent, []).filter(x => x !== root); r.unshift(root); lsSet(LS.recent, r.slice(0, 6)); }
let fpCur = null;
async function fpLoad(path) {
  $('#open-err').textContent = '';
  try {
    const j = await api('/api/folders?path=' + encodeURIComponent(path || ''));
    fpCur = j; { const p = $('#open-path'); p.value = j.path; p.scrollLeft = p.scrollWidth; } fpNote();
    $('#fp-up').disabled = !j.parent;
    $('#fp-list').innerHTML = (j.parent ? '' : j.roots.filter(r => r !== j.path).map(r => `<button data-p="${esc(r)}">${icon('folder')}${esc(r)}</button>`).join(''))
      + (j.dirs.length ? j.dirs.map(d => `<button data-p="${esc(j.path.replace(/[\\/]$/, '') + (j.path.includes('\\') ? '\\' : '/') + d.name)}">${icon('folder')}${esc(d.name)}${d.project ? '<span class="tag fit">project</span>' : ''}</button>`).join('')
        : '<p class="small muted" style="padding:8px 10px">No subfolders</p>');
    $('#fp-list').querySelectorAll('[data-p]').forEach(b => b.onclick = () => fpLoad(b.dataset.p));
    $('#open-go').disabled = !j.project;
    $('#open-new').disabled = j.project || !j.empty;
  } catch (e) { $('#open-err').textContent = e.message; }
}
function fpNote() {
  const v = $('#open-path').value, j = fpCur;
  const msgs = [];
  if (/[^\x20-\x7e]/.test(v)) msgs.push('This path has non-English characters. COLMAP and OpenCV can fail on them: prefer a folder like D:\\scan\\building.');
  if (j && j.path === v) msgs.push(j.project ? 'This folder is a project: Open project.' : j.empty ? 'Empty folder: New project here makes a project in it.' : 'Pick a folder with a project, or an empty folder for a new one.');
  $('#fp-note').textContent = msgs.join(' ');
}
function openDialog() {
  $('#open-cur').textContent = app.project.root;
  const rec = lsGet(LS.recent, []).filter(r => r !== app.project.root);
  $('#fp-recent-box').classList.toggle('hidden', !rec.length);
  $('#fp-recent').innerHTML = rec.map(r => `<button data-r="${esc(r)}" title="${esc(r)}">${esc(r.split(/[\\/]/).filter(Boolean).pop() || r)}</button>`).join('');
  $('#fp-recent').querySelectorAll('[data-r]').forEach(b => b.onclick = () => switchTo(b.dataset.r, false));
  $('#dlg-open').showModal();
  fpLoad(app.project.root.replace(/[\\/][^\\/]+[\\/]?$/, '') || app.project.root);
}
async function switchTo(path, create) {
  $('#open-err').textContent = '';
  if (!path) { $('#open-err').textContent = 'Choose a folder first.'; return; }
  if (app.editor.hasUnsaved()) {
    const m = await app.editor.saveNow();
    if (m?.length) { $('#open-err').textContent = `Not saved: ${m.join(' · ')}. Fix this first, or it is lost when the project changes.`; return; }
  }
  try { await api('/api/project/switch', { method: 'POST', body: { path, create } }); location.reload(); }
  catch (e) { $('#open-err').textContent = e.message; }
}

// ---------- tooltips (hover and keyboard focus) ----------
function bindTips() {
  let tip = null;
  const show = el => {
    hide(); const t = el.dataset.tip; if (!t) return;
    tip = document.createElement('div'); tip.className = 'tip'; tip.textContent = t; document.body.appendChild(tip);
    const r = el.getBoundingClientRect();
    tip.style.left = `${r.right + 8}px`; tip.style.top = `${Math.min(r.top, innerHeight - tip.offsetHeight - 8)}px`;
  };
  const hide = () => { tip?.remove(); tip = null; };
  document.addEventListener('mouseover', e => { const el = e.target.closest?.('[data-tip]'); if (el) show(el); });
  document.addEventListener('mouseout', e => { if (e.target.closest?.('[data-tip]')) hide(); });
  document.addEventListener('focusin', e => { const el = e.target.closest?.('[data-tip]'); if (el && el.matches(':focus-visible')) show(el); else hide(); });
  document.addEventListener('focusout', hide);
  document.addEventListener('pointerdown', hide);
}

// ---------- menu, shortcuts, drag and drop ----------
function act(a) {
  const E = app.editor;
  ({
    open: openDialog,
    'import-plan': () => $('#file-plan').click(),
    'add-video': () => $('#file-video').click(),
    'add-video-path': () => { $('#vpath-err').textContent = ''; $('#dlg-vpath').showModal(); },
    save: async () => { const m = await E.saveNow(); m?.length ? toast(`Not saved: ${m.join(' · ')}`, true) : toast('Saved', 'ok'); },
    settings: () => $('#dlg-settings').showModal(),
    'run-detail': () => { $('#dlg-run').showModal(); refreshRunDialog(app.status, app.runState); },
    results: () => { $('#dlg-results').showModal(); app.results.show(); },
    help: () => $('#dlg-help').showModal(),
    undo: E.undoAct, redo: E.redoAct, delete: E.del, fit: E.fit,
  })[a]?.();
}
app.act = act;
function bindUi() {
  const E = app.editor;
  document.querySelectorAll('.menu').forEach(m => {
    const btn = m.querySelector('.menubtn');
    const setOpen = o => { m.classList.toggle('open', o); btn.setAttribute('aria-expanded', String(o)); if (o) m.querySelector('[role=menuitem]')?.focus(); };
    btn.onclick = e => { e.stopPropagation(); setOpen(!m.classList.contains('open')); };
    m.querySelectorAll('[data-act]').forEach(b => b.onclick = () => { setOpen(false); act(b.dataset.act); });
    menuKeys(m.querySelector('.menulist'), () => { setOpen(false); btn.focus(); });
  });
  document.addEventListener('click', () => document.querySelectorAll('.menu.open').forEach(x => { x.classList.remove('open'); x.querySelector('.menubtn').setAttribute('aria-expanded', 'false'); }));
  document.querySelectorAll('dialog [data-close]').forEach(b => b.onclick = () => b.closest('dialog').close());
  $('#btn-make').onclick = () => startMake();
  $('#btn-stop').onclick = async () => {
    const ok = await ask({ title: 'Stop the build?', ok: 'Stop build', cancel: 'Keep building', danger: true,
      html: '<p>The current stage starts over next time; finished stages are kept.</p><p class="small muted">Registration cannot resume: stopping it loses its progress.</p>' });
    if (!ok) return;
    try { await api('/api/run/cancel', { method: 'POST' }); toast('Stopping after this step…'); pollStatus(); } catch (e) { toast(e.message, true); }
  };
  $('#btn-result').onclick = () => setView('result');
  $('#btn-help').onclick = () => act('help');
  $('#btn-add-video').onclick = () => $('#file-video').click();
  $('#btn-add-path').onclick = () => act('add-video-path');
  $('#guide-x').onclick = () => { lsSet(LS.guide, !lsGet(LS.guide, false)); app.refreshGuide(); };
  $('#file-plan').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) app.importer.importFile(f); };
  $('#file-video').onchange = e => { const fs = [...e.target.files]; e.target.value = ''; if (fs.length) addVideos(fs); };
  document.querySelectorAll('#viewseg button').forEach(b => b.onclick = () => setView(b.dataset.v));
  $('#ply-pick').onchange = e => loadPly(e.target.value);
  $('#ply-copy').onclick = async () => { const p = curPly(); try { await navigator.clipboard.writeText(p?.abs || ''); toast('Path copied', 'ok'); } catch { toast(`Copy this path: ${p?.abs}`); } };
  $('#ply-open').onclick = async () => { try { await api('/api/open-folder', { method: 'POST', body: { path: curPly()?.path } }); } catch (e) { toast(e.message, true); } };
  $('#notes-btn').onclick = () => { const l = $('#notes-list'); l.classList.toggle('hidden'); $('#notes-btn').setAttribute('aria-expanded', String(!l.classList.contains('hidden'))); };
  // open / new
  $('#fp-up').onclick = () => fpCur?.parent && fpLoad(fpCur.parent);
  $('#fp-go').onclick = () => fpLoad($('#open-path').value.trim().replace(/^"|"$/g, ''));
  $('#open-path').oninput = fpNote;
  $('#open-path').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); $('#fp-go').click(); } };
  $('#open-new').onclick = () => switchTo($('#open-path').value.trim(), true);
  $('#open-go').onclick = () => switchTo($('#open-path').value.trim(), false);
  $('#vpath-go').onclick = async () => {
    $('#vpath-err').textContent = '';
    try {
      const j = await api('/api/sections/add', { method: 'POST', body: { video: $('#vpath').value, name: $('#vpath-name').value.trim() || null } });
      $('#dlg-vpath').close(); toast(`Section ${j.name} added` + (j.note ? `. ${j.note}` : ''), 'ok'); await reloadProject(j.name); routeToolIfPlan();
    } catch (e) { $('#vpath-err').textContent = e.message; }
  };
  bindTips();
  // drag and drop: anywhere on the window
  let dragN = 0;
  const hasFiles = e => [...(e.dataTransfer?.types || [])].includes('Files');
  window.addEventListener('dragenter', e => { if (!hasFiles(e)) return; e.preventDefault(); dragN++; $('#drop').classList.remove('hidden'); });
  window.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('dragleave', () => { if (--dragN <= 0) { dragN = 0; $('#drop').classList.add('hidden'); } });
  window.addEventListener('drop', e => { if (!hasFiles(e)) return; e.preventDefault(); dragN = 0; $('#drop').classList.add('hidden'); handleFiles([...e.dataTransfer.files]); });
  // shortcuts
  const keyTool = Object.fromEntries([['v', 'select'], ['r', 'room'], ['d', 'door'], ['w', 'wand'], ['p', 'path'], ['m', 'mark'], ['s', 'scope'], ['h', 'hand'], ['z', 'zoom']]);
  document.addEventListener('keydown', e => {
    const k = e.key.toLowerCase(), mod = e.ctrlKey || e.metaKey;
    if (document.querySelector('dialog[open]')) { if (mod && k === 's') e.preventDefault(); return; }     // not the browser's Save page
    if (e.key === 'Escape' && document.querySelector('.menu.open')) { document.querySelector('.menu.open .menubtn').click(); return; }
    // the photo corner picker is a modal step of the import: Escape closes it only, tool keys wait
    if (app.importer.cornersOpen()) { if (e.key === 'Escape') { e.preventDefault(); app.importer.closeCorners(); } else if (mod && k === 's') e.preventDefault(); return; }
    const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName);
    if (mod && k === 's') { e.preventDefault(); act('save'); return; }
    if (mod && k === 'o') { e.preventDefault(); act('import-plan'); return; }
    if (typing) return;
    if (app.view !== 'plan' && !mod && e.key !== '?') return;     // tools and timeline live in the plan view
    if (mod && k === 'z') { e.preventDefault(); e.shiftKey ? E.redoAct() : E.undoAct(); return; }
    if (mod && k === 'y') { e.preventDefault(); E.redoAct(); return; }
    if (mod && (k === '0')) { e.preventDefault(); E.fit(); return; }
    if (mod && (k === '=' || k === '+')) { e.preventDefault(); E.view.zoom(1.25); return; }
    if (mod && k === '-') { e.preventDefault(); E.view.zoom(0.8); return; }
    if (mod) return;
    if (e.key === '?') { act('help'); return; }
    if (e.key === ' ') {
      if (document.activeElement?.tagName === 'BUTTON' || document.activeElement?.closest?.('#layers .layer')) return;
      e.preventDefault();
      if (!E.space) { E.space = true; E.view.c.style.cursor = 'grab'; }
      return;
    }
    if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); E.del(); return; }
    if (e.key === 'Escape') { if (E.overlay?.kind === 'nudge') { E.stopNudge(); return; } if (app.importer.active()) app.importer.cancel(); E.select(null); E.setTool('select'); return; }
    // a selected room or door: arrows move it (0.1 m, Shift 1 m); otherwise Left/Right step through the video
    if (e.key.startsWith('Arrow') && (E.sel?.type === 'room' || E.sel?.type === 'door') && !E.overlay) {
      const st = e.shiftKey ? 1 : 0.1, v = { ArrowLeft: [-st, 0], ArrowRight: [st, 0], ArrowUp: [0, st], ArrowDown: [0, -st] }[e.key];
      if (v) { e.preventDefault(); E.nudgeSel(...v); }
      return;
    }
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
}

main();
