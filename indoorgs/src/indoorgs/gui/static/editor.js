// Single-canvas editor: floor plan (rooms, doors) + per-section walking route and checkpoints + captured rooms (scope).
// Formats in CONTRACT.md section 4 (plan.json, path.json, scope.json). Changes auto-save shortly after; Ctrl+Z undoes.
import { api, apiFetch, toast, ask, icon, $, esc, T } from './util.js';
import { fromJson, toJson, roomPoly, boxFloor, snap, r3, pointInPoly, nearestWall, Polyline } from './model.js';
import { PlanView } from './view.js';

const RAD = Math.PI / 180;
const HANDLE = 6;              // handle size (px)
const MIN_STEP = 0.15;         // route drawing point spacing (m)
const WALK = 1.0;              // assumed walking speed when video length is unknown (m/s)
const SEC_COLORS = ['#5ec4e8', '#f7a440', '#7bd389', '#e86bb0', '#b59cf0', '#f2d04b', '#5fb8a8', '#ef6f6c'];
const SKIP = '[Not captured]';  // sentinel value (exported only)

export const TOOLS = [          // more: collapsed at first (expand with the dots button; shortcuts always work)
  { id: 'select', key: 'V', name: 'Select and move', tip: 'Select and move (V)' },
  { id: 'room', key: 'R', name: 'Room', tip: 'Room (R)\nDrag to draw a rectangle.' },
  { id: 'door', key: 'D', name: 'Door', tip: 'Door (D)\nClick a wall to add a door.' },
  'sep',
  { id: 'path', key: 'P', name: 'Route', tip: 'Route (P)\nDrag to draw the walking route.' },
  { id: 'mark', key: 'M', name: 'Checkpoint', tip: 'Checkpoint (M)\nPick a video frame, then click where you stood on the route.' },
  'sep',
  { id: 'hand', key: 'H', name: 'Pan', tip: 'Pan (H, or hold Space)' },
  { id: 'wand', key: 'W', name: 'Room wand', more: true, tip: 'Room wand (W)\nClick inside a room on the plan image.' },
  { id: 'scope', key: 'S', name: 'Captured rooms', more: true, tip: 'Captured rooms (S)\nClick the rooms this video saw. None picked = auto.' },
  { id: 'zoom', key: 'Z', name: 'Zoom', more: true, tip: 'Zoom (Z)\nClick to zoom in, Alt+click to zoom out.' },
];
const HINTS = {
  select: 'Click: select · Drag: move (hold Alt: no snap) · Arrows: nudge · Wheel: zoom',
  room: 'Drag to draw a room (hold Alt: no snap)',
  door: 'Click a wall to add a door',
  wand: 'Click inside a missing room or corridor',
  path: 'Drag the route from start to end',
  mark: 'Pick a frame, then click your position on the route',
  scope: 'Click the rooms this video saw (filled: picked, dashed: auto)',
  hand: 'Drag to pan',
  zoom: 'Click: zoom in · Alt+click: zoom out',
};

export function createEditor(app) {
  const view = new PlanView($('#plan-canvas'));
  const E = {
    view, model: { rooms: [], doors: [], source: { kind: 'boxes' } }, planExists: false,
    sec: null, paths: {}, pathExists: {}, autoA: {}, scopes: {}, cams: {},
    tool: 'select', sel: null, vis: { photo: true, rooms: true, secs: {} },
    overlay: null, drawRect: null, hoverWall: null, issues: [], space: false,
    undo: [], redo: [], dirtyPlan: false, dirtyPath: new Set(),
    planRev: 'none', pathRevs: {}, renames: {}, conflict: null, retryAfterRun: false,
  };
  // snap to the 0.1 m grid unless Alt is held (review 12-20: snapping could not be turned off)
  const snapOn = ev => !ev?.altKey;
  const roomOf = id => E.model.rooms.find(r => r.id === id);
  const secColor = name => SEC_COLORS[Math.max(0, app.sectionNames().indexOf(name)) % SEC_COLORS.length];
  const P = () => E.paths[E.sec];
  const emptyPath = () => ({ version: 1, camera_height: 1.4, sigma_xy: 0.5, sigma_z: 0.3, stroke: null, anchors: [] });
  const lineOf = d => (d?.stroke && d.stroke.length >= 2 ? new Polyline(d.stroke) : null);
  E.secColor = secColor;

  // ---------- undo ----------
  // a snapshot holds the plan, the current section and the routes of `extra` sections. Undo/redo snapshot the
  // routes the step they jump to holds too (review 12-20: redo lost a route drawn in another section)
  function snapshot(extra = []) {
    const ps = {};
    for (const n of new Set([E.sec, ...extra])) {
      const d = n && E.paths[n]; if (!d) continue;
      ps[n] = { p: d, a: d.anchors.map((x, i) => (E.autoA[n]?.has(x) ? i : -1)).filter(i => i >= 0) };
    }
    return JSON.stringify({ m: toJson(E.model), sec: E.sec, ps });
  }
  function checkpoint() { E.undo.push(snapshot()); if (E.undo.length > 100) E.undo.shift(); E.redo = []; }
  function restore(s) {
    const o = JSON.parse(s);
    E.model = fromJson(o.m);
    for (const [n, { p, a }] of Object.entries(o.ps || {})) {
      if (!app.sectionNames().includes(n)) continue;
      E.paths[n] = p; E.autoA[n] = new Set(a.map(i => p.anchors[i]).filter(Boolean)); markPath(n);
    }
    if (o.sec && o.sec !== E.sec && app.sectionNames().includes(o.sec)) app.selectSection(o.sec);
    E.sel = null; markPlan(); schedSave(); afterChange();
  }
  const secsOf = s => Object.keys(JSON.parse(s).ps || {});
  E.undoAct = () => { if (!E.undo.length) { toast('Nothing to undo'); return; } E.redo.push(snapshot(secsOf(E.undo.at(-1)))); restore(E.undo.pop()); toast('Undo'); };
  E.redoAct = () => { if (!E.redo.length) return; E.undo.push(snapshot(secsOf(E.redo.at(-1)))); restore(E.redo.pop()); toast('Redo'); };

  // ---------- auto-save ----------
  // Every edit bumps a revision; a save clears "dirty" only when no edit came in while its PUT was in flight
  // (review 12-19: an edit made during a slow PUT was lost and showed "Saved"). Saves run one at a time.
  let tSave = 0, planRev = 0;
  const pathRev = {};
  function markPlan() { E.dirtyPlan = true; planRev++; }
  function markPath(name) { E.dirtyPath.add(name); pathRev[name] = (pathRev[name] || 0) + 1; }
  function planChanged() { markPlan(); schedSave(); afterChange(); sched3d(); schedCheck(); }
  function pathChanged() { if (E.sec) { if (P()?.stroke) autoAnchors(P()); markPath(E.sec); } schedSave(); afterChange(); }
  function schedSave() { app.saveState('Saving…'); clearTimeout(tSave); tSave = setTimeout(saveAll, 800); }
  let saving = null, queued = null;
  function saveAll() {
    if (!saving) { saving = saveOnce().catch(e => [e.message]).finally(() => { saving = null; }); return saving; }
    if (!queued) queued = saving.then(() => { queued = null; return saveAll(); });   // one follow-up for every call made meanwhile
    return queued;
  }
  // rev: the file revision this page loaded ('none' = no file yet); null = a file it could not read (no check: saving
  // replaces it, as before)
  const revHdr = rev => (rev === null ? {} : { 'X-IndoorGS-Rev': rev || 'none' });
  const keepRev = (set, key) => h => { const r = h.get('X-IndoorGS-Rev'); if (r) set[key] = r; };
  // a save refused because the file changed elsewhere: autosave stops until the page is reloaded (review 12-20:
  // two tabs overwrote each other's edits without a word)
  function conflict(what, e) {
    if (!E.conflict) {
      E.conflict = { what, rev: e.rev };
      ask({ title: `${what} changed elsewhere`, ok: 'Reload', cancel: 'Not now',
        html: `<p>${esc(what)} was changed in another tab or program after this page loaded it. Saving here would overwrite that change, so this page stopped saving.</p><p>Reload to get the latest version (edits made here since the last save are lost).</p>`,
      }).then(go => { if (go) location.reload(); });     // not awaited: the save state says it at once
    }
    return `${what} changed in another tab or program: reload the page`;
  }
  // the server moved captured rooms along with a rename, or dropped deleted ones (review 12-20: stale scope.json)
  function scopeNews(list) {
    for (const x of list || []) {
      if (!x.yaml && E.scopes[x.section]) E.scopes[x.section].rooms = x.rooms;
      if (x.yaml) toast(`${x.section}: captured rooms ${x.removed.concat(Object.keys(x.renamed)).join(', ')} are set in project.yaml. Edit them there.`, true);
      else if (x.removed.length) toast(`${x.section}: captured room ${x.removed.join(', ')} removed${x.now_auto ? ', back to auto' : ''}. Pick the captured rooms again if needed.`, true);
      if (x.section === E.sec) loadScope(x.section);
    }
  }
  async function savePlan(msgs) {
    const rev = planRev;
    try {
      if (!E.model.rooms.length) {            // no rooms: plan.json is moved aside (plan_skip.json), never deleted
        if (!E.planExists) { if (rev === planRev) E.dirtyPlan = false; return; }
        const res = await api('/api/plan/clear', { method: 'POST', headers: revHdr(E.planRev) });
        E.planExists = false; E.planRev = 'none'; app.project.has_space = false; E.renames = {};
        if (rev === planRev) E.dirtyPlan = false;
        showIssues([]); scopeNews(res.scope);
        if (res.moved_to) toast(`Floor plan is empty now. The old one was kept as ${res.moved_to}.`);
        return;
      }
      const ren = { ...E.renames };
      const body = { ...toJson(E.model), ...(Object.keys(ren).length ? { _renames: ren } : {}) };
      const res = await api('/api/plan', { method: 'PUT', body, headers: revHdr(E.planRev) });
      E.planRev = res.rev || E.planRev;
      for (const [a, b] of Object.entries(ren)) if (E.renames[a] === b) delete E.renames[a];
      E.planExists = true; if (rev === planRev) E.dirtyPlan = false; showIssues(res.issues || []);
      app.project.has_space = true;
      scopeNews(res.scope);
    } catch (e) {
      if (e.conflict) msgs.push(conflict('The floor plan', e));
      else { if (e.status === 409) E.retryAfterRun = true; msgs.push(e.message); }
    }
  }
  async function saveOnce() {
    if (E.overlay) { app.saveState('Reviewing draft (not saved)'); return ['the draft on the plan is not accepted yet']; }
    if (E.conflict) { const m = [`${E.conflict.what} changed in another tab or program: reload the page`]; app.saveState('Not saved: ' + m[0], true); return m; }
    const msgs = [];
    if (E.dirtyPlan) await savePlan(msgs);
    for (const name of [...E.dirtyPath]) {
      const d = E.paths[name];
      if (!d) { E.dirtyPath.delete(name); continue; }
      if (!d.stroke || d.stroke.length < 2) { if (d.anchors.length === 0 && !E.pathExists[name]) E.dirtyPath.delete(name); else msgs.push(`${name}: not saved, no route`); continue; }
      if (d.anchors.length < 2) { msgs.push(`${name}: needs 2+ checkpoints to save`); continue; }
      const out = { version: 1, camera_height: d.camera_height, sigma_xy: d.sigma_xy, sigma_z: d.sigma_z, stroke: d.stroke,
        anchors: [...d.anchors].sort((a, b) => a.t - b.t).map(a => ({ ...(a.point ? { t: a.t, point: a.point } : { t: a.t, s: a.s }),
          ...(E.autoA[name]?.has(a) ? { auto: true } : {}) })) };
      try {
        const rev = pathRev[name];
        const res = await api(`/api/sections/${encodeURIComponent(name)}/path`, { method: 'PUT', body: out, headers: revHdr(E.pathRevs[name]) });
        if (res?.rev) E.pathRevs[name] = res.rev;
        if (rev === pathRev[name]) E.dirtyPath.delete(name);
        E.pathExists[name] = true;
        const s = app.project.sections.find(x => x.name === name); if (s) s.has_path = true;
        app.pathSaved?.(name);
      } catch (e) {
        if (e.conflict) { msgs.push(conflict(`The route of ${name}`, e)); break; }
        if (e.status === 409) E.retryAfterRun = true;
        msgs.push(`${name}: ${e.message}`);
      }
    }
    app.saveState(msgs.length ? 'Not saved: ' + msgs.join(' · ') : E.hasUnsaved() ? 'Saving…' : 'Saved', !!msgs.length);
    app.refreshGuide();
    return msgs;               // [] = everything saved (review 12-19: callers went on after a failed save)
  }
  E.saveNow = async () => { clearTimeout(tSave); E.dirtyPlan = E.dirtyPlan || !E.planExists && E.model.rooms.length > 0; return saveAll(); };
  E.hasUnsaved = () => E.dirtyPlan || E.dirtyPath.size > 0;
  // a build ended (in this GUI or a terminal): save what was edited while it ran (review 12-20: never retried)
  E.runEnded = () => { const again = E.retryAfterRun; E.retryAfterRun = false; if (E.hasUnsaved() && (again || !E.conflict)) E.saveNow(); };

  // ---------- anchors (markers) ----------
  function anchorPos(a, pl) {
    if (a.point) { if (!pl) return { q: a.point, s: null }; const pr = pl.project(a.point); return { q: pr.q, s: pr.s }; }
    return pl ? { q: pl.at(a.s), s: a.s } : null;
  }
  function posAt(d, t) {     // same rule as pathing.PathModel: constant speed between markers, stationary before/after
    const pl = lineOf(d); if (!pl) return null;
    const ks = d.anchors.map(a => [a.t, anchorPos(a, pl)?.s]).filter(k => k[1] != null).sort((a, b) => a[0] - b[0]);
    if (!ks.length) return null;
    let s;
    if (t <= ks[0][0]) s = ks[0][1];
    else if (t >= ks[ks.length - 1][0]) s = ks[ks.length - 1][1];
    else { let i = 1; while (ks[i][0] < t) i++; const [t0, s0] = ks[i - 1], [t1, s1] = ks[i]; s = t1 > t0 ? s0 + (s1 - s0) * (t - t0) / (t1 - t0) : s1; }
    return pl.at(s);
  }
  const sortedIdx = d => d.anchors.map((a, i) => i).sort((i, j) => d.anchors[i].t - d.anchors[j].t);
  E.sortedMarks = () => { const d = P(); if (!d) return []; return sortedIdx(d).map(i => ({ i, t: d.anchors[i].t, auto: E.autoA[E.sec]?.has(d.anchors[i]) })); };
  function videoLen(d) {
    const dur = app.timeline.duration();
    if (dur > 0) return dur;
    const pl = lineOf(d); return pl ? r3(pl.length / WALK) : 0;
  }
  // auto markers at route start/end if the user placed none: start = 0 s, end = video end (if unknown, last marker + remaining distance / walking speed).
  // recomputed whenever markers are added or moved (user markers unchanged)
  function autoAnchors(d, tell = false) {
    const auto = E.autoA[E.sec] || (E.autoA[E.sec] = new Set());
    const manual = d.anchors.filter(a => !auto.has(a));
    auto.clear();
    d.anchors = manual;
    const pl = lineOf(d);
    if (!pl) return;
    const ms = manual.map(a => ({ a, s: anchorPos(a, pl)?.s ?? 0 }));
    if (!ms.some(m => m.s < 0.5 || m.a.t < 0.5)) { const a = { t: 0, point: [...d.stroke[0]] }; d.anchors.push(a); auto.add(a); }
    if (!ms.some(m => m.s > pl.length - 0.5)) {
      const dur = app.timeline.duration();
      const last = ms.reduce((b, m) => (!b || m.a.t > b.a.t ? m : b), null);
      let end = last ? last.a.t + Math.max(0, pl.length - last.s) / WALK : pl.length / WALK;
      if (dur > 0) end = Math.max(dur, last ? last.a.t + 0.5 : 0);
      const a = { t: r3(end), point: [...d.stroke[d.stroke.length - 1]] }; d.anchors.push(a); auto.add(a);
      if (tell && !(dur > 0)) toast(`Video length unknown; end time estimated from walking speed (${end.toFixed(0)} s)`);
    }
  }
  E.posNow = () => { const d = P(); return d ? posAt(d, app.timeline.time()) : null; };

  // ---------- bends (same rule as pathing.required_bends) ----------
  // vertices of the line simplified with BEND_EPS (RDP) that turn BEND_ANGLE° or more require a checkpoint time. Bends within BEND_TOL m count as one
  const BEND_ANGLE = 45, BEND_EPS = 0.5, BEND_TOL = 1.0;
  function rdpIdx(pts, eps) {
    const keep = pts.map(() => false); keep[0] = keep[pts.length - 1] = true;
    const st = [[0, pts.length - 1]];
    while (st.length) {
      const [i, j] = st.pop(), [x1, y1] = pts[i], [x2, y2] = pts[j], dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy);
      let best = -1, k = -1;
      for (let m = i + 1; m < j; m++) {
        const [px, py] = pts[m], dd = L === 0 ? Math.hypot(px - x1, py - y1) : Math.abs(dy * px - dx * py + x2 * y1 - y2 * x1) / L;
        if (dd > best) { best = dd; k = m; }
      }
      if (k >= 0 && best > eps) { keep[k] = true; st.push([i, k], [k, j]); }
    }
    return keep.map((f, i) => (f ? i : -1)).filter(i => i >= 0);
  }
  function bendsOf(d) {
    const raw = (d?.stroke || []).filter((p, i, a) => !i || Math.hypot(p[0] - a[i - 1][0], p[1] - a[i - 1][1]) > 1e-6);
    if (raw.length < 3) return [];
    const pl = new Polyline(raw), idx = rdpIdx(raw, BEND_EPS), out = [];
    for (let k = 1; k < idx.length - 1; k++) {
      const [x0, y0] = raw[idx[k - 1]], [x1, y1] = raw[idx[k]], [x2, y2] = raw[idx[k + 1]];
      let turn = Math.atan2(y2 - y1, x2 - x1) - Math.atan2(y1 - y0, x1 - x0);
      turn = Math.abs(((turn + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI) / RAD;
      if (turn < BEND_ANGLE) continue;
      const s = pl.cum[idx[k]], last = out[out.length - 1];
      if (last && s - last.s1 <= BEND_TOL) { last.s1 = s; last.angle += turn; } else out.push({ s0: s, s1: s, angle: turn });
    }
    return out.map(b => ({ ...b, s: (b.s0 + b.s1) / 2, q: pl.at((b.s0 + b.s1) / 2), angle: Math.min(180, b.angle) }));
  }
  function missingBends(d) {
    const pl = lineOf(d); if (!pl) return [];
    const ss = d.anchors.map(a => anchorPos(a, pl)?.s).filter(s => s != null);
    return bendsOf(d).filter(b => !ss.some(s => s >= b.s0 - BEND_TOL && s <= b.s1 + BEND_TOL));
  }
  E.missingBends = name => (E.paths[name] ? missingBends(E.paths[name]) : []);
  function drawBends(g, d) {
    const miss = new Set(missingBends(d).map(b => b.s));
    for (const b of bendsOf(d)) {
      const X = view.sx(b.q[0]), Y = view.sy(b.q[1]), need = miss.has(b.s);
      g.save(); g.lineWidth = 2; g.strokeStyle = need ? T.err || '#ef5350' : T.ok || '#7bd389'; g.setLineDash(need ? [4, 3] : []);
      g.beginPath(); g.arc(X, Y, 13, 0, 7); g.stroke(); g.setLineDash([]);
      if (need) { g.fillStyle = T.err || '#ef5350'; g.font = '600 11px system-ui'; g.textAlign = 'center'; view.label('Needs a checkpoint', X, Y + 26); }
      g.restore();
    }
  }

  // ---------- drawing ----------
  view.draw = g => {
    const m = E.model;
    if (E.vis.rooms) {
      view.rooms(m.rooms, { selected: E.sel?.type === 'room' ? E.sel.obj : null, dim: !!E.overlay || ['path', 'mark'].includes(E.tool) });
      drawScope(g);
      for (const d of m.doors) { const r = roomOf(d.rooms[0]); view.door(d, r && roomPoly(r), E.sel?.obj === d); }
      if (E.sel?.type === 'room' && E.sel.obj.kind === 'box' && !E.overlay) drawHandles(g, E.sel.obj);
    }
    // other sections' routes faint, current section strong
    for (const name of app.sectionNames()) {
      const d = E.paths[name]; if (!d || E.vis.secs[name] === false) continue;
      if (name !== E.sec) drawRoute(g, d, secColor(name), 0.35);
    }
    if (E.sec && E.vis.secs[E.sec] !== false && P()) {
      if (E.overlay?.kind !== 'nudge') drawCams(g, E.cams[E.sec], secColor(E.sec));   // only the moved one while adjusting
      drawRoute(g, P(), secColor(E.sec), 1);
      drawFocus(g, P());
      drawBends(g, P());
      drawMarks(g, P());
      const cur = posAt(P(), app.timeline.time());
      if (cur) { g.fillStyle = T.cursor; g.strokeStyle = T.bg; g.lineWidth = 2; g.beginPath(); g.arc(view.sx(cur[0]), view.sy(cur[1]), 6, 0, 7); g.fill(); g.stroke(); }
    }
    if (E.drawRect) {
      const [a, b] = E.drawRect;
      g.strokeStyle = T.sel; g.fillStyle = T.selFill; g.lineWidth = 1.5; g.setLineDash([5, 3]);
      g.beginPath(); g.rect(view.sx(Math.min(a[0], b[0])), view.sy(Math.max(a[1], b[1])), view.px(Math.abs(b[0] - a[0])), view.px(Math.abs(b[1] - a[1])));
      g.fill(); g.stroke(); g.setLineDash([]);
      g.fillStyle = T.sel; g.font = '12px system-ui'; g.textAlign = 'center';
      view.label(`${Math.abs(b[0] - a[0]).toFixed(1)} × ${Math.abs(b[1] - a[1]).toFixed(1)} m`, view.sx((a[0] + b[0]) / 2), view.sy((a[1] + b[1]) / 2));
    }
    if (E.overlay) E.overlay.draw(g);
    if (E.hoverWall) { const { q } = E.hoverWall; g.fillStyle = T.door; g.beginPath(); g.arc(view.sx(q[0]), view.sy(q[1]), 5, 0, 7); g.fill(); }
    if (!m.rooms.length && !E.overlay && !view.bg) {
      g.fillStyle = T.mute; g.font = '15px system-ui'; g.textAlign = 'center';
      g.fillText('Drop a floor plan image here', view.w / 2, view.h / 2 - 8);
      g.font = '12px system-ui'; g.fillText('or draw rooms with the Room tool (R). A plan is optional.', view.w / 2, view.h / 2 + 14);
    }
  };
  function drawHandles(g, r) {
    const pts = boxFloor(r), rh = rotHandle(r);
    g.strokeStyle = T.handle; g.lineWidth = 1;
    g.beginPath(); g.moveTo(view.sx(r.cx), view.sy(r.cy)); g.lineTo(view.sx(rh[0]), view.sy(rh[1])); g.setLineDash([3, 3]); g.stroke(); g.setLineDash([]);
    g.fillStyle = T.bg; g.lineWidth = 1.5;
    for (const [x, y] of pts) { g.beginPath(); g.rect(view.sx(x) - HANDLE, view.sy(y) - HANDLE, HANDLE * 2, HANDLE * 2); g.fill(); g.stroke(); }
    g.beginPath(); g.arc(view.sx(rh[0]), view.sy(rh[1]), HANDLE, 0, 7); g.fill(); g.stroke();
    g.fillStyle = T.sel; g.font = '11px system-ui'; g.textAlign = 'center';
    g.fillText(`${r.w.toFixed(2)} × ${r.d.toFixed(2)} m${r.yaw ? ` · ${r.yaw.toFixed(1)}°` : ''}`, view.sx(r.cx), view.sy(r.cy) + 16);
  }
  function drawRoute(g, d, col, alpha) {
    const st = d.stroke; if (!st || st.length < 2) return;
    g.save(); g.globalAlpha = alpha; g.strokeStyle = col; g.lineWidth = alpha < 1 ? 2 : 3.5; g.lineJoin = g.lineCap = 'round';
    g.beginPath(); st.forEach(([x, y], i) => i ? g.lineTo(view.sx(x), view.sy(y)) : g.moveTo(view.sx(x), view.sy(y))); g.stroke();
    // direction arrow (middle)
    const pl = new Polyline(st), L = pl.length;
    for (const f of [0.33, 0.66]) {
      const p = pl.at(L * f), q = pl.at(Math.min(L, L * f + 0.3)), a = Math.atan2(-(q[1] - p[1]), q[0] - p[0]);
      const X = view.sx(p[0]), Y = view.sy(p[1]);
      g.fillStyle = col; g.beginPath(); g.moveTo(X + 7 * Math.cos(a), Y + 7 * Math.sin(a));
      g.lineTo(X + 6 * Math.cos(a + 2.4), Y + 6 * Math.sin(a + 2.4)); g.lineTo(X + 6 * Math.cos(a - 2.4), Y + 6 * Math.sin(a - 2.4)); g.fill();
    }
    g.fillStyle = col; g.beginPath(); g.arc(view.sx(st[0][0]), view.sy(st[0][1]), 5, 0, 7); g.fill();
    g.restore();
  }
  function drawCams(g, xy, col) {
    if (!xy?.length) return;
    g.save(); g.globalAlpha = 0.55; g.fillStyle = col;
    for (const [x, y] of xy) { g.beginPath(); g.arc(view.sx(x), view.sy(y), 1.8, 0, 7); g.fill(); }
    g.restore();
  }
  function drawMarks(g, d) {
    const pl = lineOf(d), auto = E.autoA[E.sec] || new Set();
    sortedIdx(d).forEach((i, k) => {
      const a = d.anchors[i], p = anchorPos(a, pl); if (!p) return;
      const X = view.sx(p.q[0]), Y = view.sy(p.q[1]), sel = E.sel?.type === 'mark' && E.sel.i === i;
      g.globalAlpha = auto.has(a) ? 0.7 : 1;
      g.fillStyle = T.anchor; g.strokeStyle = sel ? T.handle : secColor(E.sec); g.lineWidth = sel ? 3 : 2;
      g.beginPath(); g.arc(X, Y, 8, 0, 7); g.fill(); g.stroke();
      g.fillStyle = T.anchorTxt; g.font = '600 10px system-ui'; g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText(k + 1, X, Y + .5);
      g.textBaseline = 'alphabetic'; g.font = '11px system-ui'; g.fillStyle = T.label;
      view.label(fmt(a.t) + (auto.has(a) ? ' (auto)' : ''), X, Y - 12);
      g.globalAlpha = 1;
    });
  }
  function drawScope(g) {
    const sc = E.scopes[E.sec]; if (!sc || !E.sec) return;
    const man = new Set(sc.rooms), auto = new Set(sc.auto_rooms), show = E.tool === 'scope' || man.size;
    if (!show) return;
    for (const r of E.model.rooms) {
      if (!man.has(r.id) && !auto.has(r.id)) continue;
      view.poly(roomPoly(r));
      if (man.has(r.id)) { g.fillStyle = T.selFill; g.fill(); g.lineWidth = 2; g.strokeStyle = T.sel; g.stroke(); }
      else if (!man.size) { g.save(); g.setLineDash([6, 4]); g.lineWidth = 1.5; g.strokeStyle = T.sel; g.stroke(); g.restore(); }
    }
  }
  const fmt = t => { const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s.toFixed(1).padStart(4, '0')}`; };
  E.fmt = fmt;

  // ---------- handles, hit testing ----------
  function rotHandle(r) {
    const off = r.d / 2 + 24 / view.scale, c = Math.cos(r.yaw * RAD), s = Math.sin(r.yaw * RAD);
    return [r.cx - s * off, r.cy + c * off];
  }
  const near = (w, p, px = HANDLE + 3) => Math.hypot(view.px(w[0] - p[0]), view.px(w[1] - p[1])) <= px;
  function findWall(w) {
    let best = null;
    for (const r of E.model.rooms) {
      const nw = nearestWall(w, roomPoly(r));
      if (nw && view.px(nw.dist) < 12 && (!best || nw.dist < best.dist)) best = { ...nw, room: r };
    }
    return best;
  }
  function hitMark(w) {
    const d = P(); if (!d) return -1;
    const pl = lineOf(d);
    for (let i = d.anchors.length - 1; i >= 0; i--) {
      const p = anchorPos(d.anchors[i], pl);
      if (p && Math.hypot(view.px(w[0] - p.q[0]), view.px(w[1] - p.q[1])) < 10) return i;
    }
    return -1;
  }
  // doors follow (when a room is moved or resized)
  function doorTies(r) {
    const poly = roomPoly(r);
    return E.model.doors.filter(d => d.rooms.includes(r.id)).map(d => {
      const nw = nearestWall(d.center, poly), L = Math.hypot(nw.b[0] - nw.a[0], nw.b[1] - nw.a[1]) || 1;
      const n = [-(nw.b[1] - nw.a[1]) / L, (nw.b[0] - nw.a[0]) / L];
      let off = (d.center[0] - nw.q[0]) * n[0] + (d.center[1] - nw.q[1]) * n[1];
      if (Math.abs(off) < 0.3) off = 0;
      return { d, i: nw.i, u: nw.u, off };
    });
  }
  // which rooms a door joins: the walls within 0.3 m of it, nearest first, at most 2 (space/model.py
  // move_door(relink=True)). Review 12-20: a door kept its rooms after a drag or after a room was drawn against it.
  // A door that would join none keeps what it had (the checks then say it is off the wall).
  const DOOR_TOL = 0.3;
  function relinkDoor(d) {
    const near = E.model.rooms.map(r => ({ id: r.id, dist: nearestWall(d.center, roomPoly(r))?.dist ?? Infinity }))
      .filter(x => x.dist <= DOOR_TOL).sort((a, b) => a.dist - b.dist).slice(0, 2).map(x => x.id);
    if (near.length) d.rooms = near;
  }
  function relinkDoors() { for (const d of E.model.doors) relinkDoor(d); }
  E.relinkDoors = relinkDoors;
  function applyTies(r, ties) {
    const poly = roomPoly(r);
    for (const t of ties) {
      const a = poly[t.i % poly.length], b = poly[(t.i + 1) % poly.length], L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const n = [-(b[1] - a[1]) / L, (b[0] - a[0]) / L];
      t.d.center = [r3(a[0] + t.u * (b[0] - a[0]) + n[0] * t.off), r3(a[1] + t.u * (b[1] - a[1]) + n[1] * t.off)];
    }
  }

  // ---------- interaction ----------
  view.panMode = () => E.space || E.tool === 'hand';
  view.handler = {
    hover(w) {
      if (E.overlay) return E.overlay.hover?.(w);
      if (E.tool === 'door') { E.hoverWall = findWall(w); view.redraw(); }
      else if (E.hoverWall) { E.hoverWall = null; view.redraw(); }
    },
    down(w, ev) {
      if (E.overlay) return E.overlay.down(w, ev);
      switch (E.tool) {
        case 'room': return roomDrawAct(w, ev);
        case 'door': return addDoor(w);
        case 'wand': wandAt(w); return {};
        case 'path': return pathAct(w);
        case 'mark': {
          const hit = hitMark(w); if (hit >= 0) return markAct(hit);
          addMarkAt(w); return {};
        }
        case 'scope': {
          const r = [...E.model.rooms].reverse().find(x => pointInPoly(w, roomPoly(x)));
          if (r) { toggleScope(r.id); return {}; }
          return null;
        }
        case 'zoom': view.zoomAt(view.sx(w[0]), view.sy(w[1]), ev.altKey ? 1 / 1.6 : 1.6); return {};
      }
      return selectDown(w, ev);
    },
  };

  function selectDown(w, ev) {
    const sel = E.sel;
    if (sel?.type === 'room' && sel.obj.kind === 'box') {
      const r = sel.obj, pts = boxFloor(r);
      if (near(w, rotHandle(r))) return rotateAct(r, ev);
      for (let i = 0; i < 4; i++) if (near(w, pts[i])) return resizeAct(r, pts[(i + 2) % 4]);
    }
    const hm = E.vis.secs[E.sec] !== false ? hitMark(w) : -1;
    if (hm >= 0) return markAct(hm);
    for (const d of [...E.model.doors].reverse())
      if (Math.hypot(w[0] - d.center[0], w[1] - d.center[1]) < Math.max(d.width / 2, 8 / view.scale)) { select('door', d); return doorAct(d); }
    for (const r of [...E.model.rooms].reverse())
      if (pointInPoly(w, roomPoly(r))) { select('room', r); return moveAct(r, w); }
    select(null);
    return null;
  }
  function once(fn) { let done = false; return () => { if (!done) { done = true; fn(); } }; }
  function moveAct(r, w0) {
    const c0 = r.kind === 'box' ? [r.cx, r.cy] : null, f0 = r.kind === 'poly' ? r.floor.map(p => [...p]) : null;
    const ties = doorTies(r), cp = once(checkpoint);
    let moved = false;
    return {
      move(w, ev) {
        if (!moved && Math.hypot(view.px(w[0] - w0[0]), view.px(w[1] - w0[1])) < 3) return;
        cp();
        // the move snaps to 0.1 m steps, not the centre to the grid (review 12-20: an off-grid room jumped and
        // left the wall it shared); Alt held = no snap
        const dx = snap(w[0] - w0[0], snapOn(ev)), dy = snap(w[1] - w0[1], snapOn(ev));
        if (r.kind === 'box') { r.cx = r3(c0[0] + dx); r.cy = r3(c0[1] + dy); }
        else r.floor = f0.map(([x, y]) => [r3(x + dx), r3(y + dy)]);
        applyTies(r, ties); moved = true; view.redraw(); props();
      },
      up() { if (moved) { relinkDoors(); planChanged(); } },
    };
  }
  function resizeAct(r, opp) {
    const ties = doorTies(r), cp = once(checkpoint);     // a click on a handle without a drag is no undo step
    let moved = false;
    return {
      move(w, ev) {
        cp(); moved = true;
        const m = [snap(w[0], snapOn(ev)), snap(w[1], snapOn(ev))];
        const c = Math.cos(r.yaw * RAD), s = Math.sin(r.yaw * RAD), vx = m[0] - opp[0], vy = m[1] - opp[1];
        const lx = c * vx + s * vy, ly = -s * vx + c * vy;
        r.w = r3(Math.max(0.2, Math.abs(lx))); r.d = r3(Math.max(0.2, Math.abs(ly)));
        const sx = Math.sign(lx) || 1, sy = Math.sign(ly) || 1;
        r.cx = r3(opp[0] + (c * sx * r.w - s * sy * r.d) / 2); r.cy = r3(opp[1] + (s * sx * r.w + c * sy * r.d) / 2);
        applyTies(r, ties); view.redraw(); props();
      },
      up() { if (moved) { relinkDoors(); planChanged(); } },
    };
  }
  function rotateAct(r) {
    const ties = doorTies(r), cp = once(checkpoint);
    let moved = false;
    return {
      move(w, ev) {
        cp(); moved = true;
        let a = Math.atan2(w[1] - r.cy, w[0] - r.cx) / RAD - 90;
        a = ((a + 180) % 360 + 360) % 360 - 180;
        if (!ev.shiftKey) a = Math.round(a / 5) * 5;
        r.yaw = r3(a); applyTies(r, ties); view.redraw(); props();
      },
      up() { if (moved) { relinkDoors(); planChanged(); } },
    };
  }
  function doorAct(d) {
    const cp = once(checkpoint);
    let moved = false;
    return {
      move(w) {
        cp(); moved = true;
        const wall = findWall(w), r = wall?.room || roomOf(d.rooms[0]);       // any room's wall under the pointer
        const nw = wall || (r ? nearestWall(w, roomPoly(r)) : null);
        d.center = nw ? [r3(nw.q[0]), r3(nw.q[1])] : [r3(w[0]), r3(w[1])];
        view.redraw(); props();
      },
      up() { if (moved) { relinkDoor(d); planChanged(); props(); } },
    };
  }
  function addDoor(w) {
    const wall = findWall(w);
    if (!wall) { toast('Click on a room wall to add a door there.'); return {}; }
    checkpoint();
    const q = wall.q, rooms = [wall.room.id];
    for (const r of E.model.rooms) if (r !== wall.room && nearestWall(q, roomPoly(r)).dist < 0.3) rooms.push(r.id);
    let n = 1; while (E.model.doors.some(d => d.id === `door${n}`)) n++;
    const d = { id: `door${n}`, rooms, center: [r3(q[0]), r3(q[1])], width: 0.9, height: 2.1 };
    E.model.doors.push(d); select('door', d); planChanged();
    return doorAct(d);
  }
  function newRoomId() { let n = E.model.rooms.length + 1; while (roomOf(`room${n}`)) n++; return `room${n}`; }
  function roomDrawAct(w0, ev0) {
    const a = [snap(w0[0], snapOn(ev0)), snap(w0[1], snapOn(ev0))];
    E.drawRect = [a, a];
    return {
      move(w, ev) { E.drawRect = [a, [snap(w[0], snapOn(ev)), snap(w[1], snapOn(ev))]]; view.redraw(); },
      up() {
        const [p, q] = E.drawRect; E.drawRect = null;
        const wd = Math.abs(q[0] - p[0]), dd = Math.abs(q[1] - p[1]);
        if (wd < 0.5 || dd < 0.5) { toast('Drag to draw a room (at least 0.5 m)'); view.redraw(); return; }
        checkpoint();
        const ceil = E.model.rooms[0]?.ceiling_z ?? 2.6;
        const r = { id: newRoomId(), name: '', kind: 'box', cx: r3((p[0] + q[0]) / 2), cy: r3((p[1] + q[1]) / 2), w: r3(wd), d: r3(dd), yaw: 0, floor_z: 0, ceiling_z: ceil };
        E.model.rooms.push(r); relinkDoors(); select('room', r); planChanged();
      },
    };
  }
  function pathAct(w) {
    if (!E.sec) { toast('Add a video first: the route belongs to a video.'); return {}; }
    checkpoint();
    const d = P();
    const keepManual = d.anchors.filter(a => !E.autoA[E.sec]?.has(a));
    d.stroke = [[r3(w[0]), r3(w[1])]];
    return {
      move(w2) {
        const last = d.stroke[d.stroke.length - 1];
        if (Math.hypot(w2[0] - last[0], w2[1] - last[1]) >= MIN_STEP) { d.stroke.push([r3(w2[0]), r3(w2[1])]); view.redraw(); }
      },
      up() {
        if (d.stroke.length < 2) { d.stroke = null; toast('Route too short: drag along the path you walked.'); E.undo.pop(); view.redraw(); return; }
        d.anchors = keepManual;
        autoAnchors(d, true);
        pathChanged();
        const nb = missingBends(d).length;
        if (keepManual.length) toast(`${keepManual.length} checkpoints moved to the new route. Check where they are.`);
        else toast(nb ? `Route drawn. ${nb} sharp ${nb === 1 ? 'turn needs' : 'turns need'} a checkpoint (M).` : 'Route drawn', 'ok');
      },
    };
  }
  function addMarkAt(w) {
    if (!E.sec) { toast('Add a video first'); return; }
    const d = P(), pl = lineOf(d);
    if (!pl) { toast('Draw the route first (P), then place checkpoints on it.'); return; }
    const pr = pl.project(w);
    if (view.px(pr.dist) > 24) { toast('Click on the route line.'); return; }
    checkpoint();
    const t = r3(app.timeline.time());
    const auto = E.autoA[E.sec] || new Set();
    // replaces an auto marker near the same time
    d.anchors = d.anchors.filter(a => !(auto.has(a) && Math.abs(a.t - t) < 0.5));
    const a = { t, point: [r3(pr.q[0]), r3(pr.q[1])] };
    d.anchors.push(a);
    pathChanged();
    E.sel = { type: 'mark', i: d.anchors.indexOf(a) }; props(); afterChange();
    toast(`Checkpoint at ${fmt(t)}`, 'ok');
  }
  function markAct(i) {
    const d = P(); E.sel = { type: 'mark', i }; props(); afterChange();
    const a0 = d.anchors[i];
    if (a0) app.timeline.seek(a0.t);
    const cp = once(checkpoint);
    let moved = false;
    return {
      move(w2) {
        cp(); moved = true;
        const a = d.anchors[i], pl = lineOf(d), q = pl ? pl.project(w2).q : w2;
        delete a.s; a.point = [r3(q[0]), r3(q[1])]; E.autoA[E.sec]?.delete(a); view.redraw();
      },
      up() { if (moved) { pathChanged(); E.sel = { type: 'mark', i: d.anchors.indexOf(a0) }; props(); afterChange(); } },
    };
  }

  // ---------- captured rooms (scope) ----------
  async function loadScope(name) {
    try { E.scopes[name] = await api(`/api/sections/${encodeURIComponent(name)}/scope`); }
    catch (e) { E.scopes[name] = { rooms: [], auto_rooms: [], auto_basis: null, origin: null, yaml_rooms: [] }; }
    if (name === E.sec) { props(); view.redraw(); }
  }
  async function saveScope(ids) {
    try {
      await api(`/api/sections/${encodeURIComponent(E.sec)}/scope`, { method: 'PUT', body: { version: 1, rooms: ids } });
      toast(ids.length ? `Captured rooms: ${ids.map(id => roomOf(id)?.name || id).join(', ')}` : 'Captured rooms: auto', 'ok');
    } catch (e) { toast(e.message, true); }
    await loadScope(E.sec);
  }
  async function toggleScope(id) {
    if (!E.sec) { toast('Add a video first'); return; }
    if (E.dirtyPlan || !E.planExists) await E.saveNow();
    const cur = E.scopes[E.sec]?.rooms || [];
    saveScope(cur.includes(id) ? cur.filter(x => x !== id) : [...cur, id]);
  }
  E.scopeAuto = () => { if (E.sec) saveScope([]); };

  // ---------- room wand ----------
  function sharedDoor(a, b, id) {
    const A = [a.cx - a.w / 2, a.cy - a.d / 2, a.cx + a.w / 2, a.cy + a.d / 2], B = [b.cx - b.w / 2, b.cy - b.d / 2, b.cx + b.w / 2, b.cy + b.d / 2], e = 0.05;
    for (const ax of [0, 1]) {
      const o = 1 - ax;
      for (const [p, q] of [[A[ax + 2], B[ax]], [B[ax + 2], A[ax]]]) {
        if (Math.abs(p - q) > e) continue;
        const lo = Math.max(A[o], B[o]), hi = Math.min(A[o + 2], B[o + 2]);
        if (hi - lo < 0.3) continue;
        const c = ax === 0 ? [r3(p), r3((lo + hi) / 2)] : [r3((lo + hi) / 2), r3(p)];
        return { id, rooms: [a.id, b.id], center: c, width: r3((hi - lo) * 0.9), height: 2.1 };
      }
    }
    return null;
  }
  E.sharedDoor = sharedDoor;
  let wandBusy = false;
  async function wandAt(w) {
    if (E.overlay?.wand) return E.overlay.wand(w);
    const s = E.model.source || {};
    if (s.kind !== 'image' || !s.file) { toast('The room wand works on an imported plan image.'); return; }
    if (wandBusy) return;
    wandBusy = true; app.busy('Detecting room…');
    const off = s.offset || [0, 0];
    try {
      const j = await api('/api/plan/wand', { method: 'POST', body: {
        source_file: `floorplan/source/${s.file}`, corners: s.corners, size_m: s.size_m, px_per_m: s.px_per_m,
        point: [w[0] - off[0], w[1] - off[1]], tol: 18 } });
      checkpoint();
      const made = wandRooms(j, E.model.rooms, E.model.doors, off);
      relinkDoors(); planChanged();
      select('room', made[0]);
      toast(`${j.kind === 'corridor' ? 'Corridor' : 'Room'} found (${Math.round(j.conf * 100)}% sure)`, 'ok');
    } catch (e) { toast(e.message, true); }
    finally { wandBusy = false; app.busy(null); }
  }
  // wand result -> box rooms (appended to rooms/doors). Also used by importer
  function wandRooms(j, rooms, doors, off) {
    const base = j.kind === 'corridor' ? 'corr' : 'room', taken = new Set(rooms.map(r => r.id));
    let n = 1; while ([...taken].some(id => id === `${base}${n}` || id.startsWith(`${base}${n}_`))) n++;
    const gid = `${base}${n}`, ceil = rooms[0]?.ceiling_z ?? 2.7;
    const made = j.rooms.map((x, i) => ({
      id: j.rooms.length > 1 ? `${gid}_${i + 1}` : gid, name: j.kind === 'corridor' ? 'Corridor' : '', floor_z: 0, ceiling_z: ceil,
      kind: 'box', cx: r3(x.box.center[0] + off[0]), cy: r3(x.box.center[1] + off[1]), w: x.box.size[0], d: x.box.size[1], yaw: 0 }));
    const dt = new Set(doors.map(d => d.id));
    for (let a = 0; a < made.length; a++) for (let b = a + 1; b < made.length; b++) {
      let k = 1; while (dt.has(`${gid}_door${k}`)) k++;
      const d = sharedDoor(made[a], made[b], `${gid}_door${k}`); if (d) { doors.push(d); dt.add(d.id); }
    }
    rooms.push(...made);
    return made;
  }
  E.wandRooms = wandRooms;

  // ---------- selection, delete ----------
  function select(type, obj) {
    E.sel = type ? { type, obj } : null;
    props(); view.redraw(); app.renderLayers();
  }
  E.select = select;
  // arrow keys move the selected room or door (review 12-20: rooms and doors could not be reached by keyboard).
  // Presses in a row on the same object are one undo step.
  let nudgeLast = { obj: null, t: 0 };
  E.nudgeSel = (dx, dy) => {
    const s = E.sel; if (!s || (s.type !== 'room' && s.type !== 'door') || E.overlay) return false;
    let c = null;
    if (s.type === 'door') {
      const d = s.obj, w = [d.center[0] + dx, d.center[1] + dy], r = roomOf(d.rooms[0]);
      const nw = r ? nearestWall(w, roomPoly(r)) : null;          // a door stays on its wall: it slides along it
      c = nw ? [r3(nw.q[0]), r3(nw.q[1])] : [r3(w[0]), r3(w[1])];
      if (c[0] === d.center[0] && c[1] === d.center[1]) return true;          // across its wall: nothing to do
    }
    const now = performance.now();
    if (nudgeLast.obj !== s.obj || now - nudgeLast.t > 1000) checkpoint();
    nudgeLast = { obj: s.obj, t: now };
    if (s.type === 'room') {
      const r = s.obj, ties = doorTies(r);
      if (r.kind === 'box') { r.cx = r3(r.cx + dx); r.cy = r3(r.cy + dy); }
      else r.floor = r.floor.map(([x, y]) => [r3(x + dx), r3(y + dy)]);
      applyTies(r, ties);
    } else s.obj.center = c;
    relinkDoors(); planChanged(); props();
    return true;
  };
  E.del = () => {
    const s = E.sel; if (!s) return;
    if (s.type === 'mark') {
      checkpoint(); const d = P(); E.autoA[E.sec]?.delete(d.anchors[s.i]); d.anchors.splice(s.i, 1); E.sel = null; pathChanged(); props(); return;
    }
    if (s.type !== 'room' && s.type !== 'door') return;
    checkpoint();
    if (s.type === 'room') {
      E.model.rooms = E.model.rooms.filter(r => r !== s.obj);
      E.model.doors = E.model.doors.map(d => ({ ...d, rooms: d.rooms.filter(id => id !== s.obj.id) })).filter(d => d.rooms.length);
      relinkDoors();
    } else E.model.doors = E.model.doors.filter(d => d !== s.obj);
    select(null); planChanged();
  };

  function setTool(t) {
    if (!TOOLS.some(x => x.id === t)) return;
    E.tool = t; E.hoverWall = null;
    if (E.sel?.type === 'mark' && !['select', 'mark', 'hand', 'zoom'].includes(t)) E.sel = null;
    document.querySelectorAll('#tools button[data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === t));
    if (TOOLS.find(x => x.id === t)?.more) $('#tools-more-box').classList.remove('hidden');
    $('#tl-mark').classList.toggle('on', t === 'mark');
    view.cursor = { hand: 'grab', zoom: 'zoom-in', select: '' }[t] ?? 'crosshair';
    view.c.style.cursor = view.cursor;
    $('#hint').textContent = HINTS[t];
    if (t === 'scope' && E.sec && !E.scopes[E.sec]) loadScope(E.sec);
    if ((t === 'path' || t === 'mark' || t === 'scope') && !E.sec) toast('Add a video first: the route belongs to a video.');
    if (t === 'wand' && E.model.source?.kind !== 'image' && !E.overlay) toast('The room wand works on an imported plan image.');
    app.toolChanged?.(t);
    props(); view.redraw();
  }
  E.setTool = setTool;

  // ---------- properties panel ----------
  let fid = 0;                   // ids that tie each label to its input (screen readers)
  const num = (label, key, obj, step = 0.1, extra = '') => { const id = `pf-${++fid}`; return `<label for="${id}">${label}</label><input type="number" id="${id}" step="${step}" data-k="${key}" value="${esc(obj[key] == null ? '' : r3(obj[key]))}" ${extra}>`; };
  const txt = (label, key, obj) => { const id = `pf-${++fid}`; return `<label for="${id}">${label}</label><input type="text" id="${id}" data-k="${key}" value="${esc(obj[key] ?? '')}">`; };
  function props() {
    const el = $('#props'), s = E.sel;
    if (document.activeElement && el.contains(document.activeElement) && E.editing === (s?.obj ?? s?.i ?? 'none') && document.activeElement.tagName === 'INPUT') {
      el.querySelectorAll('input[data-k]').forEach(i => { if (i !== document.activeElement && s?.obj && typeof s.obj[i.dataset.k] === 'number') i.value = r3(s.obj[i.dataset.k]); });
      return;
    }
    E.editing = s?.obj ?? s?.i ?? 'none';
    if (E.overlay?.kind === 'nudge') return nudgeProps(el);
    if (s?.type === 'room') return roomProps(el, s.obj);
    if (s?.type === 'door') return doorProps(el, s.obj);
    if (s?.type === 'mark') return markProps(el, s.i);
    if (s?.type === 'plan') return planProps(el);
    return sectionProps(el);
  }
  E.props = props;
  function bindInputs(el, o, kind) {
    el.querySelectorAll('input[data-k]').forEach(i => i.onchange = () => setProp(o, i.dataset.k, i.value, i, kind));
  }
  function roomProps(el, o) {
    const box = o.kind === 'box', h = o.ceiling_z != null ? r3(o.ceiling_z - o.floor_z) : '';
    el.innerHTML = `<h4>Room</h4><div class="form">
      ${txt('Name', 'name', o)}
      ${box ? num('Width (m)', 'w', o) + num('Depth (m)', 'd', o) : '<label>Shape</label><span class="small muted">Polygon (move only)</span>'}
      <label for="pf-h">Ceiling height (m)</label><input type="number" step="0.1" id="pf-h" data-k="_h" value="${esc(h)}">
      </div>
      <button class="big" id="p-del">Delete room</button>
      <details class="adv"><summary>Advanced</summary><div class="form">
        ${txt('id', 'id', o)}
        ${box ? num('Centre X (m)', 'cx', o) + num('Centre Y (m)', 'cy', o) + num('Rotation (°)', 'yaw', o, 1) : ''}
        ${num('Floor height (m)', 'floor_z', o)}${num('Ceiling height above 0 (m)', 'ceiling_z', o)}</div></details>`;
    bindInputs(el, o, 'room');
    $('#p-del').onclick = E.del;
  }
  function doorProps(el, o) {
    el.innerHTML = `<h4>Door</h4><div class="form">${num('Width (m)', 'width', o)}</div>
      <p class="small muted">Drag along the wall to move.</p>
      <button class="big" id="p-del">Delete door</button>
      <details class="adv"><summary>Advanced</summary><div class="form">${txt('id', 'id', o)}
        <label for="pf-rooms">Joins rooms</label><input type="text" id="pf-rooms" data-k="rooms" value="${esc(o.rooms.join(', '))}">
        ${num('Height (m)', 'height', o)}
        <label>Position</label><span class="small">${r3(o.center[0])}, ${r3(o.center[1])}</span></div></details>`;
    bindInputs(el, o, 'door');
    $('#p-del').onclick = E.del;
  }
  function markProps(el, i) {
    const d = P(), a = d?.anchors[i];
    if (!a) { E.sel = null; return sectionProps(el); }
    const k = sortedIdx(d).indexOf(i) + 1, auto = E.autoA[E.sec]?.has(a);
    el.innerHTML = `<h4>Checkpoint ${k}</h4>
      <p class="help">${auto ? 'Placed automatically at the start or end of the route. Edit it to set it yourself.' : 'Where you stood at this video time.'}</p>
      <div class="form"><label for="m-t">Video time (s)</label><input type="number" step="0.1" min="0" id="m-t" value="${esc(a.t)}"></div>
      <div class="btnrow"><button id="m-now" title="Use the current video time">Use current time</button><button id="m-seek">Go to this frame</button></div>
      <button class="big" id="p-del">Delete checkpoint</button>`;
    const keep = () => { E.sel = { type: 'mark', i: d.anchors.indexOf(a) }; };
    $('#m-t').onchange = e => { const v = parseFloat(e.target.value); if (Number.isFinite(v) && v >= 0 && r3(v) !== a.t) { checkpoint(); a.t = r3(v); E.autoA[E.sec]?.delete(a); pathChanged(); keep(); } setTimeout(props); };
    $('#m-now').onclick = () => { checkpoint(); a.t = r3(app.timeline.time()); E.autoA[E.sec]?.delete(a); pathChanged(); keep(); props(); };
    $('#m-seek').onclick = () => app.timeline.seek(a.t);
    $('#p-del').onclick = E.del;
  }
  function planProps(el) {
    const s = E.model.source || {}, sc = s.scale;
    const sig = Number.isFinite(sc?.rel_sigma) && sc.rel_sigma > 0 ? sc.rel_sigma : 0.2;      // plan.json is a file anyone can edit
    const scaleTxt = !sc || sc.source === 'measured' ? 'measured' : `estimated (±${Math.round(sig * 100)}%, refined from the videos)`;
    el.innerHTML = `<h4>Floor Plan</h4>
      <p class="small">${E.model.rooms.length} rooms · ${E.model.doors.length} doors</p>
      ${app.project.has_plan_image ? `<div class="form"><label for="bg-op">Image opacity</label><input type="range" min="0" max="1" step="0.05" id="bg-op" value="${esc(app.bgCfg.opacity)}"></div>` : '<p class="small muted">No plan image.</p>'}
      <div class="form"><label for="all-ceil">Ceiling, all rooms (m)</label><input type="number" step="0.1" id="all-ceil" placeholder="e.g. 2.6"></div>
      <p class="small muted">Scale ${esc(scaleTxt)}</p>
      <h4 style="margin-top:12px">Checks</h4><div id="issues">${issuesHtml()}</div>
      <details class="adv"><summary>Advanced</summary>
        <div class="form" id="bg-align"></div>
        <p class="help">Where the plan image sits under the rooms.</p></details>`;
    const op = $('#bg-op'); if (op) op.oninput = () => { app.bgCfg.opacity = +op.value; app.saveBgCfg(); app.applyBg(); };
    $('#all-ceil').onchange = e => { const v = parseFloat(e.target.value); if (!isNaN(v) && v > 0) { checkpoint(); E.model.rooms.forEach(r => r.ceiling_z = r3(r.floor_z + v)); planChanged(); } };
    app.bgAlignForm($('#bg-align'));
    bindIssues();
  }
  function sectionProps(el) {
    if (!E.sec) {
      el.innerHTML = '<p class="help">Click a room, a door or a checkpoint to edit it. Add a video to start a route.</p>';
      return;
    }
    const sec = app.project.sections.find(s => s.name === E.sec) || {}, d = P() || emptyPath(), sc = E.scopes[E.sec];
    const pl = lineOf(d), marks = E.sortedMarks();
    const nm = id => esc(roomOf(id)?.name || id);
    const scopeTxt = !sc ? '<span class="muted">…</span>' : sc.rooms.length ? `${sc.rooms.map(nm).join(', ')} <span class="muted">(manual)</span>`
      : `Auto <span class="muted">${sc.auto_rooms.length ? '(' + sc.auto_rooms.map(nm).join(', ') + ')' : ''}</span>`;
    el.innerHTML = `<h4><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${secColor(E.sec)}"></span> ${esc(E.sec)}</h4>
      ${sec.images ? `<p class="small muted" title="${esc(sec.images)}">Photo folder: ${esc(String(sec.images).split(/[\\/]/).pop())}</p>`
        : `<p class="small ${sec.video_exists ? 'muted' : 'warn'}" title="${esc(sec.video || '')}">${sec.video_exists ? 'Video: ' : 'Video missing: '}${esc(String(sec.video || '').split(/[\\/]/).pop())}</p>`}
      ${sec.route_free && !pl ? `<p class="small"><b>${sec.route_free === 'import' ? 'Imported registration: no route needed' : 'Fast poses (LingBot): no route needed'}</b></p>
      <p class="small">Captured room: ${sc?.rooms.length ? '' : '<span class="miss">not set</span>'}</p>
      <p class="help">The merge places this section in the room you pick.</p>
      <button id="sec-room" class="big">Set captured room</button>`
      : `<p class="small">Route: ${pl ? `<b>${pl.length.toFixed(1)} m</b>` : '<span class="miss">not drawn yet</span> · use the Route tool (P)'}</p>
      <p class="small">Checkpoints: ${marks.length}${pl ? (() => { const nb = missingBends(d).length; return nb ? ` · <span class="miss">${nb} ${nb === 1 ? 'turn needs' : 'turns need'} one</span>` : ' · every turn has one'; })() : ''}</p>`}
      ${marks.length ? `<ul class="marks">${marks.map((m, k) => `<li data-i="${m.i}" class="${E.sel?.type === 'mark' && E.sel.i === m.i ? 'sel' : ''}">
        <span class="t">${k + 1}. ${fmt(m.t)}${m.auto ? ' <span class="muted">(auto)</span>' : ''}</span><button class="ghost" data-del="${m.i}" title="Delete checkpoint ${k + 1}" aria-label="Delete checkpoint ${k + 1}">${icon('x')}</button></li>`).join('')}</ul>` : ''}
      ${app.project.has_space ? '<button id="sec-nudge" class="big">Adjust position in the building</button><p class="help">Only if this section lands in the wrong place after a build.</p>' : ''}
      <p class="small">Captured rooms: ${scopeTxt}</p>
      <p class="help">The rooms this video saw. Auto is right for most sections.</p>
      ${sc?.rooms.length ? '<button id="sc-auto" class="big">Back to auto</button>' : ''}
      ${sc?.yaml_rooms?.length ? '<p class="small muted" title="project.yaml sections[].rooms">Captured rooms are also set in the project settings file.</p>' : ''}
      <details class="adv"><summary>Advanced</summary><div class="form">
        ${num('Camera height (m)', 'camera_height', d, 0.05, 'min="0.3"')}${num('Route slack, sideways (m)', 'sigma_xy', d, 0.1, 'min="0.01" title="How far the camera may be from the drawn route (sigma_xy)"')}${num('Route slack, height (m)', 'sigma_z', d, 0.1, 'min="0.01" title="How far the camera may be from camera height (sigma_z)"')}
      </div><p class="help">Camera height sets the scale; measure it if you can. Slack: how closely you followed the drawn route.</p>
      <div class="btnrow"><button id="sec-clear">Clear route</button></div></details>`;
    el.querySelectorAll('.marks li').forEach(li => {
      li.querySelector('.t').onclick = () => { E.sel = { type: 'mark', i: +li.dataset.i }; app.timeline.seek(P().anchors[+li.dataset.i].t); props(); afterChange(); };
      li.querySelector('[data-del]').onclick = () => { E.sel = { type: 'mark', i: +li.dataset.i }; E.del(); };
    });
    el.querySelectorAll('input[data-k]').forEach(i => i.onchange = () => {
      const v = parseFloat(i.value); if (!Number.isFinite(v) || v <= 0) { toast('Enter a number above 0', true); i.value = d[i.dataset.k]; return; }
      if (v === d[i.dataset.k]) return;
      checkpoint(); d[i.dataset.k] = v; pathChanged();
    });
    const sa = $('#sc-auto'); if (sa) sa.onclick = E.scopeAuto;
    const nb = $('#sec-nudge'); if (nb) nb.onclick = () => E.startNudge(E.sec);
    const sr = $('#sec-room'); if (sr) sr.onclick = () => E.setTool('scope');
    $('#sec-clear').onclick = () => { checkpoint(); d.stroke = null; d.anchors = []; E.autoA[E.sec]?.clear(); pathChanged(); props(); };
  }
  // a property typed in the panel. Rejected values and values that change nothing add no undo step (review 12-20:
  // they cleared the redo list)
  const ROOM_ID = /^[A-Za-z0-9_-]+$/;            // same rule as space/model.py SpaceModel._check_id (and the server)
  function setProp(o, k, v, input, kind) {
    const no = msg => { if (msg) toast(msg, true); setTimeout(props); };
    const pos = ['w', 'd', 'width', 'height'];
    let apply;
    if (k === 'id') {
      v = v.trim();
      const list = kind === 'room' ? E.model.rooms : E.model.doors;
      if (v === o.id) return no();
      if (!v || list.some(x => x !== o && x.id === v)) { input.value = o.id; return no('That id is empty or already used'); }
      if (!ROOM_ID.test(v)) { input.value = o.id; return no('Use letters, digits, _ or - only in an id'); }
      apply = () => {
        if (kind === 'room') {
          const old = o.id;
          E.model.doors.forEach(d => d.rooms = d.rooms.map(id => id === old ? v : id));
          // the server moves the captured rooms (scope.json) along; chains a->b->c are sent as a->c
          const from = Object.keys(E.renames).find(a => E.renames[a] === old);
          if (from) { if (from === v) delete E.renames[from]; else E.renames[from] = v; } else E.renames[old] = v;
        }
        o.id = v;
      };
    } else if (k === 'name') { if (v === (o.name ?? '')) return no(); apply = () => { o.name = v; }; }
    else if (k === 'rooms') {
      const ids = v.split(',').map(x => x.trim()).filter(Boolean);
      if (JSON.stringify(ids) === JSON.stringify(o.rooms)) return no();
      apply = () => { o.rooms = ids; };
    } else if (k === 'ceiling_z' && v === '') { if (o.ceiling_z == null) return no(); apply = () => { o.ceiling_z = null; }; }
    else if (k === '_h') {
      const n = parseFloat(v);
      if (!(n > 0) || !Number.isFinite(n)) return no('Enter a number above 0');
      const cz = r3(o.floor_z + n); if (cz === o.ceiling_z) return no();
      apply = () => { o.ceiling_z = cz; };
    } else {
      const n = parseFloat(v);
      if (!Number.isFinite(n) || (pos.includes(k) && n <= 0)) return no('Enter a number above 0');
      if (n === o[k]) return no();
      apply = () => {
        const ties = kind === 'room' && ['cx', 'cy', 'w', 'd', 'yaw'].includes(k) ? doorTies(o) : null;
        o[k] = n;
        if (ties) { applyTies(o, ties); relinkDoors(); }
        if (kind === 'door' && k === 'width') relinkDoor(o);
      };
    }
    checkpoint(); apply();
    E.editing = null; planChanged();
    setTimeout(props);
  }

  // ---------- checks ----------
  let tCheck = 0;
  function schedCheck() { clearTimeout(tCheck); tCheck = setTimeout(check, 400); }
  async function check() {
    if (!E.model.rooms.length) { showIssues([]); return; }
    try { showIssues((await api('/api/plan/validate', { method: 'POST', body: toJson(E.model) })).issues); } catch { /* ignore */ }
  }
  function issuesHtml() {
    const xs = E.issues;
    if (!xs.length) return '<p class="muted small">No problems found</p>';
    return `<ul class="issues">${xs.map((x, i) => `<li class="${x.level}" data-i="${i}" title="Click to select it on the plan"><i class="dot ${x.level === 'error' ? 'error' : 'warn'}"></i><span>${esc(x.message)}</span></li>`).join('')}</ul>`;
  }
  function bindIssues() {
    document.querySelectorAll('#issues li').forEach(li => li.onclick = () => {
      const x = E.issues[+li.dataset.i], doorFirst = x.kind.startsWith('door');
      for (const id of x.ids) {
        const d = E.model.doors.find(o => o.id === id), r = roomOf(id);
        if (doorFirst && d) return select('door', d);
        if (r) return select('room', r);
        if (d) return select('door', d);
      }
    });
  }
  function showIssues(xs) {
    E.issues = xs;
    const box = $('#issues'); if (box) { box.innerHTML = issuesHtml(); bindIssues(); }
    app.renderNotices();
  }

  // ---------- 3D ----------
  let t3 = 0;
  function sched3d() { clearTimeout(t3); t3 = setTimeout(() => app.update3d?.(), 200); }

  function afterChange() { view.redraw(); app.timeline.setMarks(); app.renderLayers(); app.refreshGuide(); if (E.sel?.type !== 'room' && E.sel?.type !== 'door') props(); }
  E.afterChange = afterChange;

  // ---------- loading ----------
  E.loadPlan = async () => {
    try {
      if (!app.project.has_space) throw Object.assign(new Error('missing'), { status: 404 });
      E.model = fromJson(await api('/api/plan', { onHeaders: keepRev(E, 'planRev') })); E.planExists = true; }
    catch (e) { if (e.status !== 404) toast(e.message, true); E.model = { rooms: [], doors: [], source: { kind: 'boxes' } }; E.planExists = false; E.planRev = e.status === 404 ? 'none' : null; }
    E.renames = {};
    E.sel = null; E.dirtyPlan = false; check(); sched3d();
  };
  // once the video length is known, move the auto end checkpoint to the video end (fixes values saved from a walking-speed guess). Called by timeline
  E.onDuration = () => {
    const name = E.sec, d0 = name && E.paths[name], dur = app.timeline.duration();
    if (!d0?.stroke || !(dur > 0)) return;
    const before = JSON.stringify(d0.anchors); autoAnchors(d0);
    if (JSON.stringify(d0.anchors) !== before) { markPath(name); schedSave(); afterChange(); }
  };
  // auto: true in path.json -> auto checkpoint set (once)
  function takeAuto(name) {
    const set = E.autoA[name] || (E.autoA[name] = new Set());
    for (const a of E.paths[name]?.anchors || []) if (a.auto) { set.add(a); delete a.auto; }
  }
  E.loadSection = async name => {
    if (!name) { E.sec = null; props(); afterChange(); return; }
    E.sec = name;
    const hasPath = app.project.sections.find(s => s.name === name)?.has_path;
    if (!E.paths[name] && !hasPath) { E.paths[name] = emptyPath(); E.pathExists[name] = false; }
    if (!E.paths[name]) {
      try { E.paths[name] = Object.assign(emptyPath(), await api(`/api/sections/${encodeURIComponent(name)}/path`, { onHeaders: keepRev(E.pathRevs, name) })); E.pathExists[name] = true; }
      catch (e) { if (e.status !== 404) toast(e.message, true); E.paths[name] = emptyPath(); E.pathExists[name] = false; E.pathRevs[name] = e.status === 404 ? 'none' : null; }
    }
    takeAuto(name);
    E.onDuration();
    loadScope(name);
    if (!E.cams[name] && app.project.has_space) api(`/api/sections/${encodeURIComponent(name)}/cameras`).then(j => { if (Array.isArray(j.xy) && j.xy.length) { E.cams[name] = j.xy; view.redraw(); } }).catch(() => {});
    if (E.sel?.type === 'mark') E.sel = null;
    props(); afterChange();
  };
  E.loadAllPaths = async () => {
    await Promise.all(app.sectionNames().map(async n => {
      if (E.paths[n]) return;
      if (!app.project.sections.find(s => s.name === n)?.has_path) { E.paths[n] = emptyPath(); E.pathExists[n] = false; return; }
      try { E.paths[n] = Object.assign(emptyPath(), await api(`/api/sections/${encodeURIComponent(n)}/path`, { onHeaders: keepRev(E.pathRevs, n) })); E.pathExists[n] = true; }
      catch (e) { E.paths[n] = emptyPath(); E.pathExists[n] = false; E.pathRevs[n] = e.status === 404 ? 'none' : null; }
      takeAuto(n);
    }));
    view.redraw();
  };
  E.fit = () => {
    const pts = [...E.model.rooms.flatMap(roomPoly), ...Object.entries(E.paths).filter(([n]) => E.vis.secs[n] !== false).flatMap(([, d]) => d.stroke || [])];
    if (!pts.length && view.bg?.img) {
      const b = view.bg; pts.push([b.x, b.y], [b.x + b.img.naturalWidth / b.pxPerM, b.y + b.img.naturalHeight / b.pxPerM]);
    }
    view.fit(pts);
  };
  // apply the imported draft (importer)
  E.applyDraft = (rooms, doors, source, replace) => {
    checkpoint();
    const m = E.model;
    if (replace) { m.rooms = rooms; m.doors = doors; m.source = source; }
    else {
      const ren = {}, taken = new Set(m.rooms.map(r => r.id));
      for (const r of rooms) {
        let id = r.id, n = 1;
        if (taken.has(id)) { const base = id.replace(/\d+$/, '') || 'room'; while (taken.has(`${base}${n}`)) n++; id = `${base}${n}`; }
        ren[r.id] = id; r.id = id; taken.add(id); m.rooms.push(r);
      }
      const dt = new Set(m.doors.map(d => d.id));
      for (const d of doors) { let id = d.id, n = 1; while (dt.has(id)) id = `door${n++}`; d.id = id; dt.add(id); d.rooms = d.rooms.map(x => ren[x] || x); m.doors.push(d); }
      if (source.image_align) m.source = { ...m.source, image_align: source.image_align };
      relinkDoors();
    }
    E.sel = null; planChanged(); E.fit();
  };
  // a section renamed from its row menu: move what the editor keeps under the old name
  // a section left the project: forget its route and state, so a new section with the same name starts clean
  // undo/redo snapshots name the section their route belongs to: follow a rename, forget the route of a removed one
  // (the plan part stays undoable). Review 12-19: undo after a rename PUT to the old name and 404ed forever
  function retagSnapshots(a, b) {
    const fix = s => {
      const o = JSON.parse(s); if (o.sec !== a && !(a in (o.ps || {}))) return s;
      if (o.sec === a) o.sec = b || null;
      if (o.ps && a in o.ps) { if (b) o.ps[b] = o.ps[a]; delete o.ps[a]; }
      return JSON.stringify(o);
    };
    E.undo = E.undo.map(fix); E.redo = E.redo.map(fix);
  }
  E.removed = name => {
    for (const m of [E.paths, E.pathExists, E.autoA, E.scopes, E.cams, E.vis.secs, pathRev, E.pathRevs]) delete m[name];
    E.dirtyPath.delete(name);
    if (E.sec === name) E.sec = null;
    retagSnapshots(name, null);
  };
  E.renamed = (a, b) => {
    for (const m of [E.paths, E.pathExists, E.autoA, E.scopes, E.cams, E.vis.secs, pathRev, E.pathRevs]) if (a in m) { m[b] = m[a]; delete m[a]; }
    if (E.dirtyPath.delete(a)) E.dirtyPath.add(b);
    if (E.sec === a) E.sec = b;
    retagSnapshots(a, b);
  };
  // a build finished: registered camera positions may have changed
  E.resetCams = () => { E.cams = {}; view.redraw(); };
  E.setOverlay = o => { E.overlay = o; if (!o) schedSave(); view.redraw(); };
  E.SKIP = SKIP;

  // ---------- show range to fix (folded frame range: notice -> highlight that part of the route) ----------
  // E.focus = {section, t0, t1, range}
  function drawFocus(g, d) {
    const f = E.focus; if (!f || f.section !== E.sec || f.t0 == null) return;
    const t1 = f.t1 ?? f.t0, n = 48, pts = [];
    for (let k = 0; k <= n; k++) { const q = posAt(d, f.t0 + (t1 - f.t0) * k / n); if (q) pts.push(q); }
    if (!pts.length) return;
    g.save(); g.lineJoin = g.lineCap = 'round';
    for (const [w, c, a] of [[14, T.warn || '#f2b84b', 0.35], [6, T.warn || '#f2b84b', 1]]) {
      g.globalAlpha = a; g.strokeStyle = c; g.lineWidth = w; g.beginPath();
      pts.forEach(([x, y], i) => i ? g.lineTo(view.sx(x), view.sy(y)) : g.moveTo(view.sx(x), view.sy(y)));
      if (pts.length === 1) g.lineTo(view.sx(pts[0][0]) + 0.1, view.sy(pts[0][1]));
      g.stroke();
    }
    g.globalAlpha = 1; g.fillStyle = T.warn || '#f2b84b'; g.font = '600 12px system-ui'; g.textAlign = 'center';
    const m = pts[Math.floor(pts.length / 2)];
    view.label(`Frames ${f.range || ''} · add checkpoint`, view.sx(m[0]), view.sy(m[1]) - 18);
    g.restore();
  }
  E.setFocus = f => {
    E.focus = f || null;
    if (f && f.section === E.sec && f.t0 != null && P()) {        // bring that part into view
      const pts = [];
      for (let k = 0; k <= 10; k++) { const q = posAt(P(), f.t0 + ((f.t1 ?? f.t0) - f.t0) * k / 10); if (q) pts.push(q); }
      if (pts.length) {
        const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), pad = 4;
        view.fit([[Math.min(...xs) - pad, Math.min(...ys) - pad], [Math.max(...xs) + pad, Math.max(...ys) + pad]]);
      }
    }
    view.redraw();
  };

  // ---------- adjust position (sections off by more than 2.5 m at merge): drag to move in 0.1 m, rotate by handle in 1° ----------
  // sections/<section>/manual_offset.json {dx, dy, yaw_deg, pivot}. merge applies it before automatic seam alignment
  const nudgeXf = (o, [x, y]) => {
    const a = o.yaw * RAD, c = Math.cos(a), s = Math.sin(a), px = x - o.pivot[0], py = y - o.pivot[1];
    return [c * px - s * py + o.pivot[0] + o.dx, s * px + c * py + o.pivot[1] + o.dy];
  };
  function nudgeHandle(o) {
    const L = Math.max(1.5, 70 / view.scale), a = o.yaw * RAD;
    const c = [o.pivot[0] + o.dx, o.pivot[1] + o.dy];
    return { c, h: [c[0] - Math.sin(a) * L, c[1] + Math.cos(a) * L] };
  }
  async function loadNudgePoints(o) {
    try {
      const ply = (await api('/api/results/plys')).plys.find(p => p.id.startsWith(o.section + ':'));
      if (!ply) { o.msg = 'No built result yet: showing the camera path only.'; return; }
      const buf = await (await apiFetch(`/api/results/points?path=${encodeURIComponent(ply.path)}&n=60000`)).arrayBuffer();
      const n = new DataView(buf).getUint32(0, true), xyz = new Float32Array(buf, 4, n * 3), out = [];
      for (let i = 0; i < n; i++) { const z = xyz[3 * i + 2]; if (z > 0.3 && z < 2.0) out.push([xyz[3 * i], xyz[3 * i + 1]]); }
      const step = Math.max(1, Math.floor(out.length / 15000));
      o.pts = out.filter((_, i) => i % step === 0);
    } catch (e) { o.msg = `Could not load the 3D points: ${e.message}`; }
    if (E.overlay === o) { view.redraw(); props(); }
  }
  E.startNudge = async name => {
    if (!name) return;
    if (E.overlay && E.overlay.kind !== 'nudge') { toast('Accept or cancel the floor plan draft first.', true); return; }
    if (E.hasUnsaved()) await E.saveNow();
    if (name !== E.sec) await app.selectSection(name);
    let off = { dx: 0, dy: 0, yaw_deg: 0, pivot: [0, 0], exists: false };
    try { off = await api(`/api/sections/${encodeURIComponent(name)}/offset`); } catch (e) { toast(e.message, true); return; }
    let cams = E.cams[name];
    if (!cams) {       // a failure or an empty answer is not cached: the next build makes them
      try { cams = (await api(`/api/sections/${encodeURIComponent(name)}/cameras`)).xy; } catch { cams = null; }
      cams = Array.isArray(cams) ? cams : [];
      if (cams.length) E.cams[name] = cams;
    }
    const o = { kind: 'nudge', section: name, dx: off.dx, dy: off.dy, yaw: off.yaw_deg, pivot: off.pivot, cams, pts: [], saved: true, msg: '' };
    if (!off.exists) {
      const src = cams.length ? cams : (E.paths[name]?.stroke || []);
      if (src.length) o.pivot = [r3(src.reduce((a, p) => a + p[0], 0) / src.length), r3(src.reduce((a, p) => a + p[1], 0) / src.length)];
    }
    o.saved0 = JSON.stringify([o.dx, o.dy, o.yaw]); o.exists = !!off.exists;
    o.draw = g => {
      const col = secColor(name);
      g.save(); g.globalAlpha = 0.55; g.fillStyle = col;
      for (const p of o.pts) { const [x, y] = nudgeXf(o, p); g.fillRect(view.sx(x) - 1, view.sy(y) - 1, 2, 2); }
      g.globalAlpha = 1; g.strokeStyle = col; g.lineWidth = 2.5; g.lineJoin = 'round'; g.beginPath();
      o.cams.forEach((p, i) => { const [x, y] = nudgeXf(o, p); i ? g.lineTo(view.sx(x), view.sy(y)) : g.moveTo(view.sx(x), view.sy(y)); });
      g.stroke();
      const { c, h } = nudgeHandle(o);
      g.strokeStyle = T.handle; g.lineWidth = 1.5; g.setLineDash([4, 3]); g.beginPath();
      g.moveTo(view.sx(c[0]), view.sy(c[1])); g.lineTo(view.sx(h[0]), view.sy(h[1])); g.stroke(); g.setLineDash([]);
      g.fillStyle = T.bg; g.beginPath(); g.arc(view.sx(h[0]), view.sy(h[1]), 9, 0, 7); g.fill(); g.stroke();
      { const X = view.sx(h[0]), Y = view.sy(h[1]); g.lineWidth = 1.6; g.beginPath(); g.arc(X, Y, 4.5, -0.3, 4.4); g.stroke();
        g.fillStyle = T.handle; g.beginPath(); g.moveTo(X + 4.2, Y - 3.6); g.lineTo(X + 6.8, Y + 0.4); g.lineTo(X + 2.2, Y + 0.6); g.fill(); }
      g.beginPath(); g.arc(view.sx(c[0]), view.sy(c[1]), 4, 0, 7); g.fill();
      g.font = '600 12px system-ui'; g.fillStyle = T.label;
      view.label(`Moved ${o.dx.toFixed(1)}, ${o.dy.toFixed(1)} m · turned ${o.yaw.toFixed(0)}°`, view.sx(c[0]), view.sy(c[1]) + 22);
      g.restore();
    };
    o.hover = w => { const { h } = nudgeHandle(o); view.c.style.cursor = near(w, h, 12) ? 'grab' : 'move'; };
    o.down = (w0, ev) => {
      const { c, h } = nudgeHandle(o);
      if (near(w0, h, 12)) {
        const y0 = o.yaw, a0 = Math.atan2(w0[1] - c[1], w0[0] - c[0]);
        // the drag turns in 1° steps and moves in 0.1 m steps from where it started: a stored 0.37 m stays 0.37 +
        // whole steps (review 12-20: opening and saving rounded hand-set values away)
        return { move(w) { o.yaw = r3(y0 + Math.round((Math.atan2(w[1] - c[1], w[0] - c[0]) - a0) / RAD)); o.yaw = r3(((o.yaw + 540) % 360) - 180); nudgeChanged(); } };
      }
      const d0 = [o.dx, o.dy];
      return { move(w) { o.dx = r3(d0[0] + Math.round((w[0] - w0[0]) * 10) / 10); o.dy = r3(d0[1] + Math.round((w[1] - w0[1]) * 10) / 10); nudgeChanged(); } };
    };
    E.setOverlay(o); E.sel = null;
    $('#hint').textContent = 'Drag to move (0.1 m steps) · drag the round handle to turn (1°) · Save when done';
    const pts = [...cams, ...(E.paths[name]?.stroke || [])];
    if (pts.length) view.fit(pts.map(p => nudgeXf(o, p)));
    props(); view.redraw();
    loadNudgePoints(o);
  };
  function nudgeChanged() { const o = E.overlay; o.saved = JSON.stringify([o.dx, o.dy, o.yaw]) === o.saved0; view.redraw(); props(); }
  E.saveNudge = async () => {
    const o = E.overlay; if (o?.kind !== 'nudge') return;
    if (o.saved && o.exists) { toast('Position unchanged: nothing to save'); return; }
    try {
      const r = await api(`/api/sections/${encodeURIComponent(o.section)}/offset`, { method: 'PUT', body: { dx: o.dx, dy: o.dy, yaw_deg: o.yaw, pivot: o.pivot } });
      o.dx = r.dx; o.dy = r.dy; o.yaw = r.yaw_deg; o.saved0 = JSON.stringify([o.dx, o.dy, o.yaw]); o.saved = true; o.exists = true;
      if (r.changed === false) toast('Position unchanged: nothing to save');
      else { toast('Position saved. The next build only re-runs the merge.', 'ok'); app.offsetSaved?.(o.section); }
    } catch (e) { toast(e.message, true); }
    props(); view.redraw();
  };
  E.stopNudge = async (force = false) => {
    const o = E.overlay; if (o?.kind !== 'nudge') return;
    if (!force && !o.saved && !await ask({ title: 'Discard the new position?', ok: 'Discard', cancel: 'Keep editing', danger: true, html: '<p>You moved this section but did not save.</p>' })) return;
    E.setOverlay(null); $('#hint').textContent = HINTS[E.tool]; view.c.style.cursor = view.cursor || '';
    props(); view.redraw();
  };
  function nudgeProps(el) {
    const o = E.overlay;
    el.innerHTML = `<h4><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${secColor(o.section)}"></span> ${esc(o.section)}: adjust position</h4>
      <p class="help">Drag to move, drag the round handle to turn. Rough is enough: the seams are fitted automatically.</p>
      <div class="form"><label for="nd-dx">X (m)</label><input type="number" step="0.1" id="nd-dx" value="${r3(o.dx)}">
        <label for="nd-dy">Y (m)</label><input type="number" step="0.1" id="nd-dy" value="${r3(o.dy)}">
        <label for="nd-yaw">Rotation (°)</label><input type="number" step="1" id="nd-yaw" value="${r3(o.yaw)}"></div>
      ${o.msg ? `<p class="small muted">${esc(o.msg)}</p>` : ''}
      <p class="small ${o.saved ? 'muted' : 'warn'}">${o.saved ? 'Saved' : 'Unsaved'}</p>
      <div class="btnrow"><button id="nd-save" class="primary">Save position</button><button id="nd-zero">Reset</button><button id="nd-stop">Close</button></div>`;
    for (const [id, k] of [['nd-dx', 'dx'], ['nd-dy', 'dy'], ['nd-yaw', 'yaw']]) {     // typed values are kept as typed (to 1 mm)
      $('#' + id).onchange = e => { const v = parseFloat(e.target.value); if (Number.isFinite(v)) { o[k] = r3(v); nudgeChanged(); } };
    }
    $('#nd-save').onclick = E.saveNudge;
    $('#nd-zero').onclick = () => { o.dx = 0; o.dy = 0; o.yaw = 0; nudgeChanged(); };
    $('#nd-stop').onclick = () => E.stopNudge();
  }

  // toolbar
  const ICON = {
    select: '<path d="M5 3l14 8-6 1.5L10 19z"/>',
    room: '<rect x="4" y="5" width="16" height="14" rx="1"/><path d="M4 12h5M15 12h5"/>',
    door: '<path d="M4 20h16M7 20V5h7v15"/><path d="M14 5l4 2v13"/><circle cx="12" cy="13" r=".6"/>',
    wand: '<path d="M4 20L15 9"/><path d="M15 4v3M18.5 5.5l-2 2M20 9h-3M13 6.5l-1.5-1.5"/>',
    path: '<path d="M4 18c3-1 3-6 7-7s3-5 8-6"/><circle cx="4" cy="18" r="1.6"/>',
    mark: '<path d="M12 21s-6-6.2-6-11a6 6 0 1112 0c0 4.8-6 11-6 11z"/><circle cx="12" cy="10" r="2"/>',
    scope: '<rect x="4" y="4" width="16" height="16" rx="1" stroke-dasharray="3 2.5"/><path d="M9 12l2 2 4-4"/>',
    hand: '<path d="M8 12V6a1.5 1.5 0 013 0v5M11 11V4.5a1.5 1.5 0 013 0V11M14 11V6a1.5 1.5 0 013 0v7c0 4-2.5 7-6 7s-5-2-7-6l-1-2a1.4 1.4 0 012.3-1.5L8 13"/>',
    zoom: '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5M8 10.5h5M10.5 8v5"/>',
  };
  const btn = t => `<button data-tool="${t.id}" data-tip="${esc(t.tip)}" aria-label="${esc(t.name)} (${t.key})" aria-keyshortcuts="${t.key}"><svg viewBox="0 0 24 24">${ICON[t.id]}</svg></button>`;
  $('#tools').innerHTML = TOOLS.filter(t => t === 'sep' || !t.more).map(t => t === 'sep' ? '<div class="tsep"></div>' : btn(t)).join('')
    + `<button id="tools-more" data-tip="More tools: room wand, captured rooms, zoom" aria-label="More tools" aria-expanded="false"><svg viewBox="0 0 24 24"><circle cx="6" cy="12" r="1.2"/><circle cx="12" cy="12" r="1.2"/><circle cx="18" cy="12" r="1.2"/></svg></button>
    <div class="more hidden" id="tools-more-box">${TOOLS.filter(t => t.more).map(btn).join('')}</div>`;
  document.querySelectorAll('#tools button[data-tool]').forEach(b => b.onclick = () => setTool(b.dataset.tool));
  $('#tools-more').onclick = () => { const b = $('#tools-more-box'); b.classList.toggle('hidden'); $('#tools-more').setAttribute('aria-expanded', String(!b.classList.contains('hidden'))); };
  return E;
}
