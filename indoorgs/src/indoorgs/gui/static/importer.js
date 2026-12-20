// Floor plan import: evacuation map photo / DXF / SVG -> auto draft -> on-screen review bar -> accept.
// Scale is automatic; photo corners are optional (for accuracy). Backend /api/plan/import, /api/plan/wand
import { api, apiFetch, toast, $, esc, T, rootHeader } from './util.js';
import { fromJson, roomPoly, snap, r3, pointInPoly } from './model.js';

const LOW = 0.6;
const KIND = { dxf: 'dxf', svg: 'svg', png: 'image', jpg: 'image', jpeg: 'image', bmp: 'image', webp: 'image', tif: 'image', tiff: 'image' };
export const planKind = name => KIND[String(name).split('.').pop().toLowerCase()];

export function createImporter(app) {
  const E = app.editor, view = E.view, bar = $('#import-bar');
  let cur = null;      // {file, kind, opt, url}
  let P = null;        // draft

  async function post(opt) {
    const fd = new FormData();
    fd.append('file', cur.file, cur.file.name);
    fd.append('options', JSON.stringify(opt));
    const res = await apiFetch('/api/plan/import', { method: 'POST', headers: rootHeader(), body: fd });
    return res.json();
  }

  async function importFile(file) {
    const kind = planKind(file.name);
    if (!kind) { toast('Floor plans can be .jpg, .png, .dxf or .svg files', true); return; }
    if (P) cancel();
    cur = { file, kind, opt: kind === 'image' ? { auto_corners: true } : { recenter: true } };
    await make('Detecting rooms…');
  }
  async function make(msg) {
    app.busy(msg);
    try {
      const j = await post({ ...cur.opt, save_png: false });
      start(j);
      if (j.size_note) toast(`Draft: ${j.n_rooms} rooms, ${j.size_note}. Check the size looks right.`, 'ok');
    }
    catch (e) { toast(e.message, true); }
    finally { app.busy(null); }
  }

  // ---------- draft ----------
  function start(j) {
    const m = fromJson(j.plan);
    if (j.auto_corners) cur.opt.corners = j.auto_corners;          // use the detected corners as is (apply and room wand use the same image)
    P = { j, rooms: m.rooms, doors: m.doors, source: m.source, segs: j.segments || [], off: [0, 0], items: {}, sel: null, bg: null };
    for (const it of j.items || []) for (const rid of it.rooms) P.items[rid] = { kind: it.kind, conf: it.conf };
    E.setOverlay({ draw, down, wand: wandAt });
    if (j.rectified_png) { const img = new Image(); img.onload = () => { P.bg = img; setBg(); }; img.src = j.rectified_png; }
    else view.bg = null;
    renderBar(); bar.classList.remove('hidden');
    view.fit([...P.rooms.flatMap(roomPoly), ...E.model.rooms.flatMap(roomPoly)]);
    app.refreshGuide();
  }
  function setBg() {
    if (!P?.bg) return;
    const al = P.j.plan.source.image_align;
    view.bg = { img: P.bg, opacity: 0.55, pxPerM: al.px_per_m, x: P.off[0], y: P.off[1] + (al.origin_px[1] - P.bg.naturalHeight) / al.px_per_m };
    view.redraw();
  }
  function draw(g) {
    g.strokeStyle = T.draft; g.globalAlpha = .4; g.lineWidth = 1; g.beginPath();
    for (const [a, b] of P.segs) { g.moveTo(view.sx(a[0]), view.sy(a[1])); g.lineTo(view.sx(b[0]), view.sy(b[1])); }
    g.stroke(); g.globalAlpha = 1;
    g.setLineDash([5, 3]);
    for (const r of P.rooms) {
      const pts = roomPoly(r), it = P.items[r.id], sel = P.sel === r.id;
      const col = it && it.conf < LOW ? T.draftLow : it?.kind === 'corridor' ? T.draftCorr : T.draft;
      view.poly(pts); g.fillStyle = sel ? T.sel : col; g.globalAlpha = sel ? .28 : .14; g.fill(); g.globalAlpha = 1;
      g.lineWidth = sel ? 2.5 : 1.5; g.strokeStyle = sel ? T.sel : col; g.stroke();
      const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length, cy = pts.reduce((a, p) => a + p[1], 0) / pts.length;
      g.fillStyle = sel ? T.sel : col; g.font = '11px system-ui'; g.textAlign = 'center';
      view.label((it?.kind === 'corridor' ? 'Corridor' : 'Room') + (it ? ` ${Math.round(it.conf * 100)}%` : ''), view.sx(cx), view.sy(cy));
    }
    g.setLineDash([]);
  }
  function down(w) {
    const hit = [...P.rooms].reverse().find(r => pointInPoly(w, roomPoly(r)));
    if (!hit) { if (P.sel) { P.sel = null; view.redraw(); renderBar(); } return null; }
    if (P.sel !== hit.id) { P.sel = hit.id; view.redraw(); renderBar(); }
    let last = [0, 0];
    return {                                         // dragging moves the whole draft (to fit the existing plan)
      move(p) {
        const d = [snap(p[0] - w[0]), snap(p[1] - w[1])], dx = d[0] - last[0], dy = d[1] - last[1];
        if (!dx && !dy) return;
        last = d; shift(dx, dy); view.redraw();
      },
    };
  }
  function shift(dx, dy) {
    P.off = [r3(P.off[0] + dx), r3(P.off[1] + dy)];
    for (const r of P.rooms) {
      if (r.kind === 'box') { r.cx = r3(r.cx + dx); r.cy = r3(r.cy + dy); } else r.floor = r.floor.map(([x, y]) => [r3(x + dx), r3(y + dy)]);
    }
    for (const d of P.doors) d.center = [r3(d.center[0] + dx), r3(d.center[1] + dy)];
    P.segs = P.segs.map(([a, b]) => [[a[0] + dx, a[1] + dy], [b[0] + dx, b[1] + dy]]);
    setBg();
  }
  async function wandAt(w) {
    if (cur.kind !== 'image' || !P.j.source_file) { toast('The room wand works on image plans only'); return; }
    app.busy('Detecting room…');
    try {
      const s = P.j.plan.source;
      const j = await api('/api/plan/wand', { method: 'POST', body: {
        source_file: P.j.source_file, corners: cur.opt.corners, size_m: s.size_m, px_per_m: s.px_per_m,
        point: [w[0] - P.off[0], w[1] - P.off[1]], tol: 18 } });
      const made = E.wandRooms(j, P.rooms, P.doors, P.off);
      for (const r of made) P.items[r.id] = { kind: j.kind, conf: j.conf };
      P.sel = made[0]?.id; view.redraw(); renderBar();
      toast(`${j.kind === 'corridor' ? 'Corridor' : 'Room'} added`, 'ok');
    } catch (e) { toast(e.message, true); }
    finally { app.busy(null); }
  }

  function renderBar() {
    const low = P.rooms.filter(r => P.items[r.id]?.conf < LOW).length, r = P.rooms.find(x => x.id === P.sel);
    const has = E.model.rooms.length > 0, it = r && P.items[r.id];
    const sc = P.j.plan.source.scale, sig = Number.isFinite(sc?.rel_sigma) && sc.rel_sigma > 0 ? sc.rel_sigma : 0.2;
    const none = !P.rooms.length;
    bar.innerHTML = `<div class="row1"><b>Floor plan draft</b><span class="small">${none ? '<span class="warn">No rooms found.</span>' : `${P.rooms.length} rooms · ${P.doors.length} doors${P.j.size_note ? ` · ${esc(P.j.size_note)}` : ''}`}
        ${P.j.auto_corners ? '<span class="muted">(perspective corrected)</span>' : ''}</span>
        <span class="grow"></span>
        ${none ? (cur.kind === 'image' ? '<button class="primary" id="ib-corners2">Pick corners</button><button id="ib-bgonly" title="Keep the image under the plan and draw rooms yourself">Use as background</button>' : '')
          : has ? '<button class="primary" id="ib-replace" title="Replace the current plan with this draft">Replace</button><button id="ib-add" title="Add to the current plan">Add</button>'
              : '<button class="primary" id="ib-replace">Accept</button>'}
        <button id="ib-cancel">Cancel</button></div>
      <p class="small muted" style="margin:6px 0 0">Click a room to select it. Add missing rooms with the <b>room wand (W)</b>.
        ${P.j.warnings?.length ? `<br><span class="warn">${P.j.warnings.map(esc).join(' · ')}</span>` : ''}</p>
      ${r ? `<div class="btnrow"><span class="small">Selected: <b>${it?.kind === 'corridor' ? 'Corridor' : 'Room'}</b>${it ? ` (${Math.round(it.conf * 100)}%)` : ''}</span>
        <button id="ib-del">Delete</button><button id="ib-kind">${it?.kind === 'corridor' ? 'Make it a room' : 'Make it a corridor'}</button></div>` : ''}
      <div class="btnrow">${low ? `<button id="ib-low">Delete unsure rooms (${low})</button>` : ''}
        ${cur.kind === 'image' ? '<button id="ib-corners" title="Pick the four plan corners to straighten a photo taken at an angle">Pick corners</button>' : ''}</div>
      <details class="adv"><summary>Known size</summary>
        <p class="small muted">Scale: ${sc && sc.source !== 'measured' ? `estimated (±${Math.round(sig * 100)}%), refined from video` : 'measured'}</p>
        <div class="form">${cur.kind === 'image' ? `<label>Plan width (m)</label><input type="number" step="0.1" id="ib-w" placeholder="optional">
          <label>Plan height (m)</label><input type="number" step="0.1" id="ib-h" placeholder="needs corners">
          <label>Pixels per metre</label><input type="number" step="1" id="ib-ppm" placeholder="auto">
          <label></label><label class="chk"><input type="checkbox" id="ib-old" ${cur.opt.method === 'binary' ? 'checked' : ''}> Older detector (black and white)</label>`
          : cur.kind === 'svg' ? '<label>Pixels per metre</label><input type="number" step="1" id="ib-ppm" placeholder="auto">'
          : '<label>Metres per unit</label><input type="number" step="0.001" id="ib-scale" placeholder="from the file">'
            + (P.j.level ? `<label>Floor level</label><input type="number" min="0" max="${P.j.level.levels_z_m.length - 1}" step="1" id="ib-level" value="${P.j.level.index}" title="0 = lowest; levels at z = ${P.j.level.levels_z_m.join(', ')} m">` : '')}</div>
        <div class="btnrow"><button id="ib-redo">Detect again</button></div></details>`;
    const on = (id, f) => { const b = $(id); if (b) b.onclick = f; };
    on('#ib-replace', () => apply(true));
    on('#ib-add', () => apply(false));
    on('#ib-cancel', cancel);
    on('#ib-del', () => delRooms([P.sel]));
    on('#ib-low', () => delRooms(P.rooms.filter(x => P.items[x.id]?.conf < LOW).map(x => x.id)));
    on('#ib-kind', () => {
      const rr = P.rooms.find(x => x.id === P.sel); if (!rr) return;
      const ii = P.items[rr.id] || (P.items[rr.id] = { kind: 'room', conf: 1 });
      ii.kind = ii.kind === 'corridor' ? 'room' : 'corridor'; rr.name = ii.kind === 'corridor' ? 'Corridor' : '';
      view.redraw(); renderBar();
    });
    on('#ib-corners', cornerMode);
    on('#ib-corners2', cornerMode);
    on('#ib-bgonly', () => apply(false));
    on('#ib-redo', () => {
      const o = cur.opt, n = id => parseFloat($(id)?.value), pos = x => x > 0 ? x : undefined;
      if (cur.kind === 'image') {
        const w = pos(n('#ib-w')), h = pos(n('#ib-h')), p = pos(n('#ib-ppm'));
        if (w && h && o.corners) o.size_m = [w, h]; else if (w || h) { toast('Width and height together need the four corners picked first', true); return; } else delete o.size_m;
        if (p) o.px_per_m = p; else delete o.px_per_m;
        o.method = $('#ib-old').checked ? 'binary' : 'segment';
      } else if (cur.kind === 'svg') { const p = pos(n('#ib-ppm')); if (p) o.px_per_m = p; else delete o.px_per_m; }
      else {
        const v = n('#ib-scale'); if (v > 0) o.scale_m = v; else delete o.scale_m;
        const lv = parseInt($('#ib-level')?.value, 10); if (lv >= 0) o.level = lv; else delete o.level;
      }
      endPreview(); make('Rebuilding…');
    });
  }
  function delRooms(ids) {
    const gone = new Set(ids.filter(Boolean)); if (!gone.size) return;
    P.rooms = P.rooms.filter(r => !gone.has(r.id));
    P.doors = P.doors.filter(d => !d.rooms.some(x => gone.has(x)));
    if (gone.has(P.sel)) P.sel = null;
    view.redraw(); renderBar();
  }

  // ---------- photo corners ----------
  function cornerMode() {
    const box = $('#corner-pick'), img = $('#cp-img');
    const pts = (cur.opt.corners || []).map(p => [...p]);
    cur.url = cur.url || URL.createObjectURL(cur.file);
    img.src = cur.url;
    const ordered = ps => { const by = f => ps.reduce((b, p) => f(p) < f(b) ? p : b); return [by(p => p[0] + p[1]), by(p => p[1] - p[0]), by(p => -(p[0] + p[1])), by(p => p[0] - p[1])]; };
    const paint = () => {
      const k = (img.naturalWidth || 1000) / 250;
      let s = pts.length === 4 ? `<polygon points="${ordered(pts).map(p => p.join(',')).join(' ')}" fill="${T.selFill}" stroke="${T.sel}" stroke-width="${k / 2}"/>` : '';
      s += pts.map((p, i) => `<circle cx="${p[0]}" cy="${p[1]}" r="${k * 1.8}" fill="${T.anchor}" stroke="${T.sel}" stroke-width="${k / 2}"/>
        <text x="${p[0] + k * 2.5}" y="${p[1] - k * 2}" font-size="${k * 5}" fill="${T.sel}" stroke="${T.bg}" stroke-width="${k / 3}" paint-order="stroke">${i + 1}</text>`).join('');
      $('#cp-svg').innerHTML = s;
      $('#cp-msg').textContent = `Click the four plan corners (any order) · ${pts.length}/4`;
      $('#cp-go').disabled = pts.length !== 4;
    };
    img.onload = () => { $('#cp-svg').setAttribute('viewBox', `0 0 ${img.naturalWidth} ${img.naturalHeight}`); paint(); };
    img.onclick = e => {
      const r = img.getBoundingClientRect();
      if (pts.length >= 4) pts.length = 0;
      pts.push([(e.clientX - r.left) * img.naturalWidth / r.width, (e.clientY - r.top) * img.naturalHeight / r.height]); paint();
    };
    $('#cp-reset').onclick = () => { pts.length = 0; paint(); };
    $('#cp-cancel').onclick = closeCorners;
    $('#cp-go').onclick = () => {
      if (!cur || !P || pts.length !== 4) { closeCorners(); return; }
      closeCorners();
      cur.opt.corners = pts.map(p => p.map(Math.round)); delete cur.opt.size_m;
      endPreview(); make('Correcting perspective…');
    };
    box.classList.remove('hidden'); paint();
  }

  // ---------- apply ----------
  async function apply(replace) {
    const m = E.model;
    let align = null;
    if (cur.kind === 'image') {
      app.busy('Saving underlay…');
      try {
        const j = await post({ ...cur.opt, save_png: true });
        const a = j.plan.source.image_align;
        align = { ...a, origin_px: [r3(a.origin_px[0] - P.off[0] * a.px_per_m), r3(a.origin_px[1] + P.off[1] * a.px_per_m)] };
        app.project.has_plan_image = true;
        if (j.image_size) {       // also remembered in this browser in case plan.json cannot be written (no rooms)
          Object.assign(app.bgCfg, { pxPerM: a.px_per_m, x: -align.origin_px[0] / a.px_per_m, y: (align.origin_px[1] - j.image_size[1]) / a.px_per_m });
          app.saveBgCfg();
        }
      } catch (e) { toast(e.message, true); app.busy(null); return; }
      app.busy(null);
    }
    const src = { ...P.source }; delete src.image_align;
    if (P.off[0] || P.off[1]) src.offset = [r3((src.offset?.[0] || 0) + P.off[0]), r3((src.offset?.[1] || 0) + P.off[1])];
    if (align) src.image_align = align; else if (m.source?.image_align) src.image_align = m.source.image_align;
    const rooms = P.rooms, doors = P.doors, n = rooms.length;
    if (!m.rooms.length) replace = true;                 // with no current rooms, replace the source (image, scale info) too
    endPreview(); bar.classList.add('hidden');
    E.applyDraft(rooms, doors, align && !replace ? { image_align: align } : src, replace);
    if (align) app.loadBg();
    await E.saveNow();
    toast(n ? `Floor plan ${replace ? 'applied' : 'added'}: ${n} rooms`
      : 'Plan image set as background. Draw rooms with the Room tool (R) or the room wand (W).', 'ok');
    app.refreshGuide();
  }
  // the corner picker belongs to the draft: it closes with it (review 12-19: Escape left it open, Apply then threw)
  function closeCorners() { $('#corner-pick').classList.add('hidden'); const img = $('#cp-img'); img.onclick = null; }
  const cornersOpen = () => !$('#corner-pick').classList.contains('hidden');
  function endPreview() { P = null; view.bg = null; E.setOverlay(null); app.applyBg(); }
  function cancel() {
    closeCorners();
    endPreview(); bar.classList.add('hidden'); bar.innerHTML = '';
    if (cur?.url) URL.revokeObjectURL(cur.url);
    cur = null; app.refreshGuide();
  }
  const _render = renderBar;
  return { importFile, cancel, active: () => !!P, cornersOpen, closeCorners, show: () => bar.classList.remove('hidden'), _render };
}
