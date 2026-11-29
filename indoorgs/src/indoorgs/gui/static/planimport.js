// 공간 화면: 도면 불러오기 (DXF · SVG · 사진) -> 초안 미리보기 -> 바꾸기 / 추가하기 / 취소
// 사진 초안: 방마다 믿음(%)·복도/방 표시, 클릭해서 선택 -> 삭제 · 촬영 안 함 · 복도/방 바꾸기,
// '클릭해서 영역 추가'(마법봉: /api/plan/wand) 로 빠진 방을 하나씩 더함
import { api, toast, $, esc, T } from './util.js';
import { fromJson, roomPoly, snap, r3 } from './model.js';

const SKIP = '[촬영 안 함]';        // 이름 끝 표시: 사진 초안에서 촬영 안 한 방
const LOW = 0.6;                   // 이보다 믿음 낮으면 다른 색
const KIND = { dxf: 'dxf', svg: 'svg', png: 'image', jpg: 'image', jpeg: 'image', bmp: 'image', webp: 'image', tif: 'image', tiff: 'image' };

export function initImport(ctx) {
  const { S, view, state } = ctx;
  const panel = $('#space-import-panel'), fileIn = $('#space-file');
  let cur = null;          // {file, kind, opt, corners, url}

  function open() {
    if (S.preview) { toast('불러오기 미리보기 중', true); return; }
    fileIn.value = ''; fileIn.click();
  }
  fileIn.onchange = () => {
    const f = fileIn.files[0]; if (!f) return;
    const kind = KIND[f.name.split('.').pop().toLowerCase()];
    if (!kind) { toast('.dxf .svg 또는 사진만', true); return; }
    close();
    const old = S.model.source || {};
    // 크기(축척)는 기본 자동: 사진은 문·복도 폭으로 대충 잡고 영상으로 다시 맞춤. 아는 길이는 '고급'에서 (선택)
    cur = { file: f, kind, corners: [], opt: kind === 'svg' ? { recenter: true, ppm_hint: old.kind === 'svg' && old.px_per_m || '' }
      : kind === 'dxf' ? { recenter: true } : { save_png: true } };
    setPanel(true);
    if (kind === 'image') showPhoto();
    optionsPanel();
  };

  function setPanel(on) {
    panel.classList.toggle('hidden', !on);
    $('#space-props').classList.toggle('hidden', on);
  }

  // ---------- 1. 설정 ----------
  function optionsPanel() {
    const o = cur.opt, k = cur.kind, v = x => (x == null || Number.isNaN(x) ? '' : x);
    let adv = '';     // 고급 (접힘): 아는 길이가 있을 때만
    if (k === 'svg') adv = `<label>px / m</label><input type="number" step="1" id="imp-ppm" placeholder="자동" value="${v(o.px_per_m ?? o.ppm_hint)}">`;
    if (k === 'dxf') adv = `<label>m / 도면단위</label><input type="number" step="0.001" id="imp-scale" placeholder="파일 단위로 자동" value="${v(o.scale_m)}">`;
    if (k === 'image') adv = `<label>실제 가로 (m)</label><input type="number" step="0.1" id="imp-w" placeholder="모르면 비움" value="${v(o.size_m?.[0])}">
      <label>실제 세로 (m)</label><input type="number" step="0.1" id="imp-h" placeholder="모르면 비움" value="${v(o.size_m?.[1])}">
      <label>px / m</label><input type="number" step="1" id="imp-ppm" placeholder="자동" value="${v(o.px_per_m)}">
      <label></label><label class="chk"><input type="checkbox" id="imp-flat" ${cur.flat ? 'checked' : ''}> 네 점 없이 (이미 반듯한 그림)</label>
      <label></label><label class="chk"><input type="checkbox" id="imp-png" ${o.save_png ? 'checked' : ''}> 적용할 때 plan.png 로 저장</label>
      <label></label><label class="chk" title="새 방식: 복도·방 영역 분할 + 문 + 믿음. 예전: 이진화 빈 공간 덩어리"><input type="checkbox" id="imp-old" ${o.method === 'binary' ? 'checked' : ''}> 예전 방식 (이진화)</label>`;
    if (k !== 'image') adv += `<label></label><label class="chk"><input type="checkbox" id="imp-rc" ${o.recenter ? 'checked' : ''}> 왼쪽 아래를 (0, 0) 으로</label>`;
    panel.innerHTML = `<h3>도면 불러오기</h3><p class="small muted">${esc(cur.file.name)}</p>
      <p class="small">${k === 'image' ? '사진에서 도면의 네 모서리를 클릭하세요. ' : ''}크기는 자동으로 맞춥니다.</p>
      <details class="adv"><summary class="small muted">실제 길이를 아시면 (선택)</summary><div class="form">${adv}</div></details>
      <div class="btnrow"><button class="primary" id="imp-go">초안 만들기</button><button id="imp-cancel">취소</button></div>`;
    $('#imp-go').onclick = go;
    $('#imp-cancel').onclick = close;
    const flat = $('#imp-flat'); if (flat) flat.onchange = () => { cur.flat = flat.checked; photoMsg(); };
  }
  function readOptions() {
    const o = cur.opt, num = id => parseFloat($(id)?.value);
    const pos = x => x > 0 ? x : undefined;
    if (cur.kind === 'svg') { o.px_per_m = pos(num('#imp-ppm')); if (o.px_per_m === undefined) delete o.px_per_m; }
    if (cur.kind === 'dxf') { const v = num('#imp-scale'); if (isNaN(v)) delete o.scale_m; else o.scale_m = v; }
    if (cur.kind === 'image') {
      const w = pos(num('#imp-w')), h = pos(num('#imp-h')), p = pos(num('#imp-ppm'));
      if (w && h) o.size_m = [w, h]; else delete o.size_m;          // 둘 다 있어야 씀, 아니면 자동
      if (p) o.px_per_m = p; else delete o.px_per_m;
      o.save_png = $('#imp-png').checked;
      o.method = $('#imp-old').checked ? 'binary' : 'segment';
      if (cur.flat) { delete o.corners; delete o.size_m; } else {
        if (cur.corners.length !== 4) throw new Error('사진에서 도면 네 모서리를 클릭하세요');
        o.corners = cur.corners.map(p => p.map(Math.round));
      }
    }
    if ($('#imp-rc')) o.recenter = $('#imp-rc').checked;
  }

  async function post(opt) {
    const fd = new FormData();
    fd.append('file', cur.file, cur.file.name);
    fd.append('options', JSON.stringify(opt));
    const res = await fetch('/api/plan/import', { method: 'POST', body: fd });
    const j = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof j.detail === 'string' ? j.detail : `${res.status}`);
    return j;
  }

  async function go() {
    try { readOptions(); } catch (e) { toast(e.message, true); return; }
    const btn = $('#imp-go'); btn.disabled = true; btn.textContent = '만드는 중…';
    try {
      const j = await post({ ...cur.opt, save_png: false });
      hidePhoto();
      startPreview(j);
    } catch (e) { toast(e.message, true); btn.disabled = false; btn.textContent = '초안 만들기'; }
  }

  // ---------- 사진 네 점 ----------
  function showPhoto() {
    cur.url = URL.createObjectURL(cur.file);
    const img = $('#space-photo-img');
    img.src = cur.url;
    img.onload = () => { $('#space-photo-svg').setAttribute('viewBox', `0 0 ${img.naturalWidth} ${img.naturalHeight}`); drawCorners(); };
    img.onclick = e => {
      if (cur.flat) return;
      const r = img.getBoundingClientRect();
      const p = [(e.clientX - r.left) * img.naturalWidth / r.width, (e.clientY - r.top) * img.naturalHeight / r.height];
      if (cur.corners.length >= 4) cur.corners = [];
      cur.corners.push(p); drawCorners();
    };
    $('#space-photo-reset').onclick = () => { cur.corners = []; drawCorners(); };
    $('#space-photo').classList.remove('hidden');
  }
  function hidePhoto() { $('#space-photo').classList.add('hidden'); }
  function photoMsg() {
    $('#space-photo-msg').textContent = cur.flat ? '네 점 없이: 그림 전체를 읽음'
      : `도면 네 모서리 클릭 (순서 상관없음) · ${cur.corners.length}/4`;
  }
  function ordered(ps) {        // 왼위, 오른위, 오른아래, 왼아래 (image_import.order_corners 와 같은 방식)
    const by = f => ps.reduce((b, p) => f(p) < f(b) ? p : b);
    return [by(p => p[0] + p[1]), by(p => p[1] - p[0]), by(p => -(p[0] + p[1])), by(p => p[0] - p[1])];
  }
  function drawCorners() {
    const img = $('#space-photo-img'), k = (img.naturalWidth || 1000) / 250, c = cur.corners;
    let s = '';
    if (c.length === 4) s += `<polygon points="${ordered(c).map(p => p.join(',')).join(' ')}" fill="${T.selFill}" stroke="${T.sel}" stroke-width="${k / 2}"/>`;
    s += c.map((p, i) => `<circle cx="${p[0]}" cy="${p[1]}" r="${k * 1.6}" fill="${T.anchor}" stroke="${T.sel}" stroke-width="${k / 2}"/>
      <text x="${p[0] + k * 2.5}" y="${p[1] - k * 2}" font-size="${k * 5}" fill="${T.sel}" stroke="${T.bg}" stroke-width="${k / 3}" paint-order="stroke">${i + 1}</text>`).join('');
    $('#space-photo-svg').innerHTML = s;
    photoMsg();
  }

  // ---------- 2. 미리보기 ----------
  function startPreview(j) {
    const m = fromJson(j.plan);
    const P = {
      j, rooms: m.rooms, doors: m.doors, source: m.source, segs: j.segments, off: [0, 0], measure: null, bg: null,
      draw, down, hover: null, cancel: close, key, items: {}, sel: null, wand: false, tol: 18,
    };
    for (const it of j.items || []) for (const rid of it.rooms) P.items[rid] = { group: it.id, kind: it.kind, conf: it.conf };
    S.preview = P; S.sel = null;
    if (j.rectified_png) {
      const img = new Image();
      img.onload = () => { P.bg = img; setBg(); };
      img.src = j.rectified_png;
    } else view.bg = null;
    previewPanel();
    view.fit([...P.rooms.flatMap(roomPoly), ...S.model.rooms.flatMap(roomPoly)]);
  }
  function setBg() {
    const P = S.preview; if (!P?.bg) return;
    const al = P.j.plan.source.image_align;
    view.bg = { img: P.bg, opacity: 0.45, pxPerM: al.px_per_m, x: P.off[0], y: P.off[1] + (al.origin_px[1] - P.bg.naturalHeight) / al.px_per_m };
    view.redraw();
  }
  function draw(g) {
    const P = S.preview;
    g.strokeStyle = T.draft; g.globalAlpha = .55; g.lineWidth = 1; g.beginPath();
    for (const [a, b] of P.segs) { g.moveTo(view.sx(a[0]), view.sy(a[1])); g.lineTo(view.sx(b[0]), view.sy(b[1])); }
    g.stroke(); g.globalAlpha = 1;
    g.setLineDash([5, 3]);
    for (const r of P.rooms) {
      const pts = roomPoly(r), it = P.items[r.id], skip = r.name.endsWith(SKIP), sel = P.sel === r.id;
      const col = it && it.conf < LOW ? T.draftLow : it?.kind === 'corridor' ? T.draftCorr : T.draft;
      view.poly(pts); g.fillStyle = sel ? T.sel : col; g.globalAlpha = skip ? .04 : sel ? .25 : .12; g.fill(); g.globalAlpha = skip ? .5 : 1;
      g.lineWidth = sel ? 2.5 : 1.5; g.strokeStyle = sel ? T.sel : col; g.stroke();
      const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length, cy = pts.reduce((a, p) => a + p[1], 0) / pts.length;
      g.fillStyle = sel ? T.sel : col; g.font = '11px system-ui'; g.textAlign = 'center';
      g.fillText(r.id + (it ? ` ${Math.round(it.conf * 100)}%` : ''), view.sx(cx), view.sy(cy));
      if (skip) g.fillText('촬영 안 함', view.sx(cx), view.sy(cy) + 13);
      g.globalAlpha = 1;
    }
    g.setLineDash([]);
    const ms = P.measure;
    if (ms?.length) {
      g.strokeStyle = T.cursor; g.fillStyle = T.cursor; g.lineWidth = 2; g.beginPath();
      ms.forEach((p, i) => i ? g.lineTo(view.sx(p[0]), view.sy(p[1])) : g.moveTo(view.sx(p[0]), view.sy(p[1])));
      g.stroke();
      for (const p of ms) { g.beginPath(); g.arc(view.sx(p[0]), view.sy(p[1]), 4, 0, 7); g.fill(); }
    }
  }
  function snapPt(w) {             // 선분 끝점·방 꼭짓점에 붙임 (화면 10px)
    const P = S.preview;
    let best = null, bd = 10;
    const cand = [...P.segs.flat(), ...P.rooms.flatMap(roomPoly)];
    for (const p of cand) { const d = view.px(Math.hypot(p[0] - w[0], p[1] - w[1])); if (d < bd) { bd = d; best = p; } }
    return best ? [...best] : w;
  }
  function down(w) {
    const P = S.preview;
    if (P.measure) {
      if (P.measure.length >= 2) P.measure = [];
      P.measure.push(snapPt(w)); view.redraw(); previewPanel();
      return {};
    }
    if (P.wand) { wandAt(w); return {}; }
    // 초안 방 클릭 = 선택, 끌면 초안 전체 위치 이동 (빈 곳이 아니라 초안 방 위에서만)
    const hit = [...P.rooms].reverse().find(r => inPoly(w, roomPoly(r)));
    if (!hit) { if (P.sel) { P.sel = null; view.redraw(); previewPanel(); } return null; }
    if (P.sel !== hit.id) { P.sel = hit.id; view.redraw(); previewPanel(); }
    let last = [0, 0];
    return {
      move(p) {
        const d = [snap(p[0] - w[0]), snap(p[1] - w[1])], dx = d[0] - last[0], dy = d[1] - last[1];
        if (!dx && !dy) return;
        last = d; shift(dx, dy); view.redraw();
      },
    };
  }
  function inPoly([x, y], pts) {
    let ins = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts[i], [xj, yj] = pts[j];
      if ((yi > y) !== (yj > y) && x < xi + (y - yi) * (xj - xi) / (yj - yi)) ins = !ins;
    }
    return ins;
  }
  function shift(dx, dy) {
    const P = S.preview;
    P.off = [r3(P.off[0] + dx), r3(P.off[1] + dy)];
    for (const r of P.rooms) {
      if (r.kind === 'box') { r.cx = r3(r.cx + dx); r.cy = r3(r.cy + dy); }
      else r.floor = r.floor.map(([x, y]) => [r3(x + dx), r3(y + dy)]);
    }
    for (const d of P.doors) d.center = [r3(d.center[0] + dx), r3(d.center[1] + dy)];
    P.segs = P.segs.map(([a, b]) => [[a[0] + dx, a[1] + dy], [b[0] + dx, b[1] + dy]]);
    setBg();
  }

  function scaleText() {         // 고급 안에서만 보임 (기본 화면에는 축척 말 없음)
    const s = S.preview.j.plan.source, sc = s.scale;
    if (s.kind === 'svg') return `${r3(s.px_per_m)} px/m`;
    if (s.kind === 'dxf') return `${s.scale_m} m/단위 (INSUNITS ${s.insunits})`;
    const base = s.size_m ? `${r3(s.size_m[0])} × ${r3(s.size_m[1])} m, ${r3(s.px_per_m)} px/m` : `${r3(s.px_per_m)} px/m`;
    return sc && sc.source !== 'measured' ? `${base} (자동 추정 ±${Math.round(sc.rel_sigma * 100)}%, 영상으로 다시 맞춤)` : base;
  }
  function previewPanel() {
    const P = S.preview, j = P.j;
    const ms = P.measure, mlen = ms?.length === 2 ? Math.hypot(ms[1][0] - ms[0][0], ms[1][1] - ms[0][1]) : null;
    panel.innerHTML = `<h3>도면 불러오기 · 초안</h3>
      <p class="small">방 ${P.rooms.length}개 · 문 ${P.doors.length}개 · 방을 끌면 위치 이동</p>
      ${j.warnings.length ? `<ul class="warnlist">${j.warnings.map(w => `<li>${esc(w)}</li>`).join('')}</ul>` : ''}
      ${wandHtml()}${selHtml()}
      <details class="adv" ${P.measure ? 'open' : ''}><summary class="small muted">실제 길이를 아시면 (선택)</summary>
        <p class="small muted">${esc(scaleText())}</p>
        <p class="small muted">대피도의 거리 글자(예: 20m 화살표)도 실제 길이로 쓸 수 있음.</p>
        <div class="btnrow"><button id="imp-measure" class="${P.measure ? 'on' : ''}">${P.measure ? '재기 끄기' : '두 점 재기'}</button>
          <button id="imp-back">설정 다시</button></div>
        ${P.measure ? `<p class="small">${mlen == null ? '길이를 아는 두 점을 클릭 (끝점에 붙음)' : `잰 길이 ${r3(mlen)} m`}</p>
          ${mlen ? `<div class="form"><label>실제 길이 (m)</label><input type="number" step="0.01" id="imp-real"></div>
          <div class="btnrow"><button id="imp-rescale">이 길이로 맞추기</button></div>` : ''}` : ''}
      </details>
      <div class="btnrow"><button class="primary" id="imp-replace" title="기존 방·문 대신 초안으로">바꾸기</button>
        <button id="imp-add" title="기존 방에 합치기 (id 겹치면 새 id)">추가하기</button><button id="imp-cancel">취소</button></div>
      <p class="small muted">적용해도 저장 전까지 plan.json 은 그대로.</p>`;
    $('#imp-measure').onclick = () => { P.measure = P.measure ? null : []; if (P.measure) P.wand = false; view.redraw(); previewPanel(); };
    $('#imp-back').onclick = () => { endPreview(); if (cur.kind === 'image') showPhoto(); optionsPanel(); };
    $('#imp-replace').onclick = () => apply(true);
    $('#imp-add').onclick = () => apply(false);
    $('#imp-cancel').onclick = close;
    const rs = $('#imp-rescale'); if (rs) rs.onclick = () => rescale(mlen, parseFloat($('#imp-real').value));
    bindWandSel();
  }

  // ---------- 사진 초안: 선택한 방 고치기, 마법봉 ----------
  function selHtml() {
    const P = S.preview, low = P.rooms.filter(r => P.items[r.id]?.conf < LOW).length;
    const r = P.rooms.find(x => x.id === P.sel);
    let h = '';
    if (r) {
      const it = P.items[r.id], skip = r.name.endsWith(SKIP), corr = it ? it.kind === 'corridor' : r.name.startsWith('복도');
      h += `<div class="impsel"><p class="small">선택 <b>${esc(r.id)}</b> · ${corr ? '복도' : '방'}${it ? ` · 믿음 ${Math.round(it.conf * 100)}%` : ''}
        ${r.kind === 'box' ? ` · ${r3(r.w)} × ${r3(r.d)} m` : ''}${skip ? ' · 촬영 안 함' : ''}</p>
        <div class="btnrow"><button id="imp-del" title="Delete 키">삭제</button>
        <button id="imp-skip" class="${skip ? 'on' : ''}" title="이름 끝에 ${SKIP} 를 붙임">${skip ? '촬영 안 함 해제' : '촬영 안 함'}</button>
        <button id="imp-kind">${corr ? '방으로' : '복도로'}</button></div></div>`;
    }
    if (low) h += `<div class="btnrow"><button id="imp-dellow" title="믿음 ${LOW * 100}% 미만 초안 방 지우기">믿음 낮은 것 지우기 (${low})</button></div>`;
    if (P.j.items) h += '<p class="small muted">촬영 안 한 방도 남겨도 됨: 벽 단계는 카메라가 있는 방만 씀. 방을 클릭해서 고치기.</p>';
    return h;
  }
  function wandHtml() {
    const P = S.preview;
    if (cur.kind !== 'image' || !P.j.source_file || P.j.plan.source.method === 'binary') return '';
    return `<div class="btnrow"><button id="imp-wand" class="${P.wand ? 'on' : ''}">${P.wand ? '영역 추가 끄기' : '클릭해서 영역 추가'}</button></div>
      ${P.wand ? `<p class="small">빠진 방·복도 안쪽을 클릭 (벽·문 틈 안쪽까지 채움)</p>
        <div class="form"><label>색 허용 (Lab)</label><input type="number" step="2" min="2" id="imp-tol" value="${P.tol}"></div>` : ''}`;
  }
  function bindWandSel() {
    const P = S.preview, on = (id, f) => { const b = $(id); if (b) b.onclick = f; };
    on('#imp-wand', () => { P.wand = !P.wand; if (P.wand) P.measure = null; view.redraw(); previewPanel(); });
    const tol = $('#imp-tol'); if (tol) tol.onchange = () => { const v = parseFloat(tol.value); if (v > 0) P.tol = v; };
    on('#imp-del', () => delRooms([P.sel]));
    on('#imp-dellow', () => delRooms(P.rooms.filter(r => P.items[r.id]?.conf < LOW).map(r => r.id)));
    on('#imp-skip', () => {
      const r = P.rooms.find(x => x.id === P.sel); if (!r) return;
      r.name = r.name.endsWith(SKIP) ? r.name.slice(0, -SKIP.length).trim() : `${r.name} ${SKIP}`.trim();
      view.redraw(); previewPanel();
    });
    on('#imp-kind', () => {
      const r = P.rooms.find(x => x.id === P.sel); if (!r) return;
      const it = P.items[r.id] || (P.items[r.id] = { group: r.id, kind: r.name.startsWith('복도') ? 'corridor' : 'room', conf: 1 });
      const skip = r.name.endsWith(SKIP);
      it.kind = it.kind === 'corridor' ? 'room' : 'corridor';
      r.name = (it.kind === 'corridor' ? '복도' : '') + (skip ? ` ${SKIP}` : '');
      r.name = r.name.trim();
      view.redraw(); previewPanel();
    });
  }
  function key(e) {
    const P = S.preview;
    if ((e.key === 'Delete' || e.key === 'Backspace') && P.sel) { delRooms([P.sel]); e.preventDefault(); }
  }
  function delRooms(ids) {
    const P = S.preview, gone = new Set(ids.filter(Boolean));
    if (!gone.size) return;
    P.rooms = P.rooms.filter(r => !gone.has(r.id));
    P.doors = P.doors.filter(d => !d.rooms.some(x => gone.has(x)));
    for (const id of gone) delete P.items[id];
    if (gone.has(P.sel)) P.sel = null;
    view.redraw(); previewPanel(); toast(`초안 방 ${gone.size}개 지움`);
  }
  function sharedDoor(a, b, id) {     // 축 정렬 박스 두 개가 맞닿은 변 -> 통로(문)
    const A = [a.cx - a.w / 2, a.cy - a.d / 2, a.cx + a.w / 2, a.cy + a.d / 2], B = [b.cx - b.w / 2, b.cy - b.d / 2, b.cx + b.w / 2, b.cy + b.d / 2], e = 0.05;
    for (const ax of [0, 1]) {         // 0: x 쪽 변, 1: y 쪽 변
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
  async function wandAt(w) {
    const P = S.preview, o = cur.opt;
    if (P.busy) return;
    P.busy = true;
    try {
      const j = await api('/api/plan/wand', { method: 'POST', body: {
        source_file: P.j.source_file, corners: o.corners, size_m: P.j.plan.source.size_m, px_per_m: P.j.plan.source.px_per_m,
        point: [w[0] - P.off[0], w[1] - P.off[1]], tol: P.tol } });
      const base = j.kind === 'corridor' ? 'corr' : 'room', taken = new Set(P.rooms.map(r => r.id));
      let n = 1; while ([...taken].some(id => id === `${base}${n}` || id.startsWith(`${base}${n}_`))) n++;
      const gid = `${base}${n}`, ceil = P.rooms[0]?.ceiling_z ?? 2.7;
      const made = j.rooms.map((x, i) => ({
        id: j.rooms.length > 1 ? `${gid}_${i + 1}` : gid, name: j.kind === 'corridor' ? '복도' : '', floor_z: 0, ceiling_z: ceil,
        kind: 'box', cx: r3(x.box.center[0] + P.off[0]), cy: r3(x.box.center[1] + P.off[1]), w: x.box.size[0], d: x.box.size[1], yaw: 0 }));
      const dt = new Set(P.doors.map(d => d.id));
      for (let a = 0; a < made.length; a++) for (let b = a + 1; b < made.length; b++) {
        let k = 1; while (dt.has(`${gid}_door${k}`)) k++;
        const d = sharedDoor(made[a], made[b], `${gid}_door${k}`); if (d) { P.doors.push(d); dt.add(d.id); }
      }
      for (const r of made) { P.rooms.push(r); P.items[r.id] = { group: gid, kind: j.kind, conf: j.conf }; }
      P.sel = made[0]?.id ?? null;
      view.redraw(); previewPanel();
      toast(`영역 추가: ${gid} (${j.kind === 'corridor' ? '복도' : '방'}, 박스 ${made.length}개, 믿음 ${Math.round(j.conf * 100)}%)`);
    } catch (e) { toast(e.message, true); }
    finally { P.busy = false; }
  }

  async function rescale(measured, real) {
    if (!(real > 0) || !(measured > 0)) { toast('실제 길이를 넣으세요', true); return; }
    const k = real / measured, s = S.preview.j.plan.source, o = cur.opt;
    if (cur.kind === 'svg') o.px_per_m = s.px_per_m / k;
    else if (cur.kind === 'dxf') o.scale_m = s.scale_m * k;
    else if (o.corners) { o.size_m = s.size_m.map(v => r3(v * k)); o.px_per_m = s.px_per_m; }   // 실측 = 크기 고정
    else o.px_per_m = s.px_per_m / k;
    try { const j = await post({ ...o, save_png: false }); endPreview(); startPreview(j); toast(`길이 맞춤 (×${r3(k)})`); }
    catch (e) { toast(e.message, true); }
  }

  // ---------- 3. 적용 ----------
  async function apply(replace) {
    const P = S.preview, m = S.model;
    let align = null;
    if (cur.kind === 'image' && cur.opt.save_png) {
      try {
        const j = await post({ ...cur.opt, save_png: true });
        const a = j.plan.source.image_align;
        align = { ...a, origin_px: [r3(a.origin_px[0] - P.off[0] * a.px_per_m), r3(a.origin_px[1] + P.off[1] * a.px_per_m)] };
        state.project.has_plan_image = true;
        toast(j.moved_png ? `plan.png 저장 (예전 것: ${j.moved_png})` : 'plan.png 저장');
      } catch (e) { toast(e.message, true); return; }
    }
    if (replace) {
      const src = { ...P.source }; delete src.image_align;
      if (P.off[0] || P.off[1]) src.offset = [r3((src.offset?.[0] || 0) + P.off[0]), r3((src.offset?.[1] || 0) + P.off[1])];
      if (align) src.image_align = align; else if (m.source?.image_align) src.image_align = m.source.image_align;
      m.rooms = P.rooms; m.doors = P.doors; m.source = src;
    } else {
      const ren = {}, taken = new Set(m.rooms.map(r => r.id));
      for (const r of P.rooms) {
        let id = r.id, n = 1;
        if (taken.has(id)) { const base = id.replace(/\d+$/, '') || 'room'; while (taken.has(`${base}${n}`)) n++; id = `${base}${n}`; }
        ren[r.id] = id; r.id = id; taken.add(id); m.rooms.push(r);
      }
      const dt = new Set(m.doors.map(d => d.id));
      for (const d of P.doors) {
        let id = d.id, n = 1; while (dt.has(id)) id = `door${n++}`;
        d.id = id; dt.add(id); d.rooms = d.rooms.map(x => ren[x] || x); m.doors.push(d);
      }
      if (align) m.source = { ...m.source, image_align: align };
    }
    const n = P.rooms.length;
    endPreview(); close();
    ctx.select(null); ctx.setDirty(); ctx.fit(); ctx.loadBg();
    if (!align) toast(`${replace ? '바꿈' : '추가함'}: 방 ${n}개 · 저장하면 plan.json 에 들어감`);
  }

  function endPreview() { S.preview = null; view.bg = null; ctx.applyBg(); }
  function close() {
    if (S.preview) endPreview();
    hidePhoto();
    if (cur?.url) URL.revokeObjectURL(cur.url);
    setPanel(false); panel.innerHTML = '';
    ctx.applyBg();
  }

  return { open, close };
}
