// 한 화면 편집기: 도면(방·문) + 구간별 걸어간 길·체크포인트 + 찍은 방(범위)을 큰 캔버스 하나에서.
// 형식은 CONTRACT.md 4절 (plan.json · path.json · scope.json). 바꾸면 잠시 뒤 자동 저장, Ctrl+Z 되돌리기.
import { api, toast, $, esc, T } from './util.js';
import { fromJson, toJson, roomPoly, boxFloor, snap, r3, pointInPoly, nearestWall, Polyline } from './model.js';
import { PlanView } from './view.js';

const RAD = Math.PI / 180;
const HANDLE = 6;              // 손잡이 크기 (px)
const MIN_STEP = 0.15;         // 길 그리기 점 간격 (m)
const WALK = 1.0;              // 영상 길이를 모를 때 걷는 속도 짐작 (m/s)
const SEC_COLORS = ['#4cc9f0', '#f7a440', '#7bd389', '#e86bb0', '#b59cf0', '#f2d04b', '#5fb8a8', '#ef6f6c'];
const SKIP = '[촬영 안 함]';

export const TOOLS = [          // more: 처음엔 접어 둠 (⋯ 로 펼침, 단축키는 늘 됨)
  { id: 'select', key: 'V', name: '고르기·옮기기', tip: '고르기·옮기기 (V)\n방·문·표시를 눌러 고르고 끌어서 옮김' },
  { id: 'room', key: 'R', name: '방 그리기', tip: '방 그리기 (R)\n끌어서 네모 방을 그림' },
  { id: 'door', key: 'D', name: '문 넣기', tip: '문 넣기 (D)\n방 벽을 누르면 문' },
  'sep',
  { id: 'path', key: 'P', name: '걸어간 길', tip: '걸어간 길 그리기 (P)\n영상 찍으며 걸은 길을 끌어서 그림' },
  { id: 'mark', key: 'M', name: '체크포인트', tip: '체크포인트 (M)\n아래 영상을 그 장면에 두고\n길 위 그 자리를 누름' },
  'sep',
  { id: 'hand', key: 'H', name: '화면 이동', tip: '화면 이동 (H, 또는 Space 누른 채 끌기)' },
  { id: 'wand', key: 'W', name: '자동 방 찾기', more: true, tip: '자동 방 찾기 (W)\n대피도 사진의 빈 방 안쪽을 누르면\n그 방을 알아서 그림' },
  { id: 'scope', key: 'S', name: '찍은 방', more: true, tip: '찍은 방 고르기 (S)\n이 영상이 찍은 방을 눌러 넣기·빼기\n(안 고르면 자동)' },
  { id: 'zoom', key: 'Z', name: '확대', more: true, tip: '확대 (Z)\n누르면 확대, Alt+누르면 축소, 휠도 됨' },
];
const HINTS = {
  select: '누르면 고르기 · 끌면 옮기기 · 휠: 확대',
  room: '빈 곳에서 끌면 네모 방이 생겨요',
  door: '방 벽을 누르면 문이 생겨요 (붙은 방끼리 자동 연결)',
  wand: '대피도 사진에서 빠진 방·복도 안쪽을 누르세요',
  path: '걸은 길을 처음부터 끝까지 끌어서 그리세요',
  mark: '아래에서 장면을 고르고, 그때 있던 곳을 길 위에서 누르세요',
  scope: '이 영상이 찍은 방을 누르세요 (채움 = 고름, 점선 = 자동이면 쓸 방)',
  hand: '끌어서 화면 이동',
  zoom: '누르면 확대 · Alt+누르면 축소',
};

export function createEditor(app) {
  const view = new PlanView($('#plan-canvas'));
  const E = {
    view, model: { rooms: [], doors: [], source: { kind: 'boxes' } }, planExists: false,
    sec: null, paths: {}, pathExists: {}, autoA: {}, scopes: {}, cams: {},
    tool: 'select', sel: null, vis: { photo: true, rooms: true, secs: {} },
    overlay: null, drawRect: null, hoverWall: null, issues: [], space: false,
    undo: [], redo: [], dirtyPlan: false, dirtyPath: new Set(),
  };
  const snapOn = () => true;
  const roomOf = id => E.model.rooms.find(r => r.id === id);
  const secColor = name => SEC_COLORS[Math.max(0, app.sectionNames().indexOf(name)) % SEC_COLORS.length];
  const P = () => E.paths[E.sec];
  const emptyPath = () => ({ version: 1, camera_height: 1.4, sigma_xy: 0.5, sigma_z: 0.3, stroke: null, anchors: [] });
  const lineOf = d => (d?.stroke && d.stroke.length >= 2 ? new Polyline(d.stroke) : null);
  E.secColor = secColor;

  // ---------- 되돌리기 ----------
  function snapshot() { return JSON.stringify({ m: toJson(E.model), sec: E.sec, p: E.sec ? P() : null, a: (E.sec && P() ? P().anchors.map((x, i) => (E.autoA[E.sec]?.has(x) ? i : -1)).filter(i => i >= 0) : []) }); }
  function checkpoint() { E.undo.push(snapshot()); if (E.undo.length > 100) E.undo.shift(); E.redo = []; }
  function restore(s) {
    const o = JSON.parse(s);
    E.model = fromJson(o.m);
    if (o.sec && o.p) { E.paths[o.sec] = o.p; E.autoA[o.sec] = new Set(o.a.map(i => o.p.anchors[i]).filter(Boolean)); if (o.sec !== E.sec) app.selectSection(o.sec); E.dirtyPath.add(o.sec); }
    E.sel = null; E.dirtyPlan = true; schedSave(); afterChange();
  }
  E.undoAct = () => { if (!E.undo.length) { toast('더 되돌릴 것이 없어요'); return; } E.redo.push(snapshot()); restore(E.undo.pop()); toast('되돌림'); };
  E.redoAct = () => { if (!E.redo.length) return; E.undo.push(snapshot()); restore(E.redo.pop()); toast('다시 함'); };

  // ---------- 자동 저장 ----------
  let tSave = 0;
  function planChanged() { E.dirtyPlan = true; schedSave(); afterChange(); sched3d(); schedCheck(); }
  function pathChanged() { if (E.sec) { if (P()?.stroke) autoAnchors(P()); E.dirtyPath.add(E.sec); } schedSave(); afterChange(); }
  function schedSave() { app.saveState('저장 중…'); clearTimeout(tSave); tSave = setTimeout(saveAll, 800); }
  async function saveAll() {
    if (E.overlay) { app.saveState('초안 확인 중 (아직 저장 안 함)'); return; }
    const msgs = [];
    if (E.dirtyPlan) {
      if (!E.model.rooms.length) msgs.push('방이 없어서 도면은 저장 안 함');
      else {
        try {
          const res = await api('/api/plan', { method: 'PUT', body: toJson(E.model) });
          E.planExists = true; E.dirtyPlan = false; showIssues(res.issues || []);
          app.project.has_space = true;
        } catch (e) { msgs.push(e.message); }
      }
    }
    for (const name of [...E.dirtyPath]) {
      const d = E.paths[name];
      if (!d) { E.dirtyPath.delete(name); continue; }
      if (!d.stroke || d.stroke.length < 2) { if (d.anchors.length === 0 && !E.pathExists[name]) E.dirtyPath.delete(name); else msgs.push(`${name}: 길이 아직 없어 저장 안 함`); continue; }
      if (d.anchors.length < 2) { msgs.push(`${name}: 체크포인트가 2개 이상 있어야 저장`); continue; }
      const out = { version: 1, camera_height: d.camera_height, sigma_xy: d.sigma_xy, sigma_z: d.sigma_z, stroke: d.stroke,
        anchors: [...d.anchors].sort((a, b) => a.t - b.t).map(a => ({ ...(a.point ? { t: a.t, point: a.point } : { t: a.t, s: a.s }),
          ...(E.autoA[name]?.has(a) ? { auto: true } : {}) })) };
      try {
        await api(`/api/sections/${encodeURIComponent(name)}/path`, { method: 'PUT', body: out });
        E.dirtyPath.delete(name); E.pathExists[name] = true;
        const s = app.project.sections.find(x => x.name === name); if (s) s.has_path = true;
        app.pathSaved?.(name);
      } catch (e) { msgs.push(`${name}: ${e.message}`); }
    }
    app.saveState(msgs.length ? '저장 못 함: ' + msgs.join(' · ') : '저장됨', !!msgs.length);
    app.refreshGuide();
  }
  E.saveNow = async () => { clearTimeout(tSave); E.dirtyPlan = E.dirtyPlan || !E.planExists && E.model.rooms.length > 0; await saveAll(); };
  E.hasUnsaved = () => E.dirtyPlan || E.dirtyPath.size > 0;

  // ---------- 고정점(표시) ----------
  function anchorPos(a, pl) {
    if (a.point) { if (!pl) return { q: a.point, s: null }; const pr = pl.project(a.point); return { q: pr.q, s: pr.s }; }
    return pl ? { q: pl.at(a.s), s: a.s } : null;
  }
  function posAt(d, t) {     // pathing.PathModel 과 같은 규칙: 표시 사이 일정 속도, 앞뒤는 멈춤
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
  // 길의 처음·끝에 사용자 표시가 없으면 자동 표시: 처음 = 0초, 끝 = 영상 끝 (영상 길이를 모르면 마지막 표시 + 남은 거리 / 걷는 속도).
  // 표시를 넣거나 옮길 때마다 다시 계산 (사용자 표시는 그대로)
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
      if (tell && !(dur > 0)) toast(`영상 길이를 몰라서 끝 시간을 걷는 속도로 짐작했어요 (${end.toFixed(0)}초)`);
    }
  }
  E.posNow = () => { const d = P(); return d ? posAt(d, app.timeline.time()) : null; };

  // ---------- 꺾임점 (pathing.required_bends 와 같은 규칙) ----------
  // 선을 BEND_EPS 로 단순화(RDP)한 꼭짓점 중 BEND_ANGLE° 이상 꺾인 곳은 체크포인트 시간 필수. BEND_TOL m 안 꺾임은 하나로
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
      if (need) { g.fillStyle = T.err || '#ef5350'; g.font = '600 11px system-ui'; g.textAlign = 'center'; view.label('시간 필요', X, Y + 26); }
      g.restore();
    }
  }

  // ---------- 그리기 ----------
  view.draw = g => {
    const m = E.model;
    if (E.vis.rooms) {
      view.rooms(m.rooms, { selected: E.sel?.type === 'room' ? E.sel.obj : null, dim: !!E.overlay || ['path', 'mark'].includes(E.tool) });
      drawScope(g);
      for (const d of m.doors) { const r = roomOf(d.rooms[0]); view.door(d, r && roomPoly(r), E.sel?.obj === d); }
      if (E.sel?.type === 'room' && E.sel.obj.kind === 'box' && !E.overlay) drawHandles(g, E.sel.obj);
    }
    // 다른 구간 길은 흐리게, 지금 구간은 진하게
    for (const name of app.sectionNames()) {
      const d = E.paths[name]; if (!d || E.vis.secs[name] === false) continue;
      if (name !== E.sec) drawRoute(g, d, secColor(name), 0.35);
    }
    if (E.sec && E.vis.secs[E.sec] !== false && P()) {
      if (E.overlay?.kind !== 'nudge') drawCams(g, E.cams[E.sec], secColor(E.sec));   // 손보기 중에는 옮긴 것만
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
      g.fillText('대피도 사진을 이 화면에 끌어다 놓으세요', view.w / 2, view.h / 2 - 8);
      g.font = '12.5px system-ui'; g.fillText('(또는 왼쪽 "방 그리기" 도구로 직접 그려도 돼요)', view.w / 2, view.h / 2 + 14);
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
    // 방향 화살표 (중간)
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
      view.label(fmt(a.t) + (auto.has(a) ? ' (자동)' : ''), X, Y - 12);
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

  // ---------- 손잡이·찾기 ----------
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
  // 문 따라가기 (방을 옮기거나 크기를 바꿀 때)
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
  function applyTies(r, ties) {
    const poly = roomPoly(r);
    for (const t of ties) {
      const a = poly[t.i % poly.length], b = poly[(t.i + 1) % poly.length], L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const n = [-(b[1] - a[1]) / L, (b[0] - a[0]) / L];
      t.d.center = [r3(a[0] + t.u * (b[0] - a[0]) + n[0] * t.off), r3(a[1] + t.u * (b[1] - a[1]) + n[1] * t.off)];
    }
  }

  // ---------- 조작 ----------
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
        case 'room': return roomDrawAct(w);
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
      move(w) {
        if (!moved && Math.hypot(view.px(w[0] - w0[0]), view.px(w[1] - w0[1])) < 3) return;
        cp();
        let dx = w[0] - w0[0], dy = w[1] - w0[1];
        if (r.kind === 'box') {
          const nx = snap(c0[0] + dx, snapOn()), ny = snap(c0[1] + dy, snapOn());
          r.cx = r3(nx); r.cy = r3(ny);
        } else {
          dx = snap(dx, snapOn()); dy = snap(dy, snapOn());
          r.floor = f0.map(([x, y]) => [r3(x + dx), r3(y + dy)]);
        }
        applyTies(r, ties); moved = true; view.redraw(); props();
      },
      up() { if (moved) planChanged(); },
    };
  }
  function resizeAct(r, opp) {
    const ties = doorTies(r); checkpoint();
    return {
      move(w) {
        const m = [snap(w[0], snapOn()), snap(w[1], snapOn())];
        const c = Math.cos(r.yaw * RAD), s = Math.sin(r.yaw * RAD), vx = m[0] - opp[0], vy = m[1] - opp[1];
        const lx = c * vx + s * vy, ly = -s * vx + c * vy;
        r.w = r3(Math.max(0.2, Math.abs(lx))); r.d = r3(Math.max(0.2, Math.abs(ly)));
        const sx = Math.sign(lx) || 1, sy = Math.sign(ly) || 1;
        r.cx = r3(opp[0] + (c * sx * r.w - s * sy * r.d) / 2); r.cy = r3(opp[1] + (s * sx * r.w + c * sy * r.d) / 2);
        applyTies(r, ties); view.redraw(); props();
      },
      up() { planChanged(); },
    };
  }
  function rotateAct(r) {
    const ties = doorTies(r); checkpoint();
    return {
      move(w, ev) {
        let a = Math.atan2(w[1] - r.cy, w[0] - r.cx) / RAD - 90;
        a = ((a + 180) % 360 + 360) % 360 - 180;
        if (!ev.shiftKey) a = Math.round(a / 5) * 5;
        r.yaw = r3(a); applyTies(r, ties); view.redraw(); props();
      },
      up() { planChanged(); },
    };
  }
  function doorAct(d) {
    const cp = once(checkpoint);
    let moved = false;
    return {
      move(w) {
        cp(); moved = true;
        const r = roomOf(d.rooms[0]);
        const nw = r ? nearestWall(w, roomPoly(r)) : null;
        d.center = nw ? [r3(nw.q[0]), r3(nw.q[1])] : [r3(w[0]), r3(w[1])];
        view.redraw(); props();
      },
      up() { if (moved) planChanged(); },
    };
  }
  function addDoor(w) {
    const wall = findWall(w);
    if (!wall) { toast('방 벽 위를 누르세요', true); return {}; }
    checkpoint();
    const q = wall.q, rooms = [wall.room.id];
    for (const r of E.model.rooms) if (r !== wall.room && nearestWall(q, roomPoly(r)).dist < 0.3) rooms.push(r.id);
    let n = 1; while (E.model.doors.some(d => d.id === `door${n}`)) n++;
    const d = { id: `door${n}`, rooms, center: [r3(q[0]), r3(q[1])], width: 0.9, height: 2.1 };
    E.model.doors.push(d); select('door', d); planChanged();
    return doorAct(d);
  }
  function newRoomId() { let n = E.model.rooms.length + 1; while (roomOf(`room${n}`)) n++; return `room${n}`; }
  function roomDrawAct(w0) {
    const a = [snap(w0[0]), snap(w0[1])];
    E.drawRect = [a, a];
    return {
      move(w) { E.drawRect = [a, [snap(w[0]), snap(w[1])]]; view.redraw(); },
      up() {
        const [p, q] = E.drawRect; E.drawRect = null;
        const wd = Math.abs(q[0] - p[0]), dd = Math.abs(q[1] - p[1]);
        if (wd < 0.5 || dd < 0.5) { toast('끌어서 네모를 그리세요 (0.5 m 이상)'); view.redraw(); return; }
        checkpoint();
        const ceil = E.model.rooms[0]?.ceiling_z ?? 2.6;
        const r = { id: newRoomId(), name: '', kind: 'box', cx: r3((p[0] + q[0]) / 2), cy: r3((p[1] + q[1]) / 2), w: r3(wd), d: r3(dd), yaw: 0, floor_z: 0, ceiling_z: ceil };
        E.model.rooms.push(r); select('room', r); planChanged();
      },
    };
  }
  function pathAct(w) {
    if (!E.sec) { toast('먼저 영상을 넣어 주세요 (오른쪽 "＋ 영상 추가")', true); return {}; }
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
        if (d.stroke.length < 2) { d.stroke = null; toast('길이 너무 짧아요. 끌어서 그리세요', true); E.undo.pop(); view.redraw(); return; }
        d.anchors = keepManual;
        autoAnchors(d, true);
        pathChanged();
        const nb = missingBends(d).length;
        if (keepManual.length) toast(`체크포인트 ${keepManual.length}개를 새 길 위로 옮겼어요. 자리를 확인하세요`);
        else toast(nb ? `길을 그렸어요. 꺾인 곳 ${nb}군데(빨간 "시간 필요")에 체크포인트(M)를 찍어야 만들 수 있어요` : '길을 그렸어요');
      },
    };
  }
  function addMarkAt(w) {
    if (!E.sec) { toast('먼저 영상을 넣어 주세요', true); return; }
    const d = P(), pl = lineOf(d);
    if (!pl) { toast('먼저 "걸어간 길" 도구로 길을 그리세요', true); return; }
    const pr = pl.project(w);
    if (view.px(pr.dist) > 24) { toast('길 가까이를 누르세요', true); return; }
    checkpoint();
    const t = r3(app.timeline.time());
    const auto = E.autoA[E.sec] || new Set();
    // 같은 시간 근처 자동 표시는 이것으로 바꿈
    d.anchors = d.anchors.filter(a => !(auto.has(a) && Math.abs(a.t - t) < 0.5));
    const a = { t, point: [r3(pr.q[0]), r3(pr.q[1])] };
    d.anchors.push(a);
    pathChanged();
    E.sel = { type: 'mark', i: d.anchors.indexOf(a) }; props(); afterChange();
    toast(`${fmt(t)} 에 체크포인트`);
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

  // ---------- 찍은 방 (범위) ----------
  async function loadScope(name) {
    try { E.scopes[name] = await api(`/api/sections/${encodeURIComponent(name)}/scope`); }
    catch (e) { E.scopes[name] = { rooms: [], auto_rooms: [], auto_basis: null, origin: null, yaml_rooms: [] }; }
    if (name === E.sec) { props(); view.redraw(); }
  }
  async function saveScope(ids) {
    try {
      await api(`/api/sections/${encodeURIComponent(E.sec)}/scope`, { method: 'PUT', body: { version: 1, rooms: ids } });
      toast(ids.length ? `찍은 방: ${ids.map(id => roomOf(id)?.name || id).join(', ')}` : '찍은 방: 자동');
    } catch (e) { toast(e.message, true); }
    await loadScope(E.sec);
  }
  async function toggleScope(id) {
    if (!E.sec) { toast('먼저 영상을 넣어 주세요', true); return; }
    if (E.dirtyPlan || !E.planExists) await E.saveNow();
    const cur = E.scopes[E.sec]?.rooms || [];
    saveScope(cur.includes(id) ? cur.filter(x => x !== id) : [...cur, id]);
  }
  E.scopeAuto = () => { if (E.sec) saveScope([]); };

  // ---------- 자동 방 찾기 (마법봉) ----------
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
    if (s.kind !== 'image' || !s.file) { toast('대피도 사진을 먼저 불러오면 쓸 수 있어요 (사진을 화면에 끌어다 놓기)', true); return; }
    if (wandBusy) return;
    wandBusy = true; app.busy('방을 찾는 중…');
    const off = s.offset || [0, 0];
    try {
      const j = await api('/api/plan/wand', { method: 'POST', body: {
        source_file: `floorplan/source/${s.file}`, corners: s.corners, size_m: s.size_m, px_per_m: s.px_per_m,
        point: [w[0] - off[0], w[1] - off[1]], tol: 18 } });
      checkpoint();
      const made = wandRooms(j, E.model.rooms, E.model.doors, off);
      planChanged();
      select('room', made[0]);
      toast(`${j.kind === 'corridor' ? '복도' : '방'}을 찾았어요 (믿음 ${Math.round(j.conf * 100)}%)`);
    } catch (e) { toast(e.message, true); }
    finally { wandBusy = false; app.busy(null); }
  }
  // 마법봉 결과 -> 박스 방들 (rooms·doors 배열에 더함). importer 도 씀
  function wandRooms(j, rooms, doors, off) {
    const base = j.kind === 'corridor' ? 'corr' : 'room', taken = new Set(rooms.map(r => r.id));
    let n = 1; while ([...taken].some(id => id === `${base}${n}` || id.startsWith(`${base}${n}_`))) n++;
    const gid = `${base}${n}`, ceil = rooms[0]?.ceiling_z ?? 2.7;
    const made = j.rooms.map((x, i) => ({
      id: j.rooms.length > 1 ? `${gid}_${i + 1}` : gid, name: j.kind === 'corridor' ? '복도' : '', floor_z: 0, ceiling_z: ceil,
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

  // ---------- 선택·삭제 ----------
  function select(type, obj) {
    E.sel = type ? { type, obj } : null;
    props(); view.redraw(); app.renderLayers();
  }
  E.select = select;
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
    if ((t === 'path' || t === 'mark' || t === 'scope') && !E.sec) toast('먼저 영상을 넣어 주세요 (오른쪽 "＋ 영상 추가")', true);
    if (t === 'wand' && E.model.source?.kind !== 'image' && !E.overlay) toast('자동 방 찾기는 대피도 사진을 불러온 뒤에 쓸 수 있어요');
    props(); view.redraw();
  }
  E.setTool = setTool;

  // ---------- 속성 패널 ----------
  const num = (label, key, obj, step = 0.1, extra = '') => `<label>${label}</label><input type="number" step="${step}" data-k="${key}" value="${esc(obj[key] == null ? '' : r3(obj[key]))}" ${extra}>`;
  const txt = (label, key, obj) => `<label>${label}</label><input type="text" data-k="${key}" value="${esc(obj[key] ?? '')}">`;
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
    el.innerHTML = `<h4>방</h4><div class="form">
      ${txt('이름', 'name', o)}
      ${box ? num('가로 (m)', 'w', o) + num('세로 (m)', 'd', o) : '<label>모양</label><span class="small muted">여러 각 (옮기기만)</span>'}
      <label>천장 높이 (m)</label><input type="number" step="0.1" data-k="_h" value="${h}">
      </div>
      <button class="big" id="p-del">이 방 지우기</button>
      <details class="adv"><summary>고급</summary><div class="form">
        ${txt('id', 'id', o)}
        ${box ? num('중심 x', 'cx', o) + num('중심 y', 'cy', o) + num('돌림 (°)', 'yaw', o, 1) : ''}
        ${num('바닥 높이 z', 'floor_z', o)}${num('천장 z', 'ceiling_z', o)}</div></details>`;
    bindInputs(el, o, 'room');
    $('#p-del').onclick = E.del;
  }
  function doorProps(el, o) {
    el.innerHTML = `<h4>문</h4><div class="form">${num('폭 (m)', 'width', o)}</div>
      <p class="small muted">벽을 따라 끌어서 옮길 수 있어요.</p>
      <button class="big" id="p-del">이 문 지우기</button>
      <details class="adv"><summary>고급</summary><div class="form">${txt('id', 'id', o)}
        <label>이어진 방</label><input type="text" data-k="rooms" value="${esc(o.rooms.join(', '))}">
        ${num('높이 (m)', 'height', o)}
        <label>자리</label><span class="small">${r3(o.center[0])}, ${r3(o.center[1])}</span></div></details>`;
    bindInputs(el, o, 'door');
    $('#p-del').onclick = E.del;
  }
  function markProps(el, i) {
    const d = P(), a = d?.anchors[i];
    if (!a) { E.sel = null; return sectionProps(el); }
    const k = sortedIdx(d).indexOf(i) + 1, auto = E.autoA[E.sec]?.has(a);
    el.innerHTML = `<h4>체크포인트 ${k}</h4>
      <p class="small">${auto ? '자동으로 넣은 표시 (길의 처음·끝). 끌어서 옮기거나 시간을 고치면 내 표시가 돼요.' : '영상의 이 시간에 이 자리에 있었다는 뜻이에요.'}</p>
      <div class="form"><label>영상 시간 (초)</label><input type="number" step="0.1" min="0" id="m-t" value="${a.t}"></div>
      <div class="btnrow"><button id="m-now" title="아래 영상의 지금 시간으로">지금 시간으로</button><button id="m-seek">이 장면 보기</button></div>
      <button class="big" id="p-del">이 표시 지우기</button>`;
    const keep = () => { E.sel = { type: 'mark', i: d.anchors.indexOf(a) }; };
    $('#m-t').onchange = e => { const v = parseFloat(e.target.value); if (!isNaN(v) && v >= 0) { checkpoint(); a.t = r3(v); E.autoA[E.sec]?.delete(a); pathChanged(); keep(); } setTimeout(props); };
    $('#m-now').onclick = () => { checkpoint(); a.t = r3(app.timeline.time()); E.autoA[E.sec]?.delete(a); pathChanged(); keep(); props(); };
    $('#m-seek').onclick = () => app.timeline.seek(a.t);
    $('#p-del').onclick = E.del;
  }
  function planProps(el) {
    const s = E.model.source || {}, sc = s.scale;
    const scaleTxt = !sc || sc.source === 'measured' ? '실제로 잰 크기' : `자동으로 짐작 (±${Math.round((sc.rel_sigma || 0.2) * 100)}%, 영상으로 다시 맞춤)`;
    el.innerHTML = `<h4>도면</h4>
      <p class="small">방 ${E.model.rooms.length}개 · 문 ${E.model.doors.length}개</p>
      ${app.project.has_plan_image ? `<div class="form"><label>사진 진하기</label><input type="range" min="0" max="1" step="0.05" id="bg-op" value="${app.bgCfg.opacity}"></div>` : '<p class="small muted">밑그림 사진 없음. 대피도 사진을 끌어다 놓으면 깔려요.</p>'}
      <div class="form"><label>모든 방 천장</label><input type="number" step="0.1" id="all-ceil" placeholder="m"></div>
      <p class="small muted">크기: ${esc(scaleTxt)}</p>
      <h4 style="margin-top:12px">검사</h4><div id="issues">${issuesHtml()}</div>
      <details class="adv"><summary>고급</summary>
        <div class="form" id="bg-align"></div>
        <p class="small muted">밑그림 위치·축척은 plan.json 에 저장됨.</p></details>`;
    const op = $('#bg-op'); if (op) op.oninput = () => { app.bgCfg.opacity = +op.value; app.saveBgCfg(); app.applyBg(); };
    $('#all-ceil').onchange = e => { const v = parseFloat(e.target.value); if (!isNaN(v) && v > 0) { checkpoint(); E.model.rooms.forEach(r => r.ceiling_z = r3(r.floor_z + v)); planChanged(); } };
    app.bgAlignForm($('#bg-align'));
    bindIssues();
  }
  function sectionProps(el) {
    if (!E.sec) {
      el.innerHTML = '<p class="small muted">방이나 문을 누르면 여기에서 고칠 수 있어요.</p>';
      return;
    }
    const sec = app.project.sections.find(s => s.name === E.sec) || {}, d = P() || emptyPath(), sc = E.scopes[E.sec];
    const pl = lineOf(d), marks = E.sortedMarks();
    const nm = id => esc(roomOf(id)?.name || id);
    const scopeTxt = !sc ? '<span class="muted">…</span>' : sc.rooms.length ? `${sc.rooms.map(nm).join(', ')} <span class="muted">(직접 고름)</span>`
      : `자동 <span class="muted">${sc.auto_rooms.length ? '(' + sc.auto_rooms.map(nm).join(', ') + ')' : ''}</span>`;
    el.innerHTML = `<h4><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${secColor(E.sec)}"></span> ${esc(E.sec)}</h4>
      <p class="small ${sec.video_exists ? 'muted' : 'warn'}" title="${esc(sec.video || '')}">${sec.video_exists ? '영상: ' : '영상을 찾을 수 없음: '}${esc(String(sec.video || '').split(/[\\/]/).pop())}</p>
      ${sec.route_free && !pl ? `<p class="small"><b>${sec.route_free === 'import' ? '가져온 정합으로 진행 (길 필요 없음)' : '길 없이 진행 (LingBot)'}</b></p>
      <p class="small">이 영상은 어느 방? ${sc?.rooms.length ? '' : '<span class="warn">아직 안 고름</span>'}</p>
      <button id="sec-room" class="big" title="도면에서 이 영상이 찍은 방을 한 번 누르세요. 합칠 때 그 방에 놓고 옆 구간 사진으로 맞춰요">이 영상은 어느 방? (방 누르기)</button>`
      : `<p class="small">걸어간 길: ${pl ? `<b>${pl.length.toFixed(1)} m</b>` : '<span class="warn">아직 없음</span> → 왼쪽 <b>걸어간 길</b> 도구'}</p>
      <p class="small">체크포인트 ${marks.length}개${pl ? (() => { const nb = missingBends(d).length; return nb ? ` · <span class="warn">꺾인 곳 ${nb}군데 시간 필요</span>` : ' · 꺾인 곳 시간 다 있음'; })() : ''}</p>`}
      ${marks.length ? `<ul class="marks">${marks.map((m, k) => `<li data-i="${m.i}" class="${E.sel?.type === 'mark' && E.sel.i === m.i ? 'sel' : ''}">
        <span class="t">${k + 1}. ${fmt(m.t)}${m.auto ? ' <span class="muted">(자동)</span>' : ''}</span><button data-del="${m.i}" title="지우기">×</button></li>`).join('')}</ul>` : ''}
      ${app.project.has_space ? '<button id="sec-nudge" class="big" title="합친 결과에서 이 구간이 어긋나 있으면 손으로 옮기고 돌림">위치 손보기</button>' : ''}
      <p class="small">찍은 방: ${scopeTxt}</p>
      ${sc?.rooms.length ? '<button id="sc-auto" class="big">찍은 방을 자동으로</button>' : ''}
      ${sc?.yaml_rooms?.length ? '<p class="small muted">project.yaml 에 찍은 방이 적혀 있어 여기서 못 바꿔요.</p>' : ''}
      <details class="adv"><summary>고급</summary><div class="form">
        ${num('들고 찍은 높이 (m)', 'camera_height', d, 0.05, 'min="0.3"')}${num('위치 오차 xy (m)', 'sigma_xy', d, 0.1, 'min="0.01"')}${num('높이 오차 z (m)', 'sigma_z', d, 0.1, 'min="0.01"')}
      </div><p class="small muted">들고 찍은 높이를 맞게 넣으면 크기가 더 정확해져요. 찍은 방을 바꾸면 "벽" 단계부터 다시 돌려야 반영돼요.</p>
      <div class="btnrow"><button id="sec-clear">길 지우기</button></div></details>`;
    el.querySelectorAll('.marks li').forEach(li => {
      li.querySelector('.t').onclick = () => { E.sel = { type: 'mark', i: +li.dataset.i }; app.timeline.seek(P().anchors[+li.dataset.i].t); props(); afterChange(); };
      li.querySelector('[data-del]').onclick = () => { E.sel = { type: 'mark', i: +li.dataset.i }; E.del(); };
    });
    el.querySelectorAll('input[data-k]').forEach(i => i.onchange = () => {
      const v = parseFloat(i.value); if (isNaN(v) || v <= 0) { toast('0 보다 큰 수를 넣으세요', true); i.value = d[i.dataset.k]; return; }
      checkpoint(); d[i.dataset.k] = v; pathChanged();
    });
    const sa = $('#sc-auto'); if (sa) sa.onclick = E.scopeAuto;
    const nb = $('#sec-nudge'); if (nb) nb.onclick = () => E.startNudge(E.sec);
    const sr = $('#sec-room'); if (sr) sr.onclick = () => E.setTool('scope');
    $('#sec-clear').onclick = () => { checkpoint(); d.stroke = null; d.anchors = []; E.autoA[E.sec]?.clear(); pathChanged(); props(); };
  }
  function setProp(o, k, v, input, kind) {
    checkpoint();
    if (k === 'id') {
      v = v.trim();
      const list = kind === 'room' ? E.model.rooms : E.model.doors;
      if (!v || list.some(x => x !== o && x.id === v)) { toast('id 가 비었거나 겹쳐요', true); input.value = o.id; E.undo.pop(); return; }
      if (kind === 'room') {
        E.model.doors.forEach(d => d.rooms = d.rooms.map(id => id === o.id ? v : id));
        Object.values(E.scopes).forEach(sc => { if (sc.rooms.includes(o.id)) toast('찍은 방에 쓰인 방 id 를 바꿨어요. 찍은 방을 다시 골라 주세요', true); });
      }
      o.id = v;
    } else if (k === 'name') o.name = v;
    else if (k === 'rooms') o.rooms = v.split(',').map(x => x.trim()).filter(Boolean);
    else if (k === 'ceiling_z' && v === '') o.ceiling_z = null;
    else if (k === '_h') { const n = parseFloat(v); if (!(n > 0)) { toast('0 보다 큰 수', true); E.undo.pop(); setTimeout(props); return; } o.ceiling_z = r3(o.floor_z + n); }
    else {
      const n = parseFloat(v);
      if (isNaN(n) || (['w', 'd', 'width', 'height'].includes(k) && n <= 0)) { toast('0 보다 큰 수를 넣으세요', true); E.undo.pop(); setTimeout(props); return; }
      const ties = kind === 'room' && ['cx', 'cy', 'w', 'd', 'yaw'].includes(k) ? doorTies(o) : null;
      o[k] = n;
      if (ties) applyTies(o, ties);
    }
    E.editing = null; planChanged();
    setTimeout(props);
  }

  // ---------- 검사 ----------
  let tCheck = 0;
  function schedCheck() { clearTimeout(tCheck); tCheck = setTimeout(check, 400); }
  async function check() {
    if (!E.model.rooms.length) { showIssues([]); return; }
    try { showIssues((await api('/api/plan/validate', { method: 'POST', body: toJson(E.model) })).issues); } catch { /* 무시 */ }
  }
  function issuesHtml() {
    const xs = E.issues;
    if (!xs.length) return '<p class="muted small">문제 없음</p>';
    return `<ul class="issues">${xs.map((x, i) => `<li class="${x.level}" data-i="${i}" title="누르면 그것을 고름">${x.level === 'error' ? '오류' : '확인'} · ${esc(x.message)}</li>`).join('')}</ul>`;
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

  // ---------- 불러오기 ----------
  E.loadPlan = async () => {
    try {
      if (!app.project.has_space) throw Object.assign(new Error('없음'), { status: 404 }); E.model = fromJson(await api('/api/plan')); E.planExists = true; }
    catch (e) { if (e.status !== 404) toast(e.message, true); E.model = { rooms: [], doors: [], source: { kind: 'boxes' } }; E.planExists = false; }
    E.sel = null; E.dirtyPlan = false; check(); sched3d();
  };
  // 영상 길이를 알게 되면 자동 끝 체크포인트를 영상 끝으로 (예전에 걷는 속도로 짐작해 저장한 값 고침). timeline 이 부름
  E.onDuration = () => {
    const name = E.sec, d0 = name && E.paths[name], dur = app.timeline.duration();
    if (!d0?.stroke || !(dur > 0)) return;
    const before = JSON.stringify(d0.anchors); autoAnchors(d0);
    if (JSON.stringify(d0.anchors) !== before) { E.dirtyPath.add(name); schedSave(); afterChange(); }
  };
  // path.json 의 auto: true -> 자동 체크포인트 묶음 (한 번만)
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
      try { E.paths[name] = Object.assign(emptyPath(), await api(`/api/sections/${encodeURIComponent(name)}/path`)); E.pathExists[name] = true; }
      catch (e) { if (e.status !== 404) toast(e.message, true); E.paths[name] = emptyPath(); E.pathExists[name] = false; }
    }
    takeAuto(name);
    E.onDuration();
    loadScope(name);
    if (!E.cams[name] && app.project.has_space) api(`/api/sections/${encodeURIComponent(name)}/cameras`).then(j => { E.cams[name] = j.xy; view.redraw(); }).catch(() => {});
    if (E.sel?.type === 'mark') E.sel = null;
    props(); afterChange();
  };
  E.loadAllPaths = async () => {
    await Promise.all(app.sectionNames().map(async n => {
      if (E.paths[n]) return;
      if (!app.project.sections.find(s => s.name === n)?.has_path) { E.paths[n] = emptyPath(); E.pathExists[n] = false; return; }
      try { E.paths[n] = Object.assign(emptyPath(), await api(`/api/sections/${encodeURIComponent(n)}/path`)); E.pathExists[n] = true; }
      catch { E.paths[n] = emptyPath(); E.pathExists[n] = false; }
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
  // 불러온 초안을 적용 (importer)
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
    }
    E.sel = null; planChanged(); E.fit();
  };
  E.setOverlay = o => { E.overlay = o; if (!o) schedSave(); view.redraw(); };
  E.SKIP = SKIP;

  // ---------- 고칠 구간 보기 (접힌 사진 구간: 알림 -> 길 위 그 부분 강조) ----------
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
    view.label(`사진 ${f.range || ''} · 여기에 체크포인트 하나 더`, view.sx(m[0]), view.sy(m[1]) - 18);
    g.restore();
  }
  E.setFocus = f => {
    E.focus = f || null;
    if (f && f.section === E.sec && f.t0 != null && P()) {        // 그 부분이 보이게
      const pts = [];
      for (let k = 0; k <= 10; k++) { const q = posAt(P(), f.t0 + ((f.t1 ?? f.t0) - f.t0) * k / 10); if (q) pts.push(q); }
      if (pts.length) {
        const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), pad = 4;
        view.fit([[Math.min(...xs) - pad, Math.min(...ys) - pad], [Math.max(...xs) + pad, Math.max(...ys) + pad]]);
      }
    }
    view.redraw();
  };

  // ---------- 위치 손보기 (합칠 때 2.5 m 넘게 어긋난 구간): 끌어서 옮기기 0.1 m, 손잡이로 돌리기 1° ----------
  // sections/<구간>/manual_offset.json {dx, dy, yaw_deg, pivot}. merge 가 자동 이음부 맞춤 앞에 곱함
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
      if (!ply) { o.msg = '이 구간 3D 결과가 아직 없어 카메라 위치만 보여요'; return; }
      const buf = await (await fetch(`/api/results/points?path=${encodeURIComponent(ply.path)}&n=60000`)).arrayBuffer();
      const n = new DataView(buf).getUint32(0, true), xyz = new Float32Array(buf, 4, n * 3), out = [];
      for (let i = 0; i < n; i++) { const z = xyz[3 * i + 2]; if (z > 0.3 && z < 2.0) out.push([xyz[3 * i], xyz[3 * i + 1]]); }
      const step = Math.max(1, Math.floor(out.length / 15000));
      o.pts = out.filter((_, i) => i % step === 0);
    } catch (e) { o.msg = `3D 점을 못 불러옴: ${e.message}`; }
    if (E.overlay === o) { view.redraw(); props(); }
  }
  E.startNudge = async name => {
    if (!name) return;
    if (E.overlay && E.overlay.kind !== 'nudge') { toast('도면 초안 확인을 먼저 끝내 주세요', true); return; }
    if (E.hasUnsaved()) await E.saveNow();
    if (name !== E.sec) await app.selectSection(name);
    let off = { dx: 0, dy: 0, yaw_deg: 0, pivot: [0, 0], exists: false };
    try { off = await api(`/api/sections/${encodeURIComponent(name)}/offset`); } catch (e) { toast(e.message, true); return; }
    if (!E.cams[name]) { try { E.cams[name] = (await api(`/api/sections/${encodeURIComponent(name)}/cameras`)).xy; } catch { E.cams[name] = []; } }
    const cams = E.cams[name] || [];
    const o = { kind: 'nudge', section: name, dx: off.dx, dy: off.dy, yaw: off.yaw_deg, pivot: off.pivot, cams, pts: [], saved: true, msg: '' };
    if (!off.exists) {
      const src = cams.length ? cams : (E.paths[name]?.stroke || []);
      if (src.length) o.pivot = [r3(src.reduce((a, p) => a + p[0], 0) / src.length), r3(src.reduce((a, p) => a + p[1], 0) / src.length)];
    }
    o.saved0 = JSON.stringify([o.dx, o.dy, o.yaw]);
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
      g.fillStyle = T.handle; g.font = '13px system-ui'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('↻', view.sx(h[0]), view.sy(h[1]) + 1);
      g.textBaseline = 'alphabetic';
      g.beginPath(); g.arc(view.sx(c[0]), view.sy(c[1]), 4, 0, 7); g.fill();
      g.font = '600 12px system-ui'; g.fillStyle = T.label;
      view.label(`옮김 ${o.dx.toFixed(1)}, ${o.dy.toFixed(1)} m · 돌림 ${o.yaw.toFixed(0)}°`, view.sx(c[0]), view.sy(c[1]) + 22);
      g.restore();
    };
    o.hover = w => { const { h } = nudgeHandle(o); view.c.style.cursor = near(w, h, 12) ? 'grab' : 'move'; };
    o.down = (w0, ev) => {
      const { c, h } = nudgeHandle(o);
      if (near(w0, h, 12)) {
        const y0 = o.yaw, a0 = Math.atan2(w0[1] - c[1], w0[0] - c[0]);
        return { move(w) { o.yaw = Math.round(y0 + (Math.atan2(w[1] - c[1], w[0] - c[0]) - a0) / RAD); o.yaw = ((o.yaw + 540) % 360) - 180; nudgeChanged(); } };
      }
      const d0 = [o.dx, o.dy];
      return { move(w) { o.dx = Math.round((d0[0] + w[0] - w0[0]) * 10) / 10; o.dy = Math.round((d0[1] + w[1] - w0[1]) * 10) / 10; nudgeChanged(); } };
    };
    E.setOverlay(o); E.sel = null;
    $('#hint').textContent = '끌어서 옮기기 (0.1 m) · 동그라미 ↻ 손잡이로 돌리기 (1°) · 다 되면 오른쪽 "저장"';
    const pts = [...cams, ...(E.paths[name]?.stroke || [])];
    if (pts.length) view.fit(pts.map(p => nudgeXf(o, p)));
    props(); view.redraw();
    loadNudgePoints(o);
  };
  function nudgeChanged() { const o = E.overlay; o.saved = JSON.stringify([o.dx, o.dy, o.yaw]) === o.saved0; view.redraw(); props(); }
  E.saveNudge = async () => {
    const o = E.overlay; if (o?.kind !== 'nudge') return;
    try {
      const r = await api(`/api/sections/${encodeURIComponent(o.section)}/offset`, { method: 'PUT', body: { dx: o.dx, dy: o.dy, yaw_deg: o.yaw, pivot: o.pivot } });
      o.dx = r.dx; o.dy = r.dy; o.yaw = r.yaw_deg; o.saved0 = JSON.stringify([o.dx, o.dy, o.yaw]); o.saved = true;
      toast('위치를 저장했어요. 위의 "만들기 ▶" 를 누르면 합치기만 다시 해요');
      app.offsetSaved?.(o.section);
    } catch (e) { toast(e.message, true); }
    props(); view.redraw();
  };
  E.stopNudge = (force = false) => {
    const o = E.overlay; if (o?.kind !== 'nudge') return;
    if (!force && !o.saved && !confirm('저장하지 않은 위치가 있어요. 그만할까요?')) return;
    E.setOverlay(null); $('#hint').textContent = HINTS[E.tool]; view.c.style.cursor = view.cursor || '';
    props(); view.redraw();
  };
  function nudgeProps(el) {
    const o = E.overlay;
    el.innerHTML = `<h4><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${secColor(o.section)}"></span> ${esc(o.section)} 위치 손보기</h4>
      <p class="small">합친 결과에서 이 구간이 도면·옆 구간과 어긋나 있으면, 도면 위에서 <b>끌어서 옮기고</b> <b>↻ 손잡이로 돌리세요</b>. 대충 맞추면 나머지는 자동으로 맞춰요.</p>
      <div class="form"><label>옆으로 (m)</label><input type="number" step="0.1" id="nd-dx" value="${o.dx.toFixed(1)}">
        <label>위아래로 (m)</label><input type="number" step="0.1" id="nd-dy" value="${o.dy.toFixed(1)}">
        <label>돌림 (°)</label><input type="number" step="1" id="nd-yaw" value="${o.yaw.toFixed(0)}"></div>
      ${o.msg ? `<p class="small muted">${esc(o.msg)}</p>` : ''}
      <p class="small ${o.saved ? 'muted' : 'warn'}">${o.saved ? '저장됨' : '아직 저장 안 함'}</p>
      <div class="btnrow"><button id="nd-save" class="primary">저장</button><button id="nd-zero">처음대로</button><button id="nd-stop">그만</button></div>`;
    for (const [id, k, f] of [['nd-dx', 'dx', 10], ['nd-dy', 'dy', 10], ['nd-yaw', 'yaw', 1]]) {
      $('#' + id).onchange = e => { const v = parseFloat(e.target.value); if (!isNaN(v)) { o[k] = Math.round(v * f) / f; nudgeChanged(); } };
    }
    $('#nd-save').onclick = E.saveNudge;
    $('#nd-zero').onclick = () => { o.dx = 0; o.dy = 0; o.yaw = 0; nudgeChanged(); };
    $('#nd-stop').onclick = () => E.stopNudge();
  }

  // 도구 막대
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
  const btn = t => `<button data-tool="${t.id}" data-tip="${esc(t.tip)}" aria-label="${esc(t.name)}"><svg viewBox="0 0 24 24">${ICON[t.id]}</svg><span class="k">${t.key}</span></button>`;
  $('#tools').innerHTML = TOOLS.filter(t => t === 'sep' || !t.more).map(t => t === 'sep' ? '<div class="tsep"></div>' : btn(t)).join('')
    + `<button id="tools-more" data-tip="도구 더 보기\n(자동 방 찾기 · 찍은 방 · 확대)" aria-label="도구 더 보기"><svg viewBox="0 0 24 24"><circle cx="6" cy="12" r="1.2"/><circle cx="12" cy="12" r="1.2"/><circle cx="18" cy="12" r="1.2"/></svg></button>
    <div class="more hidden" id="tools-more-box">${TOOLS.filter(t => t.more).map(btn).join('')}</div>`;
  document.querySelectorAll('#tools button[data-tool]').forEach(b => b.onclick = () => setTool(b.dataset.tool));
  $('#tools-more').onclick = () => $('#tools-more-box').classList.toggle('hidden');
  return E;
}
