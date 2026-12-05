// 한 화면(포토샵식) 껍데기: 위 막대(파일·만들기·완성본), 왼쪽 도구, 가운데 캔버스, 오른쪽 레이어·속성, 아래 영상 시간 막대.
// 끌어다 놓기 자동 처리, 다음 할 일 안내, 알림. 고급 기능(단계별 실행·기록, 후처리 설정, 보고서·벽)은 창으로.
import { api, toast, $, esc } from './util.js';
import { createEditor } from './editor.js';
import { createTimeline } from './timeline.js';
import { createImporter, planKind } from './importer.js';
import { initResults } from './results.js';
import { initSettings } from './settings.js';
import { roomPoly } from './model.js';

const VIDEO_EXT = ['mp4', 'mov', 'm4v', 'avi', 'mkv', 'mts', 'm2ts', 'webm'];
const STAGE_TXT = {
  extract: '영상에서 사진 뽑는 중', prior: '걸어간 길 계산 중', poses: 'LingBot 으로 빠르게 위치 추정 중', register: '사진 위치 맞추는 중', diagnose: '잘못 맞은 사진 빼는 중',
  walls: '벽 맞추는 중', train: '3D 만드는 중 (오래 걸려요)', snap: '벽에 붙이는 중', cleanup: '지저분한 점 정리 중',
  repair: '구멍 메우는 중', fill: '빈 곳 채우는 중', finetune: '마무리 다듬는 중', merge: '구간 합치는 중', report: '보고서 만드는 중',
};
const STATE_TXT = { done: '끝', todo: '대기', skip: '건너뜀', fail: '실패', running: '진행 중' };
const EYE = '<svg viewBox="0 0 24 24"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
const EYE_OFF = '<svg viewBox="0 0 24 24"><path d="M3 3l18 18M10.6 5.1A10 10 0 0112 5c6.4 0 10 7 10 7a17 17 0 01-3.2 4M6.1 6.1C3.6 7.9 2 12 2 12s3.6 7 10 7a9.6 9.6 0 004.9-1.3"/></svg>';

const app = {
  project: null, status: null, runState: null, notices: [], view: 'plan', bgCfg: { opacity: 0.5 }, guideMini: null,
  toast,
};
window.indoorgs = app;          // 시험·디버그용

app.sectionNames = () => (app.project?.sections || []).filter(s => !s.placeholder).map(s => s.name);
app.saveState = (msg, bad) => { const el = $('#save-state'); el.textContent = msg; el.style.color = bad ? 'var(--warn)' : ''; };
app.busy = msg => { $('#busy').classList.toggle('hidden', !msg); if (msg) $('#busy-msg').textContent = msg; };

async function main() {
  try { app.project = await api('/api/project'); }
  catch (e) { document.body.innerHTML = `<p class="warn" style="padding:24px">프로젝트를 못 읽음: ${esc(e.message)}</p>`; return; }
  try { Object.assign(app.bgCfg, JSON.parse(localStorage.getItem('indoorgs.bg.' + app.project.root) || '{}')); } catch { /* 없음 */ }
  $('#proj-name').textContent = app.project.name;
  $('#proj-name').title = app.project.root;
  document.title = `${app.project.name} · IndoorGS`;
  app.timeline = createTimeline(app);
  app.editor = createEditor(app);
  app.importer = createImporter(app);
  initSettings();
  app.results = initResults(app);
  renderSummary();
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
  app.saveState(app.editor.planExists ? '저장됨' : '');
}

// ---------- 구간 ----------
app.selectSection = async name => {
  const nd = app.editor.overlay;
  if (nd?.kind === 'nudge' && nd.section !== name) { app.editor.stopNudge(); if (app.editor.overlay) return; }
  await app.editor.loadSection(name);
  app.timeline.load(name);
  app.renderLayers();
};
async function reloadProject(selectName) {
  app.project = await api('/api/project');
  renderSummary();
  await app.editor.loadAllPaths();
  if (selectName) await app.selectSection(selectName);
  app.renderLayers(); app.refreshGuide(); loadNotices(); pollStatus();
}

// ---------- 레이어 ----------
function secBadge(name) {
  const rows = (app.status?.rows || []).filter(r => r.section === name);
  if (!rows.length) return '';
  if (rows.some(r => r.state === 'running')) return '<span class="badge run">만드는 중</span>';
  if (rows.some(r => r.state === 'fail')) return '<span class="badge fail">실패</span>';
  const act = rows.filter(r => r.state !== 'skip'), done = act.filter(r => r.state === 'done').length;
  if (act.length && done === act.length) return '<span class="badge done">완성</span>';
  return done ? `<span class="badge todo">${done}/${act.length}</span>` : '<span class="badge todo">아직</span>';
}
app.renderLayers = () => {
  const E = app.editor; if (!E) return;
  const secs = app.project.sections.filter(s => !s.placeholder);
  const selPlan = E.sel?.type === 'plan';
  let h = `<div class="layer ${selPlan ? 'sel' : ''}" data-layer="plan">
      <button class="eye ${E.vis.photo && E.vis.rooms ? '' : 'off'}" data-eye="plan" title="도면 보이기/숨기기">${E.vis.photo && E.vis.rooms ? EYE : EYE_OFF}</button>
      <span class="sw" style="background:#9a9a9a"></span>
      <span class="nm">도면<small>방 ${E.model.rooms.length}개 · 문 ${E.model.doors.length}개${app.project.has_plan_image ? ' · 사진 밑그림' : ''}</small></span>
    </div>`;
  h += secs.map(s => {
    const vis = E.vis.secs[s.name] !== false, sel = E.sec === s.name && !selPlan, d = E.paths[s.name];
    const sub = !s.video_exists ? '<span class="warn">영상 없음</span>' : d?.stroke ? '길 있음' : '길 아직 없음';
    return `<div class="layer ${sel ? 'sel' : ''}" data-layer="${esc(s.name)}">
      <button class="eye ${vis ? '' : 'off'}" data-eye="${esc(s.name)}" title="이 구간 길 보이기/숨기기">${vis ? EYE : EYE_OFF}</button>
      <span class="sw" style="background:${E.secColor(s.name)}"></span>
      <span class="nm">${esc(s.name)}<small>${sub}</small></span>${secBadge(s.name)}
    </div>`;
  }).join('');
  if (!secs.length) h += '<p class="small muted" style="padding:6px 10px">영상이 아직 없어요. 영상 파일을 화면에 끌어다 놓으세요.</p>';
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

// ---------- 다음 할 일 안내 ----------
app.refreshGuide = () => {
  const E = app.editor, el = $('#guide'); if (!E) return;
  const secs = app.project.sections.filter(s => !s.placeholder);
  const hasPlan = E.model.rooms.length > 0, hasVideo = secs.length > 0;
  // 길 없이 진행 구간 (예전 정합 가져오기·LingBot 동선 없음)은 길 그리기 대신 찍은 방 한 번 (merge 가 그 방에 놓음)
  const free = s => s.route_free && !E.paths[s.name]?.stroke;
  const routes = secs.filter(s => E.paths[s.name]?.stroke || free(s)).length;
  const needBends = secs.reduce((n, s) => n + (free(s) ? 0 : E.missingBends(s.name).length), 0);
  const st = app.status?.rows || [];
  const made = app.project.has_building || (st.length && st.filter(r => r.section !== '*').every(r => r.state === 'done' || r.state === 'skip'));
  const running = !!app.runState?.running;
  const steps = [
    { done: hasPlan, t: '대피도 사진을 끌어다 놓기', sub: app.importer?.active() ? '초안이 맞으면 위의 "이대로 쓰기"' : '사진을 화면 가운데로. 방은 알아서 찾아요', btn: ['사진 고르기', () => $('#file-plan').click()] },
    { done: hasVideo, t: '찍은 영상 넣기', sub: '영상 파일을 끌어다 놓으면 구간이 생겨요', btn: ['영상 고르기', () => $('#file-video').click()] },
    { done: hasVideo && routes === secs.length && !needBends, t: secs.length && secs.every(free) ? '이 영상은 어느 방? (구간마다 방 한 번 누르기)' : '걸어간 길 그리기 + 꺾인 곳 체크포인트', sub: !hasVideo ? '' : routes < secs.length ? `구간마다 하나 (${routes}/${secs.length}). 왼쪽 "걸어간 길"(P)`
      : `45° 넘게 꺾인 곳 ${needBends}군데에 시간이 없어요. 영상을 그 장면에 두고 빨간 "시간 필요" 자리를 체크포인트(M)로 누르세요`,
      btn: !hasVideo ? null : routes < secs.length ? ['길 그리기', () => E.setTool('path')] : ['체크포인트 찍기', () => E.setTool('mark')], opt: true },
    { done: made, t: '만들기 ▶ 누르기', sub: running ? '만드는 중… 기다리면 돼요' : '오래 걸려요 (구간당 30분~1시간)', btn: !running && hasVideo ? ['만들기', () => startMake()] : null },
  ];
  const now = steps.findIndex(s => !s.done);
  const mini = app.importer?.active() || (app.guideMini ?? now < 0);
  el.classList.toggle('mini', mini);
  el.innerHTML = `<h4>${now < 0 ? '다 됐어요! 위 "완성본 열기"' : `할 일 ${now + 1}/4`}<button id="guide-x" title="접기·펼치기">${mini ? '펼치기' : '접기'}</button></h4>
    <ol>${steps.map((s, i) => `<li class="${s.done ? 'done' : i === now ? 'now' : ''}"><span class="ck">${s.done ? '✓' : i + 1}</span>
      <span>${s.t}${s.opt ? ' <span class="muted small">(권장)</span>' : ''}${i === now && s.sub ? `<span class="sub">${s.sub}</span>` : ''}
      ${i === now && s.btn ? `<br><button data-g="${i}">${s.btn[0]}</button>` : ''}</span></li>`).join('')}</ol>`;
  $('#guide-x').onclick = () => { app.guideMini = !mini; app.refreshGuide(); };
  el.querySelectorAll('[data-g]').forEach(b => b.onclick = () => steps[+b.dataset.g].btn[1]());
  const hasRes = !!(app.project.has_building || app.plys?.length);
  $('#btn-result').classList.toggle('hidden', !hasRes);
  $('#v-result').classList.toggle('hidden', !hasRes);
  $('#timeline').classList.toggle('none', !app.sectionNames().length);
};

// ---------- 알림 ----------
async function loadNotices() {
  try { app.notices = (await api('/api/notices')).notices; } catch { app.notices = []; }
  app.renderNotices();
}
app.renderNotices = () => {
  const E = app.editor;
  const list = [...app.notices];
  for (const x of E?.issues || []) list.push({ level: x.level === 'error' ? 'error' : 'warn', text: `도면: ${x.message}` });
  const rs = app.runState;
  if (rs && rs.finished && rs.ok === false && !app.notices.some(x => x.text.includes(' 실패 — '))) list.unshift({ level: 'error', text: `만들기 실패${rs.error ? ': ' + rs.error : ''}. 고급 > 단계별 실행·기록에서 무엇이 실패했는지 볼 수 있어요` });
  const n = list.filter(x => x.level !== 'info').length;
  $('#notes-n').textContent = list.length;
  $('#notes').classList.toggle('empty', !list.length);
  $('#notes-btn').className = `notesbtn ${list.some(x => x.level === 'error') ? 'err' : n ? 'has' : ''}`;
  $('#notes-list').innerHTML = list.length ? list.map(x => `<p class="${x.level}">${esc(x.text)}</p>`).join('') : '<p class="info">알릴 것 없음</p>';
  renderFixBar();
};

// ---------- 사람이 고칠 곳: 접힌 사진 구간 -> 체크포인트 하나 더 -> 이 구간만 다시 맞추기, 이음부 -> 위치 손보기 ----------
function renderFixBar() {
  const fx = app.notices.filter(x => x.fix && !app.fixHidden?.has(x.text)).slice(0, 3), bar = $('#fix-bar');
  bar.classList.toggle('hidden', !fx.length || app.view !== 'plan');
  const busy = !!app.runState?.running;
  bar.innerHTML = fx.map((x, i) => {
    const f = x.fix, seg = f.kind !== 'seam';
    const btns = seg ? `<button data-fx="${i}" data-a="show">그 구간 보기</button>${f.path_changed ? `<button class="primary" data-fx="${i}" data-a="realign" ${busy ? 'disabled' : ''}>이 구간만 다시 맞추기</button>` : ''}`
      : `<button data-fx="${i}" data-a="nudge">위치 손보기</button>`;
    return `<div class="fx"><span>${esc(x.text)}</span>${btns}<button data-fx="${i}" data-a="hide" title="숨기기">×</button></div>`;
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
  toast(f.t0 != null ? `사진 ${f.range} = 영상 ${app.timeline.fmt(f.t0)}~${app.timeline.fmt(f.t1 ?? f.t0)}. 영상을 보면서 그때 있던 곳을 길 위에서 누르세요`
    : '이 구간 사진의 영상 시간을 못 찾았어요 (frames/done.json 확인)', f.t0 == null);
};
app.pathSaved = name => { if (app.notices.some(x => x.fix?.section === name)) loadNotices(); };
app.offsetSaved = () => { loadNotices(); pollStatus(); };
app.realign = async section => {
  const E = app.editor;
  if (E.hasUnsaved()) await E.saveNow();
  let plan;
  try { plan = await api(`/api/run/plan?section=${encodeURIComponent(section)}&realign=1`); } catch (e) { toast(e.message, true); return; }
  if (!plan.ok) { toast(plan.reason, true); return; }
  if (!confirm(`이 구간만 다시 맞춰요 (영상 특징점·짝 찾기는 그대로 써서 처음보다 빨라요):\n\n${plan.text}\n\n시작할까요?`)) return;
  try {
    await api('/api/run/realign', { method: 'POST', body: { section } });
    toast('다시 맞추기 시작! 창을 닫지 마세요');
    E.setFocus(null); app.timeline.setRange(null);
    pollStatus();
  } catch (e) { toast(e.message, true); }
};

// ---------- 밑그림 (도면 사진) ----------
// 위치·축척은 plan.json source.image_align, 진하기는 이 브라우저에만
let bgImg = null;
function bgAlign() {
  const a = app.editor.model.source?.image_align, h = bgImg?.naturalHeight || 0;
  if (a?.px_per_m > 0 && Array.isArray(a.origin_px)) return { pxPerM: a.px_per_m, x: -a.origin_px[0] / a.px_per_m, y: (a.origin_px[1] - h) / a.px_per_m };
  return { pxPerM: app.bgCfg.pxPerM || 50, x: app.bgCfg.x || 0, y: app.bgCfg.y || 0 };
}
app.saveBgCfg = () => { try { localStorage.setItem('indoorgs.bg.' + app.project.root, JSON.stringify(app.bgCfg)); } catch { /* 무시 */ } };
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
  if (!bgImg) { el.innerHTML = '<span class="small muted">밑그림 없음</span>'; return; }
  const al = bgAlign(), r3 = v => Math.round(v * 1000) / 1000;
  el.innerHTML = `<label>px / m</label><input type="number" step="1" data-b="pxPerM" value="${r3(al.pxPerM)}">
    <label>왼쪽 아래 x</label><input type="number" step="0.1" data-b="x" value="${r3(al.x)}">
    <label>왼쪽 아래 y</label><input type="number" step="0.1" data-b="y" value="${r3(al.y)}">`;
  el.querySelectorAll('input').forEach(i => i.onchange = () => {
    const n = parseFloat(i.value); if (isNaN(n) || (i.dataset.b === 'pxPerM' && n <= 0)) return;
    const a = bgAlign(); a[i.dataset.b] = n;
    const h = bgImg.naturalHeight;
    app.editor.model.source = { ...app.editor.model.source, image_align: { px_per_m: a.pxPerM, origin_px: [r3(-a.x * a.pxPerM), r3(h + a.y * a.pxPerM)], flip_y: true } };
    app.editor.saveNow(); app.applyBg();
  });
};

// ---------- 가운데 보기: 도면 / 입체 / 완성본 ----------
let three = null;
async function ensure3d() {
  if (three) return three;
  $('#view3d-msg').textContent = '3D 불러오는 중…';
  try {
    const mod = await import('./preview3d.js');
    three = await mod.createPreview($('#view3d'));
    $('#view3d-msg').textContent = '';
  } catch (e) {
    console.warn(e);
    $('#view3d-msg').textContent = '3D 보기를 못 불러왔어요 (three.js 는 인터넷 연결이 필요). 도면 편집은 그대로 쓸 수 있어요.';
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
  if (v === '3d') { t.showPoints(null); t.update(app.editor.model); $('#view3d-msg').textContent = app.editor.model.rooms.length ? '' : '방이 없어요'; }
  else await showResult();
}
async function showResult() {
  try { app.plys = (await api('/api/results/plys')).plys; } catch { app.plys = []; }
  const pick = $('#ply-pick');
  if (!app.plys.length) { $('#view3d-msg').textContent = '아직 완성본이 없어요. 위의 "만들기 ▶" 를 누르세요.'; pick.innerHTML = ''; three?.showPoints(null); three?.update({ rooms: [], doors: [] }); return; }
  const prev = pick.value;
  pick.innerHTML = app.plys.map(p => `<option value="${esc(p.path)}">${esc(p.label)}</option>`).join('');
  if (app.plys.some(p => p.path === prev)) pick.value = prev;
  await loadPly(pick.value);
}
async function loadPly(path) {
  $('#view3d-msg').textContent = '완성본 불러오는 중…'; $('#ply-info').textContent = '';
  try {
    const res = await fetch(`/api/results/points?path=${encodeURIComponent(path)}&n=200000`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.status);
    const buf = await res.arrayBuffer();
    const n = three.showPoints(buf);
    three.update(app.editor.model, { wire: true });
    $('#ply-info').textContent = `점 ${n.toLocaleString()}개로 줄여 보기 · 원본: ${path}`;
    $('#view3d-msg').textContent = '';
  } catch (e) { $('#view3d-msg').textContent = `못 불러옴: ${e.message}`; }
}

// ---------- 영상 추가 ----------
function uploadVideo(file) {
  return new Promise((ok, bad) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `/api/videos/upload?filename=${encodeURIComponent(file.name)}`);
    xhr.upload.onprogress = e => { if (e.lengthComputable) app.busy(`영상 복사 중… ${file.name} ${Math.round(e.loaded / e.total * 100)}%`); };
    xhr.onload = () => { let j = {}; try { j = JSON.parse(xhr.responseText); } catch { /* 없음 */ } xhr.status < 300 ? ok(j) : bad(new Error(j.detail || xhr.status)); };
    xhr.onerror = () => bad(new Error('업로드 실패'));
    xhr.send(file);
  });
}
async function addVideos(files) {
  let last = null;
  for (const f of files) {
    app.busy(`영상 복사 중… ${f.name}`);
    try { const j = await uploadVideo(f); last = j.name; toast(`구간 "${j.name}" 을 만들었어요 (영상은 프로젝트 videos 폴더에 복사, 원본은 그대로)`); }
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
    else toast(`모르는 파일: ${f.name} (대피도 사진이나 영상만)`, true);
  }
  if (plans.length) await app.importer.importFile(plans[0]);
  if (vids.length) await addVideos(vids);
}

// ---------- 만들기 (실행) ----------
async function startMake(section = null, until = null) {
  const E = app.editor;
  if (!app.sectionNames().length) { toast('먼저 영상을 넣어 주세요', true); return; }
  if (E.hasUnsaved()) await E.saveNow();
  const noRoute = app.project.sections.filter(s => !s.placeholder && !E.paths[s.name]?.stroke).map(s => s.name);
  const needT = app.project.sections.filter(s => !s.placeholder && (!section || s.name === section))
    .map(s => [s.name, E.missingBends(s.name).length]).filter(x => x[1] > 0);
  if (needT.length) {
    toast(`꺾인 곳 체크포인트 시간이 없어요: ${needT.map(([n, k]) => `${n} ${k}곳`).join(', ')}. 도면의 빨간 "시간 필요" 자리에 체크포인트(M)를 찍으세요`, true);
    if (needT.some(x => x[0] === E.sec) || !E.sec) E.setTool('mark'); else app.selectSection(needT[0][0]);
    return;
  }
  if (noRoute.length && E.model.rooms.length && !confirm(`걸어간 길이 없는 구간이 있어요: ${noRoute.join(', ')}\n길을 그리면 결과가 더 좋아요. 그래도 만들까요?`)) return;
  // 시작 전 확인: 돌 단계와 대략 시간 (정합이 중단된 구간은 몇 시간짜리 정합이 처음부터 다시 돎)
  let plan = null;
  try {
    const q = new URLSearchParams();
    if (section) q.set('section', section);
    if (until) q.set('until', until);
    plan = await api('/api/run/plan?' + q.toString());
  } catch (e) { toast(e.message, true); return; }
  if (!plan.sections.length) { toast('할 일이 없어요 (모두 끝남)'); return; }
  const warn = plan.long ? '\n\n정합은 중간부터 이어 하지 않아요. 몇 시간 걸려요.' : '';
  if (!confirm(`이렇게 돌아요:\n\n${plan.text}${warn}\n\n시작할까요?`)) return;
  try {
    await api('/api/run', { method: 'POST', body: { section, until } });
    toast('만들기 시작! 오래 걸려요. 창을 닫지 마세요');
    pollStatus();
  } catch (e) { toast(e.message, true); }
}
let pollT = 0;
async function pollStatus() {
  clearTimeout(pollT);
  try {
    const [st, rs] = await Promise.all([api('/api/status'), api('/api/run/state')]);
    const was = app.runState?.running;
    app.status = st; app.runState = rs;
    renderRun();
    if (was && !rs.running) { toast(rs.ok ? '다 만들었어요! "완성본 열기" 를 누르세요' : '만들다가 멈췄어요. 알림을 보세요', !rs.ok); await reloadProject(app.editor.sec); }
    app.renderLayers();
    if ($('#dlg-run').open) refreshRunDialog(st, rs);
  } catch { $('#run-msg').textContent = '서버 연결 끊김'; }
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
    const lastStart = [...(rs.lines || [])].reverse().map(l => l.match(/\] (\w+): (시작|다시 돌림)/)).find(Boolean);
    const runRow = st.rows.find(r => r.state === 'running');
    const stage = runRow?.stage || lastStart?.[1];
    const k = done + 1;
    msg = `${STAGE_TXT[stage] || '준비 중'}${runRow && runRow.section !== '*' ? ` (${runRow.section})` : ''}… ${Math.min(k, rows.length)}/${rows.length}단계`;
    if (rs.cancel_requested) msg = '멈추는 중…';
  } else if (!app.sectionNames().length) msg = '영상을 넣으면 만들 수 있어요';
  else if (rows.length && done === rows.length) msg = '완성! 모두 끝났어요';
  else if (st.rows.some(r => r.state === 'fail')) msg = `실패한 단계가 있어요 (${done}/${rows.length}) · 다시 누르면 이어서`;
  else msg = done ? `${done}/${rows.length}단계 끝 · 누르면 이어서` : '준비됨';
  $('#run-msg').textContent = msg;
  document.querySelector('.runtxt').classList.toggle('idle', !rs.running && !done && !st.rows.some(r => r.state === 'fail'));
  $('#btn-make').classList.toggle('hidden', !!rs.running);
  $('#btn-stop').classList.toggle('hidden', !rs.running);
  $('#btn-make').disabled = !app.sectionNames().length;
  app.renderNotices(); app.refreshGuide();
}

// ---------- 고급: 단계별 실행·기록 ----------
let curLog = '';
function initRunDialog() {
  $('#run-until').innerHTML += app.project.stages.map(s => `<option value="${s}">${s} · ${STAGE_TXT[s] || ''}</option>`).join('');
  $('#run-all').onclick = () => startMake(null, $('#run-until').value || null);
  $('#run-log').onchange = e => { curLog = e.target.value; refreshLog(); };
}
async function refreshRunDialog(st, rs) {
  const secs = [...new Set(st.rows.map(r => r.section))];
  const cell = Object.fromEntries(st.rows.map(r => [`${r.section}|${r.stage}`, r]));
  $('#run-grid').innerHTML = `<tr><th>구간</th>${st.stages.map(s => `<th style="text-align:center" title="${STAGE_TXT[s] || ''}">${s}</th>`).join('')}<th></th></tr>` +
    secs.map(sec => `<tr><td>${sec === '*' ? '<span class="muted">전체</span>' : esc(sec)}</td>${st.stages.map(s => {
      const r = cell[`${sec}|${s}`];
      if (!r) return '<td class="cell"></td>';
      return `<td class="cell s-${r.state}" ${r.log ? `data-log="${esc(r.log)}" title="기록 보기"` : ''}>${STATE_TXT[r.state] || r.state}</td>`;
    }).join('')}<td>${sec === '*' ? '' : `<button data-run="${esc(sec)}" ${st.running ? 'disabled' : ''}>이 구간만</button>`}</td></tr>`).join('');
  $('#run-grid').querySelectorAll('[data-run]').forEach(b => b.onclick = () => startMake(b.dataset.run, $('#run-until').value || null));
  $('#run-grid').querySelectorAll('[data-log]').forEach(td => td.onclick = () => { curLog = td.dataset.log; refreshLog(); });
  $('#run-all').disabled = st.running;
  $('#run-state').textContent = rs.running ? `실행 중 (${rs.section || '전체'}${rs.until ? ` · ${rs.until}까지` : ''}, ${rs.started} 시작)`
    : rs.finished ? `마지막 실행: ${rs.ok ? '성공' : '실패'} · ${rs.finished}${rs.error ? ' · ' + rs.error : ''}` : '';
  let logs = [];
  try { logs = await api('/api/logs'); } catch { /* 없음 */ }
  const names = logs.map(l => l.name);
  if (!curLog || (!names.includes(curLog) && names.length)) curLog = names[0] || '';
  $('#run-log').innerHTML = names.length ? names.map(n => `<option ${n === curLog ? 'selected' : ''}>${esc(n)}</option>`).join('') : '<option value="">기록 없음</option>';
  if ($('#run-follow').checked) await refreshLog(rs);
}
async function refreshLog(rs) {
  const pre = $('#run-log-text');
  let lines = [];
  if (curLog) { try { lines = (await api(`/api/logs/${encodeURIComponent(curLog)}?n=300`)).lines; } catch (e) { lines = [e.message]; } }
  else if (rs?.lines?.length) lines = rs.lines;
  const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 4;
  pre.textContent = lines.join('\n') || '기록 없음';
  if (atEnd) pre.scrollTop = pre.scrollHeight;
}

function renderSummary() {
  const p = app.project, tool = v => v ? esc(v) : '<span class="muted">없음</span>';
  const rows = [
    ['폴더', esc(p.root)], ['GPU', esc(p.gpu_profile)], ['학습', `${esc(p.train.trainer)} · ${esc(p.train.preset)}`],
    ['정합', `${esc(p.register.matcher)} · ${esc(p.register.mapper)} · 공간 위치 제약 ${p.register.use_floorplan_prior ? '사용' : '안 씀'}`],
    ['추출', `최대 ${p.extract.max_frames > 0 ? p.extract.max_frames + '장' : '제한 없음'} · min_diff ${p.extract.min_diff} · sharp_ratio ${p.extract.sharp_ratio}`],
    ['COLMAP', tool(p.tools.colmap)], ['Brush', tool(p.tools.brush)], ['LichtFeld', tool(p.tools.lichtfeld)],
    ['구간', p.sections.filter(s => !s.placeholder).map(s => `${esc(s.name)} <span class="${s.video_exists ? 'muted' : 'warn'}">${esc(s.video)}${s.video_exists ? '' : ' (없음)'}</span>`).join('<br>') || '-'],
  ];
  $('#proj-summary').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
}

// ---------- 메뉴·단축키·끌어다 놓기 ----------
function act(a) {
  const E = app.editor;
  ({
    open: () => { $('#open-cur').textContent = app.project.root; $('#dlg-open').showModal(); },
    'import-plan': () => $('#file-plan').click(),
    'add-video': () => $('#file-video').click(),
    'add-video-path': () => $('#dlg-vpath').showModal(),
    save: async () => { await E.saveNow(); toast('저장했어요'); },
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
    if (!confirm('멈출까요? 지금 하던 단계는 다음에 처음부터, 끝난 단계는 그대로 남아요.')) return;
    try { await api('/api/run/cancel', { method: 'POST' }); toast('멈추는 중…'); pollStatus(); } catch (e) { toast(e.message, true); }
  };
  $('#btn-result').onclick = () => setView('result');
  $('#btn-add-video').onclick = () => $('#file-video').click();
  $('#file-plan').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) app.importer.importFile(f); };
  $('#file-video').onchange = e => { const fs = [...e.target.files]; e.target.value = ''; if (fs.length) addVideos(fs); };
  document.querySelectorAll('#viewseg button').forEach(b => b.onclick = () => setView(b.dataset.v));
  $('#ply-pick').onchange = e => loadPly(e.target.value);
  $('#notes-btn').onclick = () => $('#notes-list').classList.toggle('hidden');
  // 열기·새로
  const sw = async create => {
    const path = $('#open-path').value.trim(); if (!path) { toast('폴더 경로를 넣으세요', true); return; }
    if (E.hasUnsaved()) await E.saveNow();
    try { await api('/api/project/switch', { method: 'POST', body: { path, create } }); location.reload(); }
    catch (e) { toast(e.message, true); }
  };
  $('#open-new').onclick = () => sw(true);
  $('#open-go').onclick = () => sw(false);
  $('#vpath-go').onclick = async () => {
    try {
      const j = await api('/api/sections/add', { method: 'POST', body: { video: $('#vpath').value, name: $('#vpath-name').value.trim() || null } });
      $('#dlg-vpath').close(); toast(`구간 "${j.name}" 추가 (영상은 그 자리 그대로)`); await reloadProject(j.name); E.setTool('path');
    } catch (e) { toast(e.message, true); }
  };
  // 끌어다 놓기: 창 어디에 놓아도
  let dragN = 0;
  const hasFiles = e => [...(e.dataTransfer?.types || [])].includes('Files');
  window.addEventListener('dragenter', e => { if (!hasFiles(e)) return; e.preventDefault(); dragN++; $('#drop').classList.remove('hidden'); });
  window.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('dragleave', () => { if (--dragN <= 0) { dragN = 0; $('#drop').classList.add('hidden'); } });
  window.addEventListener('drop', e => { if (!hasFiles(e)) return; e.preventDefault(); dragN = 0; $('#drop').classList.add('hidden'); handleFiles([...e.dataTransfer.files]); });
  // 단축키 (포토샵처럼)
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
      if (!E.spaceDragged) { /* 짧게 누르면 재생/멈춤 */ app.timeline.togglePlay(); }
      E.spaceDragged = false;
    }
  });
  E.view.c.addEventListener('pointerdown', () => { if (E.space) E.spaceDragged = true; });
  window.addEventListener('beforeunload', e => { if (E.hasUnsaved()) { E.saveNow(); e.preventDefault(); e.returnValue = ''; } });
  window.addEventListener('resize', () => app.refreshGuide());
}

main();
