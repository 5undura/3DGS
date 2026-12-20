// common: API calls, toasts, the in-app confirmation sheet, icons, theme colours
export const $ = s => document.querySelector(s);
export const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
// server messages start in lower case ("video not found: ..."): shown as sentences
export const sentence = s => { s = String(s ?? '').trim(); return s ? s[0].toUpperCase() + s.slice(1) : s; };

// the project this tab shows: writes carry it, so a tab left open after another tab switched projects is refused
let curRoot = '';
export function setRoot(r) { curRoot = r || ''; }
// the GUI token of this server launch, put into index.html by the server: writes carry it in a header as well as the
// cookie (a cookie also reaches other programs on 127.0.0.1, a header only comes from this page)
const token = document.querySelector('meta[name="indoorgs-token"]')?.content || '';
export function rootHeader() {
  const h = curRoot ? { 'X-IndoorGS-Root': encodeURIComponent(curRoot) } : {};
  if (token) h['X-IndoorGS-Token'] = token;
  return h;
}
// fetch() with the GUI's error texts: a network failure says the server is gone, an HTTP error carries the
// server's detail as a sentence (e.status set). Returns the Response when ok. Used by api() and by raw uploads.
export async function apiFetch(url, init = {}) {
  let res;
  try { res = await fetch(url, init); }
  catch { const e = new Error('The GUI server is not answering. Is the terminal window still open?'); e.status = 0; throw e; }
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try { const j = await res.json(); if (j?.detail != null) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch { /* no body */ }
    const e = new Error(sentence(msg)); e.status = res.status;
    // a save of a file that changed since this page read it (another tab, a hand edit): the page offers a reload
    e.conflict = res.headers.get('X-IndoorGS-Conflict') === '1'; e.rev = res.headers.get('X-IndoorGS-Rev');
    throw e;
  }
  return res;
}
export async function api(url, opt = {}) {
  const init = { method: opt.method || 'GET', headers: { ...(opt.method && opt.method !== 'GET' ? rootHeader() : {}), ...(opt.headers || {}) } };
  if (opt.body !== undefined) { init.body = JSON.stringify(opt.body); init.headers['Content-Type'] = 'application/json'; }
  const res = await apiFetch(url, init);
  opt.onHeaders?.(res.headers);           // e.g. the file revision (X-IndoorGS-Rev) of an editor file
  return res.headers.get('content-type')?.includes('json') ? res.json() : res.text();
}

// toast(msg, level): level true or 'err' = error, 'ok' = success, anything else = neutral info.
// A popover sits in the top layer, so it shows above an open modal dialog too.
let tid = 0;
export function toast(msg, level = 'info') {
  const t = $('#toast'); if (!t) return;
  const kind = level === true || level === 'err' ? 'err' : level === 'ok' ? 'ok' : 'info';
  t.textContent = sentence(msg);
  t.setAttribute('role', kind === 'err' ? 'alert' : 'status');
  t.className = `toast show ${kind}`;
  if (t.showPopover) { try { t.hidePopover(); } catch { /* not shown */ } try { t.showPopover(); } catch { /* unsupported */ } }
  clearTimeout(tid);
  tid = setTimeout(() => { t.classList.remove('show'); setTimeout(() => { if (!t.classList.contains('show')) try { t.hidePopover?.(); } catch { /* */ } }, 250); }, kind === 'err' ? 7000 : 2800);
}

// one confirmation sheet for the whole app (no browser confirm()). Resolves true on OK.
export function ask({ title, html = '', ok = 'OK', cancel = 'Cancel', danger = false }) {
  const d = $('#dlg-ask');
  d.querySelector('h2').textContent = title;
  d.querySelector('.ask-body').innerHTML = html;
  const okB = d.querySelector('[data-ok]'), noB = d.querySelector('[data-cancel]');
  okB.textContent = ok; okB.className = danger ? 'danger' : 'primary';
  noB.textContent = cancel;
  return new Promise(done => {
    let answer = false;
    okB.onclick = () => { answer = true; d.close(); };
    noB.onclick = () => d.close();
    d.onclose = () => done(answer);
    d.showModal(); (danger ? noB : okB).focus();      // a destructive OK is never one Enter press away
  });
}

// text input sheet (rename). Resolves the trimmed text, or null on cancel.
export function askText({ title, label, value = '', ok = 'Save', help = '', check = null }) {
  const id = 'ask-in';
  const p = ask({ title, ok, html: `<div class="form wide"><label for="${id}">${esc(label)}</label><input type="text" id="${id}" value="${esc(value)}"></div>
    ${help ? `<p class="help">${esc(help)}</p>` : ''}<p class="ferr" id="ask-err"></p>` });
  const inp = $('#' + id), d = $('#dlg-ask'), okB = d.querySelector('[data-ok]');
  inp.select();
  const validate = () => { const m = check ? check(inp.value.trim()) : ''; $('#ask-err').textContent = m || ''; okB.disabled = !!m; return !m; };
  inp.oninput = validate; validate();
  inp.onkeydown = e => { if (e.key === 'Enter' && validate()) { e.preventDefault(); okB.click(); } };
  return p.then(yes => { okB.disabled = false; return yes ? inp.value.trim() : null; });
}

// one SVG icon set (24 px grid, 1.8 stroke) for the whole chrome
const ICONS = {
  menu: '<path d="M4 7h16M4 12h16M4 17h16"/>',
  play: '<path d="M8 5.5v13l10.5-6.5z"/>',
  pause: '<path d="M8 5v14M16 5v14"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  more: '<circle cx="6" cy="12" r="1.2"/><circle cx="12" cy="12" r="1.2"/><circle cx="18" cy="12" r="1.2"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.6 9.3a2.5 2.5 0 014.8.9c0 1.8-2.4 2.2-2.4 3.8"/><path d="M12 17.2v.1"/>',
  folder: '<path d="M3.5 7.5a1.5 1.5 0 011.5-1.5h4l2 2h8a1.5 1.5 0 011.5 1.5v8A1.5 1.5 0 0119 19H5a1.5 1.5 0 01-1.5-1.5z"/>',
  copy: '<rect x="8.5" y="8.5" width="11" height="11" rx="1.5"/><path d="M15.5 8.5V6a1.5 1.5 0 00-1.5-1.5H6A1.5 1.5 0 004.5 6v8A1.5 1.5 0 006 15.5h2.5"/>',
  up: '<path d="M12 19V5M6 11l6-6 6 6"/>',
  expand: '<path d="M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7"/>',
  shrink: '<path d="M20 10h-6V4M4 14h6v6M14 10l7-7M10 14l-7 7"/>',
  build: '<path d="M7 4.5v15l12-7.5z"/>',
  stop: '<rect x="6.5" y="6.5" width="11" height="11" rx="1"/>',
  link: '<path d="M10 14a4 4 0 005.7 0l3-3a4 4 0 00-5.7-5.7l-1 1M14 10a4 4 0 00-5.7 0l-3 3a4 4 0 005.7 5.7l1-1"/>',
  film: '<rect x="3.5" y="5" width="17" height="14" rx="1.5"/><path d="M7.5 5v14M16.5 5v14M3.5 9.5h4M3.5 14.5h4M16.5 9.5h4M16.5 14.5h4"/>',
};
export const icon = (name, cls = 'i') => `<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ''}</svg>`;

export const fmtBytes = n => n == null ? '' : n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(2)} GB` : n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
export const fmtMinutes = m => m >= 90 ? `${(m / 60).toFixed(m >= 600 ? 0 : 1)} h` : `${Math.max(1, Math.round(m))} min`;

// theme colors: read CSS variables such as --cv-* from style.css once, shared by canvas, SVG and three.js
const THEME_VARS = {
  bg: 'cv-bg', grid: 'cv-grid', gridMajor: 'cv-grid-major', axisX: 'cv-axis-x', axisY: 'cv-axis-y',
  room: 'cv-room', roomDim: 'cv-room-dim', roomFill: 'cv-room-fill', roomFillDim: 'cv-room-fill-dim',
  label: 'cv-label', labelDim: 'cv-label-dim', sel: 'cv-sel', selFill: 'cv-sel-fill', handle: 'cv-handle',
  door: 'cv-door', route: 'cv-route', anchor: 'cv-anchor', anchorTxt: 'cv-anchor-txt', cursor: 'cv-cursor',
  draft: 'cv-draft', draftCorr: 'cv-draft-corr', draftLow: 'cv-draft-low', scale: 'cv-scale', bg3d: 'cv-3d-bg', wall3d: 'cv-3d-wall', floor3d: 'cv-3d-floor', edge3d: 'cv-3d-edge',
  text: 'txt', textHi: 'txt-hi', mute: 'mute', dim: 'dim', bad: 'bad', err: 'bad', ok: 'ok', warn: 'warn', acc: 'acc', line: 'line', panel: 'panel', panel2: 'panel2',
  texPhoto: 'tex-photo', texFill: 'tex-fill', texPaint: 'tex-paint',
};
const FALLBACK = { bg: '#17191c', text: '#d5d9de', sel: '#5ec4e8', door: '#e8a33d', route: '#5ec4e8' };
let themeCache = null;
export const T = new Proxy({}, {
  get(_, k) {
    if (!themeCache) {
      const cs = getComputedStyle(document.documentElement);
      themeCache = Object.fromEntries(Object.entries(THEME_VARS).map(([n, v]) => [n, cs.getPropertyValue('--' + v).trim()]));
    }
    return themeCache[k] || FALLBACK[k] || '#888';
  },
});
