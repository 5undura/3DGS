// Project view: view/save frame extraction and post-training settings (project.yaml extract, walls, cleanup)
import { api, toast, $, esc } from './util.js';

const WALL_FLAGS = [
  ['enabled', 'Refit walls to the scan', 'Move the plan walls to where the scan finds them (walls.enabled, walls/planes.json)'],
  ['seed', 'Seed points on walls', 'Give training starting points on the fitted walls (walls.seed)'],
  ['snap', 'Flatten walls', 'Snap splats near a wall onto it after training (walls.snap, splat_walls.ply)'],
  ['repair', 'Fill see-through holes', 'Fill empty or see-through wall areas from the splats around them (walls.repair, splat_repaired.ply)'],
  ['texture', 'Colours from photos', 'Take hole-fill colours from the photos, or fill them in (walls.texture, walls/tex)'],
];
const STEP_TXT = { floaters: 'Remove floaters', huge: 'Remove huge splats', needles: 'Split thin splats', sh: 'Reduce colour shimmer' };

export function initSettings(app = {}) {
  const box = $('#post-settings');
  let cur = null;

  async function load() {
    try { cur = await api('/api/settings/post'); }
    catch (e) {
      cur = null;
      box.innerHTML = `<p class="warn small">Could not load the settings: ${esc(e.message)}</p><button id="ps-retry">Try again</button>`;
      $('#ps-retry').onclick = load;
      return;
    }
    render();
  }

  function render() {
    const w = cur.walls, c = cur.cleanup;
    const order = [...c.steps, ...cur.cleanup_steps.filter(s => !c.steps.includes(s))];
    const x = cur.extract;
    box.innerHTML = `
      <div class="card"><h4>Frames from the video</h4><p class="help">All sections. Changing these rebuilds from the start.</p>
        <label class="chk" title="Off keeps every usable frame; registration gets much slower. (extract.max_frames)"><input type="checkbox" id="px-cap" ${x.max_frames > 0 ? 'checked' : ''}> Limit frames per section</label>
        <div class="form" style="margin-top:6px">
          <label for="px-max" title="Thinned evenly by time and turning. At least 50.">Most frames</label>
          <input type="number" id="px-max" min="50" step="50" value="${esc(x.max_frames > 0 ? x.max_frames : 1100)}" ${x.max_frames > 0 ? '' : 'disabled'}>
          <label for="px-diff" title="Mean brightness change from the last kept frame, 0-255 (extract.min_diff)">Skip similar frames below</label>
          <input type="number" id="px-diff" min="0.5" max="40" step="0.5" value="${esc(x.min_diff)}">
          <label for="px-sharp" title="Drop frames blurrier than this share of the nearby (about 2 s) median sharpness (extract.sharp_ratio)">Blur cut-off</label>
          <input type="number" id="px-sharp" min="0.1" max="1.5" step="0.05" value="${esc(x.sharp_ratio)}">
        </div>
        <p class="help">More frames make registration much longer (1100 frames take 2–7 h). If registration breaks apart, lower Skip similar frames.</p></div>`;
    box.innerHTML += `
      <div class="card"><h4>Walls</h4><p class="help">With a floor plan the plan walls are refit; without one, walls are found in the scan itself.</p>
        ${WALL_FLAGS.map(([k, t, tip]) => `<label class="chk" title="${esc(tip)}"><input type="checkbox" data-w="${k}" ${w[k] ? 'checked' : ''}> ${t}</label>`).join('')}
        <div class="form" style="margin-top:8px">
          <label for="ps-band" title="Only splats this close to a wall are snapped (walls.band)">Snap distance (m)</label>
          <input type="number" id="ps-band" min="0" max="0.5" step="0.005" value="${esc(w.band)}">
          <label for="ps-color" title="Leave splats whose colour differs from the wall more than this, 0-1 (walls.color_tol)">Colour tolerance</label>
          <input type="number" id="ps-color" min="0" max="1" step="0.01" value="${esc(w.color_tol)}">
        </div></div>
      <div class="card"><h4>Cleanup after training</h4><p class="help">All sections.</p>
        <label title="cleanup.enabled, makes splat_clean.ply">Cleanup
          <select id="ps-clean">
            <option value="auto" ${c.enabled === 'auto' ? 'selected' : ''}>Auto (on for ${esc(c.auto_trainers.join(', '))})</option>
            <option value="true" ${c.enabled === true ? 'selected' : ''}>On</option>
            <option value="false" ${c.enabled === false ? 'selected' : ''}>Off</option>
          </select></label>
        <p class="help">With ${esc(c.trainer)} cleanup is ${c.effective ? 'on' : 'off'}. Auto leaves LichtFeld results alone (cleanup smears their walls).</p>
        <div style="margin-top:6px">${order.map(s => `<label class="chk"><input type="checkbox" data-step="${esc(s)}" ${c.steps.includes(s) ? 'checked' : ''}> ${esc(STEP_TXT[s] || s)}</label>`).join('')}</div>
        <p class="help">Split thin splats adds splats.</p></div>`;
    const t = cur.tools || {};
    box.insertAdjacentHTML('afterbegin', `
      <div class="card" id="pt-card"><h4>Programs</h4><p class="help">Full path to each program file. Run <code>indoorgs get-tools</code> to download them, or see docs/TOOLS_PIN.md.</p>
        <div class="form">
          ${[['colmap', 'COLMAP', 'COLMAP 4.x: COLMAP.bat on Windows, the colmap binary on Linux (tools.colmap)'],
             ['brush', 'Brush', 'brush_app.exe or brush (tools.brush). The default trainer'],
             ['lichtfeld', 'LichtFeld', 'LichtFeld-Studio (tools.lichtfeld). Only if you train with LichtFeld']].map(([k, n, tip]) =>
            `<label for="pt-${k}" title="${esc(tip)}">${n}</label><input type="text" id="pt-${k}" data-tool="${k}" spellcheck="false" placeholder="Not set" value="${esc(t[k] || '')}">`).join('')}
        </div></div>`);
    box.insertAdjacentHTML('afterbegin', `
      <div class="card" id="lb-card"><h4>Fast registration <span class="tag">experimental</span></h4><p class="help">LingBot-Map guesses the camera path first, then COLMAP refines it. Uses 2.0 (non-commercial licence, CC BY-NC 4.0) if installed, else 1.0 (Apache-2.0).</p>
        <label class="chk" title="register.mode: external"><input type="checkbox" id="lb-on" ${lb && lb.enabled ? 'checked' : ''}> Use fast registration</label>
        <p class="small muted" id="lb-state">${lbText()}</p>
        <button id="lb-probe" title="Runs LingBot's Python once to check torch, CUDA and flashinfer">Check that it runs</button>
        <p class="help">Cuts registration from hours to under an hour. Results made with 2.0 are for non-commercial use only. Applies from the next registration.</p></div>`);
    box.prepend($('#pt-card'));     // programs first: without them nothing builds
    $('#lb-on').onchange = e => toggleLingbot(e.target);
    $('#lb-probe').onclick = probeLingbot;
    $('#px-cap').onchange = e => { $('#px-max').disabled = !e.target.checked; };
    $('#ps-dirty').textContent = '';
    // the LingBot switch saves at once: it does not make the form "not saved"
    box.querySelectorAll('input, select').forEach(i => { if (i.id !== 'lb-on') i.oninput = () => { $('#ps-dirty').textContent = 'Not saved yet'; }; });
  }

  let lb = null;
  function lbText() {
    if (!lb) return 'Checking LingBot…';
    const mode = lb.enabled ? 'On' : 'Off';
    let av = lb.available ? `Ready: ${lb.summary}` : `Not set up on this PC (${lb.summary}). See "LingBot" in docs/USAGE_EN.md to set it up.`;
    if (lb.user_poses) av = `Using external poses: ${lb.user_poses}`;
    else if (lb.version) av += ` · LingBot-Map ${lb.version}.0, licence ${lb.license}` + (lb.fallback ? ` (${lb.fallback})` : '');
    return esc(`${mode} · ${av}`) + (lb.warnings.length ? `<br>${esc(lb.warnings.join(' / '))}` : '');
  }
  function showLb() { const e = $('#lb-state'); if (e) e.innerHTML = lbText(); const c = $('#lb-on'); if (c && lb) c.checked = lb.enabled; }
  async function loadLingbot() {
    try { lb = await api('/api/settings/lingbot'); } catch (e) { lb = null; const x = $('#lb-state'); if (x) x.textContent = `Could not check: ${e.message}`; return; }
    showLb();
  }
  async function probeLingbot() {
    const b = $('#lb-probe'); if (b) b.disabled = true;
    const x = $('#lb-state'); if (x) x.textContent = 'Checking torch and CUDA…';
    try { lb = await api('/api/settings/lingbot/probe', { method: 'POST' }); showLb(); }
    catch (e) { showLb(); toast(e.message, true); }
    finally { if (b) b.disabled = false; }
  }
  async function toggleLingbot(el) {
    try {
      lb = await api('/api/settings/lingbot', { method: 'PUT', body: { enabled: el.checked } });
      showLb();
      toast(lb.enabled ? (lb.available || lb.user_poses ? 'Fast registration on' : 'Fast registration on, but LingBot is not set up on this PC') : 'Fast registration off', lb.enabled && !lb.available && !lb.user_poses ? true : 'ok');
    } catch (e) { el.checked = !el.checked; toast(e.message, true); }
  }

  async function save() {
    if (!cur || !$('#ps-band')) { toast('The settings did not load, so there is nothing to save. Try again first.', true); load(); return; }
    const walls = {};
    box.querySelectorAll('[data-w]').forEach(i => walls[i.dataset.w] = i.checked);
    walls.band = parseFloat($('#ps-band').value);
    walls.color_tol = parseFloat($('#ps-color').value);
    if (!isFinite(walls.band) || !isFinite(walls.color_tol)) { toast('Snap distance and colour tolerance need numbers', true); return; }
    const steps = [...box.querySelectorAll('[data-step]')].filter(i => i.checked).map(i => i.dataset.step);
    const extract = { max_frames: $('#px-cap').checked ? parseInt($('#px-max').value, 10) : 0,
      min_diff: parseFloat($('#px-diff').value), sharp_ratio: parseFloat($('#px-sharp').value) };
    if (!Object.values(extract).every(isFinite) || (extract.max_frames > 0 && extract.max_frames < 50)) { toast('Check the frame values: Most frames must be 50 or more', true); return; }
    try {
      const tools = {};
      // only the paths the user changed (a bare name found on PATH stays as written in project.yaml)
      box.querySelectorAll('[data-tool]').forEach(i => { const v = i.value.trim() || null; if (v !== ((cur.tools || {})[i.dataset.tool] || null)) tools[i.dataset.tool] = v; });
      const before = JSON.stringify(cur.tools || {});
      cur = await api('/api/settings/post', { method: 'PUT', body: { walls, extract, ...(Object.keys(tools).length ? { tools } : {}), cleanup: { enabled: { auto: 'auto', true: true, false: false }[$('#ps-clean').value], steps } } });
      render(); toast('Settings saved. They apply from the next build.', 'ok');
      if (JSON.stringify(cur.tools || {}) !== before) app.projectChanged?.();
    } catch (e) { toast(e.message, true); }
  }

  $('#ps-reset').onclick = () => (cur ? render() : load());
  $('#ps-save').onclick = save;
  load();
  loadLingbot();
}
