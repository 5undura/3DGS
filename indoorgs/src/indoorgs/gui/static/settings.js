// Project view: view/save frame extraction and post-training settings (project.yaml extract, walls, cleanup)
import { api, toast, $, esc } from './util.js';

const WALL_FLAGS = [
  ['enabled', 'Refit Planes', 'Refit floor plan planes to registered points (walls/planes.json)'],
  ['seed', 'Seed Points', 'Seed points on fitted planes for training (data_seed)'],
  ['snap', 'Wall Snap', 'Snap and flatten splats near walls after training (splat_walls.ply)'],
  ['repair', 'Plane Repair', 'Fill see-through or empty areas from surrounding splats (splat_repaired.ply)'],
  ['texture', 'Face Texture Colors', 'Take fill colors from projected photos / PatchMatch textures (walls/tex)'],
];
const STEP_TXT = { floaters: 'Floaters', huge: 'Huge Splats', needles: 'Needle Split', sh: 'SH Damping' };

export function initSettings() {
  const box = $('#post-settings');
  let cur = null;

  async function load() {
    try { cur = await api('/api/settings/post'); }
    catch (e) { box.innerHTML = `<p class="warn small">Failed to load settings: ${esc(e.message)}</p>`; return; }
    render();
  }

  function render() {
    const w = cur.walls, c = cur.cleanup;
    const order = [...c.steps, ...cur.cleanup_steps.filter(s => !c.steps.includes(s))];
    const x = cur.extract;
    box.innerHTML = `
      <div class="card"><h4>Frame Extraction <span class="muted small">all sections · re-runs from extraction</span></h4>
        <label class="chk" title="Off keeps all qualifying frames; registration gets much slower."><input type="checkbox" id="px-cap" ${x.max_frames > 0 ? 'checked' : ''}> Limit Frames per Section</label>
        <div class="form" style="margin-top:6px">
          <label title="Thinned evenly by time and rotation. Min 50.">Max Frames</label>
          <input type="number" id="px-max" min="50" step="50" value="${x.max_frames > 0 ? x.max_frames : 1100}" ${x.max_frames > 0 ? '' : 'disabled'}>
          <label title="Mean brightness difference from the last kept frame (0-255).">Min Scene Difference</label>
          <input type="number" id="px-diff" min="0.5" max="40" step="0.5" value="${x.min_diff}">
          <label title="Drop frames below this ratio of the local (~2 s) median sharpness.">Sharpness Ratio</label>
          <input type="number" id="px-sharp" min="0.1" max="1.5" step="0.05" value="${x.sharp_ratio}">
        </div>
        <p class="small muted">More frames mean much longer registration (1100 frames ≈ 2-7 h). Lower Min Scene Difference if registration breaks.</p></div>`;
    box.innerHTML += `
      <div class="card"><h4>Wall Flattening <span class="muted small">plan-frame sections only</span></h4>
        ${WALL_FLAGS.map(([k, t, tip]) => `<label class="chk" title="${esc(tip)}"><input type="checkbox" data-w="${k}" ${w[k] ? 'checked' : ''}> ${t}</label>`).join('')}
        <div class="form" style="margin-top:8px">
          <label title="Only splats within this distance of a plane are snapped.">Snap Distance (m)</label>
          <input type="number" id="ps-band" min="0" max="0.5" step="0.005" value="${w.band}">
          <label title="Skip splats whose max channel difference from the wall color exceeds this (0..1).">Color Tolerance</label>
          <input type="number" id="ps-color" min="0" max="1" step="0.01" value="${w.color_tol}">
        </div></div>
      <div class="card"><h4>Post-Training Cleanup <span class="muted small">all sections</span></h4>
        <label>Cleanup (splat_clean.ply)
          <select id="ps-clean">
            <option value="auto" ${c.enabled === 'auto' ? 'selected' : ''}>Auto (on for ${esc(c.auto_trainers.join(', '))})</option>
            <option value="true" ${c.enabled === true ? 'selected' : ''}>On</option>
            <option value="false" ${c.enabled === false ? 'selected' : ''}>Off</option>
          </select></label>
        <p class="small muted">Trainer ${esc(c.trainer)}: cleanup ${c.effective ? 'on' : 'off'}. Auto skips LichtFeld (cleanup smears walls).</p>
        <div style="margin-top:6px">${order.map(s => `<label class="chk"><input type="checkbox" data-step="${s}" ${c.steps.includes(s) ? 'checked' : ''}> ${STEP_TXT[s] || s}</label>`).join('')}</div>
        <p class="small muted">Needle Split increases splat count.</p></div>`;
    box.insertAdjacentHTML('afterbegin', `
      <div class="card" id="lb-card"><h4>Fast Registration <span class="muted small">LingBot-Map 2.0 · non-commercial (CC BY-NC 4.0) · experimental</span></h4>
        <label class="chk" title="register.mode: external. LingBot initial poses, refined by COLMAP."><input type="checkbox" id="lb-on" ${lb && lb.enabled ? 'checked' : ''}> Fast Registration (LingBot, non-commercial)</label>
        <p class="small muted" id="lb-state">${lbText()}</p>
        <button id="lb-probe" title="Runs tools.lingbot_python once to check torch, CUDA and flashinfer">Check torch/CUDA</button>
        <p class="small muted">Cuts registration from hours to under 1 h. Results (PLY) are non-commercial only. Applies to the next registration.</p></div>`);
    $('#lb-on').onchange = e => toggleLingbot(e.target);
    $('#lb-probe').onclick = probeLingbot;
    $('#px-cap').onchange = e => { $('#px-max').disabled = !e.target.checked; };
    $('#ps-dirty').textContent = '';
    box.querySelectorAll('input, select').forEach(i => i.oninput = () => { $('#ps-dirty').textContent = 'Unsaved'; });
  }

  let lb = null;
  function lbText() {
    if (!lb) return 'Checking LingBot…';
    const mode = lb.enabled ? 'On (register.mode external)' : `Off (register.mode ${lb.mode})`;
    let av = lb.available ? `Available: ${lb.summary}` : `LingBot unavailable: ${lb.summary} (project.yaml tools.lingbot_*, indoorgs check)`;
    if (lb.user_poses) av = `Using external poses: ${lb.user_poses}`;
    return esc(`${mode} · ${av}`) + (lb.warnings.length ? `<br>${esc(lb.warnings.join(' / '))}` : '');
  }
  function showLb() { const e = $('#lb-state'); if (e) e.innerHTML = lbText(); const c = $('#lb-on'); if (c && lb) c.checked = lb.enabled; }
  async function loadLingbot() {
    try { lb = await api('/api/settings/lingbot'); } catch (e) { lb = null; const x = $('#lb-state'); if (x) x.textContent = `Check failed: ${e.message}`; return; }
    showLb();
  }
  async function probeLingbot() {
    const b = $('#lb-probe'); if (b) b.disabled = true;
    const x = $('#lb-state'); if (x) x.textContent = 'Checking torch/CUDA…';
    try { lb = await api('/api/settings/lingbot/probe', { method: 'POST' }); showLb(); }
    catch (e) { showLb(); toast(e.message, true); }
    finally { if (b) b.disabled = false; }
  }
  async function toggleLingbot(el) {
    try {
      lb = await api('/api/settings/lingbot', { method: 'PUT', body: { enabled: el.checked } });
      showLb();
      toast(lb.enabled ? (lb.available || lb.user_poses ? 'Fast registration on' : 'Fast registration on, but LingBot is unavailable') : 'Fast registration off', lb.enabled && !lb.available && !lb.user_poses);
    } catch (e) { el.checked = !el.checked; toast(e.message, true); }
  }

  async function save() {
    const walls = {};
    box.querySelectorAll('[data-w]').forEach(i => walls[i.dataset.w] = i.checked);
    walls.band = parseFloat($('#ps-band').value);
    walls.color_tol = parseFloat($('#ps-color').value);
    if (!isFinite(walls.band) || !isFinite(walls.color_tol)) { toast('Invalid number', true); return; }
    const steps = [...box.querySelectorAll('[data-step]')].filter(i => i.checked).map(i => i.dataset.step);
    const extract = { max_frames: $('#px-cap').checked ? parseInt($('#px-max').value, 10) : 0,
      min_diff: parseFloat($('#px-diff').value), sharp_ratio: parseFloat($('#px-sharp').value) };
    if (!Object.values(extract).every(isFinite) || (extract.max_frames > 0 && extract.max_frames < 50)) { toast('Invalid extraction values (Max Frames must be 50+)', true); return; }
    try {
      cur = await api('/api/settings/post', { method: 'PUT', body: { walls, extract, cleanup: { enabled: { auto: 'auto', true: true, false: false }[$('#ps-clean').value], steps } } });
      render(); toast('Settings saved');
    } catch (e) { toast(e.message, true); }
  }

  $('#ps-reset').onclick = () => cur && render();
  $('#ps-save').onclick = save;
  load();
  loadLingbot();
}
