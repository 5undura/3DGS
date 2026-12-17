// Bottom timeline: scrub the selected section's video, checkpoints as dots on the time axis
import { $, esc } from './util.js';

export function createTimeline(app) {
  const video = $('#video'), track = $('#tl-track');
  let sec = null, dur = 0, range = null;      // range: frame range to fix [t0, t1] (notice "Show Range")

  const fmt = t => { t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s.toFixed(1).padStart(4, '0')}`; };
  const len = () => (dur > 0 ? dur : Math.max(60, ...(app.editor?.sortedMarks() || []).map(m => m.t + 5)));
  function paint() {
    const t = time(), L = len();          // without a video, the time picked on the timeline
    $('#tl-head').style.left = `${Math.min(100, t / L * 100)}%`;
    $('#tl-fill').style.width = `${Math.min(100, t / L * 100)}%`;
    const rg = $('#tl-range');
    rg.classList.toggle('hidden', !range);
    if (range) { rg.style.left = `${Math.min(100, range[0] / L * 100)}%`; rg.style.width = `${Math.max(0.6, Math.min(100, (range[1] - range[0]) / L * 100))}%`; }
    $('#tl-time').textContent = `${fmt(t)} / ${dur > 0 ? fmt(dur) : '?'}`;
    $('#tl-play').textContent = video.paused ? '▶' : '❚❚';
  }
  function setMarks() {
    const E = app.editor; if (!E) return;
    const L = len(), ms = E.sortedMarks();
    $('#tl-marks').innerHTML = ms.map((m, k) => `<div class="tl-mk ${m.auto ? 'auto' : ''} ${E.sel?.type === 'mark' && E.sel.i === m.i ? 'sel' : ''}"
      data-i="${m.i}" style="left:${Math.min(100, m.t / L * 100)}%" title="${k + 1}. ${fmt(m.t)}${m.auto ? ' (auto)' : ''}">${k + 1}</div>`).join('');
    $('#tl-marks').querySelectorAll('.tl-mk').forEach(d => d.onpointerdown = e => {
      e.stopPropagation();
      const i = +d.dataset.i; E.sel = { type: 'mark', i }; seek(E.paths[E.sec].anchors[i].t); E.props(); E.afterChange();
    });
    paint();
  }
  function seek(t) {
    if (video.src && dur > 0) video.currentTime = Math.max(0, Math.min(dur, t));
    else { fake = t; }
    paint(); app.editor?.view.redraw();
  }
  // allow picking a time on the timeline even without a video (for setting marker times)
  let fake = 0;
  const time = () => (video.src && dur > 0 ? video.currentTime || 0 : fake);

  track.addEventListener('pointerdown', e => {
    track.setPointerCapture(e.pointerId);
    const at = ev => { const r = track.getBoundingClientRect(); seek(Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)) * len()); };
    at(e);
    const mv = ev => at(ev), up = () => { track.removeEventListener('pointermove', mv); track.removeEventListener('pointerup', up); };
    track.addEventListener('pointermove', mv); track.addEventListener('pointerup', up);
  });
  $('#tl-play').onclick = () => togglePlay();
  $('#tl-mark').onclick = () => app.editor.setTool(app.editor.tool === 'mark' ? 'select' : 'mark');
  function togglePlay() {
    if (!(dur > 0)) { app.toast?.('Cannot play video'); return; }
    video.paused ? video.play() : video.pause();
  }
  video.addEventListener('timeupdate', () => { paint(); app.editor?.view.redraw(); });
  video.addEventListener('seeked', () => { paint(); app.editor?.view.redraw(); });
  video.addEventListener('play', paint); video.addEventListener('pause', paint);
  video.addEventListener('loadedmetadata', () => { dur = video.duration || 0; $('#video-msg').textContent = ''; app.editor?.onDuration?.(); setMarks(); });
  video.addEventListener('error', () => {
    if (!sec) return;
    dur = 0;
    const so = app.project.sections.find(s => s.name === sec);
    $('#video-msg').textContent = so?.images ? 'Photo folder section (no video)' : so?.import_model ? 'Imported registration (no video)'
      : so?.video_exists ? 'Playback not supported (e.g. H.265). Timeline still works.' : 'Video file not found';
    setMarks();
  });

  function setRange(r) { range = r && r[0] != null ? [r[0], r[1] ?? r[0]] : null; paint(); }
  function load(name) {
    sec = name; dur = 0; fake = 0; range = null;
    $('#tl-sec').innerHTML = name ? `<span style="color:${app.editor.secColor(name)}">■</span> ${esc(name)}` : '<span class="muted">No video</span>';
    $('#video-msg').textContent = name ? 'Loading…' : '';
    if (name) video.src = `/api/sections/${encodeURIComponent(name)}/video`;
    else { video.removeAttribute('src'); video.load(); }
    setMarks();
  }
  return { load, time, duration: () => dur, seek, setMarks, togglePlay, fmt, setRange };
}
