// Bottom timeline: scrub the selected section's video, checkpoints as dots on the time axis
import { $, esc, icon } from './util.js';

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
    track.setAttribute('aria-valuemin', '0'); track.setAttribute('aria-valuemax', String(Math.round(L * 10) / 10));
    track.setAttribute('aria-valuenow', String(Math.round(t * 10) / 10)); track.setAttribute('aria-valuetext', `${fmt(t)} of ${dur > 0 ? fmt(dur) : 'unknown length'}`);
    const pb = $('#tl-play'), paused = video.paused, want = paused ? 'play' : 'pause';
    if (pb.dataset.i !== want) { pb.innerHTML = icon(want); pb.dataset.i = want; pb.setAttribute('aria-label', paused ? 'Play' : 'Pause'); }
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
    const mv = ev => at(ev), up = () => { track.removeEventListener('pointermove', mv); track.removeEventListener('pointerup', up); track.removeEventListener('pointercancel', up); };
    track.addEventListener('pointermove', mv); track.addEventListener('pointerup', up); track.addEventListener('pointercancel', up);
  });
  $('#tl-play').onclick = () => togglePlay();
  $('#tl-mark').onclick = () => app.editor.setTool(app.editor.tool === 'mark' ? 'select' : 'mark');
  function togglePlay() {
    if (!(dur > 0)) { app.toast?.('This section has no playable video.'); return; }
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
    $('#video-msg').textContent = so?.images ? 'Photo folder: no video' : so?.import_model ? 'Imported registration: no video'
      : so?.video_exists ? 'This browser cannot play the video (often H.265). The timeline still works.' : 'Video file missing';
    setMarks();
  });

  // bigger preview: by the button, and automatically while placing checkpoints (you need to recognise the place)
  let bigByUser = null;
  const box = $('#tl-video'), growB = $('#tl-grow');
  function setBig(on) {
    box.classList.toggle('big', on);
    growB.innerHTML = icon(on ? 'shrink' : 'expand');
    growB.setAttribute('aria-label', on ? 'Make the video small' : 'Enlarge the video');
    growB.title = on ? 'Make the video small' : 'Enlarge the video';
  }
  growB.onclick = () => { bigByUser = !box.classList.contains('big'); setBig(bigByUser); };
  app.toolChanged = t => setBig(bigByUser ?? t === 'mark');
  setBig(false);
  $('#tl-play').innerHTML = icon('play'); $('#tl-play').dataset.i = 'play';

  function setRange(r) { range = r && r[0] != null ? [r[0], r[1] ?? r[0]] : null; paint(); }
  function load(name) {
    sec = name; dur = 0; fake = 0; range = null;
    $('#tl-sec').innerHTML = name ? `<span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${app.editor.secColor(name)}"></span>${esc(name)}` : '<span class="muted">No video selected</span>';
    $('#video-msg').textContent = name ? 'Loading video…' : 'No video';
    if (name) video.src = `/api/sections/${encodeURIComponent(name)}/video`;
    else { video.removeAttribute('src'); video.load(); }
    setMarks();
  }
  return { load, time, duration: () => dur, seek, setMarks, togglePlay, fmt, setRange };
}
