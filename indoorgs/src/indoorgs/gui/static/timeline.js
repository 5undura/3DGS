// 아래 시간 막대: 고른 구간의 영상 훑기, 체크포인트를 시간 위 점으로
import { $, esc } from './util.js';

export function createTimeline(app) {
  const video = $('#video'), track = $('#tl-track');
  let sec = null, dur = 0, range = null;      // range: 고칠 사진 구간 [t0, t1] (알림 "그 구간 보기")

  const fmt = t => { t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s.toFixed(1).padStart(4, '0')}`; };
  const len = () => (dur > 0 ? dur : Math.max(60, ...(app.editor?.sortedMarks() || []).map(m => m.t + 5)));
  function paint() {
    const t = time(), L = len();          // 영상이 없으면 시간 막대로 고른 시간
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
      data-i="${m.i}" style="left:${Math.min(100, m.t / L * 100)}%" title="${k + 1}. ${fmt(m.t)}${m.auto ? ' (자동)' : ''}">${k + 1}</div>`).join('');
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
  // 영상이 없을 때도 시간 막대로 시간을 고를 수 있게 (표시 시간 정하기)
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
    if (!(dur > 0)) { app.toast?.('영상을 재생할 수 없어요'); return; }
    video.paused ? video.play() : video.pause();
  }
  video.addEventListener('timeupdate', () => { paint(); app.editor?.view.redraw(); });
  video.addEventListener('seeked', () => { paint(); app.editor?.view.redraw(); });
  video.addEventListener('play', paint); video.addEventListener('pause', paint);
  video.addEventListener('loadedmetadata', () => { dur = video.duration || 0; $('#video-msg').textContent = ''; app.editor?.onDuration?.(); setMarks(); });
  video.addEventListener('error', () => {
    if (!sec) return;
    dur = 0;
    $('#video-msg').textContent = app.project.sections.find(s => s.name === sec)?.video_exists
      ? '화면에서는 못 틀어요 (H.265 등). 시간 막대는 쓸 수 있어요'
      : '영상 파일 없음';
    setMarks();
  });

  function setRange(r) { range = r && r[0] != null ? [r[0], r[1] ?? r[0]] : null; paint(); }
  function load(name) {
    sec = name; dur = 0; fake = 0; range = null;
    $('#tl-sec').innerHTML = name ? `<span style="color:${app.editor.secColor(name)}">■</span> ${esc(name)}` : '<span class="muted">영상 없음 — 오른쪽 "＋ 영상 추가"</span>';
    $('#video-msg').textContent = name ? '불러오는 중…' : '';
    if (name) video.src = `/api/sections/${encodeURIComponent(name)}/video`;
    else { video.removeAttribute('src'); video.load(); }
    setMarks();
  }
  return { load, time, duration: () => dur, seek, setMarks, togglePlay, fmt, setRange };
}
