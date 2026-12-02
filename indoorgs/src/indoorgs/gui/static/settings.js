// 프로젝트 화면: 사진 뽑기·학습 후 처리 설정 (project.yaml extract·walls·cleanup) 보기·저장
import { api, toast, $, esc } from './util.js';

const WALL_FLAGS = [
  ['enabled', '면 다시 맞추기', '정합 점으로 도면 면 위치를 다시 맞춤 (walls/planes.json)'],
  ['seed', '초기 점 심기', '맞춘 면 위에 초기 점 -> data_seed 로 학습'],
  ['snap', '벽에 붙이기', '학습 후 벽 근처 스플랫을 면에 붙이고 납작하게 (splat_walls.ply)'],
  ['repair', '면 메우기', '비치거나 빈 칸을 둘레 스플랫 복사로 메움 (splat_repaired.ply)'],
  ['texture', '면 텍스처 색', '메울 색을 사진 투영·PatchMatch 텍스처에서 (walls/tex)'],
];
const STEP_TXT = { floaters: '부유물', huge: '아주 큰 것', needles: '바늘 쪼개기', sh: 'SH 튐 줄이기' };

export function initSettings() {
  const box = $('#post-settings');
  let cur = null;

  async function load() {
    try { cur = await api('/api/settings/post'); }
    catch (e) { box.innerHTML = `<p class="warn small">설정 못 읽음: ${esc(e.message)}</p>`; return; }
    render();
  }

  function render() {
    const w = cur.walls, c = cur.cleanup;
    const order = [...c.steps, ...cur.cleanup_steps.filter(s => !c.steps.includes(s))];
    const x = cur.extract;
    box.innerHTML = `
      <div class="card"><h4>사진 뽑기 <span class="muted small">모든 구간 · 바꾸면 사진 뽑기부터 다시</span></h4>
        <label class="chk" title="끄면 기준을 넘는 사진을 모두 남김 (많으면 위치 맞추기가 아주 느려짐)"><input type="checkbox" id="px-cap" ${x.max_frames > 0 ? 'checked' : ''}> 구간당 최대 장수 제한</label>
        <div class="form" style="margin-top:6px">
          <label title="넘으면 시간·회전을 보고 고르게 솎음. 50 이상">최대 장수</label>
          <input type="number" id="px-max" min="50" step="50" value="${x.max_frames > 0 ? x.max_frames : 1100}" ${x.max_frames > 0 ? '' : 'disabled'}>
          <label title="마지막으로 남긴 사진과 평균 밝기 차 (0-255). 낮추면 사진이 늘어남">장면 차이 기준</label>
          <input type="number" id="px-diff" min="0.5" max="40" step="0.5" value="${x.min_diff}">
          <label title="주변 약 2초 선명도 중앙값의 이 배 미만은 흐려서 버림. 높이면 더 엄격">선명도 기준</label>
          <input type="number" id="px-sharp" min="0.1" max="1.5" step="0.05" value="${x.sharp_ratio}">
        </div>
        <p class="small muted">사진이 많을수록 위치 맞추기 시간이 크게 늘어요 (1100장 ≈ 2~7시간). 위치 맞추기가 끊기면 장면 차이 기준을 낮추세요.</p></div>`;
    box.innerHTML += `
      <div class="card"><h4>벽 평탄화 <span class="muted small">도면 좌표 구간만</span></h4>
        ${WALL_FLAGS.map(([k, t, tip]) => `<label class="chk" title="${esc(tip)}"><input type="checkbox" data-w="${k}" ${w[k] ? 'checked' : ''}> ${t}</label>`).join('')}
        <div class="form" style="margin-top:8px">
          <label title="면에서 이 거리 안의 스플랫만 붙임 (액자 등 보호)">붙일 거리 (m)</label>
          <input type="number" id="ps-band" min="0" max="0.5" step="0.005" value="${w.band}">
          <label title="그 자리 벽 색과 채널 최대 차이가 이보다 크면 안 붙임 (0..1)">색 차이 허용</label>
          <input type="number" id="ps-color" min="0" max="1" step="0.01" value="${w.color_tol}">
        </div></div>
      <div class="card"><h4>학습 후 정리 <span class="muted small">모든 구간</span></h4>
        <label>정리 (splat_clean.ply)
          <select id="ps-clean">
            <option value="auto" ${c.enabled === 'auto' ? 'selected' : ''}>자동 (${esc(c.auto_trainers.join(', '))} 만 켬)</option>
            <option value="true" ${c.enabled === true ? 'selected' : ''}>켬</option>
            <option value="false" ${c.enabled === false ? 'selected' : ''}>끔</option>
          </select></label>
        <p class="small muted">지금 학습기 ${esc(c.trainer)}: 정리 ${c.effective ? '함' : '안 함'}. LichtFeld 결과는 정리하면 벽이 번져 자동이면 끔.</p>
        <div style="margin-top:6px">${order.map(s => `<label class="chk"><input type="checkbox" data-step="${s}" ${c.steps.includes(s) ? 'checked' : ''}> ${STEP_TXT[s] || s}</label>`).join('')}</div>
        <p class="small muted">바늘 쪼개기는 스플랫 수를 늘림 (기록만).</p></div>`;
    $('#px-cap').onchange = e => { $('#px-max').disabled = !e.target.checked; };
    $('#ps-dirty').textContent = '';
    box.querySelectorAll('input, select').forEach(i => i.oninput = () => { $('#ps-dirty').textContent = '저장 안 됨'; });
  }

  async function save() {
    const walls = {};
    box.querySelectorAll('[data-w]').forEach(i => walls[i.dataset.w] = i.checked);
    walls.band = parseFloat($('#ps-band').value);
    walls.color_tol = parseFloat($('#ps-color').value);
    if (!isFinite(walls.band) || !isFinite(walls.color_tol)) { toast('숫자를 확인하세요', true); return; }
    const steps = [...box.querySelectorAll('[data-step]')].filter(i => i.checked).map(i => i.dataset.step);
    const extract = { max_frames: $('#px-cap').checked ? parseInt($('#px-max').value, 10) : 0,
      min_diff: parseFloat($('#px-diff').value), sharp_ratio: parseFloat($('#px-sharp').value) };
    if (!Object.values(extract).every(isFinite) || (extract.max_frames > 0 && extract.max_frames < 50)) { toast('사진 뽑기 숫자를 확인하세요 (최대 장수는 50 이상)', true); return; }
    try {
      cur = await api('/api/settings/post', { method: 'PUT', body: { walls, extract, cleanup: { enabled: { auto: 'auto', true: true, false: false }[$('#ps-clean').value], steps } } });
      render(); toast('설정 저장함 (다음 실행부터)');
    } catch (e) { toast(e.message, true); }
  }

  $('#ps-reset').onclick = () => cur && render();
  $('#ps-save').onclick = save;
  load();
}
