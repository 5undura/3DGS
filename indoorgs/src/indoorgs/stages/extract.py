"""1. 추출 (담당 A). 영상 -> frames/*.jpg + frames/done.json

저장소 1_extract/pick_best.py 를 함수로 옮김 (동작 같음):
선명하고(국소 중앙값의 sharp_ratio 배 이상) 마지막으로 남긴 프레임과 충분히 다른(min_diff) 프레임만 남김.
max_gap 초 동안 아무것도 안 남으면 그 구간에서 가장 선명한 프레임을 강제로 남김(빈틈 방지).
- 저장은 cv2.imencode + tofile (cv2.imwrite 는 Windows 한글 경로에서 조용히 실패)
- 파일명 f_<순번 5자리>_<원본 프레임 번호 6자리>.jpg, done.json 에 fps·total_frames·count·args
- done.json 은 맨 마지막에 씀. done.json 없이 frames/ 가 있으면 끊긴 실행 -> frames_failed_<시각> 으로 치우고 다시

최대 장수 (max_frames > 0, project.yaml extract.max_frames 기본 1100):
위 규칙으로 고른 프레임은 "후보". 1번째 읽기에서 후보와 프레임 간 차이(움직임)만 재고 저장 안 함 ->
후보가 max_frames 넘으면 thin_candidates 로 솎음 -> 2번째 읽기에서 고른 것만 저장 (안 고른 프레임은 파일로 안 생김).
솎기: 좌표 u = 시간 절반 + 누적 움직임 절반 -> u 를 같은 폭 칸으로 나눠 칸마다 가장 선명한 후보(강제 후보는 x0.85).
칸 수는 장수 <= max_frames 인 가장 큰 값 (이분 탐색). 회전 구간은 움직임이 커서 u 가 빨리 늘어 더 많이 남음.
그 뒤 빈틈 > gap_limit 초면 후보로 메우고, 넘친 만큼 빈틈이 안 커지는 곳(u 간격 가장 작은 곳)부터 뺌. 같은 입력 -> 같은 결과
"""
from __future__ import annotations

import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .. import schemas
from ..colmap.runner import move_aside
from .base import Stage, StageContext, StageResult


@dataclass
class PickArgs:
    min_diff: float = 6.0        # 마지막으로 남긴 프레임과 평균 밝기 차 (0-255)
    sharp_ratio: float = 0.75    # 국소(약 2초) 선명도 중앙값의 이 배 미만은 버림
    max_gap: float = 1.0         # 초. 이만큼 아무것도 안 남으면 가장 선명한 것 강제로
    min_gap: int = 3             # 프레임. 이보다 가깝게는 안 남김
    abs_floor_pct: float = 0.0   # 영상 전체 선명도의 이 백분위 미만은 버림 (0 = 끔, 영상을 두 번 읽음)
    sharp_res: int = 960         # 선명도 잴 때 긴 변 (0 = 원본)
    jpeg_quality: int = 95
    max_frames: int = 0          # 최대 장수 (0 = 제한 없음 = pick_best 그대로 한 번 읽기)
    thin_time_weight: float = 0.5  # 솎기 좌표에서 시간 몫 (나머지는 움직임). 1 = 시간만 고르게
    thin_gap_s: float = 0.0      # 솎은 뒤 허용 빈틈(초). 0 = 자동 max(1.5, 2.5 x 길이/max_frames)


FORCED_PENALTY = 0.85            # 솎을 때 강제(빈틈 메우기) 후보는 선명도 x 이것 -> 필요할 때만 남음


def thin_candidates(idx, sharp, forced, fps: float, budget: int, cum_motion=None,
                    time_weight: float = 0.5, gap_s: float = 0.0) -> tuple[list[int], dict]:
    """후보 프레임(원본 번호 idx, 선명도, 강제 여부)을 budget 장 이하로 솎음. (남길 원본 번호 오름차순, 기록 dict).
    cum_motion: 원본 프레임 번호별 누적 움직임 (프레임 간 썸네일 차이 합). None 이면 시간만."""
    import numpy as np
    idx = np.asarray(idx, dtype=np.int64)
    order = np.argsort(idx, kind="stable")
    idx = idx[order]
    sharp = np.asarray(sharp, dtype=float)[order]
    forced = np.asarray(forced, dtype=bool)[order]
    n = len(idx)
    info = {"method": "time_motion_bins", "budget": int(budget), "candidates": int(n),
            "forced_candidates": int(forced.sum()), "applied": False}
    if budget <= 0 or n <= budget:
        info.update(kept=int(n), forced_kept=int(forced.sum()))
        return idx.tolist(), info
    t = idx / float(fps)
    t0, t1 = float(t[0]), float(t[-1])
    T = max(t1 - t0, 1e-9)
    ut = (t - t0) / T
    um = ut
    if cum_motion is not None:
        c = np.asarray(cum_motion, dtype=float)[idx]
        if c[-1] - c[0] > 1e-9:
            um = (c - c[0]) / (c[-1] - c[0])
    w = float(min(max(time_weight, 0.0), 1.0))
    u = w * ut + (1 - w) * um
    score = sharp * np.where(forced, FORCED_PENALTY, 1.0)
    rank = np.empty(n, dtype=np.int64)
    rank[np.lexsort((idx, -score))] = np.arange(n)       # 0 = 가장 선명 (같으면 앞 프레임)

    def pick(nb: int) -> np.ndarray:
        b = np.minimum((u * nb).astype(np.int64), nb - 1)
        o = np.lexsort((rank, b))                         # 칸 순, 칸 안에서는 선명한 순
        first = np.ones(n, dtype=bool)
        first[1:] = b[o][1:] != b[o][:-1]
        return np.sort(o[first])

    lo, hi = int(budget), int(budget) * 64
    while lo < hi:                                        # 장수 <= budget 인 가장 큰 칸 수
        mid = (lo + hi + 1) // 2
        if len(pick(mid)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    ch = pick(lo).tolist()
    lim = gap_s if gap_s > 0 else max(1.5, 2.5 * T / budget)

    # 빈틈 메우기: 앞뒤 고른 것 사이(처음·끝은 첫·마지막 후보 시각까지)가 lim 초 넘으면 그 안의 후보 하나 (가운데 절반 우선, 가장 선명)
    filled = 0
    while True:
        bounds = [None] + ch + [None]
        add = None
        for k in range(len(bounds) - 1):
            a, b = bounds[k], bounds[k + 1]
            ta = t0 if a is None else t[a]
            tb = t1 if b is None else t[b]
            if tb - ta <= lim + 1e-9:
                continue
            lo_i = 0 if a is None else a + 1
            hi_i = n if b is None else b
            if lo_i >= hi_i:
                continue                                  # 후보 자체가 없는 빈틈
            inside = np.arange(lo_i, hi_i)
            g = tb - ta
            mid = inside[(t[inside] >= ta + g / 4) & (t[inside] <= tb - g / 4)]
            pool = mid if len(mid) else inside
            add = int(pool[np.argmin(rank[pool])])
            break
        if add is None:
            break
        ch = sorted(ch + [add])
        filled += 1

    # 넘치면 빼기: 빼도 빈틈이 lim 이하인 것 중 u 간격(앞뒤)이 가장 작은 것 (같으면 덜 선명한 것)
    removed = 0
    while len(ch) > budget:
        best, best_key = None, None
        for j in range(len(ch)):
            ta = t0 if j == 0 else t[ch[j - 1]]
            tb = t1 if j == len(ch) - 1 else t[ch[j + 1]]
            if tb - ta > lim + 1e-9:
                continue
            ua = 0.0 if j == 0 else u[ch[j - 1]]
            ub = 1.0 if j == len(ch) - 1 else u[ch[j + 1]]
            key = (ub - ua, -rank[ch[j]])
            if best_key is None or key < best_key:
                best, best_key = j, key
        if best is None:
            break
        ch.pop(best)
        removed += 1

    tt = [t0] + [float(t[i]) for i in ch] + [t1]
    info.update(applied=True, kept=len(ch), forced_kept=int(forced[ch].sum()), bins=int(lo),
                time_weight=w, gap_limit_s=round(float(lim), 3),
                max_gap_s=round(max(b - a for a, b in zip(tt, tt[1:])), 3),
                cand_max_gap_s=round(float(np.diff(t).max()) if n > 1 else 0.0, 3),
                filled=filled, removed=removed, over_budget=len(ch) > budget,
                motion=cum_motion is not None)
    return idx[ch].tolist(), info


def _sharpness(frame, sharp_res: int):
    """(라플라시안 분산, 960px 회색 이미지). pick_best.sharpness 와 같음."""
    import cv2
    h, w = frame.shape[:2]
    s = 960.0 / max(h, w)
    gray = cv2.cvtColor(cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    if sharp_res == 960:
        return cv2.Laplacian(gray, cv2.CV_64F).var(), gray
    if sharp_res <= 0 or sharp_res >= max(h, w):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        r = sharp_res / max(h, w)
        g = cv2.cvtColor(cv2.resize(frame, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(g, cv2.CV_64F).var(), gray


def _open(video: str):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없음: {video}")
    return cap


def _floor(video: str, pct: float, sharp_res: int) -> float:
    import numpy as np
    cap = _open(video)
    vals = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vals.append(_sharpness(frame, sharp_res)[0])
    cap.release()
    if not vals:
        raise RuntimeError(f"프레임 없음: {video}")
    return float(np.percentile(np.array(vals), pct))


def _scan(video: str, a: PickArgs, log: Callable[[str], None], on_keep) -> dict:
    """pick_best 규칙으로 영상을 한 번 읽음. 남길 때마다 on_keep(frame, 번호, 강제여부).
    돌려줌: fps, total(읽은 수), header(영상 정보 수), forced, motion(프레임 간 썸네일 차이, 번호별)."""
    import cv2
    import numpy as np
    cap = _open(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_gap = max(1, int(round(a.max_gap * fps)))
    hist: deque = deque(maxlen=max(1, int(2 * fps)))
    floor = _floor(video, a.abs_floor_pct, a.sharp_res) if a.abs_floor_pct > 0 else None

    last_thumb, last_keep, prev_thumb = None, -10 ** 9, None
    cand = None   # (선명도, 번호, 프레임, 썸네일): 마지막으로 남긴 뒤 가장 선명한 것
    idx = kept = forced = 0
    motion: list[float] = []
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        sharp, gray = _sharpness(frame, a.sharp_res)
        hist.append(sharp)
        thumb = cv2.resize(gray, (160, int(160 * gray.shape[0] / gray.shape[1])),
                           interpolation=cv2.INTER_AREA).astype(np.int16)
        motion.append(0.0 if prev_thumb is None else float(np.abs(thumb - prev_thumb).mean()))
        prev_thumb = thumb
        if cand is None or sharp > cand[0]:
            cand = (sharp, idx, frame, thumb)
        med = statistics.median(hist)
        sharp_ok = sharp >= a.sharp_ratio * med
        far_enough = idx - last_keep >= a.min_gap
        diff = 255.0 if last_thumb is None else float(np.abs(thumb - last_thumb).mean())
        above = floor is None or sharp >= floor
        if sharp_ok and far_enough and diff >= a.min_diff and above:
            on_keep(frame, idx, False, sharp)
            kept += 1
            last_thumb, last_keep, cand = thumb, idx, None
        elif idx - last_keep >= max_gap and cand is not None and (floor is None or cand[0] >= floor):
            on_keep(cand[2], cand[1], True, cand[0])
            kept += 1
            forced += 1
            last_thumb, last_keep, cand = cand[3], cand[1], None
        idx += 1
        if idx % 3000 == 0:
            log(f"  {idx}/{header} 프레임, {kept}장 (강제 {forced}), {idx / (time.time() - t0):.1f} f/s")
    cap.release()
    if idx == 0:
        raise RuntimeError(f"프레임을 하나도 못 읽음: {video}")
    return {"fps": fps, "total": idx, "header": header, "kept": kept, "forced": forced,
            "motion": motion, "seconds": time.time() - t0}


def _writer(out_dir: Path, a: PickArgs):
    import cv2
    state = {"n": 0}

    def save(frame, i):
        state["n"] += 1
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
        if not ok:
            raise RuntimeError(f"JPEG 인코딩 실패 (프레임 {i})")
        buf.tofile(str(out_dir / f"f_{state['n']:05d}_{i:06d}.jpg"))
    return save, state


def _save_selected(video: str, out_dir: Path, a: PickArgs, keep: list[int], log: Callable[[str], None]) -> int:
    """2번째 읽기: 원본 번호 keep 인 프레임만 저장 (나머지는 grab 만)."""
    want = set(keep)
    last = max(keep)
    save, st = _writer(out_dir, a)
    cap = _open(video)
    idx = 0
    t0 = time.time()
    while idx <= last:
        if idx in want:
            ok, frame = cap.read()
            if not ok:
                break
            save(frame, idx)
        elif not cap.grab():
            break
        idx += 1
        if idx % 3000 == 0:
            log(f"  저장 {idx}/{last + 1} 프레임, {st['n']}장, {idx / (time.time() - t0):.1f} f/s")
    cap.release()
    if st["n"] != len(want):
        raise RuntimeError(f"2번째 읽기에서 프레임이 모자람 ({st['n']}/{len(want)}장, {idx} 프레임에서 끝)")
    return st["n"]


def pick_frames(video: str, out_dir: Path, a: PickArgs,
                log: Callable[[str], None] = lambda m: None) -> dict:
    """영상에서 쓸 만한 프레임을 골라 out_dir 에 저장. done.json 에 들어갈 내용(dict)을 돌려줌.
    a.max_frames > 0 이면 두 번 읽음 (1번째: 후보·움직임만, 2번째: 솎아 고른 것만 저장)."""
    import numpy as np
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    if a.max_frames <= 0:
        save, _ = _writer(out_dir, a)
        r = _scan(video, a, log, lambda fr, i, f, s: save(fr, i))
        log(f"{video}: {r['fps']:.3f} fps, {r['total']} 프레임")
        log(f"끝: {r['kept']}장 (빈틈 메우려 강제 {r['forced']}), {time.time() - t_start:.0f}초")
        if r["kept"] > 3000:
            log("경고: 3000장 넘음 -> 정합이 느림. extract.max_frames 를 켤 것 (예: 1100)")
        elif r["kept"] < 800:
            log("참고: 800장 미만. 정합이 끊기면 extract.min_diff 를 줄일 것 (예: 4)")
        return {"version": schemas.VERSION, "video": str(video), "fps": r["fps"], "total_frames": r["total"],
                "count": r["kept"], "forced": r["forced"], "args": asdict(a)}

    cands: list[tuple[int, float, bool]] = []
    r = _scan(video, a, log, lambda fr, i, f, s: cands.append((i, float(s), bool(f))))
    fps = r["fps"]
    log(f"{video}: {fps:.3f} fps, {r['total']} 프레임. 후보 {len(cands)}장 (강제 {r['forced']}), 1번째 읽기 {r['seconds']:.0f}초")
    if not cands:
        return {"version": schemas.VERSION, "video": str(video), "fps": fps, "total_frames": r["total"],
                "count": 0, "forced": 0, "args": asdict(a)}
    cum = np.concatenate([[0.0], np.cumsum(r["motion"][1:])]) if r["motion"] else None
    keep, info = thin_candidates([c[0] for c in cands], [c[1] for c in cands], [c[2] for c in cands], fps,
                                 a.max_frames, cum, a.thin_time_weight, a.thin_gap_s)
    if info["applied"]:
        log(f"후보 {len(cands)}장이 최대 {a.max_frames}장보다 많아 {len(keep)}장으로 줄임 "
            f"(정합 시간 때문). 선명한 것 위주, 도는 곳은 더 촘촘히, 가장 긴 빈틈 {info['max_gap_s']:.1f}초"
            + (" (후보 자체 빈틈이 더 김)" if info["max_gap_s"] > info["gap_limit_s"] else ""))
        if info["over_budget"]:
            log(f"참고: 빈틈을 {info['gap_limit_s']:.1f}초 안으로 지키느라 최대 장수보다 {len(keep) - a.max_frames}장 많음")
    else:
        log(f"후보 {len(cands)}장 <= 최대 {a.max_frames}장, 모두 남김")
    n = _save_selected(video, out_dir, a, keep, log)
    forced_kept = info["forced_kept"]
    log(f"끝: {n}장 (빈틈 메우기 강제 {forced_kept}), {time.time() - t_start:.0f}초")
    if n < 800:
        log("참고: 800장 미만. 정합이 끊기면 extract.min_diff 를 줄일 것 (예: 4)")
    thin = dict(info)
    thin["read_seconds"] = round(r["seconds"], 1)
    return {"version": schemas.VERSION, "video": str(video), "fps": fps, "total_frames": r["total"],
            "count": n, "forced": forced_kept, "candidates": len(cands), "forced_candidates": r["forced"],
            "thin": thin, "args": asdict(a)}


class Extract(Stage):
    name = "extract"

    def applies(self, ctx: StageContext) -> bool:
        # 예전 정합 가져오기 구간 (sections[].import_model): 사진은 그 폴더 것을 씀 -> 영상에서 안 뽑음
        return not getattr(ctx.section, "import_model", None)

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.frames_done]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.frames]

    def is_done(self, ctx: StageContext) -> bool:
        done = super().is_done(ctx)
        if done and not ctx.rerun:     # 끝난 추출이 지금 max_frames 보다 많으면 알림만 (뒤 단계도 다시 돌아야 해서 자동으로는 안 다시 뽑음)
            try:
                d = schemas.read_json(ctx.paths.frames_done)
                mf = ctx.project.cfg.extract.max_frames
                if mf > 0 and int(d.get("count", 0)) > mf and int((d.get("args") or {}).get("max_frames", 0)) != mf:
                    ctx.log(f"참고: 이미 뽑은 프레임 {d['count']}장 > extract.max_frames {mf}. "
                            f"줄이려면 --rerun extract (이전 frames 는 frames_prev_<시각> 으로 보관)")
            except Exception:  # noqa: BLE001
                pass
        return done

    def run(self, ctx: StageContext) -> StageResult:
        video = ctx.section.video
        if not Path(video).exists():
            return StageResult(False, f"영상 없음: {video}")
        frames = ctx.paths.frames
        if frames.exists() and any(frames.iterdir()):
            old = move_aside(frames)
            ctx.log(f"끝나지 않은 frames -> {old.name} 로 옮기고 다시")
        e = ctx.project.cfg.extract
        args = PickArgs(min_diff=e.min_diff, sharp_ratio=e.sharp_ratio, max_frames=e.max_frames)
        try:
            done = pick_frames(video, frames, args, ctx.log)
        except Exception as ex:  # noqa: BLE001
            old = move_aside(frames)
            return StageResult(False, f"추출 실패: {ex} (중간 결과 {old.name if old else '-'})")
        if done["count"] == 0:
            old = move_aside(frames)
            return StageResult(False, f"남긴 프레임 0장 (중간 결과 {old.name if old else '-'})")
        schemas.write_json(ctx.paths.frames_done, done)
        return StageResult(True, f"{done['count']}장 / {done['total_frames']} 프레임 ({done['fps']:.3f} fps)",
                           [ctx.paths.frames_done])
