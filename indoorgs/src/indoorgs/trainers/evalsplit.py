"""평가 사진 고정 (12-04 N5, docs/REVIEW_LINGBOT_FABLE.md 2-1 "PSNR 비교가 대부분 직접 비교 아님").

문제: Brush (--eval-split-every N) 와 LichtFeld (--eval --test-every N) 는 '등록된 사진을 이름순으로 늘어놓은 순번 i' 에서
i % N == 0 을 평가로 뺌 (소스 확인: Brush v0.3.0 crates/brush-dataset/src/formats/colmap.rs = images.bin 을 이름순 정렬 후
enumerate (파일이 없는 사진도 순번을 차지), LichtFeld v0.5.4.3 src/training/trainer.cpp = 사진 파일이 있는 카메라만 이름순 정렬 후
i % test_every). 등록 장수가 하나만 바뀌어도 그 뒤 평가 사진이 모두 밀려 실행끼리 PSNR 이 다른 사진으로 잰 값이 됨.
두 학습기 모두 평가 사진 목록을 받는 CLI 옵션은 없음 (LichtFeld CameraDataset 의 included_images 는 CLI 에서 안 씀).

해결: 평가 사진을 '원본 프레임 번호'로 고정 (train.eval_list) 하고, 학습기의 every-N 규칙이 정확히 그 사진들을 고르도록
데이터 폴더를 따로 만듦 (data_eval/): 사진 이름 앞에 순번 "s00000_" 을 붙여 이름순 = 원하는 순번이 되게 하고
평가 사진을 순번 0, N, 2N ... 에, 학습 사진을 나머지에 둠. 사진은 하드 링크 (안 되면 심볼릭 링크, 그것도 안 되면 복사).
자세·3D 점은 그대로 (images.bin 이름만 바뀜, points3D.bin 그대로 복사).
- 평가 사진이 칸보다 많으면 (뒤쪽 평가 칸이 모자람) 남은 평가 사진은 데이터에서 뺌 ("eval_dropped": 학습도 평가도 안 함).
- 학습 사진이 남으면 그 뒤 i % N == 0 칸에 학습 사진이 들어가 평가로 빠짐 ("eval_extra": 고정 목록 밖, PSNR 평균에서 뺌 - Brush.
  LichtFeld 는 metrics.csv 평균이라 못 뺌 -> n 기록). 둘 다 보통 몇 장.

train.eval_list:
  null (기본)  예전 그대로 (등록 순번 8장마다 = 실행끼리 평가 사진이 다를 수 있음)
  "auto"       프레임 순번(extract 파일 이름 f_<순번5>_<원본6>.jpg 의 순번 = frames 폴더 안 번호)이 eval_every 의 배수인 사진.
               같은 frames 폴더에서 나온 실행끼리는 등록 장수와 상관없이 같은 사진으로 평가 (등록 안 된 것만 빠짐).
               이름에 순번이 없으면 이름의 마지막 숫자 묶음.
  [이름, ...]  사진 이름 목록 (확장자 무관) 또는 "파일.txt" (한 줄에 이름 하나, # 주석)
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from ..colmap import model as cm

PREFIX_FMT = "s{:05d}_"
MARK = "split.json"
_F_RE = re.compile(r"^(?:[A-Za-z0-9]+_)?f_(\d+)_(\d+)$")   # 앞 접두어(같이 학습 c1_ 등)는 무시


def frame_index(name: str) -> int | None:
    """f_<순번>_<원본>.jpg -> 순번. 아니면 이름의 마지막 숫자 묶음. 숫자가 없으면 None."""
    stem = Path(name).stem
    m = _F_RE.match(stem)
    if m:
        return int(m.group(1))
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else None


def _stem(name: str) -> str:
    return Path(name).stem


def read_list(spec, base: Path | None = None) -> list[str]:
    if isinstance(spec, str):
        p = Path(spec)
        if not p.is_absolute() and base is not None:
            p = base / p
        lines = p.read_text(encoding="utf-8").splitlines()
        return [ln.split("#", 1)[0].strip() for ln in lines if ln.split("#", 1)[0].strip()]
    return [str(x) for x in spec]


def pick_eval(names: list[str], spec, every: int, base: Path | None = None) -> set[str]:
    """등록 사진 이름들 중 평가 사진 (원래 이름). spec = "auto" | 목록 | 파일 경로."""
    if spec == "auto":
        out = set()
        for n in names:
            i = frame_index(n)
            if i is not None and i % every == 0:
                out.add(n)
        return out
    want = {_stem(x) for x in read_list(spec, base)}
    return {n for n in names if _stem(n) in want}


def plan_slots(names: list[str], eval_names: set[str], every: int) -> tuple[list[tuple[str, str]], dict]:
    """(원래 이름, 새 이름) 순서 목록 + 기록. 새 이름순 순번 i 에서 i % every == 0 이 평가."""
    ev = sorted(n for n in names if n in eval_names)
    tr = sorted(n for n in names if n not in eval_names)
    order, extra, i = [], [], 0
    ie = it = 0
    while ie < len(ev) or it < len(tr):
        if i % every == 0:
            if ie < len(ev):
                order.append(ev[ie]); ie += 1
            elif it < len(tr):
                order.append(tr[it]); extra.append(tr[it]); it += 1
            else:
                break
        else:
            if it < len(tr):
                order.append(tr[it]); it += 1
            else:
                break                                  # 남은 평가 사진은 칸이 없음
        i += 1
    dropped = ev[ie:]
    pairs = [(n, PREFIX_FMT.format(k) + n) for k, n in enumerate(order)]
    stable = [n for k, n in enumerate(order) if k % every == 0 and n not in set(extra)]
    info = {"every": every, "n_images": len(order), "n_eval": sum(1 for k in range(len(order)) if k % every == 0),
            "eval_stable": stable, "eval_extra": extra, "eval_dropped": dropped}
    return pairs, info


def _link(src: Path, dst: Path) -> str:
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        pass
    try:
        os.symlink(src.resolve(), dst)
        return "symlink"
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)
        return "copy"


def build(data_dir: Path, out_dir: Path, spec, every: int, base: Path | None = None, log=lambda m: None) -> dict:
    """data_dir (images/ + sparse/0) -> out_dir (이름을 바꾼 사진 링크 + sparse/0). out_dir 에 우리 표시(split.json)가 있으면
    지우고 다시 만듦 (링크·사본뿐, 원본 사진은 안 건드림). 표시 없는 폴더가 있으면 멈춤. 돌려줌 split.json 내용."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if out_dir.exists():
        if not (out_dir / MARK).exists():
            raise FileExistsError(f"{out_dir} 가 있는데 평가 나누기 폴더가 아님 ({MARK} 없음) - 손으로 확인")
        shutil.rmtree(out_dir)
    m = cm.read_model(data_dir / "sparse" / "0")
    names = [im.name for im in m.images.values()]
    ev = pick_eval(names, spec, every, base)
    if not ev:
        raise ValueError(f"평가 사진이 하나도 안 골라짐 (train.eval_list = {spec!r})")
    pairs, info = plan_slots(names, ev, every)
    ren = dict(pairs)
    out_dir.mkdir(parents=True)
    (out_dir / "images").mkdir()
    src_img = data_dir / "images"
    how = set()
    for old, new in pairs:
        f = src_img / old
        if not f.exists():
            raise FileNotFoundError(f"사진 없음: {f}")
        (out_dir / "images" / new).parent.mkdir(parents=True, exist_ok=True)
        how.add(_link(f, out_dir / "images" / new))
    keep = {iid: im for iid, im in m.images.items() if im.name in ren}
    if len(keep) != len(m.images):          # 칸이 없어 뺀 평가 사진: 모델에서도 뺌
        m, _ = cm.remove_images(m, {im.name for im in m.images.values() if im.name not in ren})
    for im in m.images.values():
        im.name = ren[im.name]
    cm.write_model(m, out_dir / "sparse" / "0")
    for f in data_dir.iterdir():            # init.ply 같은 위쪽 파일 (images·sparse 빼고)
        if f.is_file():
            _link(f, out_dir / f.name)
    rec = {"version": 1, "source": str(data_dir), "spec": spec if isinstance(spec, str) else "list",
           "link": sorted(how), "rename": {new: old for old, new in pairs}, **info}
    (out_dir / MARK).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"평가 사진 고정 ({rec['spec']}): {len(info['eval_stable'])}장 + 목록 밖 {len(info['eval_extra'])}장, "
        f"칸이 없어 뺀 평가 사진 {len(info['eval_dropped'])}장, 사진 {'/'.join(sorted(how))} -> {out_dir.name}")
    return rec


def original_name(split: dict, new_stem: str) -> str | None:
    for new, old in split.get("rename", {}).items():
        if _stem(new) == new_stem:
            return old
    return None
