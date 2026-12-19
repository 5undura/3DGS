"""헛양성 대조군: 실제 모델(+변형)에서 period_repair.plan 조건(find_paired_jumps 통과 + 20장+ 블록)이 켜지는지.
  python fp_controls.py <모델 폴더>...   (images.bin 만 읽음)
변형: orig, skip(가운데 15% 뺌), drop30(무작위 30% 뺌), thin3(3장에 1장), twice(같은 길 두 번), twice_rev(되돌아옴),
      shuffle(프레임 번호 섞음), parallel3/parallel_p(끝에서 옆으로 3 m / 주기 길이만큼 옮긴 평행 복도로 이어 되돌아옴)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from indoorgs.colmap import model as cm
from indoorgs.stages.diagnose import SHIFT_WARN_BLOCK, find_paired_jumps, frame_no


def fires(names, C):
    pj = find_paired_jumps(names, C)
    on = not pj["reject"] and any(b["n"] >= SHIFT_WARN_BLOCK and b["state"] for b in pj["blocks"])
    return on, pj


def nm(i):
    return f"f_{i:05d}_{i:06d}.jpg"


def variants(names, C, rng):
    fr = np.array([frame_no(n) for n in names]); o = np.argsort(fr); names = [names[i] for i in o]; C = C[o]; fr = fr[o]
    n = len(names); yield "orig", names, C
    a, b = int(n * .425), int(n * .575)
    k = np.r_[0:a, b:n]; yield "skip", [names[i] for i in k], C[k]
    k = np.sort(rng.choice(n, int(n * .7), replace=False)); yield "drop30", [names[i] for i in k], C[k]
    k = np.arange(0, n, 3); yield "thin3", [names[i] for i in k], C[k]
    step = int(np.median(np.diff(fr))) or 1
    last = fr[-1]
    jit = lambda X: X + rng.normal(0, .02, X.shape)
    yield "twice", names + [nm(last + step * (i + 1)) for i in range(n)], np.r_[C, jit(C)]
    yield "twice_rev", names + [nm(last + step * (i + 1)) for i in range(n)], np.r_[C, jit(C[::-1])]
    p = rng.permutation(fr); yield "shuffle", [nm(int(x)) for x in p], C
    d = C[-1] - C[0]; d[2] = 0; d /= np.linalg.norm(d) + 1e-12
    side = np.array([-d[1], d[0], 0.0])
    med = np.median(np.linalg.norm(np.diff(C, axis=0), axis=1))
    for tag, off in (("parallel3", 3.0), ("parallel_p", 4.5)):
        m = max(int(off / max(med, 1e-6)), 2)
        cross = C[-1] + np.outer(np.linspace(0, 1, m + 2)[1:-1], side * off)
        back = jit(C[::-1] + side * off)
        extra = np.r_[cross, back]
        yield tag, names + [nm(last + step * (i + 1)) for i in range(len(extra))], np.r_[C, extra]


rng = np.random.default_rng(0)
bad = 0
for f in sys.argv[1:]:
    ims = list(cm.read_images(Path(f)).values())
    names = [im.name for im in ims]
    if sum(frame_no(x) is not None for x in names) < 10:
        print(f"{f}: no frame numbers, skip"); continue
    keep = [i for i, x in enumerate(names) if frame_no(x) is not None]
    names = [names[i] for i in keep]; C = np.array([ims[i].center for i in keep])
    row = []
    for tag, nn, CC in variants(names, C, rng):
        on, pj = fires(nn, CC)
        bad += on and tag != "orig"
        row.append(f"{tag}:{'ON' if on else '-'}({pj['jumps']},{(pj['reject'] or 'ok')[:18]})")
    print(f"{f} n={len(names)}\n   " + "  ".join(row), flush=True)
print("variants firing:", bad)
