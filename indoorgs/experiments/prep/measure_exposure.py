"""How much does exposure drift in a data folder? (CPU, no training, no files written.)

  python measure_exposure.py <data folder with images/ + sparse/0> [...]

Solves the same per-image gains as train.exposure (src/indoorgs/trainers/prep.py) and prints the spread in stops
(p5 / median / p95 / max-min) and the largest jump between neighbour frames. Spread under ~0.1 stop: exposure
correction will change little; 0.3+ stop: worth trying train.exposure / joint.exposure.
For a joint/link data folder (names <section>_...), also the median per section.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from indoorgs.colmap import model as cm
from indoorgs.trainers import prep


def measure(data: Path) -> dict:
    m = cm.read_model(data / "sparse" / "0")
    I, P, V, names = prep.sample_observations(m, data / "images")
    g = prep.solve_gains(I, P, V, len(names))
    st = np.log2(g.mean(1))
    out = {"images": len(names), "observations": len(I),
           "p5": float(np.percentile(st, 5)), "median": float(np.median(st)), "p95": float(np.percentile(st, 95)),
           "range": float(st.max() - st.min()), "max_jump": float(np.abs(np.diff(st)).max()) if len(st) > 1 else 0.0,
           "white_balance_spread": float(np.percentile(np.log2(g[:, 0] / g[:, 2]), 95)
                                         - np.percentile(np.log2(g[:, 0] / g[:, 2]), 5))}
    secs: dict[str, list] = {}
    for n, s in zip(names, st, strict=True):
        if "_f_" in n:
            secs.setdefault(n.split("_f_")[0], []).append(s)
    if len(secs) > 1:
        out["sections"] = {k: round(float(np.median(v)), 3) for k, v in sorted(secs.items())}
    return out


def main(argv) -> int:
    if not argv:
        print(__doc__)
        return 1
    for a in argv:
        r = measure(Path(a))
        print(f"{a}: {r['images']} images, {r['observations']:,} obs; stops p5 {r['p5']:+.2f} median {r['median']:+.2f} "
              f"p95 {r['p95']:+.2f}, range {r['range']:.2f}, largest neighbour jump {r['max_jump']:.2f}, "
              f"red/blue spread {r['white_balance_spread']:.2f}")
        for k, v in (r.get("sections") or {}).items():
            print(f"    {k}: {v:+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
