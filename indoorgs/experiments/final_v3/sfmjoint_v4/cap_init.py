"""Brush 0.3.0 은 스플랫이 65535*256 = 16,776,960 을 넘으면 wgpu dispatch 한도로 죽음 (4차 시작점 16.4M -> 성장 중 16.9M 에서 panic).
시작점을 불투명도 낮은 것부터 지워 N 개 (기본 13,000,000 = 5차 joint10b 시작점 크기) 로 줄임. 원본은 init_full.ply 로 이름만 바꿔 둠.
  python cap_init.py <data> [N]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from indoorgs import plyio
d = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 13_000_000
full = d / "init_full.ply"
if not full.exists():
    (d / "init.ply").rename(full)
p = plyio.read(full)
keep = np.sort(np.argsort(-p.data["opacity"])[:N])
q = plyio.GaussianPly(p.data[keep], p.comments)
plyio.write(d / "init.ply", q)
rep = {"from": int(p.n), "to": int(q.n), "opacity_cut_logit": float(np.sort(p.data["opacity"])[::-1][N - 1])}
(d / "cap_init.json").write_text(json.dumps(rep, indent=1)); print(rep)
