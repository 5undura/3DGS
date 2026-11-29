"""끝난 e2e 작업 폴더를 복사해 "1차까지 같고 후보 짝부터 다른" 실행을 만듦 (SPEED.md 5절, 후보 방식 비교용).

  python fork_candidates.py <원본 작업> <새 작업> [seq_overlap=20]

- 복사: project.yaml, floorplan/, sections/v4/{frames(심볼릭 링크 그대로), path.json, colmap/}, logs 는 안 복사
- 새 db.db 에서 이름 순 앞뒤 seq_overlap 장 밖의 짝(= 후보 짝 단계가 넣은 것)을 matches·two_view_geometries 에서 지움
  -> 특징·앞뒤 짝·1차(pass1) 결과는 원본과 같고, 후보 짝만 다시 찾게 됨
- candidates.done·verify.done·mapper.done·register.json 은 안 복사 (db_verified.db·sparse 등은 register 가 끝나지 않은 결과로 보고 옆으로 치움)
그다음 run_e2e.py <장면> <새 작업> ... --register '{"candidates": "strata"}' 로 이어서 돌림 (특징·1차는 건너뜀).
"""
from __future__ import annotations

import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

MAX_ID = 2147483647
SKIP = {"candidates.done", "verify.done", "mapper.done", "register.json", "candidates.json", "db_verified.db",
        "db_global.db", "strata_pairs.txt"}


def main(src: Path, dst: Path, seq_overlap: int = 20) -> None:
    if dst.exists():
        raise SystemExit(f"이미 있음: {dst}")
    dst.mkdir(parents=True)
    shutil.copy2(src / "project.yaml", dst / "project.yaml")
    shutil.copytree(src / "floorplan", dst / "floorplan")
    s_sec, d_sec = src / "sections" / "v4", dst / "sections" / "v4"
    d_sec.mkdir(parents=True)
    shutil.copytree(s_sec / "frames", d_sec / "frames", symlinks=True)
    shutil.copy2(s_sec / "path.json", d_sec / "path.json")
    (d_sec / "colmap").mkdir()
    for f in (s_sec / "colmap").iterdir():
        if f.name in SKIP or f.name.startswith(("sparse", "data")) and f.name != "sparse_pass1":
            continue
        if f.is_dir():
            shutil.copytree(f, d_sec / "colmap" / f.name)
        else:
            shutil.copy2(f, d_sec / "colmap" / f.name)
    db = d_sec / "colmap" / "db.db"
    with closing(sqlite3.connect(str(db))) as c, c:
        names = dict(c.execute("SELECT image_id, name FROM images"))
        rank = {iid: k for k, (iid, _) in enumerate(sorted(names.items(), key=lambda t: t[1]))}
        drop = []
        for (pid,) in c.execute("SELECT pair_id FROM matches"):
            a, b = divmod(int(pid), MAX_ID)
            if abs(rank[a] - rank[b]) > seq_overlap:
                drop.append((pid,))
        c.executemany("DELETE FROM matches WHERE pair_id=?", drop)
        c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", drop)
        left = c.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0]
    print(f"후보 짝 {len(drop)}개 지움, 남은 짝 {left}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 20)
