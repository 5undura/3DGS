"""단계 0: 한 PLY 를 한 표 줄로: held-out PSNR (구간별 + 문/길 덩어리별) + 문 7곳 door_floaters + NaN + 반투명 + 스플랫 수.

  python eval_all.py --name merge41 --ply <project>/merged/building.ply --data <project>/sfmjoint/eval_ref
결과: <project>/sfmjoint/eval/<name>/ (렌더, door 그림), 요약 json 은 repo sfmjoint/eval/<name>.json,
표 줄은 repo sfmjoint/eval_table.md 에 덧붙임.
렌더 = run_eval.ps1 방식 (Brush 머리말 사본을 init, 학습률 1e-12 1스텝, --eval-split-every 2 = build_eval_data 의 a 줄).
"""
from __future__ import annotations
import os as _os, sys as _sys
PROJ = _os.environ.get("INDOORGS_PROJECT") or _sys.exit("set INDOORGS_PROJECT to the final_v3 project folder")   # was a lab-PC path

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
BRUSH = "C:/tools/brush/brush_app.exe"
PROJECT = Path(PROJ)
WORK = PROJECT / "sfmjoint" / "eval"


def rehead(src: Path, dst: Path):
    import shutil
    with open(src, "rb") as f:
        h = b""
        while not h.endswith(b"end_header\n"):
            h += f.readline()
        lines = [l for l in h.split(b"\n") if l and not l.startswith(b"comment")]
        new = [lines[0], lines[1], b"comment Exported from Brush", b"comment Vertical axis: y", b"comment SH degree: 2"] + lines[2:]
        with open(dst, "wb") as g:
            g.write(b"\n".join(new) + b"\n")
            shutil.copyfileobj(f, g, 1 << 24)


def ply_stats(path: Path) -> dict:
    with open(path, "rb") as f:
        h = b""
        while not h.endswith(b"end_header\n"):
            h += f.readline()
        props = [l.split()[-1].decode() for l in h.split(b"\n") if l.startswith(b"property")]
        n = int([l for l in h.split(b"\n") if l.startswith(b"element vertex")][0].split()[2])
        d = np.fromfile(f, dtype=np.float32, count=n * len(props)).reshape(n, len(props))
    op = d[:, props.index("opacity")]
    fin = np.isfinite(op)
    o = 1 / (1 + np.exp(-np.clip(op[fin], -60, 60)))
    return {"splats": n, "nan_rows": int(np.isnan(d).any(1).sum()), "inf_rows": int(np.isinf(d).any(1).sum()),
            "translucent_pct": round(100 * float((o < 0.5).mean()), 1)}


def psnr(ev: Path, gt: Path, chunks: list, split: dict) -> dict:
    import cv2
    kind = {}
    for c in chunks:              # 이름 -> door/path
        names = split[c["section"]]
        i0, i1 = names.index(c["first"]), names.index(c["last"])
        for nm in names[i0:i1 + 1]:
            kind[(c["section"], nm)] = c["kind"]
    acc = {}
    for p in sorted(ev.glob("*.png")):
        sec, rest = p.stem.split("__", 1)
        orig = rest.split("_", 1)[1] + ".jpg"
        g = gt / (p.stem + ".jpg")
        if not g.exists():
            continue
        r = cv2.imread(str(p)).astype(np.float32) / 255
        t = cv2.resize(cv2.imread(str(g)), (r.shape[1], r.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        v = 10 * np.log10(1 / max(float(((r - t) ** 2).mean()), 1e-10))
        for key in (sec, "kind_" + kind.get((sec, orig), "?"), "all"):
            acc.setdefault(key, []).append(v)
    return {k: [round(float(np.mean(v)), 2), len(v)] for k, v in acc.items()}


def doors(name: str, ply: Path, layout: Path) -> dict:
    m = WORK / name / "merged_view"
    (m / "parts").mkdir(parents=True, exist_ok=True)
    part = m / "parts" / "building.ply"
    if not part.exists():
        os.link(ply, part)
    lay = m / "layout.json"
    if not lay.exists():
        lay.write_text(layout.read_text(encoding="utf-8"), encoding="utf-8")
    # door_floaters 는 parts/<구간>.ply 이름으로만 카메라를 읽음 -> 구간마다 점 1개(멀리, 투명) 빈 파트
    NL = chr(10)
    hdr = ("ply" + NL + "format binary_little_endian 1.0" + NL + "element vertex 1" + NL +
           "".join(f"property float {k}{NL}" for k in ("x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2")) +
           "end_header" + NL).encode()
    for sec in json.loads(layout.read_text(encoding="utf-8"))["sections"]:
        q = m / "parts" / f"{sec}.ply"
        if not q.exists():
            q.write_bytes(hdr + np.array([1e4, 1e4, 1e4, -20, -10, -10, -10], np.float32).tobytes())
    out = WORK / name / "doors"
    subprocess.run([sys.executable, str(REPO / "experiments/merge_diag/door_floaters.py"), "--merged", str(m),
                    "--bounds", str(PROJECT / "merge_bounds.json"),
                    "--log", str(REPO / "experiments/final_v3/merge34/merge34.log"),
                    "--project", str(PROJECT), "--out", str(out)], check=True, capture_output=True)
    S = json.loads((out / "door_floaters.json").read_text(encoding="utf-8"))
    tot = {"fog": 0, "solid": 0, "isolated": 0, "on_camera_path": 0, "big": 0}
    per = {}
    for d in S:
        dn = d["door"]
        c = {k: 0 for k in tot}
        for s in d["sections"].values():
            for side in s.values():
                for k in tot:
                    c[k] += side[k]
        per[dn] = c
        for k in tot:
            tot[k] += c[k]
    return {"total": tot, "per_door": per}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ply", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path, help="build_eval_data 결과")
    ap.add_argument("--layout", type=Path, default=PROJECT / "merged/layout.json", help="door_floaters 카메라 길용")
    ap.add_argument("--note", default="")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--split", type=Path, default=REPO / "experiments/final_v3/sfmjoint/eval_split.json")
    ap.add_argument("--work-root", type=Path, default=WORK, help="렌더 폴더 (4차: <v4 work>/eval)")
    ap.add_argument("--out-dir", type=Path, default=REPO / "experiments/final_v3/sfmjoint", help="eval/<name>.json, eval_table.md 위치")
    ap.add_argument("--no-doors", action="store_true", help="door_floaters 안 함 (5차 문 상자 전용)")
    a = ap.parse_args()
    E = a.work_root / a.name
    (E / "data").mkdir(parents=True, exist_ok=True)
    split_path = a.split
    SP = json.loads(split_path.read_text(encoding="utf-8"))
    rec = {"name": a.name, "ply": str(a.ply), "data": str(a.data), "note": a.note}
    rec.update(ply_stats(a.ply))
    if not a.skip_render:
        init = E / "data" / "init.ply"
        rehead(a.ply, init)
        for sub in ("images", "sparse"):
            if not (E / "data" / sub).exists():
                subprocess.run(["cmd", "/c", "mklink", "/J", str(E / "data" / sub), str(a.data / sub)],
                               check=True, capture_output=True)
        cmd = [BRUSH, str(E / "data"), "--sh-degree", "2", "--max-resolution", "1920", "--total-steps", "30001",
               "--start-iter", "30000", "--lr-mean", "1e-12", "--lr-mean-end", "1e-12", "--lr-scale", "1e-12",
               "--lr-scale-end", "1e-12", "--lr-rotation", "1e-12", "--lr-opac", "1e-12", "--lr-coeffs-dc", "1e-12",
               "--growth-stop-iter", "0", "--refine-every", "99999", "--eval-split-every", "2", "--eval-every", "1",
               "--eval-save-to-disk", "--export-every", "99999", "--export-path", str(E / "out")]
        with open(E / "brush.log", "wb") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        init.unlink(missing_ok=True)
        (E / "out" / "export_30001.ply").unlink(missing_ok=True)
        rec["psnr"] = psnr(E / "out" / "eval_30001", a.data / "images", SP["chunks"], SP["sections"])
    jd = a.out_dir / "eval"
    jd.mkdir(parents=True, exist_ok=True)
    if a.skip_render and (jd / f"{a.name}.json").exists():       # 렌더 다시 안 하고 이전 PSNR 재사용
        rec["psnr"] = json.loads((jd / f"{a.name}.json").read_text(encoding="utf-8")).get("psnr", {})
    rec["doors"] = {"total": {"fog": 0, "solid": 0, "isolated": 0, "on_camera_path": 0, "big": 0}, "skipped": True} if a.no_doors         else doors(a.name, a.ply, a.layout)
    (jd / f"{a.name}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    P = rec.get("psnr", {})
    g = lambda k: P.get(k, ["-"])[0]
    t = rec["doors"]["total"]
    row = (f"| {a.name} | {g('all')} | {g('kind_door')} | {g('kind_path')} | {g('corridor12')} | {g('room3')} | "
           f"{g('room4')} | {g('room5')} | {g('room6')} | {t['fog']:,} / {t['isolated']:,} / {t['on_camera_path']:,} | "
           f"{rec['nan_rows']:,} / {rec['inf_rows']:,} | {rec['translucent_pct']}% | {rec['splats']:,} | {a.note} |")
    tab = a.out_dir / "eval_table.md"
    if not tab.exists():
        tab.write_text("| run | held-out 전체 | 문 덩어리 | 길 덩어리 | 복도 | r3 | r4 | r5 | r6 | 문 7곳 안개/외톨이/카메라길 | NaN/inf 줄 | 반투명 | 스플랫 | 메모 |\n"
                       "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
    with open(tab, "a", encoding="utf-8") as f:
        f.write(row + "\n")
    print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
