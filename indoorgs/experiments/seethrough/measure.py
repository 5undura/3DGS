"""이미 있는 PLY 의 '벽·바닥 비침' 을 학습 시점과 새 시점으로 재기 (CPU, GPU·학습기 필요 없음).

  python measure.py <ply> <planes.json> <COLMAP 모델 폴더(sparse/0 또는 그 위)> [--out 폴더] [--crops 4]
  합친 PLY (merged/building.ply 등 건물 좌표) 면: --layout merged/layout.json --section <구간 이름>
    (그 구간 4x4 를 면·카메라에 곱해 PLY 좌표로 옮김. 이음부·수평 보정이 그 뒤에 곱해졌으면 몇 cm 어긋날 수 있음 ->
     '면 근처 스플랫' 비율 경고를 볼 것)

재는 것 (indoorgs.walls.repair, 파이프라인 stats.json wall_seethrough 와 같은 식)
- 학습 시점 비침 % (wall_seethrough): 학습 카메라가 보는 맞춘 면 칸 중 덮임 < 0.5. 12-04 까지 보고서의 '벽 비침'.
- 새 시점 비침 % (novel_seethrough): 학습 카메라를 옆 ±0.5 m·위아래 ±0.3 m·좌우 ±30도·아래로(-35~+15도) 돌린 시점에서
  본 면 칸으로 쏜 광선 덮임 < 0.5 비율 (괄호 = < 0.9). 면 종류별 (벽 / 바닥 / 천장).
  덮임 = 면 앞 6 cm ~ 뒤 50 cm 가우시안 불투명도 합 (1 - Π(1 - α)).
- 그림 (--crops N): 새 시점 비침이 큰 N 개 시점. 열 = 그 시점의 원래 학습 카메라 | 새 시점 | 새 시점 '면 층만'
  (면 앞 6 cm ~ 뒤 50 cm 스플랫만, 그 밖은 지움). 분홍 = 뒤가 비침 (덮임 1 미만만큼 섞임).
- --vr (12-04 N1, indoorgs/walls/vrview.py): VR 시점 비침. 동선 둘레 1 m 격자의 눈높이 1.6·1.2 m 에서 벽 정면·바닥 수직 아래·
  비스듬히·천장·수평 8방향을 보고, 면 ±5 cm (--band) 안 불투명도만 '막힘(면 위)' 으로 셈. 면 뒤 5~50 cm 가 가려 주는 것은
  '뒤쪽 안개가 가림' (바닥은 '바닥 아래 거울상이 가림') 으로 따로. 덮임 < 0.5 / < 0.9 비율, 면 종류별·최악 면.
  같은 광선을 예전 구간(앞 6 cm ~ 뒤 50 cm)으로 잰 값과 학습 카메라 흔든 시점(새 지표)도 같이 적음 (예전 vs 새 비교).
  그림 (--vr-crops N): VR 시점 중 비침이 큰 N 개. 열 = 전체 | 면 위만 (면 ±band 스플랫만). 분홍 = 뒤가 비침.
결과: <out>/<ply 이름>_seethrough.json (+ _crops.png, _vr_crops.png). 원본 파일은 읽기만 함.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from indoorgs import plyio  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402
from indoorgs.walls import planes as wp, repair, vrview  # noqa: E402

TRUSTED = ("fit", "infer", "fit_scaled")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_planes(path: Path, all_planes: bool = False):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    planes = [wp.plane_from_json(q) for q in d["planes"]]
    fit = {f["id"]: f for f in d.get("fit", [])}
    if all_planes or not fit:
        return planes, "모든 면" if all_planes else "모든 면 (fit 정보 없음)"
    use = [p for p in planes if (fit.get(p.id) or {}).get("source") in TRUSTED]
    return use, f"맞춘 면 {len(use)}/{len(planes)} (source {'/'.join(TRUSTED)})"


def layout_matrix(path: Path, section: str) -> np.ndarray:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    tab = d.get("sections", d)
    e = tab[section] if isinstance(tab, dict) else next(s for s in tab if s.get("name") == section)
    M = e.get("matrix_4x4", e.get("matrix"))
    if M is None:
        raise KeyError(f"{section}: matrix_4x4 없음")
    return np.asarray(M, float)


def transform(planes, C, Rs, M):
    from indoorgs.walls.plan_align import apply_to_plane
    A = M[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    Rm = A / s
    planes = [apply_to_plane(M, p) for p in planes]
    C = C @ A.T + M[:3, 3]
    Rs = np.einsum("nij,kj->nik", Rs, Rm)          # cam_from_world' = R Rmᵀ
    return planes, C, Rs


def near_plane_fraction(ply, planes, behind=0.5, front=0.06) -> float:
    P = ply.xyz
    near = np.zeros(len(P), bool)
    for p in planes:
        sd = p.signed_dist(P)
        m = (sd > -behind) & (sd < front)
        if m.any():
            idx = np.flatnonzero(m)
            near[idx[p.contains_uv(p.uv(P[idx]), 0.1)]] = True
    return float(near.mean()) if len(P) else 0.0


def plane_layer_mask(ply, planes, behind=0.5, front=0.06):
    P = ply.xyz
    keep = np.zeros(len(P), bool)
    for p in planes:
        sd = p.signed_dist(P)
        m = (sd > -behind) & (sd < front)
        if m.any():
            idx = np.flatnonzero(m)
            keep[idx[p.contains_uv(p.uv(P[idx]), 0.1)]] = True
    return keep


def crops(ply, planes, views, C, Rs, nv: dict, out_png: Path, n: int, res: int, hfov: float):
    import cv2
    import splat_render as sr
    pv = nv.get("per_view") or {}
    rays = np.asarray(pv.get("rays", []), float)
    bad = np.asarray(pv.get("bad", []), float)
    if not len(rays):
        return []
    score = np.where(rays >= 20, bad / np.maximum(rays, 1), -1)
    pick = [int(k) for k in np.argsort(-score)[:n] if score[k] > 0]
    if not pick:
        pick = [int(k) for k in np.argsort(-rays)[:n]]
    H = int(round(res * 0.625))
    layer = plane_layer_mask(ply, planes)
    rows = []
    for k in pick:
        b = int(views["base"][k])
        v_tr = sr.view_from_colmap(Rs[b], C[b])
        v_nv = {key: views[key][k] for key in ("pos", "fwd", "right", "up")}
        tiles = []
        for v, keep, label in ((v_tr, None, "train view"), (v_nv, None, "novel view"),
                               (v_nv, layer, "novel: plane layer only")):
            img, _ = sr.render(ply, v, res, H, hfov, keep=keep)
            t = (img[..., ::-1] * 255).round().astype(np.uint8).copy()
            cv2.putText(t, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        r = np.concatenate(tiles, 1)
        cv2.putText(r, f"view {k} (cam {b}): {100 * score[k]:.0f}% rays see-through", (4, H - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(r)
        log(f"그림: 새 시점 {k} (학습 카메라 {b}) 비치는 광선 {100 * max(score[k], 0):.0f}%")
    cv2.imwrite(str(out_png), np.concatenate(rows, 0))
    return pick


def vr_crops(ply, planes, V, vr: dict, out_png: Path, n: int, res: int, band: float):
    """VR 시점 중 면 위 덮임 < 0.9 광선 비율이 큰 n 개 (눈 자리가 겹치지 않게). 행 = 시점, 열 = 전체 | 면 위만."""
    import cv2
    import splat_render as sr
    pv = vr.get("per_view") or {}
    rays = np.asarray(pv.get("rays", []), float)
    hi = max(k for k in pv if k.startswith("bad_"))
    bad = np.asarray(pv.get(hi, []), float)
    if not len(rays):
        return []
    score = np.where(rays >= 20, bad / np.maximum(rays, 1), -1)
    pick, used = [], set()
    for k in np.argsort(-score):
        if score[k] < 0 or len(pick) >= n:
            break
        key = (int(V["point"][k]), str(V["kind"][k]))
        if key in used:
            continue
        used.add(key)
        pick.append(int(k))
    H = res
    layer = vrview.band_mask(ply, planes, band)
    rows = []
    for k in pick:
        v = {key: V[key][k] for key in ("pos", "fwd", "right", "up")}
        tiles = []
        for keep, label in ((None, "VR view"), (layer, f"plane +-{band * 100:.0f}cm only")):
            img, _ = sr.render(ply, v, res, H, vrview.VR_HFOV, keep=keep)
            t = (img[..., ::-1] * 255).round().astype(np.uint8).copy()
            cv2.putText(t, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        r = np.concatenate(tiles, 1)
        cv2.putText(r, f"view {k} {V['kind'][k]} eye {V['eye_h'][k]:.1f}m: {100 * score[k]:.0f}% rays cover<0.9",
                    (4, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(r)
        log(f"VR 그림: 시점 {k} ({V['kind'][k]}, 눈 {V['eye_h'][k]:.1f} m) 덮임<0.9 광선 {100 * score[k]:.0f}%")
    if rows:
        cv2.imwrite(str(out_png), np.concatenate(rows, 0))
    return pick


def summary_lines(name, old, nv) -> list[str]:
    f = lambda v: "-" if v is None else f"{v:.1f}%"  # noqa: E731
    lines = [f"[{name}]",
             f"  학습 시점 비침 (덮임<{old['min_cover']:g}): 벽 {f(old['walls_pct'])}, 전체 {f(old['all_pct'])}",
             f"  새 시점 비침  (덮임<{nv['min_cover']:g}): 벽 {f(nv['walls_pct'])}, 바닥 {f(nv['floor_pct'])}, "
             f"천장 {f(nv['ceiling_pct'])}, 전체 {f(nv['all_pct'])}",
             f"  새 시점 비침  (덮임<{nv['strict_cover']:g}): 벽 {f(nv['walls_pct_strict'])}, 바닥 {f(nv['floor_pct_strict'])}, "
             f"천장 {f(nv['ceiling_pct_strict'])}, 전체 {f(nv['all_pct_strict'])}",
             "  면별 (본 넓이 m² | 학습 시점 % | 새 시점 % | 새 시점 <0.9 %):"]
    for pid, fn in nv["faces"].items():
        fo = old["faces"].get(pid, {})
        lines.append(f"    {pid:24s} {fn['kind']:7s} {fn['seen_m2']:8.1f} | {f(fo.get('pct')):>7s} | {f(fn['pct']):>7s} | "
                     f"{f(fn['pct_strict']):>7s}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("planes", help="walls/planes.json")
    ap.add_argument("model", help="COLMAP 모델 폴더 (data_clean, data_clean/sparse/0 ...)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: PLY 옆 seethrough/)")
    ap.add_argument("--layout", default=None, help="합친 PLY 면 merged/layout.json")
    ap.add_argument("--section", default=None, help="--layout 의 구간 이름")
    ap.add_argument("--all-planes", action="store_true", help="맞추지 못한 도면 면까지 (기본: 맞춘 면만)")
    ap.add_argument("--crops", type=int, default=4, help="그림 시점 수 (0 = 그림 없음)")
    ap.add_argument("--res", type=int, default=320, help="그림 가로 픽셀")
    ap.add_argument("--cell", type=float, default=0.2, help="새 시점 판정 칸 (m)")
    ap.add_argument("--max-cells", type=int, default=600, help="면마다 잴 칸 수 (무작위)")
    ap.add_argument("--min-cover", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--support", type=int, default=0,
                    help="N > 0: 새 시점·VR 비침은 SfM 점(track 있는 것)이 면 ±--support-band 안에 N 개 이상인 칸만 셈 (허공 칸 제외, P13-2; 학습 시점 비침은 그대로). 0 = 모든 칸")
    ap.add_argument("--support-band", type=float, default=0.06, help="--support 의 면 두께 반쪽 (m, 측정 좌표 단위)")
    ap.add_argument("--vr", action="store_true", help="VR 시점 비침도 잼 (눈높이 격자, 면 ±band)")
    ap.add_argument("--band", type=float, default=vrview.VR_BAND, help="VR: '면 위' 두께 반쪽 (m)")
    ap.add_argument("--vr-grid", type=float, default=vrview.VR_GRID, help="VR: 눈 자리 격자 간격 (m)")
    ap.add_argument("--vr-points", type=int, default=vrview.VR_MAX_POINTS, help="VR: 눈 자리 최대 수 (CPU 시간)")
    ap.add_argument("--vr-heights", default=",".join(f"{h:g}" for h in vrview.EYE_HEIGHTS), help="VR: 눈높이 (m, 쉼표)")
    ap.add_argument("--vr-crops", type=int, default=4, help="VR 그림 시점 수 (0 = 없음)")
    ap.add_argument("--vr-res", type=int, default=240, help="VR 그림 한 변 픽셀 (90x90도)")
    a = ap.parse_args(argv)

    ply_path = Path(a.ply)
    out = Path(a.out) if a.out else ply_path.parent / "seethrough"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ply = plyio.read(ply_path)
    planes, why = load_planes(Path(a.planes), a.all_planes)
    mdir, _ = cm.find_model(Path(a.model))
    m = cm.read_model(mdir)
    ims = list(m.images.values())
    C = np.array([im.center for im in ims])
    Rs = np.array([im.R for im in ims])
    S = np.array([pt.xyz for pt in m.points.values() if len(pt.track) > 0], float).reshape(-1, 3)   # no wall seeds
    log(f"PLY {ply.n:,}개, {why}, 사진 {len(ims)} ({mdir})")
    fr = json.loads(Path(a.planes).read_text(encoding="utf-8")).get("frame")
    if fr and not a.layout:      # walls.detect planes: measure in the metric detection frame (planes.json frame)
        M = np.asarray(fr["matrix_4x4"], float)
        planes, C, Rs = transform(planes, C, Rs, M)
        S = S @ M[:3, :3].T + M[:3, 3]
        ply = plyio.transform(ply, M)
        log(f"검출 면 (planes_source detected): PLY·면·카메라를 미터 좌표로 옮김 (1 단위 = {fr.get('m_per_unit', 0):.4g} m)")
    if a.layout:
        if fr:
            ap.error("검출 면(frame)은 --layout 없이 구간 PLY 로만 잼")
        if not a.section:
            ap.error("--layout 에는 --section 도")
        M = layout_matrix(Path(a.layout), a.section)
        planes, C, Rs = transform(planes, C, Rs, M)
        S = S @ M[:3, :3].T + M[:3, 3]
        log(f"layout {a.section} 4x4 를 면·카메라에 곱함 (배율 {np.cbrt(np.linalg.det(M[:3, :3])):.4f})")
    frac = near_plane_fraction(ply, planes)
    log(f"면 근처(앞 6 cm ~ 뒤 50 cm) 스플랫 {frac:.1%}")
    if frac < 0.15:
        log("경고: 면 근처 스플랫이 적음 -> PLY 와 planes.json·모델 좌표가 다를 수 있음 (합친 PLY 면 --layout/--section)")
    old = repair.wall_seethrough(ply, planes, C, min_cover=a.min_cover)
    log(f"학습 시점 {old['seconds']:.0f}초")
    views = repair.novel_views(C, Rs, planes, rng=a.seed)
    mask = None
    if a.support > 0:
        mask = repair.support_masks(planes, S, a.cell, a.support_band, a.support)
        n_in = sum(int(v.sum()) for v in mask.values())
        log(f"--support {a.support}: SfM 점 {len(S):,}개로 근거 있는 칸 {n_in:,}개만 셈 (칸 {a.cell} m, ±{a.support_band} m)")
    nv = repair.novel_seethrough(ply, planes, views, cell=a.cell, max_cells=a.max_cells, min_cover=a.min_cover,
                                 rng=a.seed, per_view=True, cell_mask=mask)
    log(f"새 시점 {len(views['pos'])}개, {nv['seconds']:.0f}초")
    res = {"ply": str(ply_path), "planes": str(a.planes), "model": str(mdir), "planes_used": why,
           "layout": a.layout, "section": a.section, "count": int(ply.n),
           "support": {"min_pts": a.support, "band": a.support_band} if a.support > 0 else None,
           "translucent_ratio": round(float((ply.opacity() < 0.5).mean()), 4), "near_plane_fraction": round(frac, 4),
           "train_view": {k: old[k] for k in ("walls_pct", "all_pct", "faces", "cell", "min_cover", "cameras")},
           "novel_view": {k: v for k, v in nv.items() if k != "per_view"}}
    if a.crops > 0:
        png = out / f"{ply_path.stem}_crops.png"
        res["crops"] = {"png": str(png), "views": crops(ply, planes, views, C, Rs, nv, png, a.crops, a.res, 80.0)}
    vr = vrj = None
    if a.vr:
        heights = tuple(float(h) for h in a.vr_heights.split(",") if h.strip())
        V = vrview.vr_views(planes, C, Rs, heights=heights, grid=a.vr_grid, max_points=a.vr_points, rng=a.seed)
        log(f"VR 눈 자리 {len(V['points'])}곳 (격자 {V['n_grid']}, 뺌 {V['culled']}), 시점 {len(V['pos'])}개")
        vr = vrview.vr_seethrough(ply, planes, V, band=a.band, cell=a.cell, max_cells=a.max_cells, rng=a.seed,
                                  per_view=True, cell_mask=mask)
        log(f"VR 시점 {vr['seconds']:.0f}초")
        vrj = vrview.vr_seethrough(ply, planes, views, band=a.band, cell=a.cell, max_cells=a.max_cells, rng=a.seed,
                                   hfov=repair.NOVEL_HFOV, vfov=repair.NOVEL_VFOV, cell_mask=mask)
        log(f"흔든 학습 시점 + 새 지표 {vrj['seconds']:.0f}초")
        kinds = {str(k): int((V["kind"] == k).sum()) for k in np.unique(V["kind"])}
        res["vr_view"] = {**{k: v for k, v in vr.items() if k != "per_view"}, "eye_points": len(V["points"]),
                          "view_kinds": kinds, "culled": V["culled"], "heights": list(heights), "grid": a.vr_grid}
        res["vr_jitter"] = vrj
        if a.vr_crops > 0:
            png = out / f"{ply_path.stem}_vr_crops.png"
            res["vr_crops"] = {"png": str(png), "views": vr_crops(ply, planes, V, vr, png, a.vr_crops, a.vr_res, a.band)}
    res["seconds"] = round(time.time() - t0, 1)
    js = out / f"{ply_path.stem}_seethrough.json"
    js.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n".join(summary_lines(ply_path.name, old, nv)))
    if vr is not None:
        print(f"  VR 시점 비침 (면 ±{a.band * 100:.0f} cm 만 막힘, 눈 자리 {res['vr_view']['eye_points']}곳 · "
              f"시점 {vr['views']}개):")
        print("\n".join(vrview.summary_text(vr)))
        print("  흔든 학습 시점 + 새 지표 (면 ±band):")
        print("\n".join(vrview.summary_text(vrj)))
    print(f"반투명(불투명도<0.5) {res['translucent_ratio']:.1%} · 결과 {js}")


if __name__ == "__main__":
    main()
