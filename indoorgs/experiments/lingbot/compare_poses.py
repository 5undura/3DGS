"""LingBot-Map 2.0 (또는 다른 바깥 자세) 와 COLMAP 정합·동선 비교. 복도 1·2 에서 LingBot 자세가 COLMAP 보다 나은지 판단용.

  python compare_poses.py --lingbot <LingBot 출력 폴더> [--colmap <모델 폴더>] [--project <프로젝트> --section corridor1]
                          [--db <db.db>] [--out <새 폴더>] [--frame-size 3840x2160]

입력 (LingBot 출력은 꼭, 나머지는 있는 만큼):
- --lingbot: infer.py --output 폴더 (manifest.json + *.npz) 또는 poses.json (colmap/external_poses.py 형식)
- --colmap: COLMAP 모델 (예: sections/<s>/colmap/sparse_refined/0, sparse_aligned/0). 없고 --project 면 register.json 의 model
  (왜곡 있는 원래 카메라라야 에피폴라 검사가 맞음. data/sparse/0 은 왜곡 보정 카메라라 DB 카메라로 대신 씀)
- --project/--section: priors.json (동선 위치), floorplan/plan.json (도면 크기 출처), colmap/db.db (재방문 짝), frames/
- --db: 재방문 에피폴라 검사용 COLMAP DB (없으면 프로젝트의 db.db, 그것도 없으면 건너뜀)

출력 (--out, 기본 ./compare_<LingBot 폴더 이름>, 이미 있으면 _2, _3 ...):
- compare.json: 전부 (사진별 오차 포함)
- summary.txt: 한국어 요약 + 대략 판단
- trajectories.png (matplotlib 있으면) 또는 trajectories.svg: 위에서 본 궤적 (동선 회색, COLMAP 파랑, LingBot 주황, 순간이동 빨강)

좌표: COLMAP 이 있으면 COLMAP 좌표 (register 결과면 도면 m), 없고 동선이 있으면 도면 좌표, 둘 다 없으면 LingBot 좌표 (수평만).
LingBot-Map 2.0 은 CC BY-NC 4.0 (비상업). 결과는 연구·시험용.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from indoorgs.colmap import external_poses as xp  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402
from indoorgs.colmap import pose_compare as pc  # noqa: E402
from indoorgs.colmap import revisit  # noqa: E402
from indoorgs.colmap.pair_verify import level_rotation  # noqa: E402

EXT = "LingBot"


# ---------------------------------------------------------------- 입력 찾기
def find_section(project: Path, section: str | None) -> Path | None:
    if project is None:
        return None
    secs = project / "sections"
    if section:
        return secs / section
    cands = [d for d in sorted(secs.iterdir()) if d.is_dir()] if secs.is_dir() else []
    if len(cands) == 1:
        return cands[0]
    if cands:
        raise SystemExit(f"구간이 여러 개: {[d.name for d in cands]} -> --section 으로 고를 것")
    return None


def model_from_register(sec: Path) -> Path | None:
    info = sec / "colmap" / "register.json"
    if info.is_file():
        m = json.loads(info.read_text(encoding="utf-8")).get("model")
        if m and (sec / "colmap" / m).is_dir():
            return sec / "colmap" / m
    return None


def db_camera(db: Path) -> cm.Camera | None:
    import sqlite3
    from contextlib import closing
    uri = f"file:{Path(db).resolve().as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as c:
        row = c.execute("SELECT camera_id, model, width, height, params FROM cameras").fetchone()
    if not row:
        return None
    cid, mdl, w, h, pb = row
    return cm.Camera(cid, mdl, int(w), int(h), np.frombuffer(pb, np.float64).copy())


def pick_camera(model: cm.Model | None, db: Path, focal: float | None) -> tuple[cm.Camera | None, str]:
    """DB 특징점(원래 사진 좌표)을 펼 카메라. 모델 카메라가 DB 카메라와 크기가 같으면 그것, 아니면 DB 카메라
    (feature_extractor 초기값이라 초점이 틀릴 수 있어 바깥 자세 초점이 있으면 그것으로 바꿈)."""
    dc = db_camera(db)
    if model is not None and model.cameras:
        c = next(iter(model.cameras.values()))
        if dc is None or (c.width, c.height) == (dc.width, dc.height):
            return c, "COLMAP 모델 카메라"
    if dc is None:
        return None, "카메라 없음"
    if focal:
        name = cm.CAM_NAMES.get(dc.model)
        p = np.array(dc.params, float)
        if name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            p[0] = focal
        else:
            p[0] = p[1] = focal
        return cm.Camera(dc.id, dc.model, dc.width, dc.height, p), "DB 카메라 + 바깥 자세 초점"
    return dc, "DB 카메라 (초점은 초기값)"


# ---------------------------------------------------------------- 비교
def compare(ext: xp.ExternalPoses, colmap: cm.Model | None = None, priors: dict | None = None, db: Path | None = None,
            plan: dict | None = None, min_gap: int = 30, radius: float = 1.0, chunk: int = 100,
            teleport_k: float = 6.0, level: bool = True) -> tuple[dict, dict]:
    """돌려줌 (결과 dict, 궤적 그림용 {"frame", "tracks": {이름: (n,3)}, "marks": [(x, y)]})."""
    E = pc.from_external(ext)
    Cm = pc.from_model(colmap) if colmap is not None else None
    res: dict = {"external": {"source": ext.source, **{k: v for k, v in ext.info.items() if k != "dir"},
                              "focal_px": ext.focal()}}
    pri_xyz = {f["image"]: np.asarray(f["xyz"], float) for f in (priors or {}).get("frames", [])}
    if plan is not None:
        try:
            from indoorgs.space.plan_scale import plan_scale_info
            res["plan_scale"] = plan_scale_info((plan or {}).get("source"))
        except Exception as e:  # noqa: BLE001
            res["plan_scale"] = {"error": str(e)}
    # 기준 좌표
    frame, E_ref = "external", None
    if Cm is not None:
        s, A, b, st = pc.align_sim3(E, Cm)
        E_ref, frame = pc.apply_sim(E, s, A, b), "colmap"
        res["align_to_colmap"] = {**st, "transform": {"scale": s, "rotation": A.tolist(), "translation": b.tolist()}}
        res["colmap"] = {"images": len(Cm), "common": st["common"]}
        err = pc.pose_errors(E_ref, Cm)
        res["vs_colmap"] = {k: err[k] for k in ("pos", "rot_deg", "worst")}
        res["per_frame_vs_colmap"] = err["per_frame"]
    if pri_xyz:
        out = {}
        for nm, P in ((EXT, E), ("COLMAP", Cm)):
            if P is None:
                continue
            try:
                s, A, b, st = pc.align_to_priors(P, priors, level=level)
                out[nm] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}
                out[nm]["scale_to_plan"] = round(s, 5)
                if nm == EXT and E_ref is None:
                    E_ref, frame = pc.apply_sim(E, s, A, b), "plan"
            except ValueError as e:
                out[nm] = {"error": str(e)}
        res["vs_priors"] = out
        res["scale"] = {"external_to_plan": out.get(EXT, {}).get("scale_to_plan"),
                        "chunk_external": pc.chunk_scale(E, pri_xyz, chunk)}
        if Cm is not None:
            res["scale"]["chunk_colmap"] = pc.chunk_scale(Cm, pri_xyz, chunk)
            if "align_to_colmap" in res and out.get("COLMAP", {}).get("scale_to_plan"):
                res["scale"]["colmap_to_plan"] = out["COLMAP"]["scale_to_plan"]
    if E_ref is None:                                   # 수평만 맞춤 (축척 모름)
        _, R, C = ext.arrays()
        Q = level_rotation(R, C) if level and len(R) >= 3 else np.eye(3)
        E_ref = pc.apply_sim(E, 1.0, Q, np.zeros(3))
    res["frame"] = frame
    # 순간이동
    res["teleports"] = {EXT: pc.teleports(E_ref, k=teleport_k)}
    if Cm is not None:
        res["teleports"]["COLMAP"] = pc.teleports(Cm, k=teleport_k)
    # 재방문: 상대 자세 (두 출처가 있을 때)
    if Cm is not None:
        pairs = sorted(set(pc.revisit_pairs(Cm, min_gap, radius)) | set(pc.revisit_pairs(E_ref, min_gap, radius)))
        res["revisit_relative"] = {"min_gap": min_gap, "radius": radius, **pc.revisit_relative(E_ref, Cm, pairs)}
    # 재방문: DB 먼 짝 에피폴라
    if db is not None and Path(db).is_file():
        cam, how = pick_camera(colmap, Path(db), ext.focal())
        if cam is not None:
            pd = revisit.read_pairs(Path(db), cam, min_inliers=30, min_gap=min_gap)
            K, _ = revisit.camera_to_cv(cam)
            f = float(K[0, 0])
            ep = {EXT: pc.revisit_epipolar(E_ref, pd, f)}
            if Cm is not None:
                ep["COLMAP"] = pc.revisit_epipolar(Cm, pd, f)
            res["revisit_epipolar"] = {"camera": how, "db_far_pairs": len(pd.pairs), "min_gap": min_gap,
                                       **{k: {kk: vv for kk, vv in v.items() if kk != "per_pair"} for k, v in ep.items()},
                                       "common": pc.common_epipolar(ep)}
    tracks = {}
    if pri_xyz:
        tracks["동선"] = np.array([pri_xyz[n] for n in pc.order_names(pri_xyz)])
    if Cm is not None:
        tracks["COLMAP"] = np.array([Cm[n][1] for n in pc.order_names(Cm)])
    tracks[EXT] = np.array([E_ref[n][1] for n in pc.order_names(E_ref)])
    marks = [tuple(E_ref[t["b"]][1][:2]) for t in res["teleports"][EXT]["list"]]
    if frame == "colmap" and pri_xyz:
        d = [np.linalg.norm(Cm[n][1] - pri_xyz[n]) for n in Cm if n in pri_xyz]
        res["colmap_in_plan_coords"] = bool(d and float(np.median(d)) < 2.0)
        if not res["colmap_in_plan_coords"]:
            tracks.pop("동선", None)                     # COLMAP 이 도면 좌표가 아니면 동선은 같이 못 그림
    return res, {"frame": frame, "tracks": tracks, "marks": marks}


def verdict(res: dict) -> tuple[str, list[str]]:
    """대략 판단: (한 줄, 근거). 재방문 에피폴라 > 순간이동 > COLMAP 과의 차 순으로 봄."""
    why, plus, minus = [], 0, 0
    ce = (res.get("revisit_epipolar") or {}).get("common") or {}
    if ce.get("pairs", 0) >= 20 and ce.get(EXT) and ce.get("COLMAP"):
        a, b = ce[EXT], ce["COLMAP"]
        if a["ok_frac"] > b["ok_frac"] + 0.05 and a["median_px"] < b["median_px"]:
            plus += 2
            why.append(f"재방문 짝이 LingBot 자세로 더 잘 맞음 (2 px 이하 {a['ok_frac']:.0%} vs {b['ok_frac']:.0%})")
        elif b["ok_frac"] > a["ok_frac"] + 0.05 and b["median_px"] < a["median_px"]:
            minus += 2
            why.append(f"재방문 짝이 COLMAP 자세로 더 잘 맞음 (2 px 이하 {b['ok_frac']:.0%} vs {a['ok_frac']:.0%})")
        else:
            why.append("재방문 에피폴라는 비슷함")
    tp = res.get("teleports", {})
    if EXT in tp and "COLMAP" in tp:
        a, b = tp[EXT]["teleports"] + tp[EXT]["rot_jumps"], tp["COLMAP"]["teleports"] + tp["COLMAP"]["rot_jumps"]
        if a < b:
            plus += 1
            why.append(f"순간이동·회전 튐이 적음 ({a} vs {b})")
        elif a > b:
            minus += 1
            why.append(f"순간이동·회전 튐이 많음 ({a} vs {b})")
    sc = res.get("scale", {})
    ke, kc = (sc.get("chunk_external") or {}).get("spread"), (sc.get("chunk_colmap") or {}).get("spread")
    if ke is not None and kc is not None and ke > kc + 0.1:
        minus += 1
        why.append(f"구간마다 축척이 흔들림 (LingBot {ke:.0%} vs COLMAP {kc:.0%}) = 드리프트")
    if not why:
        return "판단 못 함 (COLMAP 모델·DB 가 있어야 비교됨)", why
    if plus > minus:
        return "LingBot 이 나아 보임 -> register.mode external 로 정합해 볼 가치 있음", why
    if minus > plus:
        return "COLMAP 이 나아 보임 -> LingBot 자세는 짝 후보·초기값 정도로만", why
    return "비슷하거나 섞임 -> 3D 로 이중상·순간이동 자리를 직접 볼 것", why


def summary_ko(res: dict) -> str:
    L = ["LingBot-Map 2.0 자세 비교 (CC BY-NC 4.0, 비상업)", ""]
    ex = res["external"]
    L.append(f"LingBot: 사진 {ex.get('frames')}장 중 자세 {ex.get('poses')}장, 처리 크기 {ex.get('input_wh')}, "
             f"원래 크기 {ex.get('image_wh')}, 초점 {ex.get('focal_px') and round(ex['focal_px'], 1)} px"
             + (", 가로세로 비가 달라 가운데 잘림" if ex.get("aspect_cropped") else ""))
    unit = {"colmap": "COLMAP 단위", "plan": "도면 m", "external": "LingBot 단위"}[res["frame"]]
    if res["frame"] == "colmap" and res.get("colmap_in_plan_coords"):
        unit = "도면 m"
    if "vs_colmap" in res:
        a, v = res["align_to_colmap"], res["vs_colmap"]
        L.append(f"COLMAP 과 공통 {a['common']}장 (맞춤에 쓴 것 {a['inliers']}), 축척 {a['scale']:.4f}")
        L.append(f"  맞춘 뒤 위치 차 중앙 {v['pos'].get('median')} / 90% {v['pos'].get('p90')} / 최대 {v['pos'].get('max')} ({unit}), "
                 f"회전 차 중앙 {v['rot_deg'].get('median')}° / 90% {v['rot_deg'].get('p90')}°")
        if v["worst"]:
            L.append("  가장 다른 사진: " + ", ".join(f"{w['image']} {w['pos']}" for w in v["worst"][:5]))
    for nm, t in res.get("teleports", {}).items():
        L.append(f"순간이동 {nm}: {t['teleports']}곳, 회전 튐 {t['rot_jumps']}곳"
                 + (" (" + ", ".join(f"{x['a']}->{x['b']} x{x['ratio']}" for x in t["list"][:3]) + ")" if t["list"] else ""))
    rr = res.get("revisit_relative")
    if rr and rr.get("pairs"):
        L.append(f"재방문 짝 {rr['pairs']}개 (번호 차 > {rr['min_gap']}, {rr['radius']} 안): 두 출처 상대 위치 차 중앙 "
                 f"{rr['trans'].get('median')} ({unit}), 상대 회전 차 중앙 {rr['rot_deg'].get('median')}°")
    re_ = res.get("revisit_epipolar")
    if re_:
        c = re_["common"]
        L.append(f"재방문 에피폴라 (DB 먼 짝 {re_['db_far_pairs']}개 중 공통 {c['pairs']}개, {re_['camera']}):")
        for nm in (EXT, "COLMAP"):
            if c.get(nm):
                L.append(f"  {nm}: 중앙 {c[nm]['median_px']} px, 90% {c[nm]['p90_px']} px, 2 px 이하 {c[nm]['ok_frac']:.0%}")
    vp = res.get("vs_priors")
    if vp:
        for nm, st in vp.items():
            if "error" in st:
                L.append(f"동선 맞춤 {nm}: 실패 {st['error']}")
            else:
                L.append(f"동선 맞춤 {nm}: 잔차 중앙 {st.get('resid_median_m')} m, 90% {st.get('resid_p90_m')} m, "
                         f"1 m 넘는 사진 {st.get('far_1m')}, 축척 {st.get('scale_to_plan')}")
    sc = res.get("scale")
    if sc:
        ce = sc.get("chunk_external") or {}
        L.append(f"축척: LingBot 1 단위 = 도면 {sc.get('external_to_plan')} m, {ce.get('chunk')}장마다 축척 차 "
                 f"{ce.get('spread') if ce.get('spread') is None else format(ce['spread'], '.0%')}"
                 + (f" (COLMAP {sc['chunk_colmap']['spread']:.0%})" if (sc.get("chunk_colmap") or {}).get("spread") is not None else ""))
    if res.get("plan_scale"):
        L.append(f"도면 크기 출처: {res['plan_scale'].get('source')} (추정이면 도면 m 도 ±{res['plan_scale'].get('rel_sigma', 0):.0%})")
    v, why = verdict(res)
    L += ["", f"판단 (대략): {v}"] + [f"  - {w}" for w in why]
    L.append("  ※ 점수만으로 정하지 말고 3D 로 소화전·대피도 이중상 자리를 직접 볼 것")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- 그림
COLORS = {"동선": "#9e9e9e", "COLMAP": "#1f77b4", EXT: "#ff7f0e"}


def write_svg(path: Path, tracks: dict, marks: list, title: str = "", size: int = 900) -> Path:
    """위에서 본 궤적 (x 오른쪽, y 위). matplotlib 없이 손으로 씀."""
    pts = np.concatenate([t[:, :2] for t in tracks.values() if len(t)] + ([np.array(marks)] if marks else []))
    lo, hi = pts.min(0), pts.max(0)
    span = float(max(hi - lo)) or 1.0
    pad = 40
    sc = (size - 2 * pad) / span
    W = int(2 * pad + (hi[0] - lo[0]) * sc)
    H = int(2 * pad + (hi[1] - lo[1]) * sc) + 30

    def xy(p):
        return pad + (p[0] - lo[0]) * sc, H - pad - (p[1] - lo[1]) * sc

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="white"/>']
    for k, (nm, t) in enumerate(tracks.items()):
        if len(t) < 2:
            continue
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(xy, t[:, :2]))
        out.append(f'<polyline points="{d}" fill="none" stroke="{COLORS.get(nm, "#333")}" stroke-width="1.5"/>')
        out.append(f'<text x="{pad + 120 * k}" y="20" font-size="14" fill="{COLORS.get(nm, "#333")}">{nm}</text>')
    for m in marks:
        x, y = xy(m)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="red"/>')
    out.append(f'<text x="{pad}" y="{H - 8}" font-size="12" fill="#444">{title} (눈금 없음, 가로 {span:.2f})</text>')
    out.append("</svg>")
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def plot(out_dir: Path, tracks: dict, marks: list, title: str) -> Path:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return write_svg(out_dir / "trajectories.svg", tracks, marks, title)
    fig, ax = plt.subplots(figsize=(10, 8))
    lab = {"동선": "route", "COLMAP": "COLMAP", EXT: "LingBot"}     # 글꼴에 한글이 없을 수 있어 영어
    for nm, t in tracks.items():
        if len(t):
            ax.plot(t[:, 0], t[:, 1], "-", lw=1.2, color=COLORS.get(nm), label=lab.get(nm, nm))
    if marks:
        m = np.array(marks)
        ax.plot(m[:, 0], m[:, 1], "o", color="red", ms=5, label="teleport")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(title)
    p = out_dir / "trajectories.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 실행
def new_dir(p: Path) -> Path:
    if not p.exists():
        return p
    k = 2
    while Path(f"{p}_{k}").exists():
        k += 1
    return Path(f"{p}_{k}")


def run(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lingbot", required=True, type=Path, help="LingBot 출력 폴더 또는 poses.json")
    ap.add_argument("--colmap", type=Path, help="COLMAP 모델 폴더 (cameras/images/points3D)")
    ap.add_argument("--project", type=Path, help="IndoorGS 프로젝트 폴더")
    ap.add_argument("--section", help="구간 이름 (프로젝트에 구간이 여러 개일 때)")
    ap.add_argument("--db", type=Path, help="COLMAP db.db (재방문 짝)")
    ap.add_argument("--out", type=Path, help="결과 폴더 (새로 만듦)")
    ap.add_argument("--frame-size", help="원래 사진 크기 WxH (기본: COLMAP 카메라 또는 사진에서 읽음)")
    ap.add_argument("--min-gap", type=int, default=30, help="재방문: 사진 번호 차 이보다 큰 짝")
    ap.add_argument("--radius", type=float, default=1.0, help="재방문: 중심 거리 이 안 (기준 좌표 단위)")
    ap.add_argument("--chunk", type=int, default=100, help="축척 흐름: 사진 몇 장마다")
    ap.add_argument("--teleport-k", type=float, default=6.0, help="순간이동: 중앙 걸음의 몇 배")
    ap.add_argument("--no-level", action="store_true", help="짐벌 수평 가정 끔")
    ap.add_argument("--allow-incomplete", action="store_true", help="끝나지 않은 LingBot 출력도 있는 만큼 읽음")
    a = ap.parse_args(argv)

    sec = find_section(a.project, a.section) if a.project else None
    colmap_dir = a.colmap or (model_from_register(sec) if sec else None)
    model = cm.read_model(colmap_dir) if colmap_dir else None
    wh = tuple(int(v) for v in a.frame_size.lower().split("x")) if a.frame_size else None
    if wh is None and model is not None and model.cameras:
        c = next(iter(model.cameras.values()))
        if c.model != cm.CAM_IDS["PINHOLE"]:            # 왜곡 보정 카메라(data/sparse/0)는 크기가 다를 수 있음
            wh = (c.width, c.height)
    ext = xp.read_external(a.lingbot, image_wh=wh, frames_dir=(sec / "frames") if sec else None,
                           allow_incomplete=a.allow_incomplete)
    priors = plan = None
    if sec and (sec / "colmap" / "priors.json").is_file():
        priors = json.loads((sec / "colmap" / "priors.json").read_text(encoding="utf-8"))
    if a.project and (a.project / "floorplan" / "plan.json").is_file():
        plan = json.loads((a.project / "floorplan" / "plan.json").read_text(encoding="utf-8"))
    db = a.db or ((sec / "colmap" / "db.db") if sec and (sec / "colmap" / "db.db").is_file() else None)
    res, fig = compare(ext, model, priors, db, plan, a.min_gap, a.radius, a.chunk, a.teleport_k, not a.no_level)
    res["inputs"] = {"lingbot": str(a.lingbot), "colmap": str(colmap_dir) if colmap_dir else None,
                     "project": str(a.project) if a.project else None, "section": sec.name if sec else None,
                     "db": str(db) if db else None}
    out = new_dir(a.out or Path.cwd() / f"compare_{Path(a.lingbot).name}")
    out.mkdir(parents=True)
    (out / "compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    txt = summary_ko(res)
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    p = plot(out, fig["tracks"], fig["marks"], f"frame: {fig['frame']}")
    print(txt + f"\n결과: {out} (그림 {p.name})")
    return out


if __name__ == "__main__":
    try:
        run()
    except xp.ExternalPoseError as e:
        raise SystemExit(f"오류: {e}")
