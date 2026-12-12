"""SfM 수준 연결 + 전체 BA (sfmjoint 단계 1/2): 복도(ref) + 방들을 한 COLMAP 모델로 묶고 bundle_adjuster.

시작 배치 = merged/layout.json 에서 방의 manual_offset (손 보정: dx, dy, yaw, scale) 만 되돌린 것
          (= room_hint + room_scale 자동 배치. global seam 은 room3 실패, room4~6 거부라 쓸 수 없음).
복도는 기준 배치 그대로 (손 보정 없음) = 건물 좌표의 기준(게이지).

단계 (work 폴더에 단계별 결과, 이미 있으면 건너뜀 = 이어 하기):
 1 select   복도: 방 문 중심에서 수평 --ref-radius m 안 카메라 전부. 방: 전부.
 2 features 구간·카메라마다 폴더 (하드링크) -> feature_extractor (PINHOLE, 카메라 값은 구간 모델 값으로 고정).
            구간 db 특징점은 왜곡 보정 전 좌표라 못 씀 (seam_register.py 와 같은 이유) -> data_clean 에서 새로 뽑음.
 3 pairs    구간 안: 구간 모델에서 3D 점을 30개 이상 같이 보는 이미지 쌍 (이미지마다 상위 --covis-k) + 시간 이웃 ±3.
            구간 사이: 복도 쪽 = 문 중심 2.5 m 안 (건물 좌표, 복도는 믿을 만함), 방 쪽 = 시작 배치로 문 중심
            --room-door-radius m 안 (시작 배치가 2~3 m 틀릴 수 있어 넓게), 각각 0.25 m x 8방향 칸으로 솎음 -> 모든 A x B.
            matches_importer (기하 검증 = COLMAP 기본 two-view geometry).
 4 init     방마다: 복도 자세 고정 point_triangulator -> image_registrator 로 방 이미지 붙이기 (3번) ->
            붙은 방 이미지의 (방 모델 자세 -> 건물 자세) sim3 를 회전 평균 + 최소제곱 + 이상치 제거로 -> 시작 행렬 대체.
            붙은 이미지 < --min-reg 면 그 방은 시작 배치 그대로 ("약함").
 5 ba       모든 이미지 (복도 기준 자세, 방 = 4 의 행렬) -> point_triangulator -> bundle_adjuster (초점·주점·왜곡 고정)
            -> point_triangulator (점 추가, clear 0) -> bundle_adjuster.
 6 report   최종 모델을 복도 이미지로 기준 배치에 다시 맞춤 (게이지) -> 방마다 최종 행렬 (방 이미지 sim3 fit)
            -> 기준 배치(merge16 = merge41)와 문틀 위치 차 (cm), yaw 차, 시작 배치 대비 스케일, 구간 사이 트랙 수 (문마다),
            재투영 오차 (model_analyzer: 원래 구간 모델 vs 합친 모델). 위에서 본 그림.

  python sfm_link.py --rooms room3 --work C:/3DGS/final_v3/sfmjoint/step1
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
sys.path.insert(0, str(HERE.parents[2] / "merge_diag"))
sys.path.insert(0, str(HERE.parent))
from indoorgs import plyio  # noqa: E402
from indoorgs.colmap import model as cm, database  # noqa: E402
from indoorgs.colmap.seam_register import set_camera, db_camera_size, thin  # noqa: E402
from indoorgs.stages.merge import manual_matrix  # noqa: E402
from indoorgs.project import SectionPaths  # noqa: E402
from make_eval_split import doors_xy  # noqa: E402

COLMAP = "C:/tools/colmap/bin/colmap.exe"
LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def colmap(*args, out=None):
    cmd = [COLMAP] + [str(a) for a in args]
    log("colmap " + " ".join(cmd[1:3]))
    with open(out or (LOG.parent / "colmap.log"), "ab") as f:
        f.write(("\n### " + " ".join(cmd) + "\n").encode())
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"colmap {args[0]} failed ({r.returncode})")


def centers(m: cm.Model, M: np.ndarray | None = None):
    """name -> (R_world_from_cam? no: R_c (cam_from_world), C) in building coords if M."""
    out = {}
    if M is not None:
        s, R, t = plyio.similarity_parts(M)
    for im in m.images.values():
        Rc, tc = im.R, np.asarray(im.t, float)
        if M is not None:
            Rc = Rc @ R.T
            tc = s * tc - Rc @ t
        out[im.name] = (Rc, -Rc.T @ tc)
    return out


def fit_sim3(Rs_src, C_src, Rs_dst, C_dst, rot_tol=3.0, pos_tol=0.15, iters=3):
    """dst = s R src + t from per-image cam_from_world rotations and centers.
    R per image: R_dst_c = R_src_c R^T -> R = R_dst_c^T R_src_c. Rotation = chordal mean, then s, t least squares."""
    n = len(C_src)
    # 강건한 시작: 이미지별 회전 중 다른 이미지들과 rot_tol 안에서 가장 많이 맞는 것 (반복 문에 잘못 붙은 이미지 제외)
    Rall0 = np.einsum("nji,njk->nik", Rs_dst, Rs_src)
    cand = np.arange(n) if n <= 400 else np.linspace(0, n - 1, 400).astype(int)
    cnt = [int((np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", Rall0, Rall0[c]) - 1) / 2, -1, 1))) < rot_tol).sum())
           for c in cand]
    c0 = cand[int(np.argmax(cnt))]
    keep = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", Rall0, Rall0[c0]) - 1) / 2, -1, 1))) < rot_tol
    for _ in range(iters + 2):
        Ri = np.einsum("nji,njk->nik", Rs_dst[keep], Rs_src[keep])
        U, _, Vt = np.linalg.svd(Ri.sum(0))
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        a, b = C_src[keep] @ R.T, C_dst[keep]
        am, bm = a.mean(0), b.mean(0)
        s = float(((a - am) * (b - bm)).sum() / max(((a - am) ** 2).sum(), 1e-12))
        t = bm - s * am
        Rall = np.einsum("nji,njk->nik", Rs_dst, Rs_src)
        rerr = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", Rall, R) - 1) / 2, -1, 1)))
        perr = np.linalg.norm(s * C_src @ R.T + t - C_dst, axis=1)
        new = (rerr < rot_tol) & (perr < pos_tol)
        if new.sum() < 6:
            break
        keep = new
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = s * R, t
    return M, {"n": int(n), "inliers": int(keep.sum()), "rot_med_deg": round(float(np.median(rerr[keep])), 3),
               "pos_med_cm": round(100 * float(np.median(perr[keep])), 2),
               "spread_m": round(float(np.std(C_dst[keep], 0).max()), 3)}


def mparts(M):
    s, R, t = plyio.similarity_parts(M)
    return s, float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), t


def main() -> int:
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, default=Path("C:/3DGS/final_v3"))
    ap.add_argument("--ref", default="corridor12")
    ap.add_argument("--rooms", required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--bounds", type=Path, default=Path("C:/3DGS/final_v3/merge_bounds.json"))
    ap.add_argument("--doorlog", type=Path, default=HERE.parents[1] / "merge34/merge34.log")
    ap.add_argument("--ref-radius", type=float, default=6.0)
    ap.add_argument("--door-radius", type=float, default=2.5)
    ap.add_argument("--room-door-radius", type=float, default=4.5)
    ap.add_argument("--max-cross-a", type=int, default=150)
    ap.add_argument("--max-cross-b", type=int, default=250)
    ap.add_argument("--covis-k", type=int, default=12)
    ap.add_argument("--max-image-size", type=int, default=2000)
    ap.add_argument("--min-reg", type=int, default=10)
    ap.add_argument("--ba-gpu", action="store_true", help="bundle_adjuster --BundleAdjustmentCeres.use_gpu 1")
    a = ap.parse_args()
    W = a.work
    W.mkdir(parents=True, exist_ok=True)
    LOG = W / "sfm_link.log"
    rooms = a.rooms.split(",")
    secs = [a.ref] + rooms
    L = json.load(open(a.project / "merged/layout.json", encoding="utf-8"))["sections"]
    Mref = {s: np.array(L[s]["matrix_4x4"], float) for s in secs}
    Mauto = {}
    for s in secs:
        Mm, rec = manual_matrix(SectionPaths(a.project / "sections" / s))
        Mauto[s] = Mref[s] if Mm is None else np.linalg.inv(Mm) @ Mref[s]
        log(f"{s}: manual {rec or '-'} -> start = layout without manual")
    D = [d for d in doors_xy(a.bounds, a.doorlog) if d["room"] in rooms]
    models = {s: cm.read_model(a.project / "sections" / s / "data_clean" / "sparse" / "0") for s in secs}
    img_dir = {s: a.project / "sections" / s / "data_clean" / "images" for s in secs}

    # 1 select
    selp = W / "select.json"
    if not selp.exists():
        sel = {}
        Cref = centers(models[a.ref], Mref[a.ref])
        dxy = np.array([d["xy"] for d in D])
        sel[a.ref] = sorted(n for n, (_, C) in Cref.items()
                            if np.min(np.hypot(dxy[:, 0] - C[0], dxy[:, 1] - C[1])) <= a.ref_radius)
        for r in rooms:
            sel[r] = sorted(im.name for im in models[r].images.values())
        selp.write_text(json.dumps(sel, indent=0), encoding="utf-8")
    sel = json.loads(selp.read_text(encoding="utf-8"))
    for s in secs:
        log(f"select {s}: {len(sel[s])} images")
    db = W / "db.db"
    # 2 features
    if not (W / "features.done").exists():
        if db.exists():
            db.unlink()
        for s in secs:
            m = models[s]
            byname = {im.name: im for im in m.images.values()}
            groups = {}
            for n in sel[s]:
                groups.setdefault(byname[n].camera_id, []).append(n)
            for c, names in groups.items():
                g = W / "img" / f"{s}_cam{c}"
                g.mkdir(parents=True, exist_ok=True)
                for n in names:
                    dst = g / f"{s}__{n}"
                    if not dst.exists():
                        os.link(img_dir[s] / n, dst)
                    al = W / "img_all" / f"{s}__{n}"
                    al.parent.mkdir(exist_ok=True)
                    if not al.exists():
                        os.link(img_dir[s] / n, al)
                cam = m.cameras[c]
                before = set(v[1] for v in database.read_images(db).values()) if db.exists() else set()
                colmap("feature_extractor", "--database_path", db, "--image_path", g, "--ImageReader.single_camera", "1",
                       "--ImageReader.camera_model", cm.CAM_NAMES[cam.model], "--FeatureExtraction.max_image_size",
                       a.max_image_size, "--FeatureExtraction.use_gpu", "1")
                ids = database.read_images(db)
                cids = {ids[f"{s}__{n}"][1] for n in names if f"{s}__{n}" in ids} - before
                if len(cids) != 1:
                    raise RuntimeError(f"{s} cam {c}: DB cameras {cids}")
                cid = cids.pop()
                set_camera(db, cid, cam)
                log(f"features {s} cam{c}: {len(names)} images -> DB camera {cid}")
        (W / "features.done").write_text("ok")
    ids = database.read_images(db)

    # 3 pairs
    if not (W / "matches.done").exists():
        import scipy.sparse as sp
        pairs = set()
        stat = {}
        for s in secs:
            m = models[s]
            want = set(sel[s])
            ims = [im for im in m.images.values() if im.name in want]
            idx = {im.id: k for k, im in enumerate(ims)}
            rows, cols = [], []
            for p in m.points.values():
                tr = np.asarray(p.track)
                if len(tr) < 2:
                    continue
                ks = [idx[int(i)] for i in np.unique(tr[:, 0]) if int(i) in idx]
                rows += ks
                cols += [p.id] * len(ks)
            A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(ims), max(cols) + 1))
            Cv = (A @ A.T).tocsr()
            n0 = len(pairs)
            for i in range(len(ims)):
                row = Cv.getrow(i)
                js, vs = row.indices, row.data
                ok = (js != i) & (vs >= 30)
                js, vs = js[ok], vs[ok]
                for j in js[np.argsort(-vs)][:a.covis_k]:
                    pairs.add(tuple(sorted((f"{s}__{ims[i].name}", f"{s}__{ims[j].name}"))))
            order = sorted(sel[s], key=lambda n: (re.match(r"(.*?)f_", n).group(1) if re.match(r"(.*?)f_", n) else "",
                                                  int(re.search(r"f_(\d+)", n).group(1)) if re.search(r"f_(\d+)", n) else 0))
            for k in range(len(order)):
                for d in (1, 2, 3):
                    if k + d < len(order):
                        pairs.add(tuple(sorted((f"{s}__{order[k]}", f"{s}__{order[k + d]}"))))
            stat[s] = len(pairs) - n0
        Cref = centers(models[a.ref], Mref[a.ref])
        cross = {}
        for r in rooms:
            Cb = centers(models[r], Mauto[r])
            for d in [d for d in D if d["room"] == r]:
                x, y = d["xy"]

                def near(Cs, names, rad, mx):
                    nn = [n for n in names if np.hypot(Cs[n][1][0] - x, Cs[n][1][1] - y) <= rad]
                    if not nn:
                        return []
                    CC = np.array([Cs[n][1] for n in nn])
                    F = np.array([Cs[n][0].T @ np.array([0, 0, 1.0]) for n in nn])
                    k = thin(CC, F, np.zeros(len(nn)), np.arange(len(nn)), mx)
                    return [nn[i] for i in k]
                A_ = near(Cref, sel[a.ref], a.door_radius, a.max_cross_a)
                B_ = near(Cb, sel[r], a.room_door_radius, a.max_cross_b)
                key = f"{r}_{d['side']}_{x if d['side'][0] == 'y' else y:.2f}"
                cross[key] = {"a": len(A_), "b": len(B_)}
                for na in A_:
                    for nb in B_:
                        pairs.add(tuple(sorted((f"{a.ref}__{na}", f"{r}__{nb}"))))
        log(f"pairs: within {stat}, cross {cross}, total {len(pairs)}")
        (W / "pairs.txt").write_text("".join(f"{p} {q}\n" for p, q in sorted(pairs)), encoding="utf-8")
        (W / "pairs_stat.json").write_text(json.dumps({"within": stat, "cross": cross, "total": len(pairs)}, indent=1))
        colmap("matches_importer", "--database_path", db, "--match_list_path", W / "pairs.txt", "--match_type", "pairs",
               "--FeatureMatching.use_gpu", "1")
        (W / "matches.done").write_text("ok")

    def write_init(path, parts, include):
        """parts: {sec: M}; include(sec, name) -> bool. Point-less model with DB ids."""
        cams, imgs = {}, {}
        for s, M in parts.items():
            m = models[s]
            for im in m.images.values():
                nm = f"{s}__{im.name}"
                if nm not in ids or not include(s, im.name):
                    continue
                iid, cid = ids[nm]
                if cid not in cams:
                    c = m.cameras[im.camera_id]
                    cams[cid] = cm.Camera(cid, c.model, c.width, c.height, np.asarray(c.params, float))
                sc, R, t = plyio.similarity_parts(M)
                Rc = im.R @ R.T
                imgs[iid] = cm.Image(iid, plyio.mat_to_quat(Rc[None])[0], sc * np.asarray(im.t, float) - Rc @ t, cid, nm)
        path.mkdir(parents=True, exist_ok=True)
        cm.write_model(cm.Model(cams, imgs, {}), path)
        return len(imgs)

    tri_args = ["--refine_intrinsics", "0", "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0",
                "--Mapper.ba_refine_principal_point", "0"]
    # 4 init alignment per room
    initp = W / "init_align.json"
    IA = json.loads(initp.read_text()) if initp.exists() else {}
    for r in rooms:
        if r in IA:
            continue
        w4 = W / f"align_{r}"
        n = write_init(w4 / "init", {a.ref: Mref[a.ref]}, lambda s, nm: nm in set(sel[a.ref]))
        colmap("point_triangulator", "--database_path", db, "--image_path", W / "img_all", "--input_path", w4 / "init",
               "--output_path", (w4 / "tri0").mkdir(parents=True, exist_ok=True) or w4 / "tri0", "--clear_points", "1", *tri_args)
        cur, nreg = w4 / "tri0", 0
        regdir = None
        for k in range(1, 4):
            rd = w4 / f"reg{k}"
            rd.mkdir(exist_ok=True)
            try:
                colmap("image_registrator", "--database_path", db, "--input_path", cur, "--output_path", rd,
                       "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0")
            except RuntimeError:
                break
            mm = cm.read_model(rd)
            got = sum(1 for im in mm.images.values() if im.name.startswith(r + "__") and len(np.asarray(im.pid)) and
                      (np.asarray(im.pid) >= 0).sum() >= 20)
            log(f"{r} register round {k}: {got} room images")
            if got <= nreg:
                break
            nreg, regdir = got, rd
            td = w4 / f"tri{k}"
            td.mkdir(exist_ok=True)
            colmap("point_triangulator", "--database_path", db, "--image_path", W / "img_all", "--input_path", rd,
                   "--output_path", td, "--clear_points", "1", *tri_args)
            cur = td
        rec = {"registered": nreg}
        if regdir is not None and nreg >= a.min_reg:
            mm = cm.read_model(regdir)
            Cs = centers(models[r])
            Rs1, C1, Rs2, C2 = [], [], [], []
            for im in mm.images.values():
                if im.name.startswith(r + "__") and (np.asarray(im.pid) >= 0).sum() >= 20:
                    o = Cs[im.name.split("__", 1)[1]]
                    Rs1.append(o[0]); C1.append(o[1]); Rs2.append(im.R); C2.append(-im.R.T @ np.asarray(im.t, float))
            M, f = fit_sim3(np.array(Rs1), np.array(C1), np.array(Rs2), np.array(C2))
            rec.update(fit=f)
            if f["inliers"] >= a.min_reg:
                rec["M"] = M.tolist()
        if "M" not in rec:
            rec["M"] = Mauto[r].tolist()
            rec["weak"] = True
        s0, y0, t0 = mparts(Mauto[r])
        s1, y1, t1 = mparts(np.array(rec["M"]))
        rec["vs_start"] = {"scale": round(s1 / s0, 4), "yaw_deg": round(y1 - y0, 3), "dxy": [round(float(v), 3) for v in (t1 - t0)[:2]]}
        log(f"{r} init: {json.dumps(rec.get('fit'))} weak={rec.get('weak', False)} vs start {rec['vs_start']}")
        IA[r] = rec
        initp.write_text(json.dumps(IA, indent=1))

    # 5 full BA
    ba_args = ["--BundleAdjustment.refine_focal_length", "0", "--BundleAdjustment.refine_principal_point", "0",
               "--BundleAdjustment.refine_extra_params", "0"] + (["--BundleAdjustmentCeres.use_gpu", "1"] if a.ba_gpu else [])
    F = W / "full"
    if not (F / "ba2" / "images.bin").exists():
        parts = {a.ref: Mref[a.ref], **{r: np.array(IA[r]["M"]) for r in rooms}}
        sets = {s: set(sel[s]) for s in secs}
        write_init(F / "init", parts, lambda s, nm: nm in sets[s])
        for src, dst, clear in (("init", "tri1", "1"), ("ba1", "tri2", "0")):
            if src == "ba1":
                (F / "ba1").mkdir(exist_ok=True)
                colmap("bundle_adjuster", "--input_path", F / "tri1", "--output_path", F / "ba1", *ba_args)
            (F / dst).mkdir(exist_ok=True)
            colmap("point_triangulator", "--database_path", db, "--image_path", W / "img_all", "--input_path", F / src,
                   "--output_path", F / dst, "--clear_points", clear, *tri_args)
        (F / "ba2").mkdir(exist_ok=True)
        colmap("bundle_adjuster", "--input_path", F / "tri2", "--output_path", F / "ba2", *ba_args)

    # 6 report
    J = cm.read_model(F / "ba2")
    Cj = {im.name: (im.R, -im.R.T @ np.asarray(im.t, float)) for im in J.images.values()}
    Cr = centers(models[a.ref], Mref[a.ref])
    nm_ref = [n for n in Cj if n.startswith(a.ref + "__")]
    G, gfit = fit_sim3(np.array([Cj[n][0] for n in nm_ref]), np.array([Cj[n][1] for n in nm_ref]),
                       np.array([Cr[n.split("__", 1)[1]][0] for n in nm_ref]), np.array([Cr[n.split("__", 1)[1]][1] for n in nm_ref]),
                       rot_tol=1.0, pos_tol=0.05)
    rep = {"gauge_fit_corridor": gfit, "rooms": {}, "init": IA}
    sG, RG, tG = plyio.similarity_parts(G)
    for r in rooms:
        Cs = centers(models[r])
        nm = [n for n in Cj if n.startswith(r + "__")]
        Rs1 = np.array([Cs[n.split("__", 1)[1]][0] for n in nm])
        C1 = np.array([Cs[n.split("__", 1)[1]][1] for n in nm])
        Rs2 = np.array([Cj[n][0] @ RG.T for n in nm])
        C2 = np.array([sG * RG @ Cj[n][1] + tG for n in nm])
        Mf, ff = fit_sim3(Rs1, C1, Rs2, C2, rot_tol=2.0, pos_tol=0.10)
        T = Mf @ np.linalg.inv(Mref[r])
        sR, yR, _ = mparts(Mref[r])
        sF, yF, _ = mparts(Mf)
        sA, yA, _ = mparts(Mauto[r])
        dd = {}
        for d in [d for d in D if d["room"] == r]:
            for z in (0.1, 1.0, 2.0):
                p = np.array([d["xy"][0], d["xy"][1], z, 1.0])
                key = f"{d['side']}_{d['xy'][0] if d['side'][0] == 'y' else d['xy'][1]:.2f}"
                dd.setdefault(key, []).append(round(100 * float(np.linalg.norm((T @ p)[:3] - p[:3])), 2))
        # cross tracks per door: points seen by ref and room images, within door radius
        iid_sec = {im.id: im.name.split("__", 1)[0] for im in J.images.values()}
        tracks = {}
        for d in [d for d in D if d["room"] == r]:
            key = f"{d['side']}_{d['xy'][0] if d['side'][0] == 'y' else d['xy'][1]:.2f}"
            tracks[key] = 0
        for p in J.points.values():
            tr = np.asarray(p.track)
            ss = {iid_sec[int(i)] for i in tr[:, 0]}
            if a.ref in ss and r in ss:
                X = sG * RG @ np.asarray(p.xyz, float) + tG
                for d in [d for d in D if d["room"] == r]:
                    key = f"{d['side']}_{d['xy'][0] if d['side'][0] == 'y' else d['xy'][1]:.2f}"
                    if np.hypot(X[0] - d["xy"][0], X[1] - d["xy"][1]) <= a.door_radius:
                        tracks[key] += 1
        rep["rooms"][r] = {"fit": ff, "M_final": Mf.tolist(), "door_err_cm_z0.1/1/2": dd,
                           "yaw_vs_ref_deg": round(yF - yR, 3), "scale_vs_start": round(sF / sA, 4),
                           "scale_ref_vs_start": round(sR / sA, 4), "scale_vs_ref": round(sF / sR, 4),
                           "cross_tracks_per_door": tracks, "weak_init": IA[r].get("weak", False)}
        log(f"{r}: {json.dumps(rep['rooms'][r]['door_err_cm_z0.1/1/2'])} yaw {yF - yR:+.3f} scale/start {sF / sA:.4f} "
            f"(ref {sR / sA:.4f}) tracks {tracks}")
    # reprojection (model_analyzer)
    def reproj(path):
        out = W / "analyzer.txt"
        with open(out, "wb") as f:
            subprocess.run([COLMAP, "model_analyzer", "--path", str(path)], stdout=f, stderr=subprocess.STDOUT)
        t = out.read_text(errors="replace")
        m = re.search(r"Mean reprojection error:\s*([\d.]+)", t)
        return float(m.group(1)) if m else None
    rep["reproj_px"] = {"joint_ba2": reproj(F / "ba2"), "joint_tri1": reproj(F / "tri1")}
    for s in secs:
        rep["reproj_px"][f"section_{s}"] = reproj(a.project / "sections" / s / "data_clean" / "sparse" / "0")
    rep["joint_counts"] = {"images": len(J.images), "points": len(J.points)}
    log(f"reproj {rep['reproj_px']}")
    (W / "result.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    # 위에서 본 그림
    import cv2
    allC = {"ref": np.array([Cr[n][1] for n in Cr])}
    pts = []
    for r in rooms:
        Cs = centers(models[r])
        for tag, M in (("auto", Mauto[r]), ("ref", Mref[r]), ("final", np.array(rep["rooms"][r]["M_final"]))):
            s_, R_, t_ = plyio.similarity_parts(M)
            pts.append((r, tag, np.array([s_ * R_ @ C + t_ for _, C in Cs.values()])))
    xs = np.concatenate([allC["ref"][:, 0]] + [p[2][:, 0] for p in pts])
    ys = np.concatenate([allC["ref"][:, 1]] + [p[2][:, 1] for p in pts])
    rc = [d for d in D]
    x0, x1 = min([p[2][:, 0].min() for p in pts]) - 2, max([p[2][:, 0].max() for p in pts]) + 2
    y0, y1 = min([p[2][:, 1].min() for p in pts]) - 2, max([p[2][:, 1].max() for p in pts]) + 2
    px = 0.02
    H, Wd = int((y1 - y0) / px), int((x1 - x0) / px)
    img = np.full((H, Wd, 3), 255, np.uint8)
    def P(x, y):
        return int((x - x0) / px), int((y1 - y) / px)
    for C in allC["ref"]:
        if x0 < C[0] < x1 and y0 < C[1] < y1:
            cv2.circle(img, P(C[0], C[1]), 1, (160, 160, 160), -1)
    col = {"auto": (60, 60, 230), "ref": (230, 120, 30), "final": (40, 170, 40)}
    for r, tag, C in pts:
        for c in C[::2]:
            cv2.circle(img, P(c[0], c[1]), 1, col[tag], -1)
    for d in rc:
        cv2.circle(img, P(*d["xy"]), 6, (0, 0, 0), 2)
    for k, (tag, c) in enumerate(col.items()):
        cv2.putText(img, {"auto": "start (no manual)", "ref": "merge16 (manual)", "final": "SfM link + BA"}[tag],
                    (10, 30 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
    cv2.putText(img, "grey = corridor cams, black circle = door", (10, 30 + 30 * 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(str(W / "topview.png"), img)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
