"""4차 범용성 확인: sfmjoint/sfm_link.py 와 같은 방법 (구간 사이 매칭 + 시작 정렬 + 전체 BA) 을 4차 6구간에.
5차 스크립트는 그대로 두고, 4차에 없는 것 (문 목록, data_clean 폴더 구조, merged/layout.json) 만 바꾼 사본.
바꾼 곳 (상용 파이프라인 항목, README 목록과 같음):
  A. 입력: 구간 모델 <src>/<s>/sparse/0 + 이미지 <src>/<s>/images, 배치 = layout_v4.json (_convention: Brush y-down, 바닥 y=0, 위 = -y).
     건물 좌표 (z 위) 로 U2B = [[1,0,0],[0,0,1],[0,-1,0]] 곱해서 씀 (회전이라 similarity 유지).
     unity_fix_4x4 (Unity y-up 에서 y축 회전 + xz 이동) 는 y 반전과 바뀌지 않는다고 보고 y-down 좌표에 그대로 곱함 (추정).
  B. 시작 배치 = layout_v4 matrix_4x4 에서 손 보정 (unity_fix_4x4, 구간 5 만 있음) 을 뺀 것. 기준 (손 보정) = unity_fix @ matrix.
  C. 문 목록이 없음 -> "접점": 시작 배치에서 두 구간 카메라가 수평 --contact-radius m 안으로 가까운 곳을 2 m 칸으로 묶어
     카메라 쌍 ≥ --min-contact 인 칸 중 구간 쌍마다 쌍 수 상위 --max-contacts-per-pair 곳의 중심을 문 대신 씀. 구간 사이 쌍 = 접점마다 양쪽 --door-radius m 안 카메라 (솎음) 전부.
  D. 기준 구간 하나에만 붙이지 않고, 접점 그래프를 따라 (BFS) 이미 정렬된 이웃 구간들에 차례로 붙임.
  E. 복도 일부 선택 (--ref-radius) 없음: 4차는 전체 5,432장이라 모든 구간 모든 이미지.
  F. 보고: 문틀 오차 대신 접점 중심 (카메라 높이, ±1 m) 오차 vs 손 보정, yaw·scale vs 손 보정·시작.
단계·이어 하기·출력 이름은 sfm_link.py 와 같음 (select/features/pairs/init/ba/report).
  python sfm_link_v4.py --src C:/3DGS/v4_up/src --work C:/3DGS/v4_up/sfmlink --ref 2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
sys.path.insert(0, str(HERE.parents[1] / "sfmjoint"))
from indoorgs import plyio  # noqa: E402
from indoorgs.colmap import model as cm, database  # noqa: E402
from indoorgs.colmap.seam_register import set_camera, thin  # noqa: E402
import sfm_link as S  # noqa: E402  (log, colmap, centers, fit_sim3, mparts)

U2B = np.eye(4)
U2B[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]   # layout_v4 = Brush y-down (위 = -y) -> z 위


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--layout", type=Path, default=HERE.parents[3].parent / "tools/layout_v4.json")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--sections", default="1,2,3,4,5,6")
    ap.add_argument("--ref", default="2")
    ap.add_argument("--contact-radius", type=float, default=1.5)
    ap.add_argument("--min-contact", type=int, default=20)
    ap.add_argument("--door-radius", type=float, default=3.0)
    ap.add_argument("--max-cross", type=int, default=80)
    ap.add_argument("--covis-k", type=int, default=12)
    ap.add_argument("--max-image-size", type=int, default=2000)
    ap.add_argument("--min-reg", type=int, default=10)
    ap.add_argument("--contacts-only", action="store_true")
    ap.add_argument("--max-contacts-per-pair", type=int, default=3)
    a = ap.parse_args()
    W = a.work
    W.mkdir(parents=True, exist_ok=True)
    S.LOG = W / "sfm_link.log"
    log, colmap = S.log, S.colmap
    secs = a.sections.split(",")
    rooms = [s for s in secs if s != a.ref]
    LV = json.load(open(a.layout, encoding="utf-8"))
    Mstart, Mhand = {}, {}
    for s in secs:
        M = np.array(LV[s]["matrix_4x4"], float)
        F = np.array(LV[s].get("unity_fix_4x4", np.eye(4)), float)
        Mstart[s] = U2B @ M
        Mhand[s] = U2B @ F @ M
        log(f"{s}: {LV[s]['name']} unity_fix={'unity_fix_4x4' in LV[s]}")
    models = {s: cm.read_model(a.src / s / "sparse" / "0") for s in secs}
    img_dir = {s: a.src / s / "images" for s in secs}
    sel = {s: sorted(im.name for im in models[s].images.values()) for s in secs}
    for s in secs:
        log(f"select {s}: {len(sel[s])} images")
    Cst = {s: S.centers(models[s], Mstart[s]) for s in secs}

    # C. contacts in start layout
    cp = W / "contacts.json"
    if not cp.exists():
        con = []
        for i, s in enumerate(secs):
            for t in secs[i + 1:]:
                A = np.array([c for _, c in Cst[s].values()])
                B = np.array([c for _, c in Cst[t].values()])
                d = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
                ia, ib = np.nonzero(d <= a.contact_radius)
                if len(ia) == 0:
                    continue
                mid = (A[ia, :2] + B[ib, :2]) / 2
                cell = np.floor(mid / 2.0).astype(int)
                keys, inv, cnt = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
                for k in np.nonzero(cnt >= a.min_contact)[0]:
                    m = inv.ravel() == k
                    xy = mid[m].mean(0)
                    z = float(np.median(np.concatenate([A[ia[m], 2], B[ib[m], 2]])))
                    con.append({"a": s, "b": t, "xy": [round(float(xy[0]), 3), round(float(xy[1]), 3)], "z": round(z, 3),
                                "pairs": int(cnt[k])})
        top = []
        for key in sorted({(c["a"], c["b"]) for c in con}):
            top += sorted([c for c in con if (c["a"], c["b"]) == key], key=lambda c: -c["pairs"])[:a.max_contacts_per_pair]
        con = top
        cp.write_text(json.dumps(con, indent=1), encoding="utf-8")
    con = json.loads(cp.read_text(encoding="utf-8"))
    log(f"contacts: {[(c['a'], c['b'], c['xy'], c['pairs']) for c in con]}")
    if a.contacts_only:
        return 0

    db = W / "db.db"
    # 2 features (= sfm_link.py)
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
        pairs, stat = set(), {}
        for s in secs:
            m = models[s]
            ims = list(m.images.values())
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
            order = sorted(sel[s], key=lambda n: int(re.search(r"f_(\d+)", n).group(1)) if re.search(r"f_(\d+)", n) else 0)
            for k in range(len(order)):
                for d in (1, 2, 3):
                    if k + d < len(order):
                        pairs.add(tuple(sorted((f"{s}__{order[k]}", f"{s}__{order[k + d]}"))))
            stat[s] = len(pairs) - n0

        def near(Cs, x, y, rad, mx):
            nn = [n for n in Cs if np.hypot(Cs[n][1][0] - x, Cs[n][1][1] - y) <= rad]
            if not nn:
                return []
            CC = np.array([Cs[n][1] for n in nn])
            Fw = np.array([Cs[n][0].T @ np.array([0, 0, 1.0]) for n in nn])
            return [nn[i] for i in thin(CC, Fw, np.zeros(len(nn)), np.arange(len(nn)), mx)]
        cross = {}
        for c in con:
            x, y = c["xy"]
            A_ = near(Cst[c["a"]], x, y, a.door_radius, a.max_cross)
            B_ = near(Cst[c["b"]], x, y, a.door_radius, a.max_cross)
            cross[f"{c['a']}-{c['b']}@{x:.1f},{y:.1f}"] = {"a": len(A_), "b": len(B_)}
            for na in A_:
                for nb in B_:
                    pairs.add(tuple(sorted((f"{c['a']}__{na}", f"{c['b']}__{nb}"))))
        log(f"pairs: within {stat}, cross {cross}, total {len(pairs)}")
        (W / "pairs.txt").write_text("".join(f"{p} {q}\n" for p, q in sorted(pairs)), encoding="utf-8")
        (W / "pairs_stat.json").write_text(json.dumps({"within": stat, "cross": cross, "total": len(pairs)}, indent=1))
        colmap("matches_importer", "--database_path", db, "--match_list_path", W / "pairs.txt", "--match_type", "pairs",
               "--FeatureMatching.use_gpu", "1")
        (W / "matches.done").write_text("ok")

    def write_init(path, parts):
        cams, imgs = {}, {}
        for s, M in parts.items():
            m = models[s]
            sc, R, t = plyio.similarity_parts(M)
            for im in m.images.values():
                nm = f"{s}__{im.name}"
                if nm not in ids:
                    continue
                iid, cid = ids[nm]
                if cid not in cams:
                    c = m.cameras[im.camera_id]
                    cams[cid] = cm.Camera(cid, c.model, c.width, c.height, np.asarray(c.params, float))
                Rc = im.R @ R.T
                imgs[iid] = cm.Image(iid, plyio.mat_to_quat(Rc[None])[0], sc * np.asarray(im.t, float) - Rc @ t, cid, nm)
        path.mkdir(parents=True, exist_ok=True)
        cm.write_model(cm.Model(cams, imgs, {}), path)
        return len(imgs)

    tri_args = ["--refine_intrinsics", "0", "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0",
                "--Mapper.ba_refine_principal_point", "0"]
    # D. init: BFS over contact graph from ref; anchor = already aligned neighbours
    nb = {s: set() for s in secs}
    for c in con:
        nb[c["a"]].add(c["b"]); nb[c["b"]].add(c["a"])
    order, q, seen = [], deque([a.ref]), {a.ref}
    while q:
        u = q.popleft()
        for v in sorted(nb[u]):
            if v not in seen:
                seen.add(v); order.append(v); q.append(v)
    unreached = [s for s in rooms if s not in seen]
    log(f"align order {order}, no contact: {unreached}")
    initp = W / "init_align.json"
    IA = json.loads(initp.read_text()) if initp.exists() else {}
    cur_M = {a.ref: Mstart[a.ref], **{r: np.array(IA[r]["M"]) for r in IA}}
    for r in order:
        if r in IA:
            continue
        anchors = [s for s in nb[r] if s in cur_M]
        w4 = W / f"align_{r}"
        write_init(w4 / "init", {s: cur_M[s] for s in anchors})
        (w4 / "tri0").mkdir(parents=True, exist_ok=True)
        colmap("point_triangulator", "--database_path", db, "--image_path", W / "img_all", "--input_path", w4 / "init",
               "--output_path", w4 / "tri0", "--clear_points", "1", *tri_args)
        cur, nreg, regdir = w4 / "tri0", 0, None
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
            log(f"{r} register round {k}: {got} images (anchors {anchors})")
            if got <= nreg:
                break
            nreg, regdir = got, rd
            td = w4 / f"tri{k}"
            td.mkdir(exist_ok=True)
            colmap("point_triangulator", "--database_path", db, "--image_path", W / "img_all", "--input_path", rd,
                   "--output_path", td, "--clear_points", "1", *tri_args)
            cur = td
        rec = {"registered": nreg, "anchors": anchors}
        if regdir is not None and nreg >= a.min_reg:
            mm = cm.read_model(regdir)
            Cs = S.centers(models[r])
            Rs1, C1, Rs2, C2 = [], [], [], []
            for im in mm.images.values():
                if im.name.startswith(r + "__") and (np.asarray(im.pid) >= 0).sum() >= 20:
                    o = Cs[im.name.split("__", 1)[1]]
                    Rs1.append(o[0]); C1.append(o[1]); Rs2.append(im.R); C2.append(-im.R.T @ np.asarray(im.t, float))
            M, f = S.fit_sim3(np.array(Rs1), np.array(C1), np.array(Rs2), np.array(C2))
            rec.update(fit=f)
            if f["inliers"] >= a.min_reg:
                rec["M"] = M.tolist()
        if "M" not in rec:
            rec["M"] = Mstart[r].tolist()
            rec["weak"] = True
        s0, y0, t0 = S.mparts(Mstart[r])
        s1, y1, t1 = S.mparts(np.array(rec["M"]))
        rec["vs_start"] = {"scale": round(s1 / s0, 4), "yaw_deg": round(y1 - y0, 3), "dxy": [round(float(v), 3) for v in (t1 - t0)[:2]]}
        log(f"{r} init: {json.dumps(rec.get('fit'))} weak={rec.get('weak', False)} vs start {rec['vs_start']}")
        IA[r] = rec
        cur_M[r] = np.array(rec["M"])
        initp.write_text(json.dumps(IA, indent=1))
    for r in unreached:
        IA.setdefault(r, {"M": Mstart[r].tolist(), "weak": True, "no_contact": True})

    # 5 full BA (= sfm_link.py, all images)
    ba_args = ["--BundleAdjustment.refine_focal_length", "0", "--BundleAdjustment.refine_principal_point", "0",
               "--BundleAdjustment.refine_extra_params", "0"]
    F = W / "full"
    if not (F / "ba2" / "images.bin").exists():
        parts = {a.ref: Mstart[a.ref], **{r: np.array(IA[r]["M"]) for r in rooms}}
        write_init(F / "init", parts)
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
    Cr = S.centers(models[a.ref], Mstart[a.ref])
    nm_ref = [n for n in Cj if n.startswith(a.ref + "__")]
    G, gfit = S.fit_sim3(np.array([Cj[n][0] for n in nm_ref]), np.array([Cj[n][1] for n in nm_ref]),
                         np.array([Cr[n.split("__", 1)[1]][0] for n in nm_ref]), np.array([Cr[n.split("__", 1)[1]][1] for n in nm_ref]),
                         rot_tol=1.0, pos_tol=0.05)
    rep = {"ref": a.ref, "gauge_fit_ref": gfit, "sections": {}, "init": IA, "contacts": con}
    sG, RG, tG = plyio.similarity_parts(G)
    iid_sec = {im.id: im.name.split("__", 1)[0] for im in J.images.values()}
    ctr = [0] * len(con)
    for p in J.points.values():
        tr = np.asarray(p.track)
        ss = {iid_sec[int(i)] for i in tr[:, 0]}
        if len(ss) < 2:
            continue
        X = sG * RG @ np.asarray(p.xyz, float) + tG
        for k, c in enumerate(con):
            if c["a"] in ss and c["b"] in ss and np.hypot(X[0] - c["xy"][0], X[1] - c["xy"][1]) <= a.door_radius:
                ctr[k] += 1
    for k, c in enumerate(con):
        c["cross_tracks"] = ctr[k]
    for r in rooms:
        Cs = S.centers(models[r])
        nm = [n for n in Cj if n.startswith(r + "__")]
        if not nm:
            continue
        Rs1 = np.array([Cs[n.split("__", 1)[1]][0] for n in nm])
        C1 = np.array([Cs[n.split("__", 1)[1]][1] for n in nm])
        Rs2 = np.array([Cj[n][0] @ RG.T for n in nm])
        C2 = np.array([sG * RG @ Cj[n][1] + tG for n in nm])
        Mf, ff = S.fit_sim3(Rs1, C1, Rs2, C2, rot_tol=2.0, pos_tol=0.10)
        T = Mf @ np.linalg.inv(Mhand[r])
        sH, yH, _ = S.mparts(Mhand[r]); sF, yF, _ = S.mparts(Mf); sA, yA, _ = S.mparts(Mstart[r])
        ce = {}
        for c in con:
            if r not in (c["a"], c["b"]):
                continue
            for dz in (-1.0, 0.0, 1.0):
                pnt = np.array([c["xy"][0], c["xy"][1], c["z"] + dz, 1.0])
                ce.setdefault(f"{c['a']}-{c['b']}@{c['xy'][0]:.1f},{c['xy'][1]:.1f}", []).append(
                    round(100 * float(np.linalg.norm((T @ pnt)[:3] - pnt[:3])), 1))
        rep["sections"][r] = {"fit": ff, "M_final": Mf.tolist(), "contact_err_cm_z-1/0/+1": ce,
                              "yaw_vs_hand_deg": round(yF - yH, 3), "yaw_vs_start_deg": round(yF - yA, 3),
                              "scale_vs_hand": round(sF / sH, 4), "scale_vs_start": round(sF / sA, 4),
                              "hand_scale_vs_start": round(sH / sA, 4), "hand_yaw_vs_start_deg": round(yH - yA, 3),
                              "weak_init": IA[r].get("weak", False)}
        log(f"{r}: {json.dumps(rep['sections'][r])[:600]}")

    def reproj(path):
        out = W / "analyzer.txt"
        with open(out, "wb") as f:
            subprocess.run([S.COLMAP, "model_analyzer", "--path", str(path)], stdout=f, stderr=subprocess.STDOUT)
        m = re.search(r"Mean reprojection error:\s*([\d.]+)", out.read_text(errors="replace"))
        return float(m.group(1)) if m else None
    rep["reproj_px"] = {"joint_ba2": reproj(F / "ba2"), "joint_tri1": reproj(F / "tri1")}
    for s in secs:
        rep["reproj_px"][f"section_{s}"] = reproj(a.src / s / "sparse" / "0")
    rep["joint_counts"] = {"images": len(J.images), "points": len(J.points)}
    log(f"reproj {rep['reproj_px']}")
    (W / "result.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    # top view
    import cv2
    pts = []
    for s in secs:
        Cs = S.centers(models[s])
        Ms = {"start": Mstart[s], "hand": Mhand[s], "final": np.array(rep["sections"][s]["M_final"]) if s in rep["sections"] else None}
        if s == a.ref:
            Ms["final"] = Mstart[s]
        for tag, M in Ms.items():
            if M is None:
                continue
            s_, R_, t_ = plyio.similarity_parts(M)
            pts.append((s, tag, np.array([s_ * R_ @ C + t_ for _, C in Cs.values()])))
    allp = np.concatenate([p[2] for p in pts])
    x0, x1 = allp[:, 0].min() - 2, allp[:, 0].max() + 2
    y0, y1 = allp[:, 1].min() - 2, allp[:, 1].max() + 2
    px = 0.02
    img = np.full((int((y1 - y0) / px), int((x1 - x0) / px), 3), 255, np.uint8)
    P = lambda x, y: (int((x - x0) / px), int((y1 - y) / px))
    col = {"start": (60, 60, 230), "hand": (230, 120, 30), "final": (40, 170, 40)}
    for s, tag, C in pts:
        for c in C[::2]:
            cv2.circle(img, P(c[0], c[1]), 1, col[tag], -1)
    for c in con:
        cv2.circle(img, P(*c["xy"]), 8, (0, 0, 0), 2)
    for k, (tag, c) in enumerate(col.items()):
        cv2.putText(img, {"start": "start (layout_v4 - hand fix)", "hand": "layout_v4 (hand)", "final": "SfM link + BA"}[tag],
                    (10, 30 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
    cv2.putText(img, "black circle = contact (door stand-in)", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(str(W / "topview.png"), img)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
