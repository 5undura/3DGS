"""복도 1 자세 보정 (처음부터 다시 정합하지 않음). 원본 프로젝트는 읽기만, 결과는 --work 폴더에만 씀.

  select    DB 사본에서 먼 사진 짝 중 지금 모델로 보아 같은 곳인 것만 남김 (같은 점의 3D 어긋남 < 0.6 m)
  iterate   지금 자세에서 다시 삼각측량 (허용 오차를 크게 -> 작게) + bundle adjustment 반복
  finalize  마지막 반복 결과를 원래 좌표에 닮음 변환으로 맞추고, 휘었는지 확인해 저장

모든 단계 뒤에 같은 평가용 짝(다시 방문한 곳)으로 에피폴라 오차를 잼.

  python 1_refine_poses.py select
  python 1_refine_poses.py iterate 80 40 20 10 4 4
  python 1_refine_poses.py finalize
"""
import argparse
import shutil
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import paths
from indoorgs.colmap import model as cm
from indoorgs.colmap import pair_verify, runner

SRC_DB = paths.P_C2 / "sections" / "corridor1" / "colmap" / "db.db"     # 매칭이 모두 있는 원본 DB (검증 전)
BASE = paths.P_C1_FOLD / "sections" / "corridor1"
MAXID = 2147483647
SCALE = 1.0616            # 모델 단위 -> m (그때 합치기의 크기. 문턱·표시에만 씀)
MAX_OFFSET = 0.6          # m. 대피도·안내문처럼 닮은 다른 곳은 1 m 이상 떨어져 있었음
SEQ = 10                  # 시간 순서로 이 안의 짝은 그대로 둠
WORK = paths.P_C1_NEW / "sections" / "corridor1" / "colmap" / "refine"
LOG = None
num = lambda name: int(name.split("_")[1])


def log(msg):
    msg = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def load_base():
    mdl = cm.read_model(BASE / "colmap" / "sparse_floor" / "0")
    cam = list(mdl.cameras.values())[0]
    fx, fy, cx, cy, k1, k2, p1, p2 = cam.params          # OPENCV
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    return mdl, K, np.array([k1, k2, p1, p2])


def read_db(path, K, dist, min_rows=15):
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    names = dict(con.execute("select image_id, name from images"))
    kp = {}
    for i, r, c, d in con.execute("select image_id, rows, cols, data from keypoints"):
        x = np.frombuffer(d, np.float32).reshape(r, c)[:, :2].astype(float)
        kp[i] = cv2.undistortPoints(x[:, None], K, dist)[:, 0]
    pairs = {}
    for pid, r, d in con.execute("select pair_id, rows, data from two_view_geometries where rows >= ?", (min_rows,)):
        b = pid % MAXID
        a = (pid - b) // MAXID
        pairs[pid] = (a, b, np.frombuffer(d, np.uint32).reshape(r, 2).copy())
    con.close()
    return names, kp, pairs


def epi(images, kp, a, b, m, fx):
    """두 사진의 자세로 만든 에피폴라선과 일치점의 거리 중앙값 (px)."""
    A, B = images[a], images[b]
    R = B.R @ A.R.T
    t = B.t - R @ A.t
    n = np.linalg.norm(t)
    if n < 0.03:
        return np.nan
    t = t / n
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    x1 = np.c_[kp[a][m[:, 0]], np.ones(len(m))]
    x2 = np.c_[kp[b][m[:, 1]], np.ones(len(m))]
    l2, l1 = x1 @ E.T, x2 @ E
    d = np.abs(np.sum(x2 * l2, 1)) / np.sqrt(l2[:, 0] ** 2 + l2[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2 + 1e-18)
    return float(np.median(d) * fx)


def select():
    if WORK.exists():
        raise SystemExit(f"{WORK} 가 이미 있음")
    WORK.mkdir(parents=True)
    base, K, dist = load_base()
    log("DB 읽기")
    names, kp, pairs = read_db(SRC_DB, K, dist)
    order = {i: k for k, (n, i) in enumerate(sorted((n, i) for i, n in names.items()))}
    ims = base.images
    assert all(names[i] == im.name for i, im in ims.items()), "DB 와 모델의 사진 번호가 다름"
    st = defaultdict(int)
    drop, evalset = [], {}
    for pid, (a, b, m) in pairs.items():
        if abs(order[a] - order[b]) <= SEQ:
            st["순서 가까움(그대로)"] += 1
            continue
        if a not in ims or b not in ims:
            drop.append(pid)
            st["삭제: 모델에 없는 사진"] += 1
            continue
        pa, pb = ims[a].pid[m[:, 0]], ims[b].pid[m[:, 1]]
        ok = (pa >= 0) & (pb >= 0)
        e = epi(ims, kp, a, b, m, K[0, 0])
        if ok.sum() >= 10:
            # 같은 특징점이 두 방문에서 각각 놓인 3D 위치의 차이
            X = np.array([base.points[i].xyz for i in pa[ok]])
            Y = np.array([base.points[i].xyz for i in pb[ok]])
            off = float(np.median(np.linalg.norm(X - Y, axis=1))) * SCALE
            if off < MAX_OFFSET:
                st["남김: 3D 어긋남 작음"] += 1
                evalset[pid] = (off, e)
            else:
                drop.append(pid)
                st["삭제: 3D 어긋남 큼(닮은 다른 곳)"] += 1
        elif e < 8:
            st["남김: 자세와 이미 맞음"] += 1
        else:
            drop.append(pid)
            st["삭제: 확인 못 함"] += 1
    wal = Path(str(SRC_DB) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise SystemExit("원본 DB 의 WAL 에 내용이 있음: 사본이 불완전할 수 있어 멈춤")
    shutil.copy2(SRC_DB, WORK / "db_refine.db")
    con = sqlite3.connect(WORK / "db_refine.db")
    with con:
        con.executemany("delete from two_view_geometries where pair_id=?", [(p,) for p in drop])
    con.close()
    log("짝 " + str(len(pairs)) + " | " + ", ".join(f"{k} {v}" for k, v in st.items()))
    np.save(WORK / "evalset.npy", np.array([(p, o, e) for p, (o, e) in evalset.items()], float))


def measure(model_dir, label, base, db, fx):
    names, kp, pairs = db
    mdl = cm.read_model(model_dir)
    ev = np.load(WORK / "evalset.npy")
    E, blocks = [], defaultdict(list)
    for pid, _, _ in ev:
        a, b, m = pairs[int(pid)]
        if a not in mdl.images or b not in mdl.images:
            continue
        e = epi(mdl.images, kp, a, b, m, fx)
        if np.isnan(e):
            continue
        E.append(e)
        i, j = sorted((num(names[a]), num(names[b])))
        for lab, A, B in (("250<->300", (250, 300), (300, 350)), ("250<->350", (250, 300), (350, 400)),
                          ("200<->300", (200, 250), (300, 350)), ("400<->550", (400, 450), (550, 600)),
                          ("750<->850", (750, 800), (850, 900))):
            if A[0] <= i < A[1] and B[0] <= j < B[1]:
                blocks[lab].append(e)
    E = np.array(E)
    common = sorted(set(base.images) & set(mdl.images))
    old = np.array([base.images[i].center for i in common])
    new = np.array([mdl.images[i].center for i in common])
    move = np.linalg.norm(old - new, axis=1) * SCALE
    log(f"{label}: 사진 {len(mdl.images)}, 점 {len(mdl.points)}, 재투영 {np.mean([p.error for p in mdl.points.values()]):.2f}px")
    log(f"  다시 방문 짝 {len(E)}: 오차 중앙 {np.median(E):.1f}px, <3px {np.mean(E < 3):.0%}, >10px {np.mean(E > 10):.0%} | "
        + ", ".join(f"{k} {np.median(v):.1f}px({len(v)})" for k, v in sorted(blocks.items())))
    log(f"  처음 위치에서 이동(m): 중앙 {np.median(move):.3f}, 95% {np.percentile(move, 95):.3f}, 최대 {move.max():.2f}")


def run(args, name):
    t = time.time()
    r = runner.run([paths.COLMAP, *map(str, args)], log_file=WORK / f"{name}.log")
    if not r.ok:
        raise SystemExit(f"{name} 실패 {r.code}")
    log(f"{name} 끝 ({(time.time() - t) / 60:.1f}분)")


def iterate(schedule):
    base, K, dist = load_base()
    db = read_db(SRC_DB, K, dist)
    cur = BASE / "colmap" / "sparse_floor" / "0"
    measure(cur, "처음", base, db, K[0, 0])
    start = 1
    while (WORK / f"it{start}_ba").exists():
        cur = WORK / f"it{start}_ba"
        start += 1
    for k, e in enumerate(schedule, start):
        tri, ba = WORK / f"it{k}_tri", WORK / f"it{k}_ba"
        tri.mkdir()
        ba.mkdir()
        ang = 4 if e >= 60 else 3 if e >= 30 else 2
        run(["point_triangulator", "--database_path", WORK / "db_refine.db", "--image_path", BASE / "frames",
             "--input_path", cur, "--output_path", tri, "--clear_points", 1, "--refine_intrinsics", 0,
             "--Mapper.filter_max_reproj_error", e, "--Mapper.tri_merge_max_reproj_error", e,
             "--Mapper.tri_complete_max_reproj_error", e, "--Mapper.tri_create_max_angle_error", ang,
             "--Mapper.tri_continue_max_angle_error", ang, "--Mapper.ba_refine_focal_length", 0,
             "--Mapper.ba_refine_extra_params", 0], f"it{k}_tri")
        run(["bundle_adjuster", "--input_path", tri, "--output_path", ba,
             "--BundleAdjustment.refine_focal_length", 0, "--BundleAdjustment.refine_extra_params", 0,
             "--BundleAdjustment.refine_principal_point", 0, "--BundleAdjustmentCeres.max_num_iterations", 100,
             "--BundleAdjustmentCeres.max_num_images_direct_sparse_cpu_solver", 2000], f"it{k}_ba")
        measure(ba, f"반복 {k} (허용 {e}px)", base, db, K[0, 0])
        cur = ba


def umeyama(X, Y):
    """Y ~= s R X + t"""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / np.mean(np.sum(Xc ** 2, 1))
    return s, R, my - s * R @ mx


def shape(mdl, label):
    """x 3 m 구간마다 바닥 높이·카메라 높이·벽 방향 (모델이 휘었는지)."""
    tr = np.array([len(p.track) for p in mdl.points.values()])
    P = np.array([p.xyz for p in mdl.points.values()])[tr >= 4]
    C = np.array([im.center for im in mdl.images.values()])
    log(f"{label}: x 구간별 바닥 높이 / 카메라 높이 / 벽 방향")
    for a in range(6, 24, 3):
        s_ = (P[:, 0] >= a) & (P[:, 0] < a + 3)
        low = P[s_ & (P[:, 2] > -0.5) & (P[:, 2] < 0.4)]
        if len(low) < 200:
            continue
        h, e = np.histogram(low[:, 2], bins=np.arange(-0.5, 0.41, 0.01))
        fz = e[np.argmax(h)] + 0.005
        cz = C[(C[:, 0] >= a) & (C[:, 0] < a + 3), 2]
        q = P[s_ & (P[:, 2] > fz + 0.4) & (P[:, 2] < fz + 1.9)]
        best = None
        for th in np.arange(-12, 12.01, 0.2):
            c, sn = np.cos(np.radians(th)), np.sin(np.radians(th))
            y = sn * (q[:, 0] - a - 1.5) + c * q[:, 1]
            hh = np.histogram(y, bins=np.arange(y.min(), y.max() + 0.05, 0.05))[0].astype(float)
            sc = (hh ** 2).sum()
            if best is None or sc > best[0]:
                best = (sc, th)
        log(f"   x {a:2d}-{a + 3:2d}: 바닥 z {fz:+.2f}  카메라 {np.median(cz) - fz if len(cz) else float('nan'):.2f}  "
            f"벽 기울기 보정 {best[1]:+.1f}도  (벽 점 {len(q)})")


def finalize(source, out):
    base, K, dist = load_base()
    new = cm.read_model(source)
    ids = sorted(set(base.images) & set(new.images))
    X = np.array([new.images[i].center for i in ids])
    Y = np.array([base.images[i].center for i in ids])
    w = np.ones(len(X), bool)
    for _ in range(6):                        # 크게 움직인 카메라를 빼며 맞춤
        s, R, t = umeyama(X[w], Y[w])
        r = np.linalg.norm(s * X @ R.T + t - Y, axis=1) * SCALE
        w = r <= max(np.percentile(r, 60), 0.1)
    log(f"원래 좌표에 맞춤: 축척 {s:.4f}, 남는 차이(m) 중앙 {np.median(r):.3f}, 95% {np.percentile(r, 95):.3f}, 최대 {r.max():.2f}")
    ali = pair_verify.transform_model(new, s, R, t)
    shape(base, "보정 전")
    shape(ali, "보정 후")
    if out.exists():
        raise SystemExit(f"{out} 가 이미 있음")
    out.mkdir(parents=True)
    cm.write_model(ali, out)
    log(f"저장: {out} (사진 {len(ali.images)}, 점 {len(ali.points)})")
    measure(out, "저장한 모델", base, read_db(SRC_DB, K, dist), K[0, 0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["select", "iterate", "finalize"])
    ap.add_argument("schedule", nargs="*", type=int, help="iterate 의 허용 오차(px) 순서")
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--out", type=Path, help="finalize 결과 폴더 (기본 <work>/final)")
    ap.add_argument("--log", type=Path, help="기록 파일 (기본 <work>/refine.log)")
    a = ap.parse_args()
    WORK = a.work
    LOG = a.log or WORK / "refine.log"
    if a.step == "select":
        select()
    elif a.step == "iterate":
        iterate(a.schedule or [80, 40, 20, 10, 4, 4])
    else:
        finalize(WORK / "it6_ba", a.out or WORK / "final")
