"""합치기 이음부 사진 맞춤 (merge.seam_image_align, 12-04). 두 구간 B -> A 닮음 변환을 사진으로 구함.

왜: 도면(대피도) + 벽 선으로 구간마다 따로 놓으면 이음부에 10~20 cm / 1~2도가 남고 (복도 폭 3.2 vs 2 m, plan_align 축척
x1.12), 촬영 위치 나누기가 바로 이음부에서 잘라 그 계단이 보임 (5090 2차 복도 1+2 "접합부가 이상하게 합쳐짐").
예전 Unity 합치기(place.py + 손 행렬)는 겹침을 남겨 덜 보였음. 여기서는 겹치는 곳 사진으로 B 를 A 모델 좌표에 직접 붙임.

순서 (구간 출력은 읽기만, 임시 작업은 merged/seam_work/<B>__<A>/):
1 고르기   시작 배치(도면·layout.json·손 위치)로 놓은 카메라 중심이 수평 dist 안에서 다른 구간 카메라와 가까운 사진
           (모자라면 두 구간 카메라가 모두 dist 안에 있는 도면 문 근처). 25 cm x 8방향 칸마다 하나, 구간당 max_images 장까지.
2 특징점   seam_work/.../img_a, img_b 로 복사(하드 링크 먼저) 후 feature_extractor 를 구간마다 한 번씩
           (--ImageReader.single_camera 1 이라 모델 카메라마다 폴더를 따로 뽑아 DB 카메라 하나씩). 카메라 값은 각 구간 모델 값으로 sqlite 에서 바꾸고
           prior_focal_length 1 (image_registrator 가 초점거리를 다시 추정하지 않게).
           구간 db.db 특징점은 안 씀: 왜곡 보정 전 프레임 좌표라 학습 좌표 모델(data/ 의 PINHOLE)과 안 맞음. 사진 수십 장이라 새로 뽑아도 짧음.
3 짝       A x B (B 사진마다 수평 dist + 1 m 안·앞 방향 차이 ~107도 안 A 사진 가까운 15장) + A x A·B x B (2 m 안·60도 안 8장)
           -> pairs.txt -> matches_importer --match_type pairs.
4 A 고정   A 사진만 A 모델 자세로 점 없는 모델(init) -> point_triangulator(--refine_intrinsics 0, Mapper.ba_refine_* 0)
           -> image_registrator 가 B 사진을 A 좌표에 붙임 (A 자세는 그대로). 붙은 B 까지 point_triangulator 로 점을 늘려
           image_registrator 를 REG_ROUNDS 번까지 (B 사진이 A 가 본 면을 조금만 볼 때: 합성에서 1번만이면 33장 중 7장).
5 묶음 조정 bundle_adjuster(초점거리·왜곡·주점 고정) -> point_triangulator -> bundle_adjuster (BA_ROUNDS) = 이음부 모델 J.
           한 장씩 붙인 자세(PnP)는 A 가 몇 장으로만 본 먼 점에 붙어 10~20 cm·2~4도 틀림 (합성) -> 조정 뒤 씀. 참고로 기록 direct.
6 맞춤     T_A = (J 의 A 사진 -> A 모델 원래 자세), T_B = (J 의 B 사진 -> B 모델 원래 자세) 를 따로 구해 S = T_A T_B^-1
           (조정이 A 를 조금 움직여도 흡수). fit_sim3: 회전 = 사진별 R R'^T 의 medoid 근처 평균 (곧은 복도여도 굴림이 정해짐),
           그 회전으로 축척·이동 최소제곱, 위치 POS_TOL·회전 ROT_TOL 밖은 빼고 다시. B 쪽 inlier >= min_images,
           inlier 비율 >= 0.5, 두 쪽 잔차 RMS <= max_resid, 퍼짐(표준편차) >= MIN_SPREAD 일 때만 씀.
           시작 배치와 이음부에서 max_change m / MAX_CHANGE_DEG 도 / 축척 MAX_SCALE_RATIO 배 넘게 다르면 안 씀 (대칭 복도 잘못 붙음 방지).
           합성(RESULTS_seam_image.md): 이음부 오차 중앙 약 2 cm (시작 배치와 상관없이, 축척 1% 안팎 남음).
결과 S (4x4) = B 모델 좌표 -> A 모델 좌표. merge 가 M_B = M_A S 로 씀 (B 의 도면 기준 변환·벽 선 맞춤 대신).
같은 입력(두 모델 images.bin, 고른 사진, 설정)이면 result.json 을 다시 씀 (merge 를 손 위치 때문에 다시 돌려도 COLMAP 안 돎).
COLMAP 옵션 이름은 stages/register.py 가 이미 쓰는 것만.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import database, model as cmodel, runner

SEAM_DIR = "seam_work"
VIEW_CELL = 0.25           # 고르기 칸 (m) x 8 방향
PAIR_K_AB = 15
PAIR_K_AA = 8
PAIR_AA_DIST = 2.0
POS_TOL = 0.10             # inlier 위치 허용 (m)
ROT_TOL = 2.0              # inlier 회전 허용 (도)
MIN_SPREAD = 0.5           # inlier 카메라 퍼짐 (중심에서 표준편차, m) 미만이면 축척을 못 믿음
MIN_POINTS = 50            # A 쪽 삼각측량 점이 이보다 적으면 실패
MAX_CHANGE_DEG = 20.0      # 시작 배치와 회전 차이 한도 (도)
MAX_SCALE_RATIO = 1.4      # 시작 배치와 축척 비 한도
BA_ROUNDS = 2              # bundle_adjuster 횟수 (사이에 point_triangulator 로 점 다시)
REG_ROUNDS = 3             # image_registrator 횟수 (사이에 point_triangulator 로 붙은 B 까지 점 만듦)
TIMEOUT = 3600             # COLMAP 명령마다 (초)
VERSION = 4   # 4: 모델 카메라마다 DB 카메라 (12-07)


@dataclass
class Source:
    """구간 하나: 학습 좌표 모델(data_clean, 없으면 data)과 그 사진 폴더."""
    name: str
    model_dir: Path
    image_dir: Path


@dataclass
class Opts:
    dist: float = 3.0              # 이음부 사진: 다른 구간 카메라와 수평 거리 (m, 시작 배치)
    max_images: int = 40           # 구간당 이음부 사진 최대 수
    min_images: int = 6            # 붙은 B 사진 중 inlier 최소 수
    max_resid: float = 0.05        # inlier 위치 잔차 RMS 한도 (m)
    max_change: float = 3.0        # 시작 배치와 이음부 위치 차이 한도 (m)


def section_source(name: str, paths) -> Source | None:
    for root in (paths.data_clean, paths.data):
        try:
            d, _ = cmodel.find_model(root / "sparse" / "0")
        except FileNotFoundError:
            continue
        return Source(name, d, root / "images")
    return None


# ---------------------------------------------------------------- 고르기·짝
def _apply(M, X):
    M = np.asarray(M, float)
    return X @ M[:3, :3].T + M[:3, 3]


def _scale(M) -> float:
    return float(np.cbrt(abs(np.linalg.det(np.asarray(M, float)[:3, :3]))))


def cam_table(m: cmodel.Model) -> tuple[list[str], np.ndarray, np.ndarray, list[int]]:
    """(이름, R_wc (N,3,3), 중심 (N,3), 카메라 id) 이름 순."""
    ims = sorted(m.images.values(), key=lambda im: im.name)
    Rw = np.array([im.R.T for im in ims]).reshape(-1, 3, 3)
    C = np.array([im.center for im in ims]).reshape(-1, 3)
    return [im.name for im in ims], Rw, C, [im.camera_id for im in ims]


def thin(C: np.ndarray, F: np.ndarray, d: np.ndarray, idx: np.ndarray, max_n: int, cell: float = VIEW_CELL) -> np.ndarray:
    """idx 중 수평 cell 칸 x 8 방향마다 다른 구간에 가장 가까운 하나, 그래도 max_n 넘으면 영상(이름) 순으로 고르게."""
    if not len(idx):
        return idx
    order = idx[np.argsort(d[idx], kind="stable")]
    ang = np.floor((np.degrees(np.arctan2(F[order, 1], F[order, 0])) % 360) / 45).astype(int)
    key = np.c_[np.floor(C[order, :2] / cell).astype(int), ang]
    _, first = np.unique(key, axis=0, return_index=True)
    keep = np.sort(order[first])
    if len(keep) > max_n:
        keep = keep[np.round(np.linspace(0, len(keep) - 1, max_n)).astype(int)]
    return keep


def pick_seam(CA: np.ndarray, FA: np.ndarray, CB: np.ndarray, FB: np.ndarray, opts: Opts,
              doors: list | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """도면 좌표(m) 카메라 중심·앞 방향 -> (A 사진 번호, B 사진 번호, 방식)."""
    from scipy.spatial import cKDTree
    dA = cKDTree(CB[:, :2]).query(CA[:, :2])[0]
    dB = cKDTree(CA[:, :2]).query(CB[:, :2])[0]
    ia, ib = np.flatnonzero(dA < opts.dist), np.flatnonzero(dB < opts.dist)
    how = "cameras"
    if (len(ia) < opts.min_images or len(ib) < opts.min_images) and doors:
        best = None
        for did, c in doors:
            ra = np.hypot(CA[:, 0] - c[0], CA[:, 1] - c[1])
            rb = np.hypot(CB[:, 0] - c[0], CB[:, 1] - c[1])
            ja, jb = np.flatnonzero(ra < opts.dist), np.flatnonzero(rb < opts.dist)
            if len(ja) >= opts.min_images and len(jb) >= opts.min_images and (
                    best is None or min(len(ja), len(jb)) > best[0]):
                best = (min(len(ja), len(jb)), did, ja, jb, ra, rb)
        if best is not None:
            _, did, ia, ib, dA, dB = best
            how = f"door {did}"
    return thin(CA, FA, dA, ia, opts.max_images), thin(CB, FB, dB, ib, opts.max_images), how


def make_pairs(CA, FA, CB, FB, dist: float) -> list[tuple[int, int, str]]:
    """(i, j, 'ab'|'aa'|'bb'): ab = A i x B j, aa = A i x A j, bb = B i x B j. 입력은 고른 사진만 (도면 좌표)."""
    out = []
    for j in range(len(CB)):
        r = np.hypot(*(CA[:, :2] - CB[j, :2]).T)
        ok = np.flatnonzero((r < dist + 1.0) & ((FA[:, :2] @ FB[j, :2]) /
                                                 np.maximum(np.linalg.norm(FA[:, :2], axis=1) * np.linalg.norm(FB[j, :2]), 1e-9)
                                                 >= -0.3))
        out += [(int(i), j, "ab") for i in ok[np.argsort(r[ok])][:PAIR_K_AB]]
    for C, F, tag in ((CA, FA, "aa"), (CB, FB, "bb")):
        seen = set()
        for i in range(len(C)):
            r = np.hypot(*(C[:, :2] - C[i, :2]).T)
            cosf = (F[:, :2] @ F[i, :2]) / np.maximum(np.linalg.norm(F[:, :2], axis=1) * np.linalg.norm(F[i, :2]), 1e-9)
            ok = np.flatnonzero((r < PAIR_AA_DIST) & (cosf >= 0.5) & (np.arange(len(C)) != i))
            for k in ok[np.argsort(r[ok])][:PAIR_K_AA]:
                key = (min(i, int(k)), max(i, int(k)))
                if key not in seen:
                    seen.add(key)
                    out.append((key[0], key[1], tag))
    return out


# ---------------------------------------------------------------- 닮음 변환
def _ang(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """회전 사이 각 (도). Ra (N,3,3), Rb (3,3) 또는 (N,3,3)."""
    tr = np.einsum("nij,ij->n", Ra, Rb) if Rb.ndim == 2 else np.einsum("nij,nij->n", Ra, Rb)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def _proj_rot(A: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(A)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def fit_sim3(RwA: np.ndarray, CA: np.ndarray, RwB: np.ndarray, CB: np.ndarray, pos_tol: float = POS_TOL,
             rot_tol: float = ROT_TOL, min_n: int = 3, iters: int = 6) -> tuple[np.ndarray | None, dict]:
    """같은 사진들의 A 좌표 자세 (R_wc, 중심) 와 B 좌표 자세 -> X_A = s R X_B + t 인 4x4.
    회전은 사진별 R_wcA R_wcB^T 들의 medoid 에서 rot_tol 안 평균, 축척·이동은 그 회전으로 중심 최소제곱 (inlier 만).
    pos_tol 은 A 좌표 단위. 돌려줌 (4x4 또는 None, 기록: inlier 번호·잔차)."""
    n = len(CA)
    rec: dict = {"n": int(n)}
    if n < max(min_n, 2):
        return None, {**rec, "reason": f"사진 {n}장 (최소 {max(min_n, 2)})"}
    Ri = np.einsum("nij,nkj->nik", RwA, RwB)
    D = np.array([_ang(Ri, Ri[k]) for k in range(n)])
    R = _proj_rot(Ri[int(np.argmin(np.median(D, 1)))])
    inl_r = _ang(Ri, R) < rot_tol
    if inl_r.sum() < min_n:
        return None, {**rec, "reason": f"회전이 맞는 사진 {int(inl_r.sum())}장"}
    R = _proj_rot(Ri[inl_r].sum(0))
    BR = CB @ R.T
    iu, ju = np.triu_indices(n, 1)
    ok = inl_r[iu] & inl_r[ju]
    db = np.linalg.norm(BR[iu] - BR[ju], axis=1)
    da = np.linalg.norm(CA[iu] - CA[ju], axis=1)
    big = ok & (db > max(1e-9, 0.3 * np.median(db[ok]) if ok.any() else 0))
    if not big.any():
        return None, {**rec, "reason": "카메라가 한 점에 모임 (축척 못 정함)"}
    s = float(np.median(da[big] / db[big]))
    t = np.median(CA - s * BR, 0)
    inl = inl_r.copy()
    for _ in range(iters):
        res = np.linalg.norm(CA - (s * BR + t), axis=1)
        new = inl_r & (res < pos_tol)
        if new.sum() < min_n:
            return None, {**rec, "reason": f"위치가 맞는 사진 {int(new.sum())}장 (허용 {pos_tol:.3g})",
                          "res_median": float(np.median(res))}
        Rn = _proj_rot(Ri[new].sum(0))
        BRn = CB @ Rn.T
        a0, b0 = CA[new].mean(0), BRn[new].mean(0)
        bc = BRn[new] - b0
        den = float((bc * bc).sum())
        if den < 1e-12:
            return None, {**rec, "reason": "inlier 카메라가 한 점에 모임"}
        s = float(((CA[new] - a0) * bc).sum() / den)
        t = a0 - s * b0
        R, BR = Rn, BRn
        if np.array_equal(new, inl):
            break
        inl = new
    res = np.linalg.norm(CA - (s * BR + t), axis=1)
    rr = _ang(Ri, R)
    S = np.eye(4)
    S[:3, :3] = s * R
    S[:3, 3] = t
    rec.update(inliers=int(inl.sum()), inlier_idx=np.flatnonzero(inl).tolist(), scale=s,
               res_rms=float(np.sqrt(np.mean(res[inl] ** 2))), res_median=float(np.median(res[inl])),
               res_max=float(res[inl].max()), rot_median_deg=float(np.median(rr[inl])), rot_max_deg=float(rr[inl].max()),
               spread=float(np.sqrt(np.sum(CA[inl].var(0)))))
    return S, rec


def compare(S_new: np.ndarray, S_old: np.ndarray, MA: np.ndarray, p_b: np.ndarray) -> dict:
    """B 모델 -> 도면 좌표 두 변환 (MA S_new, MA S_old) 차이: 이음부 점 p_b 위치(m), 회전·수평 회전·축척 비."""
    Mn, Mo = np.asarray(MA) @ S_new, np.asarray(MA) @ S_old
    sn, so = _scale(Mn), _scale(Mo)
    dR = (Mn[:3, :3] / sn) @ (Mo[:3, :3] / so).T
    yaw = math.degrees(math.atan2(dR[1, 0], dR[0, 0]))
    rot = float(_ang(dR[None], np.eye(3))[0])
    return {"shift_m": round(float(np.linalg.norm(_apply(Mn, p_b) - _apply(Mo, p_b))), 4),
            "dz_m": round(float((_apply(Mn, p_b) - _apply(Mo, p_b))[2]), 4),
            "rot_deg": round(rot, 3), "yaw_deg": round(yaw, 3), "scale_ratio": round(sn / so, 5)}


# ---------------------------------------------------------------- DB·파일
def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def flat(name: str) -> str:
    return name.replace("\\", "__").replace("/", "__")


def set_camera(db: Path, camera_id: int, cam: cmodel.Camera) -> None:
    """DB 카메라 값을 모델 카메라로 (COLMAP 4.2.1 cameras 표: model, width, height, params f64, prior_focal_length)."""
    with closing(sqlite3.connect(str(db))) as c, c:
        c.execute("UPDATE cameras SET model=?, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=?",
                  (int(cam.model), int(cam.width), int(cam.height), np.asarray(cam.params, np.float64).tobytes(),
                   int(camera_id)))


def db_camera_size(db: Path, camera_id: int) -> tuple[int, int] | None:
    with closing(sqlite3.connect(str(db))) as c:
        r = c.execute("SELECT width, height FROM cameras WHERE camera_id=?", (int(camera_id),)).fetchone()
    return None if r is None else (int(r[0]), int(r[1]))


def _sha(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- 한 쌍
def align_pair(exe: str | None, a: Source, b: Source, MA: np.ndarray, MB: np.ndarray, work: Path, opts: Opts,
               log=lambda m: None, extract_args=(), match_args=(), doors: list | None = None,
               ) -> tuple[np.ndarray | None, dict]:
    """B -> A 모델 좌표 닮음 변환 (4x4) 과 기록. MA, MB = 시작 배치 (모델 -> 도면 좌표). doors = [(id, (x, y))]."""
    t0 = time.time()
    rec: dict = {"ref": a.name, "applied": False}
    if not exe:
        return None, {**rec, "reason": "COLMAP 없음 (tools.colmap)"}
    try:
        ma, mb = cmodel.read_model(a.model_dir), cmodel.read_model(b.model_dir)
    except (FileNotFoundError, OSError, ValueError) as e:
        return None, {**rec, "reason": f"모델 읽기 실패 {e}"}
    na, RwA, CA, cidA = cam_table(ma)
    nb, RwB, CB, cidB = cam_table(mb)
    if len(na) < opts.min_images or len(nb) < opts.min_images:
        return None, {**rec, "reason": f"모델 사진 수 부족 ({len(na)}, {len(nb)})"}
    PA, PB = _apply(MA, CA), _apply(MB, CB)
    FA = RwA[:, :, 2] @ np.asarray(MA, float)[:3, :3].T
    FB = RwB[:, :, 2] @ np.asarray(MB, float)[:3, :3].T
    ia, ib, how = pick_seam(PA, FA, PB, FB, opts, doors)
    rec.update(how=how, images_a=int(len(ia)), images_b=int(len(ib)))
    if len(ia) < opts.min_images or len(ib) < opts.min_images:
        return None, {**rec, "reason": f"이음부 사진 부족 (A {len(ia)}, B {len(ib)}, 최소 {opts.min_images}, "
                                       f"카메라 사이 {opts.dist} m 안)"}
    miss = [n for n, src in [(na[i], a) for i in ia] + [(nb[j], b) for j in ib] if not (src.image_dir / n).is_file()]
    if miss:
        return None, {**rec, "reason": f"사진 없음 {len(miss)}장 (예: {miss[0]})"}
    # 구간 모델 카메라마다 DB 카메라 하나 (같이 학습 묶음 corridor12 는 c1_·c2_ 카메라 둘, 12-07 final_v2)
    grpA = {int(c): [i for i in ia if cidA[i] == c] for c in sorted({cidA[i] for i in ia})}
    grpB = {int(c): [j for j in ib if cidB[j] == c] for c in sorted({cidB[j] for j in ib})}
    rec["cameras"] = [len(grpA), len(grpB)]
    key = hashlib.sha1(json.dumps({"v": VERSION, "exe": str(exe), "a": _sha(a.model_dir / "images.bin") if (a.model_dir / "images.bin").exists() else str(a.model_dir),
                                   "b": _sha(b.model_dir / "images.bin") if (b.model_dir / "images.bin").exists() else str(b.model_dir),
                                   "ia": [na[i] for i in ia], "ib": [nb[j] for j in ib],
                                   "cam": [[ma.cameras[c].params.tolist() for c in grpA], [mb.cameras[c].params.tolist() for c in grpB]],
                                   "o": [opts.min_images, opts.max_resid], "x": [list(map(str, extract_args)),
                                                                                  list(map(str, match_args))]},
                                  sort_keys=True).encode()).hexdigest()
    res_f = work / "result.json"
    if res_f.exists():
        try:
            old = json.loads(res_f.read_text(encoding="utf-8"))
            if old.get("key") == key and "rec" in old:
                S = None if old.get("S") is None else np.asarray(old["S"], float)
                r = dict(old["rec"])
                if S is not None:
                    r["vs_start"] = compare(S, np.linalg.inv(MA) @ MB, MA, CB[ib].mean(0))
                    S, r = _judge(S, r, opts)
                r["cached"] = True
                log(f"이음부 사진 맞춤 {b.name} -> {a.name}: 이전 결과 다시 씀 ({res_f})")
                return S, {**rec, **r}
        except (ValueError, KeyError, TypeError):
            pass
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)            # 이 merge 의 임시 결과 (구간 출력 아님)
    work.mkdir(parents=True, exist_ok=True)
    clog = work / "colmap.log"

    def colmap(*args) -> runner.ToolResult:
        log(f"이음부 사진 맞춤 {b.name} -> {a.name}: COLMAP {args[0]}")
        return runner.run([exe, *args], log_file=clog, timeout=TIMEOUT)

    def fail(msg: str, cache: bool = True) -> tuple[None, dict]:
        """cache: 같은 입력이면 다시 해도 같을 실패만 result.json 에 (COLMAP 명령 실패는 경로·설치를 고치면 달라지므로 안 남김)."""
        r = {**rec, "reason": f"{msg} (COLMAP 출력: {clog})", "seconds": round(time.time() - t0, 1)}
        if cache:
            _save(res_f, key, None, r)
        return None, r

    dirs = {"a": work / "img_a", "b": work / "img_b", "all": work / "img_all"}
    dirs["all"].mkdir()
    for tag, src, names, idx in (("a", a, na, ia), ("b", b, nb, ib)):
        dirs[tag].mkdir()
        for i in idx:
            _link(src.image_dir / names[i], dirs[tag] / f"{tag}__{flat(names[i])}")
            _link(src.image_dir / names[i], dirs["all"] / f"{tag}__{flat(names[i])}")
    db = work / "db.db"
    dbcam: dict[tuple[str, int], int] = {}
    for tag, m, src, names, grp in (("a", ma, a, na, grpA), ("b", mb, b, nb, grpB)):
        for c, idx in grp.items():
            cam = m.cameras[c]
            gdir = work / f"img_{tag}_cam{c}"
            gdir.mkdir()
            for i in idx:
                _link(src.image_dir / names[i], gdir / f"{tag}__{flat(names[i])}")
            r = colmap("feature_extractor", "--database_path", db, "--image_path", gdir,
                       "--ImageReader.single_camera", "1", "--ImageReader.camera_model", cmodel.CAM_NAMES[cam.model],
                       *map(str, extract_args))
            if not r.ok:
                return fail(f"feature_extractor 실패 ({tag} 카메라 {c}, 코드 {r.code})", cache=False)
            ids = database.read_images(db)
            got = {ids.get(f"{tag}__{flat(names[i])}") for i in idx}
            if None in got:
                return fail(f"DB 에 없는 사진 (특징점 뽑기 실패, {tag} 카메라 {c})")
            dc = {v[1] for v in got}
            if len(dc) != 1 or dc & set(dbcam.values()):
                return fail(f"DB 카메라가 모델 카메라마다 하나가 아님 ({tag} 카메라 {c}: {sorted(dc)})")
            cid = dc.pop()
            if db_camera_size(db, cid) != (cam.width, cam.height):
                return fail(f"{tag} 카메라 {c} 사진 크기 {db_camera_size(db, cid)} 가 모델 카메라 {cam.width}x{cam.height} 와 다름")
            set_camera(db, cid, cam)
            dbcam[(tag, c)] = cid
    ids = database.read_images(db)
    a_ids = {na[i]: ids.get(f"a__{flat(na[i])}") for i in ia}
    b_ids = {nb[j]: ids.get(f"b__{flat(nb[j])}") for j in ib}
    pa, pb = PA[ia], PB[ib]
    pairs = make_pairs(pa, FA[ia], pb, FB[ib], opts.dist)
    lines = []
    for i, j, kind in pairs:
        n1 = f"b__{flat(nb[ib[i]])}" if kind == "bb" else f"a__{flat(na[ia[i]])}"
        n2 = f"a__{flat(na[ia[j]])}" if kind == "aa" else f"b__{flat(nb[ib[j]])}"
        lines.append(f"{n1} {n2}\n")
    (work / "pairs.txt").write_text("".join(lines), encoding="utf-8")
    rec["pairs"] = {t: sum(1 for p in pairs if p[2] == t) for t in ("ab", "aa", "bb")}
    r = colmap("matches_importer", "--database_path", db, "--match_list_path", work / "pairs.txt", "--match_type", "pairs",
               *map(str, match_args))
    if not r.ok:
        return fail(f"matches_importer 실패 (코드 {r.code})", cache=False)
    cams = {}
    for c in grpA:
        cam, d = ma.cameras[c], dbcam[("a", c)]
        cams[d] = cmodel.Camera(d, cam.model, cam.width, cam.height, np.asarray(cam.params, float))
    by_name = {im.name: im for im in ma.images.values()}
    images = {}
    for i in ia:
        iid = a_ids[na[i]][0]
        src = by_name[na[i]]
        images[iid] = cmodel.Image(iid, np.asarray(src.q, float), np.asarray(src.t, float), dbcam[("a", int(cidA[i]))],
                                   f"a__{flat(na[i])}")
    cmodel.write_model(cmodel.Model(cams, images, {}), work / "init")
    (work / "tri").mkdir()
    r = colmap("point_triangulator", "--database_path", db, "--image_path", dirs["a"], "--input_path", work / "init",
               "--output_path", work / "tri", "--clear_points", "1", "--refine_intrinsics", "0",
               "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0")
    if not (r.ok and (work / "tri" / "images.bin").exists()):
        return fail(f"point_triangulator 실패 (코드 {r.code})", cache=False)
    tri = cmodel.read_model(work / "tri")
    rec["points_a"] = tri.num_points
    if tri.num_points < MIN_POINTS:
        return fail(f"A 이음부 삼각측량 점 {tri.num_points}개 (최소 {MIN_POINTS})")
    # B 를 붙이고 -> 붙은 B 까지 다시 삼각측량 -> 더 붙이기 (B 사진이 A 가 본 면을 조금만 볼 때 넓혀 감, 자세는 안 바뀜)
    cur, reg_dir, nreg = work / "tri", None, -1
    for k in range(1, REG_ROUNDS + 1):
        rd = work / f"reg{k}"
        rd.mkdir()
        r = colmap("image_registrator", "--database_path", db, "--input_path", cur, "--output_path", rd)
        if not (r.ok and (rd / "images.bin").exists()):
            if reg_dir is None:
                return fail(f"image_registrator 실패 (코드 {r.code})", cache=False)
            break
        m = cmodel.read_model(rd)
        n = sum(1 for im in m.images.values() if im.name.startswith("b__") and _registered(m, im))
        rec.setdefault("registered_rounds", []).append(n)
        if n <= nreg:
            break
        reg_dir, nreg = rd, n
        if k == REG_ROUNDS or n >= len(ib):
            break
        td = work / f"tri{k + 1}"
        td.mkdir()
        r = colmap("point_triangulator", "--database_path", db, "--image_path", dirs["all"], "--input_path", rd,
                   "--output_path", td, "--clear_points", "1", "--refine_intrinsics", "0",
                   "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0")
        if not (r.ok and (td / "images.bin").exists()):
            break
        cur = td
    reg = cmodel.read_model(reg_dir)
    byname = {im.name: im for im in reg.images.values()}
    # A 자세는 그대로여야 함 (고정 확인)
    moved = [float(np.linalg.norm(byname[f"a__{flat(na[i])}"].center - CA[i])) for i in ia
             if f"a__{flat(na[i])}" in byname]
    rec["a_moved_max"] = round(max(moved) * _scale(MA), 5) if moved else None
    got = [j for j in ib if f"b__{flat(nb[j])}" in byname and _registered(reg, byname[f"b__{flat(nb[j])}"])]
    rec["registered_b"] = len(got)
    if len(got) < opts.min_images:
        return fail(f"A 에 붙은 B 사진 {len(got)}장 (최소 {opts.min_images})")
    sA, sB = _scale(MA), _scale(MB)
    # (참고) 붙인 자세 그대로: 사진 한 장씩 PnP 라 먼 점만 보는 사진은 10~20 cm·2~4도 틀림 (합성)
    _, drec = _fit_side(reg, "b", nb, got, RwB, CB, POS_TOL / sB, opts.min_images)
    S0 = None
    if drec.get("S") is not None:
        S0 = np.linalg.inv(drec.pop("S"))      # (B 모델 -> reg = A 모델)
        rec["direct"] = {**_side_rec(drec, sB, len(got)), "scale_b_to_a": round(_scale(S0), 6)}
    # 묶음 조정: A·B 자세·점을 함께 (초점거리 등 고정) -> 조정 모델 J. A 원래 자세 <- J, B 원래 자세 <- J 를 따로 맞춰 잇기
    #   S = T_A T_B^-1. 조정이 A 를 조금 움직여도(기준 자유도) 두 맞춤이 흡수. A 쪽 잔차 = A 모델과 이음부 사진의 불일치
    cur = reg_dir
    for k in range(1, BA_ROUNDS + 1):
        bd = work / f"ba{k}"
        bd.mkdir()
        r = colmap("bundle_adjuster", "--input_path", cur, "--output_path", bd, "--BundleAdjustment.refine_focal_length", "0",
                   "--BundleAdjustment.refine_extra_params", "0", "--BundleAdjustment.refine_principal_point", "0",
                   "--BundleAdjustmentCeres.max_num_iterations", "100")
        if not (r.ok and (bd / "images.bin").exists()):
            if k == 1:
                return fail(f"bundle_adjuster 실패 (코드 {r.code})", cache=False)
            break
        cur = bd
        if k < BA_ROUNDS:
            td = work / f"ba{k}_tri"
            td.mkdir()
            r = colmap("point_triangulator", "--database_path", db, "--image_path", dirs["all"], "--input_path", bd,
                       "--output_path", td, "--clear_points", "1", "--refine_intrinsics", "0",
                       "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0")
            if not (r.ok and (td / "images.bin").exists()):
                break
            cur = td
    J = cmodel.read_model(cur)
    jn = {im.name for im in J.images.values() if _registered(J, im)}
    ja = [i for i in ia if f"a__{flat(na[i])}" in jn]
    jb = [j for j in got if f"b__{flat(nb[j])}" in jn]
    TA, arec = _fit_side(J, "a", na, ja, RwA, CA, POS_TOL / sA, opts.min_images)
    TB, brec = _fit_side(J, "b", nb, jb, RwB, CB, POS_TOL / sB, opts.min_images)
    if TA is None or TB is None:
        return fail(f"묶음 조정 뒤 맞춤 못 함: A {arec.get('reason', '-')}, B {brec.get('reason', '-')}")
    S = TA @ np.linalg.inv(TB)
    arec.pop("S", None)
    brec.pop("S", None)
    ra, rb = _side_rec(arec, sA, len(ja)), _side_rec(brec, sB, len(jb))
    r = {**rec, "inliers": rb["inliers"], "inlier_frac": rb["inlier_frac"],
         "resid_cm": {k: round(max(ra["resid_cm"][k], rb["resid_cm"][k]), 2) for k in ("rms", "median", "max")},
         "resid_deg": {k: round(max(ra["resid_deg"][k], rb["resid_deg"][k]), 3) for k in ("median", "max")},
         "spread_m": min(ra["spread_m"], rb["spread_m"]), "a_side": ra, "b_side": rb,
         "scale_b_to_a": round(_scale(S), 6),
         "outliers": [nb[jb[k]] for k in range(len(jb)) if k not in set(brec["inlier_idx"])][:20],
         "b_to_a_4x4": [[round(float(v), 9) for v in row] for row in S], "seconds": round(time.time() - t0, 1)}
    if S0 is not None:
        r["direct"]["vs_ba"] = compare(S0, S, MA, CB[ib].mean(0))
    _save(res_f, key, S, r)
    r["vs_start"] = compare(S, np.linalg.inv(MA) @ MB, MA, CB[ib].mean(0))
    return _judge(S, r, opts)


def _fit_side(J: cmodel.Model, tag: str, names: list[str], idx: list[int], Rw: np.ndarray, C: np.ndarray,
              pos_tol: float, min_n: int) -> tuple[np.ndarray | None, dict]:
    """J 의 그 구간 사진 자세 -> 원래 모델 자세 닮음 변환 (원래 = T J)."""
    byname = {im.name: im for im in J.images.values()}
    ims = [byname[f"{tag}__{flat(names[i])}"] for i in idx]
    if len(ims) < max(min_n, 2):
        return None, {"reason": f"사진 {len(ims)}장"}
    T, rec = fit_sim3(Rw[idx], C[idx], np.array([im.R.T for im in ims]), np.array([im.center for im in ims]),
                      pos_tol=pos_tol, min_n=min_n)
    rec["S"] = T
    return T, rec


def _side_rec(f: dict, s: float, n: int) -> dict:
    """fit_sim3 기록 -> layout.json 용 (원래 모델 단위 x s = m)."""
    return {"images": n, "inliers": f["inliers"], "inlier_frac": round(f["inliers"] / max(n, 1), 3),
            "resid_cm": {"rms": round(100 * f["res_rms"] * s, 2), "median": round(100 * f["res_median"] * s, 2),
                         "max": round(100 * f["res_max"] * s, 2)},
            "resid_deg": {"median": round(f["rot_median_deg"], 3), "max": round(f["rot_max_deg"], 3)},
            "spread_m": round(f["spread"] * s, 3)}


def _registered(reg: cmodel.Model, im: cmodel.Image) -> bool:
    """image_registrator 결과에서 자세가 생긴 사진인지. frames.bin 이 있으면 그 사진이 든 프레임이 있는지,
    없으면 images.bin 에 있으면 등록으로 봄 (COLMAP 은 등록된 것만 씀)."""
    if reg.frames is None:
        return True
    return any(st == cmodel.SENSOR_CAMERA and did == im.id for fr in reg.frames for st, _, did in fr.data)


def _judge(S: np.ndarray, r: dict, opts: Opts) -> tuple[np.ndarray | None, dict]:
    r = dict(r)
    vs = r.get("vs_start", {})
    why = []
    if r["inliers"] < opts.min_images:
        why.append(f"inlier {r['inliers']} < {opts.min_images}")
    if r["inlier_frac"] < 0.5:
        why.append(f"inlier 비율 {r['inlier_frac']} < 0.5")
    if r["resid_cm"]["rms"] > 100 * opts.max_resid:
        why.append(f"잔차 RMS {r['resid_cm']['rms']} cm > {100 * opts.max_resid:g}")
    if r["spread_m"] < MIN_SPREAD:
        why.append(f"카메라 퍼짐 {r['spread_m']} m < {MIN_SPREAD}")
    if vs and vs["shift_m"] > opts.max_change:
        why.append(f"시작 배치와 이음부 {vs['shift_m']} m 차이 > {opts.max_change}")
    if vs and vs["rot_deg"] > MAX_CHANGE_DEG:
        why.append(f"시작 배치와 회전 {vs['rot_deg']}도 차이 > {MAX_CHANGE_DEG}")
    if vs and not (1 / MAX_SCALE_RATIO <= vs["scale_ratio"] <= MAX_SCALE_RATIO):
        why.append(f"시작 배치와 축척 비 {vs['scale_ratio']}")
    if why:
        r.update(applied=False, reason="안 씀: " + ", ".join(why))
        return None, r
    r.update(applied=True)
    r.pop("reason", None)
    return S, r


def _save(f: Path, key: str, S, r: dict) -> None:
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"key": key, "S": None if S is None else np.asarray(S).tolist(),
                                 "rec": {k: v for k, v in r.items() if k not in ("applied", "vs_start", "cached")}},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass
