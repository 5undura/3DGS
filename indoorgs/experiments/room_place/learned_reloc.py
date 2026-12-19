"""Place a room in the corridor with a learned matcher (RoMa): relocalize the room video's corridor frames.

Why: corridor_match (wall-slice matching) leaves room4/room5 ambiguous - corridor doors repeat ~2.8 m apart, so the
wall shape fits several spots. Seam image alignment (seam_register, SIFT) attaches only 0-7 room images (white
walls). What tells the right door from its neighbor is the context around it (room signs, extinguishers, the far
corridor end, several doors seen at a slant), which needs image matching that works on low-texture walls.

romatch (RoMa, https://github.com/Parskatt/RoMa) is MIT-licensed (its DINOv2 backbone Apache-2.0) and is not
included: install it yourself for the match step.

Three steps (only `match` needs the GPU / torch / romatch):

  pairs  room frames (start/end corridor runs from the corridor_match json, thinned to --max-b per run) x corridor
         frames near where EVERY candidate (and the optional fake +-shift candidates) puts them -> pairs.json
  match  RoMa on each pair -> matches/<i>.npz (xyA, xyB in original pixels, certainty)
  solve  (a) score each candidate with its pose held fixed: share of confident matches with Sampson error < --px
         (no RANSAC freedom - a wrong door gives a self-consistent but different relative pose, so its far
         context matches miss the predicted epipolar lines)
         (b) direct relocalization: per pair essential matrix -> relative rotation + direction; each room frame's
         center = intersection of the direction lines from 2+ corridor cameras, rotation = robust mean; then
         seam_register.fit_sim3 (room model -> corridor model) and a planar (yaw, dx, dy) fit in building
         coordinates (scale stays fixed: rooms are scaled by camera height and manual_offset has no scale)
         Decision: best real candidate >= --min-ratio x the next one, the direct result within --pos-tol of that
         candidate, start and end runs within --pos-tol of each other. Otherwise "unresolved".

Frames: everything is in the coordinates of the layout corridor_match used (layout_merge1.json in final_v3, before
any manual_offset). Using a layout that already has a manual_offset applied would apply the offset twice.

  python learned_reloc.py pairs --project <project> --room room6 --match-json match2/room6.json \
      --layout layout_merge1.json --fake-shift 2.8 --out reloc/room6
  python learned_reloc.py match --pairs reloc/room6/pairs.json            (venv with torch + romatch)
  python learned_reloc.py solve --pairs reloc/room6/pairs.json [--write-manual]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from indoorgs import seams  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402
from indoorgs.colmap.seam_register import _ang, _proj_rot, fit_sim3, thin  # noqa: E402

VERSION = 1


# ---------------------------------------------------------------- geometry
def apply(M, P):
    M = np.asarray(M, float)
    return np.asarray(P, float) @ M[:3, :3].T + M[:3, 3]


def sim_parts(T):
    """4x4 similarity -> (scale, rotation)."""
    T = np.asarray(T, float)
    s = float(np.cbrt(abs(np.linalg.det(T[:3, :3]))))
    return s, _proj_rot(T[:3, :3] / s)


def move_poses(T, Rw, C):
    """Camera poses (R_wc, centers) under a similarity T."""
    _, R = sim_parts(T)
    return np.einsum("ij,njk->nik", R, Rw), apply(T, C)


def cand_matrix(yaw_deg, t, pivot):
    """Building-plane move of a candidate (same as merge.manual_matrix)."""
    M = seams.rot_z(float(yaw_deg), (float(pivot[0]), float(pivot[1]), 0.0))
    M[0, 3] += float(t[0])
    M[1, 3] += float(t[1])
    return M


def rel_pose(RwA, CA, RwB, CB):
    """x_B = R x_A + t (camera coordinates) from world poses."""
    R = RwB.T @ RwA
    t = RwB.T @ (CA - CB)
    return R, t


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def sampson(E, xa, xb):
    """Sampson distance (normalized image units) of x_b^T E x_a = 0; xa, xb (N,2) normalized coordinates."""
    a = np.c_[xa, np.ones(len(xa))]
    b = np.c_[xb, np.ones(len(xb))]
    Ea = a @ E.T
    Etb = b @ E
    num = np.einsum("ij,ij->i", b, Ea) ** 2
    den = Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-18))


def normalize(xy, K):
    return (np.asarray(xy, float) - [K[2], K[3]]) / [K[0], K[1]]


def intersect_lines(P, D):
    """Least-squares point closest to lines P + l D (D unit). Returns (point, rms distance, min pair angle deg)."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for p, d in zip(P, D):
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ p
    X = np.linalg.lstsq(A, b, rcond=None)[0]
    res = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - p)) for p, d in zip(P, D)]
    ang = max((math.degrees(math.acos(min(1.0, abs(float(D[i] @ D[j])))))
               for i in range(len(D)) for j in range(i + 1, len(D))), default=0.0)
    return X, float(np.sqrt(np.mean(np.square(res)))), ang


def planar_fit(P, Q, pivot, yaw_deg=None):
    """2D rigid fit (no scale) Q ~ R (P - pivot) + pivot + d -> (yaw deg, d, rms). yaw_deg given: shift only."""
    P2, Q2 = np.asarray(P, float)[:, :2], np.asarray(Q, float)[:, :2]
    pm, qm = P2.mean(0), Q2.mean(0)
    H = (P2 - pm).T @ (Q2 - qm)
    yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1]) if yaw_deg is None else math.radians(yaw_deg)
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    pv = np.asarray(pivot, float)[:2]
    d = qm - pv - R @ (pm - pv)
    res = np.linalg.norm((P2 - pv) @ R.T + pv + d - Q2, axis=1)
    return math.degrees(yaw), d, float(np.sqrt(np.mean(res ** 2)))


# ---------------------------------------------------------------- sections
def sec_root(project: Path, name: str) -> Path:
    for d in ("data_clean", "data"):
        if (project / "sections" / name / d / "sparse" / "0").exists():
            return project / "sections" / name / d
    raise FileNotFoundError(f"{name}: no data_clean/data sparse/0 under {project / 'sections' / name}")


def intrinsics(cam: cm.Camera) -> list[float]:
    p = [float(v) for v in cam.params]
    if cam.model in (0, 2, 3, 8, 9):          # SIMPLE_*: f, cx, cy, ...
        return [p[0], p[0], p[1], p[2]]
    return [p[0], p[1], p[2], p[3]]           # PINHOLE / OPENCV / ...: fx, fy, cx, cy, ...


def load_section(project: Path, name: str) -> dict:
    root = sec_root(project, name)
    m = cm.read_model(root / "sparse" / "0")
    ims = sorted(m.images.values(), key=lambda im: im.name)
    models = {m.cameras[im.camera_id].model for im in ims}
    return {"root": root, "names": [im.name for im in ims],
            "Rw": np.array([im.R.T for im in ims]).reshape(-1, 3, 3),
            "C": np.array([im.center for im in ims]).reshape(-1, 3),
            "K": [intrinsics(m.cameras[im.camera_id]) for im in ims],
            "size": [(m.cameras[im.camera_id].width, m.cameras[im.camera_id].height) for im in ims],
            "distorted": sorted(cm.CAM_NAMES[k] for k in models if k not in (0, 1))}


def corridor_axis(Cb_ref: np.ndarray, pivot, r=4.0) -> np.ndarray:
    """Main horizontal direction of the corridor cameras near pivot (building coordinates)."""
    P = Cb_ref[np.hypot(Cb_ref[:, 0] - pivot[0], Cb_ref[:, 1] - pivot[1]) < r][:, :2]
    if len(P) < 3:
        P = Cb_ref[:, :2]
    w, v = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    return v[:, -1]


# ---------------------------------------------------------------- pairs
def cmd_pairs(a) -> int:
    lay = json.loads(a.layout.read_text(encoding="utf-8-sig"))["sections"]
    Mref, Mroom = np.array(lay[a.ref]["matrix_4x4"]), np.array(lay[a.room]["matrix_4x4"])
    mj = json.loads(a.match_json.read_text(encoding="utf-8-sig"))
    ref, room = load_section(a.project, a.ref), load_section(a.project, a.room)
    for s, n in ((ref, a.ref), (room, a.room)):
        if s["distorted"]:
            print(f"warning: {n} camera models {s['distorted']}: distortion ignored (expects undistorted data_clean)")
    crun = mj["candidates"]["run"]
    pivot = mj["runs"][crun]["pivot"]
    cands = [{"k": str(c["k"]), "yaw": c["yaw"], "t": c["t"], "fake": False, "score_cm": c.get("score")}
             for c in mj["candidates"]["list"]]
    RwA_b, CA_b = move_poses(Mref, ref["Rw"], ref["C"])          # corridor cameras, building coordinates
    if a.fake_shift:
        ax = corridor_axis(CA_b, pivot)
        for c in [c for c in cands if not c["fake"]][:1]:
            for sgn in (1, -1):
                cands.append({"k": f"fake{'+' if sgn > 0 else '-'}", "yaw": c["yaw"], "fake": True,
                              "t": [round(c["t"][0] + sgn * a.fake_shift * ax[0], 3),
                                    round(c["t"][1] + sgn * a.fake_shift * ax[1], 3)]})
    runs = {n: r for n, r in mj["runs"].items() if n in ("start", "end") and "frames" in r}
    if not runs:
        print("ERROR: no start/end run in the corridor_match json")
        return 2
    FA = RwA_b[:, :, 2]
    b_idx, b_run = [], {}
    for n, r in runs.items():
        idx = np.arange(r["frames"][0], r["frames"][1] + 1)
        idx = idx[idx < len(room["names"])]
        keep = thin(room["C"], room["Rw"][:, :, 2], np.zeros(len(room["C"])), idx, a.max_b)
        for i in keep:
            b_run.setdefault(int(i), n)
        b_idx += [int(i) for i in keep]
    b_idx = sorted(set(b_idx))
    pairs: dict[tuple[int, int], set] = {}
    cosmax = math.cos(math.radians(a.ang))
    for c in cands:
        Mc = cand_matrix(c["yaw"], c["t"], pivot) @ Mroom
        RwB_b, CB_b = move_poses(Mc, room["Rw"][b_idx], room["C"][b_idx])
        for j, bi in enumerate(b_idx):
            d = np.hypot(CA_b[:, 0] - CB_b[j, 0], CA_b[:, 1] - CB_b[j, 1])
            ok = np.flatnonzero((d < a.dist) & (FA @ RwB_b[j][:, 2] > cosmax))
            for ai in ok[np.argsort(d[ok])][: a.per_cand]:
                pairs.setdefault((int(ai), bi), set()).add(c["k"])
    used_a = sorted({p[0] for p in pairs})
    rec = {"version": VERSION, "project": str(a.project), "room": a.room, "ref": a.ref, "layout": str(a.layout),
           "match_json": str(a.match_json), "pivot": pivot, "cand_run": crun, "candidates": cands,
           "Mref": Mref.tolist(), "Mroom": Mroom.tolist(),
           "ref_images": {ref["names"][i]: {"path": str(ref["root"] / "images" / ref["names"][i]), "K": ref["K"][i],
                                            "size": ref["size"][i], "Rw": ref["Rw"][i].tolist(),
                                            "C": ref["C"][i].tolist()} for i in used_a},
           "room_images": {room["names"][i]: {"path": str(room["root"] / "images" / room["names"][i]),
                                              "K": room["K"][i], "size": room["size"][i], "run": b_run[i],
                                              "Rw": room["Rw"][i].tolist(), "C": room["C"][i].tolist()}
                           for i in b_idx},
           "pairs": [[ref["names"][ai], room["names"][bi], sorted(ks)] for (ai, bi), ks in sorted(pairs.items())]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pairs.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    per = {c["k"]: sum(c["k"] in ks for ks in pairs.values()) for c in cands}
    print(f"{a.room}: {len(b_idx)} room frames ({', '.join(f'{n} {sum(v == n for v in b_run.values())}' for n in runs)})"
          f", {len(used_a)} corridor frames, {len(pairs)} pairs (per candidate {per}) -> {a.out / 'pairs.json'}")
    missing = [p for p in [*(v['path'] for v in rec['ref_images'].values()),
                           *(v['path'] for v in rec['room_images'].values())] if not Path(p).exists()]
    if missing:
        print(f"warning: {len(missing)} image files missing, e.g. {missing[0]}")
    return 0 if pairs else 2


# ---------------------------------------------------------------- match (GPU)
def cmd_match(a) -> int:
    rec = json.loads(a.pairs.read_text(encoding="utf-8"))
    out = a.out or a.pairs.parent / "matches"
    out.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        import romatch
    except ImportError as e:
        print(f"ERROR: {e} - run this step in the RoMa venv")
        return 2
    make = getattr(romatch, f"roma_{a.model}", None)
    if make is None:
        print(f"ERROR: romatch has no roma_{a.model}; has: {[n for n in dir(romatch) if n.startswith('roma')]}")
        return 2
    dev = torch.device(a.device)
    model = make(device=dev)
    print(f"RoMa {a.model} on {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}), "
          f"{len(rec['pairs'])} pairs -> {out}", flush=True)
    t0, done = time.time(), 0
    for i, (na, nb, _) in enumerate(rec["pairs"]):
        f = out / f"{i:05d}.npz"
        if f.exists():
            continue
        A, B = rec["ref_images"][na], rec["room_images"][nb]
        (wa, ha), (wb, hb) = A["size"], B["size"]
        warp, cert = model.match(A["path"], B["path"], device=dev)
        m, c = model.sample(warp, cert, num=a.n_sample)
        ka, kb = model.to_pixel_coordinates(m, ha, wa, hb, wb)
        np.savez_compressed(f, xyA=ka.cpu().numpy().astype(np.float32), xyB=kb.cpu().numpy().astype(np.float32),
                            conf=c.cpu().numpy().astype(np.float32), a=na, b=nb)
        done += 1
        if done % 20 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(rec['pairs'])}  {el / done:.2f} s/pair, eta {el / done * (len(rec['pairs']) - i - 1) / 60:.1f} min",
                  flush=True)
    print(f"done: {done} new pairs in {(time.time() - t0) / 60:.1f} min")
    return 0


# ---------------------------------------------------------------- solve
def load_matches(rec: dict, mdir: Path) -> list[dict | None]:
    out = []
    for i, (na, nb, _) in enumerate(rec["pairs"]):
        f = mdir / f"{i:05d}.npz"
        if not f.exists():
            out.append(None)
            continue
        z = np.load(f)
        out.append({"xyA": z["xyA"].astype(float), "xyB": z["xyB"].astype(float), "conf": z["conf"].astype(float)})
    return out


def tol_norm(px, img, ref_width):
    """Pixel tolerance given at --ref-width image width -> normalized image units for this image.
    RoMa matches at about 864 px, so a 4K photo's pixel is far finer than the matches (2 px at 4K = 0.05 deg)."""
    return px * img["size"][0] / (ref_width * img["K"][0])


def score_candidates(rec, M, P, a) -> dict:
    """Per candidate, with its pose held fixed:
    agree  share of usable pairs whose free essential-matrix pose agrees with the candidate's predicted relative pose
           (rotation within --agree-rot, translation direction within --agree-dir). A neighbouring door 2.8 m away
           flips the direction from corridor camera to room camera, so it fails here even with the same rotation.
    epi    share of confident matches within --score-px (at --ref-width) of the predicted epipolar lines (info)."""
    Mref, Mroom, piv = np.array(rec["Mref"]), np.array(rec["Mroom"]), rec["pivot"]
    out = {}
    for c in rec["candidates"]:
        T = np.linalg.inv(Mref) @ cand_matrix(c["yaw"], c["t"], piv) @ Mroom      # room model -> corridor model
        fr, n_in, n_all, agree, used, rerr, derr = [], 0, 0, 0, 0, [], []
        for (na, nb, _), m, pp in zip(rec["pairs"], M, P):
            if m is None:
                continue
            keep = m["conf"] >= a.min_conf
            if keep.sum() < a.min_matches:
                continue
            A, B = rec["ref_images"][na], rec["room_images"][nb]
            RwB, CB = move_poses(T, np.array([B["Rw"]]), np.array([B["C"]]))
            R, t = rel_pose(np.array(A["Rw"]), np.array(A["C"]), RwB[0], CB[0])
            if np.linalg.norm(t) < 1e-9:
                continue
            tu = t / np.linalg.norm(t)
            E = skew(tu) @ R
            e = sampson(E, normalize(m["xyA"][keep], A["K"]), normalize(m["xyB"][keep], B["K"]))
            k = int((e < tol_norm(a.score_px, B, a.ref_width)).sum())
            fr.append(k / keep.sum())
            n_in += k
            n_all += int(keep.sum())
            if pp is not None:
                Re, te = pp[0], pp[1]
                re_ = float(_ang(Re[None], R)[0])
                de = math.degrees(math.acos(max(-1.0, min(1.0, float(te @ tu)))))
                used += 1
                rerr.append(re_)
                derr.append(de)
                agree += re_ < a.agree_rot and de < a.agree_dir
        out[c["k"]] = {"pairs": len(fr), "agree": round(agree / used, 4) if used else 0.0, "agree_pairs": agree,
                       "posed_pairs": used,
                       "rot_err_median": round(float(np.median(rerr)), 2) if rerr else None,
                       "dir_err_median": round(float(np.median(derr)), 2) if derr else None,
                       "mean_frac": round(float(np.mean(fr)), 4) if fr else 0.0,
                       "pooled_frac": round(n_in / n_all, 4) if n_all else 0.0, "fake": c["fake"]}
    return out


def pair_pose(m, A, B, a):
    """Essential matrix -> (R, t unit, inliers) or (None, reason)."""
    import cv2
    keep = m["conf"] >= a.min_conf
    if keep.sum() < a.min_matches:
        return None, f"{int(keep.sum())} confident matches"
    xa, xb = normalize(m["xyA"][keep], A["K"]), normalize(m["xyB"][keep], B["K"])
    th = tol_norm(a.px, B, a.ref_width)
    try:  # degenerate samples (e.g. near-duplicate points) can trip OpenCV's solvePoly assertion
        E, mask = cv2.findEssentialMat(xa, xb, np.eye(3), method=cv2.RANSAC, prob=0.9999, threshold=th)
    except cv2.error:
        return None, "no essential matrix"
    if E is None or E.shape != (3, 3):
        return None, "no essential matrix"
    n_e = int(mask.sum())
    H, hm = cv2.findHomography(xa, xb, cv2.RANSAC, th)
    n_h = int(hm.sum()) if hm is not None else 0
    if n_e < a.min_inliers:
        return None, f"{n_e} E inliers"
    if n_h >= a.max_h_ratio * n_e:
        return None, f"planar: H {n_h} / E {n_e} inliers"
    n, R, t, mk = cv2.recoverPose(E, xa, xb, np.eye(3), mask=mask.copy())
    if n < a.min_inliers:
        return None, f"{n} inliers in front"
    return (R, t.ravel() / np.linalg.norm(t), n, n_h / max(n_e, 1)), ""


def pair_poses(rec, M, a, log):
    """Free essential-matrix pose of every matched pair (None where it fails)."""
    out, reasons = [], {}
    for (na, nb, _), m in zip(rec["pairs"], M):
        if m is None:
            out.append(None)
            continue
        r, why = pair_pose(m, rec["ref_images"][na], rec["room_images"][nb], a)
        if r is None:
            key = why.split(":")[0] if why.startswith("planar") else why.split(" ", 1)[-1]
            reasons[key] = reasons.get(key, 0) + 1
        out.append(r)
    log(f"  pair poses: {sum(r is not None for r in out)} usable; skipped {reasons}")
    return out


def locate(rec, P, a, log):
    """Direct relocalization of each room frame in corridor-model coordinates."""
    per_b: dict[str, list] = {}
    for (na, nb, _), r in zip(rec["pairs"], P):
        if r is None:
            continue
        A = rec["ref_images"][na]
        R, t, n, hr = r
        RwA, CA = np.array(A["Rw"]), np.array(A["C"])
        per_b.setdefault(nb, []).append({"a": na, "Rw": RwA @ R.T, "P": CA, "D": RwA @ (-R.T @ t), "n": n})
    est = {}
    for nb, L in per_b.items():
        if len(L) < 2:
            continue
        Rs = np.array([x["Rw"] for x in L])
        med = int(np.argmin([np.median(_ang(Rs, Rs[k])) for k in range(len(Rs))]))
        good = [x for x, d in zip(L, _ang(Rs, Rs[med])) if d < a.rot_tol]
        if len(good) < 2:
            continue
        X, rms, ang = intersect_lines(np.array([x["P"] for x in good]), np.array([x["D"] for x in good]))
        front = all(float((X - x["P"]) @ x["D"]) > 0 for x in good)
        if ang < a.min_angle or not front:
            continue
        est[nb] = {"Rw": _proj_rot(np.sum([x["Rw"] for x in good], 0)), "C": X, "rms": rms, "angle": ang,
                   "n_pairs": len(good)}
    return est


def direct_fit(rec, est, names, a):
    """Room model -> corridor model similarity from relocalized frames, then planar move in building coordinates."""
    if len(names) < a.min_frames:
        return None, {"reason": f"{len(names)} relocalized frames (min {a.min_frames})"}
    Mref, Mroom = np.array(rec["Mref"]), np.array(rec["Mroom"])
    s_ref, _ = sim_parts(Mref)
    B = rec["room_images"]
    S, f = fit_sim3(np.array([est[n]["Rw"] for n in names]), np.array([est[n]["C"] for n in names]),
                    np.array([B[n]["Rw"] for n in names]), np.array([B[n]["C"] for n in names]),
                    pos_tol=a.pos_tol / s_ref, rot_tol=a.rot_tol, min_n=a.min_frames)
    if S is None:
        return None, {"reason": f.get("reason")}
    inl = [names[i] for i in f["inlier_idx"]]
    P = apply(Mroom, np.array([B[n]["C"] for n in inl]))
    Q = apply(Mref, np.array([est[n]["C"] for n in inl]))
    T = Mref @ S @ np.linalg.inv(Mroom)              # building-coordinate correction
    s_rel, _ = sim_parts(T)
    yaw_pos = planar_fit(P, Q, rec["pivot"])[0]      # from camera positions only (short runs: noisy)
    yaw = math.degrees(math.atan2(T[1, 0] - T[0, 1], T[0, 0] + T[1, 1]))   # from camera orientations
    yaw, d, rms = planar_fit(P, Q, rec["pivot"], yaw)
    r = {"frames": len(names), "inliers": len(inl), "scale_check": round(s_rel, 4),
         "res_rms_model": round(f["res_rms"], 4), "spread_model": round(f["spread"], 3),
         "yaw_deg": round(yaw, 3), "yaw_from_positions": round(yaw_pos, 2), "t": [round(float(v), 4) for v in d], "planar_rms": round(rms, 4),
         "b_to_a_4x4": S.tolist()}
    if abs(s_rel - 1) > 0.05:
        r["scale_note"] = f"scale {s_rel:.3f}: room scale looks {100 * (s_rel - 1):+.0f}% off (not applied)"
    return r, {}


def cand_dist(rec, c, yaw, t, names):
    """Mean horizontal distance between where candidate c and move (yaw, t) put the given room cameras."""
    Mroom, piv = np.array(rec["Mroom"]), rec["pivot"]
    P = apply(Mroom, np.array([rec["room_images"][n]["C"] for n in names]))
    A = apply(cand_matrix(c["yaw"], c["t"], piv), P)[:, :2]
    B = apply(cand_matrix(yaw, t, piv), P)[:, :2]
    return float(np.linalg.norm(A - B, axis=1).mean())


def draw_pairs(rec, M, best_k, out: Path, n=4):
    """Matches of the n pairs with most confident matches (for a person to look at)."""
    try:
        import cv2
    except ImportError:
        return
    idx = [i for i, (p, m) in enumerate(zip(rec["pairs"], M)) if m is not None and best_k in p[2]]
    idx = sorted(idx, key=lambda i: -(M[i]["conf"] > 0.5).sum())[:n]
    rows = []
    for i in idx:
        na, nb, _ = rec["pairs"][i]
        pa_, pb_ = rec["ref_images"][na]["path"], rec["room_images"][nb]["path"]
        if not (Path(pa_).exists() and Path(pb_).exists()):
            continue
        ia, ib = cv2.imread(pa_), cv2.imread(pb_)
        if ia is None or ib is None:
            continue
        s = 640 / ia.shape[1]
        ia, ib = cv2.resize(ia, None, fx=s, fy=s), cv2.resize(ib, (int(ib.shape[1] * 640 / ib.shape[1]),
                                                                   int(ib.shape[0] * 640 / ib.shape[1])))
        sb = 640 / rec["room_images"][nb]["size"][0]
        h = max(ia.shape[0], ib.shape[0])
        canvas = np.zeros((h, 1280, 3), np.uint8)
        canvas[: ia.shape[0], :640], canvas[: ib.shape[0], 640:] = ia, ib
        m = M[i]
        sel = np.flatnonzero(m["conf"] > 0.5)[::max(1, (m["conf"] > 0.5).sum() // 150)]
        for k in sel:
            pa = tuple(int(v) for v in m["xyA"][k] * s)
            pb = (int(m["xyB"][k][0] * sb) + 640, int(m["xyB"][k][1] * sb))
            cv2.line(canvas, pa, pb, (0, 255, 0), 1)
        cv2.putText(canvas, f"{na} | {nb}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        rows.append(canvas)
    if rows:
        w = max(r.shape[0] for r in rows)
        cv2.imwrite(str(out), np.vstack([np.pad(r, ((0, w - r.shape[0]), (0, 0), (0, 0))) for r in rows]))


def solve(rec: dict, M: list, a, log=print) -> dict:
    n_ok = sum(m is not None for m in M)
    out = {"room": rec["room"], "ref": rec["ref"], "layout": rec["layout"], "pairs": len(M), "matched": n_ok,
           "settings": {k: getattr(a, k) for k in ("min_conf", "px", "score_px", "ref_width", "agree_rot",
                                                   "agree_dir", "pos_tol", "rot_tol", "min_ratio",
                                                   "min_matches", "min_inliers", "min_frames")}}
    P = pair_poses(rec, M, a, log)
    sc = score_candidates(rec, M, P, a)
    out["scores"] = sc
    order = sorted(sc, key=lambda k: (-sc[k]["agree"], -sc[k]["mean_frac"]))
    for k in order:
        v = sc[k]
        log(f"  candidate {k:6s}: pose agrees in {v['agree']:.3f} of {v['posed_pairs']} pairs (median rot err "
            f"{v['rot_err_median']}, dir err {v['dir_err_median']} deg), epipolar share {v['mean_frac']:.3f}"
            f"{'  [fake]' if v['fake'] else ''}")
    best = order[0] if order else None
    ratio = (sc[best]["agree"] / max(sc[order[1]]["agree"], 1e-6)) if len(order) > 1 else None
    out["best"], out["ratio"] = best, (round(ratio, 3) if ratio is not None else None)
    est = locate(rec, P, a, log)
    out["relocalized"] = {n: {"C": [round(float(v), 4) for v in e["C"]], "rms": round(e["rms"], 4),
                              "angle": round(e["angle"], 1), "pairs": e["n_pairs"]} for n, e in est.items()}
    B = rec["room_images"]
    fits = {}
    for run in ("all", "start", "end"):
        names = sorted(n for n in est if run == "all" or B[n]["run"] == run)
        r, why = direct_fit(rec, est, names, a)
        fits[run] = r or why
        if r:
            log(f"  direct {run:5s}: {r['inliers']}/{r['frames']} frames, yaw {r['yaw_deg']:+.2f}, "
                f"t ({r['t'][0]:+.2f}, {r['t'][1]:+.2f}), planar rms {r['planar_rms']:.3f}, scale {r['scale_check']:.3f}")
        else:
            log(f"  direct {run:5s}: none ({why.get('reason')})")
    out["direct"] = fits
    cands = {c["k"]: c for c in rec["candidates"]}
    allnames = sorted(B)
    problems = []
    D = fits["all"] if "yaw_deg" in fits["all"] else None
    if D:
        dist = {k: round(cand_dist(rec, c, D["yaw_deg"], D["t"], allnames), 3) for k, c in cands.items()}
        out["direct_to_candidate"] = dist
        near = min(dist, key=dist.get)
        log(f"  direct vs candidates: {dist}")
        if dist[near] > a.pos_tol:
            problems.append(f"direct result is {dist[near]:.2f} from the nearest candidate {near}")
        elif near != best:
            problems.append(f"direct result is at candidate {near}, epipolar score prefers {best}")
        if "yaw_deg" in fits["start"] and "yaw_deg" in fits["end"]:
            se = cand_dist(rec, {"yaw": fits["start"]["yaw_deg"], "t": fits["start"]["t"]},
                           fits["end"]["yaw_deg"], fits["end"]["t"], allnames)
            out["start_end_diff"] = round(se, 3)
            if se > a.pos_tol:
                problems.append(f"start and end runs differ by {se:.2f}")
    else:
        problems.append("no direct relocalization")
    if best is None:
        problems.append("no candidate scored")
    else:
        if sc[best]["fake"]:
            problems.append(f"a fake (shifted) candidate {best} scores best: the score cannot tell doors apart here")
        if ratio is not None and ratio < a.min_ratio:
            problems.append(f"best/second pose-agreement share {ratio:.2f} < {a.min_ratio}")
    out["problems"] = problems
    out["ok"] = not problems
    if D:
        out["manual_offset"] = {"dx": D["t"][0], "dy": D["t"][1], "yaw_deg": D["yaw_deg"],
                                "pivot": [round(float(v), 4) for v in rec["pivot"]]}
    log(f"-> {'OK' if out['ok'] else 'UNRESOLVED'}: best {best} (ratio {out['ratio']})"
        + ("" if out["ok"] else "; " + "; ".join(problems)))
    return out


def cmd_solve(a) -> int:
    rec = json.loads(a.pairs.read_text(encoding="utf-8"))
    mdir = a.matches or a.pairs.parent / "matches"
    M = load_matches(rec, mdir)
    if not any(m is not None for m in M):
        print(f"ERROR: no matches in {mdir}")
        return 2
    out_base = a.out or a.pairs.parent / f"{rec['room']}_reloc"
    lines = []

    def log(s):
        print(s)
        lines.append(s)
    log(f"{rec['room']}: {sum(m is not None for m in M)}/{len(M)} pairs matched")
    res = solve(rec, M, a, log)
    if res.get("best"):
        draw_pairs(rec, M, res["best"], out_base.with_name(out_base.name + "_matches.png"))
    if a.write_manual:
        if not res["ok"]:
            log("not writing manual_offset.json (unresolved)")
        else:
            f = Path(a.project or rec["project"]) / "sections" / rec["room"] / "manual_offset.json"
            if f.exists():
                f.rename(f.with_name(f.stem + "_prev.json"))
            f.write_text(json.dumps(res["manual_offset"] | {"source": "learned_reloc.py"}, indent=1), encoding="utf-8")
            log(f"   wrote {f}")
            res["wrote"] = str(f)
    out_base.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if res["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--project", required=True, type=Path)
    p.add_argument("--room", required=True)
    p.add_argument("--ref", default="corridor12")
    p.add_argument("--match-json", required=True, type=Path, help="corridor_match.py output <room>.json")
    p.add_argument("--layout", required=True, type=Path, help="the layout corridor_match used (before manual_offset)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--max-b", type=int, default=40, help="room frames per run")
    p.add_argument("--per-cand", type=int, default=8, help="corridor frames per room frame per candidate")
    p.add_argument("--dist", type=float, default=2.5, help="corridor frames within this (building units)")
    p.add_argument("--ang", type=float, default=60.0, help="and viewing direction within this (deg)")
    p.add_argument("--fake-shift", type=float, default=0.0,
                   help="add two fake candidates shifted +-this along the corridor (negative control)")
    p = sub.add_parser("match")
    p.add_argument("--pairs", required=True, type=Path)
    p.add_argument("--out", type=Path, default=None, help="default <pairs dir>/matches")
    p.add_argument("--model", default="outdoor", help="romatch roma_<model> (README demo: outdoor)")
    p.add_argument("--n-sample", type=int, default=5000)
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("solve")
    p.add_argument("--pairs", required=True, type=Path)
    p.add_argument("--matches", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="output base (default <pairs dir>/<room>_reloc)")
    p.add_argument("--project", type=Path, default=None, help="for --write-manual (default: from pairs.json)")
    p.add_argument("--min-conf", type=float, default=0.5)
    p.add_argument("--ref-width", type=float, default=1000.0,
                   help="pixel tolerances are given at this image width (RoMa matches at ~864 px, photos are 4K)")
    p.add_argument("--px", type=float, default=1.5, help="essential-matrix RANSAC tolerance (px at --ref-width)")
    p.add_argument("--score-px", type=float, default=4.0, help="epipolar share tolerance (px at --ref-width)")
    p.add_argument("--agree-rot", type=float, default=5.0, help="candidate pose agreement: rotation (deg)")
    p.add_argument("--agree-dir", type=float, default=15.0, help="and translation direction (deg)")
    p.add_argument("--min-matches", type=int, default=100)
    p.add_argument("--min-inliers", type=int, default=60)
    p.add_argument("--max-h-ratio", type=float, default=0.9, help="homography/E inliers above this = planar, skip")
    p.add_argument("--rot-tol", type=float, default=3.0)
    p.add_argument("--min-angle", type=float, default=8.0, help="min angle between direction lines (deg)")
    p.add_argument("--min-frames", type=int, default=5)
    p.add_argument("--pos-tol", type=float, default=0.3, help="building units")
    p.add_argument("--min-ratio", type=float, default=1.5)
    p.add_argument("--write-manual", action="store_true")
    a = ap.parse_args(argv)
    return {"pairs": cmd_pairs, "match": cmd_match, "solve": cmd_solve}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
