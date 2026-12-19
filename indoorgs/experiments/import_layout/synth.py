"""합성: 복도 1개(도면 좌표로 정합됨) + 방 4개(예전 COLMAP 정합 = 제멋대로 좌표, y-down, 축척 다름).

방 3·4·5 는 layout_v4 형식 배치(y-down, 예전 건물 좌표 = 도면과 다른 원점·방향 G)가 있고, 방 6 은 배치 없이 찍은 방만 고름.
merge 가 (1) y-down -> z-up, (2) 찍은 방 중심으로 예전 건물 -> 도면 G 추정, (3) 방 6 은 방 힌트(수평·카메라 높이 축척·벽 맞춤 방향),
(4) 이음부 사진 맞춤(가짜: 참값 S 를 돌려주되 실제 판정 _judge·시작 배치 비교 그대로)으로 복도에 붙임.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from indoorgs import placement, plyio, schemas
from indoorgs.colmap import model as cm
from indoorgs.colmap.pair_verify import rot2qvec

CEIL = 2.6
H_CAM = 1.4
CORR = {"id": "corr", "box": {"center": [0, 0], "size": [20, 2.4], "yaw_deg": 0}}
ROOMS = {   # id: (중심, 크기, 문 x, 문이 있는 벽 y)
    "r3": ((-6.0, 3.2), (4.0, 4.0)),
    "r4": ((0.0, 3.7), (5.0, 5.0)),
    "r5": ((6.0, -3.2), (4.0, 4.0)),
    "r6": ((-2.5, -3.4), (3.0, 4.4)),
}
DOORS = {"r3": (-6.0, 1.2), "r4": (0.5, 1.2), "r5": (6.0, -1.2), "r6": (-2.5, -1.2)}


def plan_dict() -> dict:
    rooms = [{**CORR, "floor_z": 0, "ceiling_z": CEIL}]
    for rid, (c, sz) in ROOMS.items():
        rooms.append({"id": rid, "box": {"center": list(c), "size": list(sz), "yaw_deg": 0}, "floor_z": 0, "ceiling_z": CEIL})
    doors = [{"id": f"d_{rid}", "rooms": ["corr", rid], "center": list(DOORS[rid]), "width": 1.0, "height": 2.1}
             for rid in ROOMS]
    return {"version": 1, "units": "m", "rooms": rooms, "doors": doors, "source": {"kind": "boxes"}}


def gimbal_R(yaw: float) -> np.ndarray:
    f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, f)
    return np.stack([x, y, f], 1)


def _box_poly(c, sz):
    cx, cy = c
    w, h = sz[0] / 2, sz[1] / 2
    return np.array([[cx - w, cy - h], [cx + w, cy - h], [cx + w, cy + h], [cx - w, cy + h]])


def wall_points(poly, doors, rng, step=0.08) -> np.ndarray:
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        L = float(np.linalg.norm(b - a))
        u = (b - a) / L
        for s in np.arange(0, L, step):
            p = a + u * s
            for z in np.arange(0.05, CEIL, step * 1.5):
                if any(np.linalg.norm(p - np.asarray(d)) < 0.5 and z < 2.1 for d in doors):
                    continue
                out.append([p[0], p[1], z])
    W = np.array(out)
    lo, hi = poly.min(0), poly.max(0)
    g = np.stack(np.meshgrid(np.arange(lo[0] + 0.1, hi[0], 0.2), np.arange(lo[1] + 0.1, hi[1], 0.2)), -1).reshape(-1, 2)
    F = np.c_[g, np.zeros(len(g))]
    Cc = np.c_[g, np.full(len(g), CEIL)]
    X = np.concatenate([W, F, Cc])
    return X + rng.normal(0, 0.01, X.shape)


def room_cameras(rid, rng, n=70, off=(0.4, -0.3)):
    """문 안쪽에서 시작해 방 안을 (중심에서 조금 비켜) 한 바퀴, 벽 쪽을 봄."""
    c, sz = ROOMS[rid]
    door = np.asarray(DOORS[rid])
    inward = np.sign(c[1] - door[1])
    start = door + [0, 0.6 * inward]
    ctr = np.asarray(c) + off
    r = 0.28 * min(sz)
    C, R = [], []
    k0 = n // 6
    for i in range(k0):                                  # 문 -> 원 위
        t = i / k0
        p = start + t * (ctr + [0, -inward * r] - start)
        C.append([p[0], p[1], H_CAM])
        R.append(gimbal_R(math.atan2(inward, 0) + rng.normal(0, 0.1)))
    for i in range(n - k0):
        a = -inward * math.pi / 2 + 2 * math.pi * i / (n - k0)
        p = ctr + r * np.array([math.cos(a), math.sin(a)])
        C.append([p[0], p[1], H_CAM + rng.normal(0, 0.02)])
        R.append(gimbal_R(a + rng.normal(0, 0.15)))
    return np.array(C), np.array(R)


def corridor_cameras(rng, n=120):
    C, R = [], []
    for i in range(n):
        x = -9 + 18 * i / (n - 1)
        C.append([x, 0.1 * math.sin(i / 7), H_CAM])
        R.append(gimbal_R((0.0 if i % 20 < 14 else math.pi / 2 * (1 if i % 40 < 20 else -1)) + rng.normal(0, 0.1)))
    return np.array(C), np.array(R)


CLUTTER = 0.0     # 방 안 물건 점 비율 (벽 점 수 대비). run.py 가 바꿈


def clutter_points(poly, n, rng) -> np.ndarray:
    """방 안 상자 물건 (책상·선반 높이 0.4~1.8 m) 겉면 점. 벽 띠(0.4~1.9 m)에 섞여 방향 찾기를 방해."""
    lo, hi = poly.min(0) + 0.3, poly.max(0) - 0.3
    out = []
    for _ in range(4):
        c = rng.uniform(lo, hi)
        sz = rng.uniform([0.4, 0.4, 0.4], [1.2, 0.8, 1.8])
        a = rng.uniform(0, np.pi)
        P = rng.uniform(-0.5, 0.5, (n // 4, 3)) * sz
        k = rng.integers(0, 3, len(P))
        P[np.arange(len(P)), k] = np.sign(P[np.arange(len(P)), k]) * sz[k] / 2
        R2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        out.append(np.c_[P[:, :2] @ R2.T + c, P[:, 2] + sz[2] / 2])
    return np.concatenate(out)


def section_scene(rid, rng):
    if rid == "corr":
        poly = _box_poly(CORR["box"]["center"], CORR["box"]["size"])
        C, R = corridor_cameras(rng)
        doors = list(DOORS.values())
    else:
        poly = _box_poly(*ROOMS[rid])
        C, R = room_cameras(rid, rng)
        doors = [DOORS[rid]]
    X = wall_points(poly, doors, rng)
    if CLUTTER > 0 and rid != "corr":
        X = np.concatenate([X, clutter_points(poly, int(CLUTTER * len(X)), rng)])
    return C, R, X


def transform(C, R, X, T):
    """T (4x4 닮음, 도면 -> 모델)."""
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    Rt = T[:3, :3] / s
    return C @ T[:3, :3].T + T[:3, 3], np.einsum("ij,njk->nik", Rt, R), X @ T[:3, :3].T + T[:3, 3]


def build_model(C, R_wc, X, rng) -> cm.Model:
    cams = {1: cm.Camera(1, 1, 640, 360, np.array([500.0, 500.0, 320.0, 180.0]))}
    images = {}
    for i in range(len(C)):
        Rcw = R_wc[i].T
        images[i + 1] = cm.Image(i + 1, rot2qvec(Rcw), -Rcw @ C[i], 1, f"f_{i + 1:05d}_{i * 10:06d}.jpg")
    pts = {}
    for j in range(len(X)):
        ids = rng.choice(len(C), 3, replace=False) + 1
        pts[j + 1] = cm.Point3D(j + 1, X[j], np.array([200, 200, 200], np.uint8), 0.5,
                                np.c_[ids, np.zeros(3)].astype(np.uint32))
    return cm.Model(cams, images, pts)


def sim(scale, axis, deg, t) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    Rm = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    M = np.eye(4)
    M[:3, :3] = scale * Rm
    M[:3, 3] = t
    return M


# 참값: 예전 건물 (z-up 으로 바꾼 뒤) -> 도면. 방마다 M_v4 (모델 -> 예전 건물 y-down)
G_TRUE = placement.rot_z(37.0)
G_TRUE[:3, 3] = [4.0, -11.0, 0.0]
V4 = {"r3": sim(1.0164, [1, 0.3, 0.2], 140, [0.3, -1.3, 2.0]),
      "r4": sim(0.3111, [0.2, 1, 0.1], 200, [-6.1, -1.46, 15.21]),
      "r5": sim(0.5315, [0.5, 0.5, 1], 75, [-2.35, -1.6, 5.87])}
R6_MODEL = sim(1 / 0.2997, [1, 1, 0], 110, [3.0, 1.0, -2.0])   # 도면 -> 방 6 모델 (배치 없음)


def model_to_plan_true(rid) -> np.ndarray:
    if rid == "corr":
        return np.eye(4)
    if rid == "r6":
        return np.linalg.inv(R6_MODEL)
    return G_TRUE @ placement.AX_Y_DOWN @ V4[rid]


def make_project(root: Path, seed: int = 0, seam: bool = True) -> dict:
    """프로젝트 폴더 + 예전 정합 폴더(old/<방>/images + sparse/0) + merged/layout.json(layout_v4) + scope.json.
    돌려줌 {구간: (모델 C, R, X)}."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "floorplan").mkdir(exist_ok=True)
    schemas.write_json(root / "floorplan" / "plan.json", plan_dict())
    yaml = ["tools: {colmap: colmap_fake}", "sections:", "  - {name: corr, video: corr.mp4}"]
    for rid in ROOMS:
        yaml.append(f"  - {{name: {rid}, import_model: \"old/{{section}}/data\"}}")
    yaml.append(f"merge: {{seam_image_align: {str(seam).lower()}, door_icp: false, level_floor: false, seam_align: false}}")
    (root / "project.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    out = {}
    for rid in ["corr", *ROOMS]:
        C, R, X = section_scene(rid, rng)
        T = np.linalg.inv(model_to_plan_true(rid))
        Cm, Rm, Xm = transform(C, R, X, T)
        m = build_model(Cm, Rm, Xm, rng)
        out[rid] = (Cm, Rm, Xm)
        if rid == "corr":
            sec = root / "sections" / "corr"
            cm.write_model(m, sec / "data" / "sparse" / "0")
            (sec / "data" / "images").mkdir(parents=True)
            schemas.write_json(sec / "colmap" / "register.json", {"version": 1, "mapper": "pose_prior_mapper",
                                                                   "mode": "pair_verify", "aligned": True})
        else:
            d = root / "old" / rid / "data"
            cm.write_model(m, d / "sparse" / "0")
            (d / "images").mkdir(parents=True)
            schemas.write_json(root / "sections" / rid / "scope.json", {"version": 1, "rooms": [rid]})
        for im in m.images.values():
            img_dir = (root / "sections" / "corr" / "data" / "images") if rid == "corr" else (root / "old" / rid / "data" / "images")
            (img_dir / im.name).write_bytes(b"jpg")
        ply = plyio.make(len(Xm), plyio.brush_names(0))
        for k in ply.names:
            ply.data[k] = np.zeros(len(Xm), np.float32)
        ply.data["x"], ply.data["y"], ply.data["z"] = Xm[:, 0], Xm[:, 1], Xm[:, 2]
        ply.data["rot_0"][:] = 1.0
        ply.data["opacity"][:] = 3.0
        ply.data["scale_0"][:] = ply.data["scale_1"][:] = ply.data["scale_2"][:] = -4.0
        plyio.write(root / "sections" / rid / "train" / "brush_default" / "splat.ply", ply)
    lay = {"_convention": V4_CONVENTION, "section_keys": {"r3": "3", "r4": "4", "r5": "5"}}
    for rid, key in lay["section_keys"].items():
        lay[key] = {"name": rid, "matrix_4x4": V4[rid].tolist()}
    (root / "merged").mkdir(exist_ok=True)
    schemas.write_json(root / "merged" / "layout.json", lay)
    return out


# convention text of the layout_v4 format (y-down Brush/3DGS coordinates); a stand-in, no real building data
V4_CONVENTION = "Brush/3DGS y-down: floor y=0, up=-y, 1 unit=1 m."


def synthetic_v4(seed: int = 0) -> dict:
    """A layout_v4-format file with made-up placements (keys "3".."6"): y-down similarity matrices (scale s, yaw
    about +y, a small tilt about x, shift in x/y/z) and their "scale" field, rounded like the old Unity layout
    files (matrix 6 digits, scale 5), so the matrices are similarities only up to rounding."""
    rng = np.random.default_rng(seed)
    out = {"_convention": V4_CONVENTION}
    for k in ("3", "4", "5", "6"):
        s = float(rng.uniform(0.5, 2.0))
        yaw = float(rng.uniform(-180, 180))
        c, d = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        M = np.eye(4)
        t = np.radians(rng.uniform(0.5, 2.0))
        tilt = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        M[:3, :3] = s * np.array([[c, 0, d], [0, 1, 0], [-d, 0, c]]) @ tilt
        M[:3, 3] = [rng.uniform(-20, 20), rng.uniform(-0.3, 0.3), rng.uniform(-20, 20)]
        M = np.round(M, 6)
        out[k] = {"name": f"room{k}", "scale": round(s, 5), "yaw_deg": round(yaw, 3),
                  "pos_xz": [float(M[0, 3]), float(M[2, 3])], "matrix_4x4": M.tolist()}
    return out


def fake_align_pair(models: dict, truth=model_to_plan_true):
    """seam_register.align_pair 대신: 참값 S = (A 도면<-모델)^-1 (B 도면<-모델) 을 이음부 판정(_judge)에 넣음."""
    from indoorgs.colmap import seam_register as sr

    def f(exe, a, b, MA, MB, work, opts, log=lambda m: None, *args, **kw):
        S = np.linalg.inv(truth(a.name)) @ truth(b.name)
        Cb = models[b.name][0]
        r = {"ref": a.name, "how": "fake", "inliers": 20, "inlier_frac": 1.0, "registered_b": 20,
             "resid_cm": {"rms": 1.0, "median": 1.0, "max": 2.0}, "resid_deg": {"median": 0.1, "max": 0.2},
             "spread_m": 1.0, "b_to_a_4x4": S.tolist()}
        r["vs_start"] = sr.compare(S, np.linalg.inv(MA) @ MB, MA, Cb.mean(0))
        return sr._judge(S, r, opts)
    return f


def placement_error(M: np.ndarray, rid: str, models: dict) -> dict:
    """구간 배치 M (모델 -> 도면) 과 참값: 카메라 위치 오차(m), 회전 차(도), 수평 회전 차, 축척 비."""
    T = model_to_plan_true(rid)
    C = models[rid][0]
    P, Q = C @ M[:3, :3].T + M[:3, 3], C @ T[:3, :3].T + T[:3, 3]
    e = np.linalg.norm(P - Q, axis=1)
    sM, sT = np.cbrt(np.linalg.det(M[:3, :3])), np.cbrt(np.linalg.det(T[:3, :3]))
    dR = (M[:3, :3] / sM) @ (T[:3, :3] / sT).T
    ang = math.degrees(math.acos(max(-1, min(1, (np.trace(dR) - 1) / 2))))
    return {"pos_median_m": round(float(np.median(e)), 3), "pos_max_m": round(float(e.max()), 3),
            "rot_deg": round(ang, 2), "yaw_deg": round(math.degrees(math.atan2(dR[1, 0], dR[0, 0])), 2),
            "scale_ratio": round(float(sM / sT), 4)}
