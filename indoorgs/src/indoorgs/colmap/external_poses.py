"""바깥 자세(외부 SLAM·학습 모델이 낸 카메라 자세) 읽기. numpy 만 (사진 크기 읽을 때 PIL 또는 OpenCV).

지금 읽는 형식 두 가지 (read_external 이 알아서 고름):
1) LingBot-Map 2.0 (Robbyant, github.com/Robbyant/lingbot-map-v2, 가중치 robbyant/lingbot-map-v2-base-streaming)
   `infer.py --images <폴더> --output <새 폴더>` 출력 폴더. **CC BY-NC 4.0 (비상업)**: 연구·시험용으로만.
   출력 형식 (lingbot_map2/utils/cli.py, load_fn.py, pose_enc.py 를 읽어 확인, 2026-12-02 클론):
   - manifest.json: status ("running" | "failed" | "complete"), image_paths (입력 순서 = 파일 이름 자연 순서),
     input_wh [w, h] (처리 크기, 기본 512x288), pose_convention "C2W", scene_scale "arbitrary", completed_outputs [npz 이름]
   - <start:06d>_<end:06d>.npz: poses_c2w [N,4,4], intrinsics [N,3,3] (처리 크기 기준, 주점 = 가운데 W/2·H/2),
     raw_indices [N] (image_paths 번호), depth [N,h,w,1]·depth_conf [N,h,w] (처리 크기, 자세 이동과 같은 제멋대로 축척,
     z 깊이 = 광학축 방향. --no-depth 면 없음. read_lingbot_depth 가 따로 읽음), (frame_indices, pose_enc 는 안 읽음)
   - 카메라 축 OpenCV (x 오른쪽, y 아래, z 앞) = COLMAP 카메라와 같음. 첫 묶음은 scale_frames(8)장, 그 뒤는 1장씩
   - 사진은 "덮기" 크기 바꿈 + 가운데 자르기 (cover_resize): s = max(w/W, h/H), round(W s) x round(H s) 로 줄인 뒤
     가운데 w x h. 4K 16:9 -> 512x288 은 자르기 없음. 내부 파라미터는 원래 크기로 되돌려 씀 (rescale_K)
   - 공개 가중치는 루프 보정(GCR) 없는 온라인 모델 -> 재방문 때 드리프트가 남을 수 있음
2) 일반 JSON (다른 바깥 자세용, write_pose_json 이 씀):
   {"version": 1, "source": "...", "frames": [{"image": "f_00001_000000.jpg", "c2w": 4x4, "K": 3x3 (선택, 원래 크기)}],
    "image_wh": [W, H] (선택)}

돌려주는 자세는 모두 c2w (카메라 -> 월드, OpenCV 카메라 축). 축척·원점은 출처마다 제멋대로 (scene_scale arbitrary).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LINGBOT_MANIFEST = "manifest.json"
POSE_JSON = "poses.json"
DEPTH_STORE = "indoorgs_depth.npz"   # poses 단계가 LingBot 출력 폴더 안에 쓰는 깊이 간추림 (k 장마다, float16)
_NPZ_RE = re.compile(r"^(\d{6})_(\d{6})\.npz$")


class ExternalPoseError(ValueError):
    """바깥 자세를 못 읽음 (한국어 메시지)."""


@dataclass
class ExternalPoses:
    source: str                                  # "lingbot" | "json"
    names: list[str]                             # 입력 순서
    c2w: dict[str, np.ndarray]                   # 이름 -> 4x4
    K: dict[str, np.ndarray] = field(default_factory=dict)   # 이름 -> 3x3 (원래 사진 크기 기준, 없으면 빈 dict)
    image_wh: tuple[int, int] | None = None      # 원래 사진 크기 (K 의 기준)
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.c2w)

    def arrays(self, names: list[str] | None = None) -> tuple[list[str], np.ndarray, np.ndarray]:
        """(있는 이름들, R_wc (n,3,3), C (n,3)). names 를 주면 그 순서로 있는 것만."""
        nm = [n for n in (self.names if names is None else names) if n in self.c2w]
        if not nm:
            return [], np.zeros((0, 3, 3)), np.zeros((0, 3))
        T = np.array([self.c2w[n] for n in nm], float)
        return nm, T[:, :3, :3].copy(), T[:, :3, 3].copy()

    def focal(self) -> float | None:
        """원래 크기 기준 초점거리 중앙값 (fx, fy 평균). K 가 없으면 None."""
        if not self.K:
            return None
        f = [0.5 * (k[0, 0] + k[1, 1]) for k in self.K.values()]
        return float(np.median(f))

    def scale_K_to(self, wh: tuple[int, int]) -> None:
        """K 를 원래 사진 크기 wh 기준으로 (register 가 DB 카메라 크기로 부름). 처리 크기 K 면 덮기·자르기를 되돌리고,
        다른 크기 기준이면 비율로. 기준 크기를 모르는 일반 JSON K 는 그대로 두고 wh 만 적음."""
        wh = (int(wh[0]), int(wh[1]))
        if self.K and self.image_wh != wh:
            in_wh = self.info.get("input_wh")
            if self.info.get("K_scaled") is False and in_wh and in_wh[0] > 0:
                self.K = {n: rescale_K(k, wh, tuple(in_wh)) for n, k in self.K.items()}
            elif self.image_wh:
                S = np.diag([wh[0] / self.image_wh[0], wh[1] / self.image_wh[1], 1.0])
                self.K = {n: S @ k for n, k in self.K.items()}
            self.info["K_scaled"] = True
        self.image_wh = wh
        self.info["image_wh"] = list(wh)

    def fingerprint(self) -> str:
        """자세 내용 지문 (register 의 완료 표시용: 바깥 자세가 바뀌면 짝 후보부터 다시)."""
        h = hashlib.sha1(self.source.encode())
        for n in sorted(self.c2w):
            h.update(n.encode())
            h.update(np.round(self.c2w[n], 6).astype("<f8").tobytes())
        return h.hexdigest()


def basename(p: str) -> str:
    """윈도·리눅스(WSL) 경로 모두에서 파일 이름만."""
    return re.split(r"[\\/]", str(p))[-1]


def cover_crop(raw_wh: tuple[int, int], out_wh: tuple[int, int]) -> tuple[float, float, int, int]:
    """LingBot load_fn.cover_resize 와 같은 계산: (sx, sy, left, top). sx = 줄인 너비 / 원래 너비 (반올림 때문에 sx, sy 가 조금 다름)."""
    W, H = map(int, raw_wh)
    w, h = map(int, out_wh)
    s = max(w / W, h / H)
    rw, rh = round(W * s), round(H * s)
    return rw / W, rh / H, (rw - w) // 2, (rh - h) // 2


def rescale_K(K: np.ndarray, raw_wh: tuple[int, int], out_wh: tuple[int, int]) -> np.ndarray:
    """처리 크기(out_wh) 기준 K -> 원래 크기(raw_wh) 기준. 화소 모서리 기준 좌표 (COLMAP 과 같음, 주점 W/2 = 가운데):
    원래 x = (처리 x + left) / sx."""
    sx, sy, left, top = cover_crop(raw_wh, out_wh)
    K = np.asarray(K, float)
    out = np.eye(3)
    out[0, 0] = K[0, 0] / sx
    out[1, 1] = K[1, 1] / sy
    out[0, 1] = K[0, 1] / sx
    out[0, 2] = (K[0, 2] + left) / sx
    out[1, 2] = (K[1, 2] + top) / sy
    return out


def image_size(path: Path) -> tuple[int, int] | None:
    """사진 크기 (w, h). 못 읽으면 None."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:  # noqa: BLE001
        pass
    try:
        import cv2
        a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return None if a is None else (int(a.shape[1]), int(a.shape[0]))
    except Exception:  # noqa: BLE001
        return None


def _check_pose(T: np.ndarray, what: str) -> np.ndarray:
    """4x4 c2w 검사 + 회전을 가장 가까운 회전 행렬로 (SVD). 틀리면 ExternalPoseError."""
    T = np.asarray(T, float)
    if T.shape == (3, 4):
        T = np.vstack([T, [0, 0, 0, 1.0]])
    if T.shape != (4, 4):
        raise ExternalPoseError(f"{what}: 자세 모양이 {T.shape} (4x4 여야 함)")
    if not np.all(np.isfinite(T)):
        raise ExternalPoseError(f"{what}: 자세에 nan/inf 가 있음")
    R = T[:3, :3]
    U, S, Vt = np.linalg.svd(R)
    if np.linalg.det(U @ Vt) < 0 or S.min() < 0.5 or S.max() > 2.0:
        raise ExternalPoseError(f"{what}: 회전 행렬이 아님 (특이값 {np.round(S, 3).tolist()})")
    T = T.copy()
    T[:3, :3] = U @ Vt
    return T


def read_lingbot(out_dir: Path, image_wh: tuple[int, int] | None = None, frames_dir: Path | None = None,
                 allow_incomplete: bool = False) -> ExternalPoses:
    """LingBot-Map 2.0 출력 폴더 -> ExternalPoses (이름 = manifest image_paths 의 파일 이름).
    image_wh: 원래 사진 크기. 없으면 frames_dir/<이름> 또는 manifest 경로의 첫 사진에서 읽음 (못 읽으면 K 는 처리 크기 그대로,
    info["K_scaled"] = False). allow_incomplete: status 가 complete 가 아니어도 있는 npz 만 읽음 (끊긴 실행 확인용)."""
    d = Path(out_dir)
    mf = d / LINGBOT_MANIFEST
    if not d.is_dir():
        raise ExternalPoseError(f"LingBot 출력 폴더가 없음: {d}")
    if not mf.is_file():
        raise ExternalPoseError(f"{mf} 없음: LingBot infer.py --output 폴더가 아님")
    try:
        man = json.loads(mf.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ExternalPoseError(f"{mf} 를 못 읽음 (JSON 오류 {e})") from None
    status = man.get("status")
    if status != "complete" and not allow_incomplete:
        why = {"running": "아직 도는 중이거나 중간에 끊김", "failed": f"실패 ({man.get('error', '')})"}.get(
            status, f"상태 {status!r}")
        raise ExternalPoseError(f"LingBot 실행이 끝나지 않음: {why}. 다시 돌리고 status 가 complete 인지 확인 ({mf})")
    conv = man.get("pose_convention")
    if conv not in (None, "C2W"):
        raise ExternalPoseError(f"pose_convention {conv!r}: C2W 만 읽음")
    paths = man.get("image_paths") or []
    if not paths:
        raise ExternalPoseError(f"{mf}: image_paths 가 비어 있음")
    names = [basename(p) for p in paths]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})[:5]
        raise ExternalPoseError(f"입력 사진 이름이 겹침 {dup} (폴더가 여러 개 섞였는지 확인)")
    in_wh = tuple(int(v) for v in (man.get("input_wh") or (0, 0)))
    files = man.get("completed_outputs") or sorted(p.name for p in d.glob("*.npz") if _NPZ_RE.match(p.name))
    c2w: dict[str, np.ndarray] = {}
    Kp: dict[str, np.ndarray] = {}
    for fn in files:
        p = d / fn
        if not p.is_file():
            raise ExternalPoseError(f"manifest 에 있는 {fn} 가 없음 (출력 폴더를 옮기다 빠졌는지 확인)")
        with np.load(p, allow_pickle=False) as z:
            if "poses_c2w" not in z.files:
                raise ExternalPoseError(f"{fn}: poses_c2w 없음")
            P = np.asarray(z["poses_c2w"], float)
            Ks = np.asarray(z["intrinsics"], float) if "intrinsics" in z.files else None
            if "raw_indices" in z.files:
                idx = np.asarray(z["raw_indices"], int).reshape(-1)
            else:
                m = _NPZ_RE.match(fn)
                if not m:
                    raise ExternalPoseError(f"{fn}: raw_indices 도 없고 이름도 <시작>_<끝>.npz 가 아님")
                idx = np.arange(int(m.group(1)), int(m.group(2)))
        if P.ndim != 3 or len(P) != len(idx):
            raise ExternalPoseError(f"{fn}: poses_c2w {P.shape} 와 번호 {len(idx)}개가 안 맞음")
        for k, i in enumerate(idx):
            if not 0 <= i < len(names):
                raise ExternalPoseError(f"{fn}: 번호 {i} 가 입력 사진 수 {len(names)} 밖")
            nm = names[i]
            c2w[nm] = _check_pose(P[k], f"{fn} #{i} ({nm})")
            if Ks is not None:
                Kp[nm] = np.asarray(Ks[k], float).reshape(3, 3)
    if not c2w:
        raise ExternalPoseError(f"{d}: 자세가 든 npz 가 없음")
    missing = [n for n in names if n not in c2w]
    if missing and not allow_incomplete:
        raise ExternalPoseError(f"자세가 없는 사진 {len(missing)}장 (예: {missing[:3]}). 출력이 덜 끝남")
    # 원래 사진 크기
    wh = tuple(int(v) for v in image_wh) if image_wh else None
    if wh is None:
        for cand in ([Path(frames_dir) / names[0]] if frames_dir else []) + [Path(paths[0])]:
            wh = image_size(cand)
            if wh:
                break
    K: dict[str, np.ndarray] = {}
    scaled = False
    if Kp and wh and in_wh[0] > 0 and in_wh[1] > 0:
        K = {n: rescale_K(k, wh, in_wh) for n, k in Kp.items()}
        scaled = True
    elif Kp:
        K = Kp
    sx, sy, left, top = cover_crop(wh, in_wh) if (wh and in_wh[0] > 0) else (None, None, None, None)
    info = {"dir": str(d), "status": status, "frames": len(names), "poses": len(c2w), "missing": len(missing),
            "input_wh": list(in_wh), "image_wh": list(wh) if wh else None, "K_scaled": scaled,
            "crop_px": [left, top] if left is not None else None,
            "aspect_cropped": bool(left or top) if left is not None else None,
            "scene_scale": man.get("scene_scale"), "keyframe_interval": man.get("keyframe_interval"),
            "persistent": len(man.get("persistent_raw_ids") or []),
            "license": "CC BY-NC 4.0 (LingBot-Map 2.0, 비상업)"}
    if sx is not None and abs(sx - sy) > 1e-3:
        info["axis_scale_diff"] = round(abs(sx - sy), 5)
    return ExternalPoses("lingbot", names, c2w, K, wh, info)


def read_pose_json(path: Path) -> ExternalPoses:
    """일반 JSON (모듈 설명 2) -> ExternalPoses."""
    path = Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ExternalPoseError(f"바깥 자세 파일이 없음: {path}") from None
    except ValueError as e:
        raise ExternalPoseError(f"{path} 를 못 읽음 (JSON 오류 {e})") from None
    fr = d.get("frames") if isinstance(d, dict) else None
    if not fr:
        raise ExternalPoseError(f"{path}: frames 가 비어 있음 (형식: {{\"frames\": [{{\"image\", \"c2w\"}}]}})")
    names, c2w, K = [], {}, {}
    for k, f in enumerate(fr):
        nm = basename(f.get("image", ""))
        if not nm or "c2w" not in f:
            raise ExternalPoseError(f"{path}: frames[{k}] 에 image 또는 c2w 가 없음")
        if nm in c2w:
            raise ExternalPoseError(f"{path}: 사진 이름이 겹침 {nm}")
        names.append(nm)
        c2w[nm] = _check_pose(np.asarray(f["c2w"], float), f"{path.name} {nm}")
        if f.get("K") is not None:
            K[nm] = np.asarray(f["K"], float).reshape(3, 3)
    wh = tuple(int(v) for v in d["image_wh"]) if d.get("image_wh") else None
    return ExternalPoses(d.get("source", "json"), names, c2w, K, wh,
                         {"file": str(path), "frames": len(names), "poses": len(names)})


def write_pose_json(ep: ExternalPoses, path: Path) -> None:
    fr = []
    for n in ep.names:
        if n not in ep.c2w:
            continue
        e = {"image": n, "c2w": np.round(ep.c2w[n], 9).tolist()}
        if n in ep.K:
            e["K"] = np.round(ep.K[n], 6).tolist()
        fr.append(e)
    d = {"version": 1, "source": ep.source, "frames": fr}
    if ep.image_wh:
        d["image_wh"] = list(ep.image_wh)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d), encoding="utf-8")


def read_external(path: Path, image_wh: tuple[int, int] | None = None, frames_dir: Path | None = None,
                  allow_incomplete: bool = False) -> ExternalPoses:
    """폴더에 manifest.json 이 있으면 LingBot, poses.json 이 있으면 일반 JSON, .json 파일이면 일반 JSON."""
    p = Path(path)
    if p.is_dir() and (p / LINGBOT_MANIFEST).is_file():
        return read_lingbot(p, image_wh, frames_dir, allow_incomplete)
    if p.is_dir() and (p / POSE_JSON).is_file():
        return read_pose_json(p / POSE_JSON)
    if p.is_file() and p.suffix.lower() == ".json":
        return read_pose_json(p)
    if not p.exists():
        raise ExternalPoseError(f"바깥 자세 경로가 없음: {p}")
    raise ExternalPoseError(f"{p}: {LINGBOT_MANIFEST}(LingBot 출력) 또는 {POSE_JSON} 가 없음")


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """두 회전 차이 (도)."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


# ---------------------------------------------------------------- 깊이 (12-05, register.lingbot_depth)
@dataclass
class DepthSet:
    """LingBot 깊이 묶음. depth·conf (M, h, w) float16, 처리 크기(depth_wh) 화소. 값은 LingBot 단위 (자세 이동과 같은 축척)."""
    names: list[str]
    depth: np.ndarray
    conf: np.ndarray
    input_wh: tuple[int, int]                    # LingBot 처리 크기 (cover_resize 결과)
    image_wh: tuple[int, int] | None             # 원래 사진 크기
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.names)

    @property
    def depth_wh(self) -> tuple[int, int]:
        return int(self.depth.shape[2]), int(self.depth.shape[1])


def depth_order_pick(n: int, stride: int) -> list[int]:
    """입력 순서 번호 중 깊이를 남길 것: 0, stride, 2 stride, ... (마지막 장도)."""
    stride = max(1, int(stride))
    k = list(range(0, n, stride))
    if n and k[-1] != n - 1:
        k.append(n - 1)
    return k


def _depth_arrays(z, fn: str) -> tuple[np.ndarray, np.ndarray]:
    if "depth" not in z.files:
        raise ExternalPoseError(f"{fn}: depth 없음 (LingBot 을 --no-depth 로 돌렸음. register.lingbot_depth: true 로 다시)")
    D = np.asarray(z["depth"])
    if D.ndim == 4 and D.shape[-1] == 1:
        D = D[..., 0]
    if D.ndim != 3:
        raise ExternalPoseError(f"{fn}: depth 모양 {D.shape} ([N,h,w,1] 또는 [N,h,w] 여야 함)")
    if "depth_conf" in z.files:
        Cf = np.asarray(z["depth_conf"])
        if Cf.ndim == 4 and Cf.shape[-1] == 1:
            Cf = Cf[..., 0]
        if Cf.shape != D.shape:
            raise ExternalPoseError(f"{fn}: depth_conf {Cf.shape} 와 depth {D.shape} 모양이 다름")
    else:
        Cf = np.ones_like(D)
    return D, Cf


def read_depth_store(path: Path) -> DepthSet:
    with np.load(Path(path), allow_pickle=False) as z:
        names = [str(v) for v in z["names"]]
        info = json.loads(str(z["info"])) if "info" in z.files else {}
        wh = tuple(int(v) for v in z["image_wh"]) if "image_wh" in z.files and int(z["image_wh"][0]) > 0 else None
        return DepthSet(names, np.asarray(z["depth"], np.float16), np.asarray(z["conf"], np.float16),
                        tuple(int(v) for v in z["input_wh"]), wh, info)


def write_depth_store(ds: DepthSet, path: Path) -> Path:
    """깊이 간추림 npz (float16). 1,100장 4장마다 = 275장 x 512x288 x 2 x 2 B = 약 160 MB."""
    path = Path(path)
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez(tmp, names=np.array(ds.names), depth=ds.depth.astype(np.float16), conf=ds.conf.astype(np.float16),
             input_wh=np.array(ds.input_wh, int), image_wh=np.array(ds.image_wh or (0, 0), int),
             info=np.array(json.dumps(ds.info, ensure_ascii=False)))
    tmp.replace(path)
    return path


def read_lingbot_depth(out_dir: Path, stride: int = 1, image_wh: tuple[int, int] | None = None,
                       frames_dir: Path | None = None, use_store: bool = True) -> DepthSet:
    """LingBot 출력 폴더의 깊이 (k = stride 장마다, float16). 폴더에 DEPTH_STORE 가 있고 그 간격이 stride 를 나누면 그것을 씀.
    없으면 npz 를 하나씩 열어 depth·depth_conf 를 읽음 (모두 float32 로 두면 1,100장 1.3 GB 라 고른 장만)."""
    d = Path(out_dir)
    store = d / DEPTH_STORE
    if use_store and store.is_file():
        ds = read_depth_store(store)
        s0 = int(ds.info.get("stride", 1))
        if stride % s0 == 0:
            if stride != s0:
                order = {n: i for i, n in enumerate(ds.info.get("order", ds.names))}
                keep = [i for i, n in enumerate(ds.names) if order.get(n, 0) % stride == 0]
                ds = DepthSet([ds.names[i] for i in keep], ds.depth[keep], ds.conf[keep], ds.input_wh, ds.image_wh,
                              {**ds.info, "stride": stride})
            if image_wh:
                ds.image_wh = tuple(int(v) for v in image_wh)
            return ds
    mf = d / LINGBOT_MANIFEST
    if not mf.is_file():
        raise ExternalPoseError(f"{mf} 없음: 깊이를 읽을 LingBot 출력 폴더가 아님")
    try:
        man = json.loads(mf.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ExternalPoseError(f"{mf} 를 못 읽음 (JSON 오류 {e})") from None
    paths = man.get("image_paths") or []
    names = [basename(p) for p in paths]
    in_wh = tuple(int(v) for v in (man.get("input_wh") or (0, 0)))
    want = set(depth_order_pick(len(names), stride))
    files = man.get("completed_outputs") or sorted(p.name for p in d.glob("*.npz") if _NPZ_RE.match(p.name))
    got_n, got_d, got_c = [], [], []
    for fn in files:
        m = _NPZ_RE.match(fn)
        if m and not any(int(m.group(1)) <= i < int(m.group(2)) for i in want):
            continue                                   # 고른 장이 없는 묶음은 열지 않음
        p = d / fn
        if not p.is_file():
            raise ExternalPoseError(f"manifest 에 있는 {fn} 가 없음")
        with np.load(p, allow_pickle=False) as z:
            idx = np.asarray(z["raw_indices"], int).reshape(-1) if "raw_indices" in z.files else \
                np.arange(int(m.group(1)), int(m.group(2)))
            sel = [k for k, i in enumerate(idx) if int(i) in want]
            if not sel:
                continue
            D, Cf = _depth_arrays(z, fn)
            for k in sel:
                got_n.append(names[int(idx[k])])
                got_d.append(D[k].astype(np.float16))
                got_c.append(Cf[k].astype(np.float16))
    if not got_n:
        raise ExternalPoseError(f"{d}: 깊이가 든 npz 가 없음")
    wh = tuple(int(v) for v in image_wh) if image_wh else None
    if wh is None:
        for cand in ([Path(frames_dir) / names[0]] if frames_dir else []) + [Path(paths[0])]:
            wh = image_size(cand)
            if wh:
                break
    order = sorted(range(len(got_n)), key=lambda i: names.index(got_n[i]))
    D = np.stack([got_d[i] for i in order])
    if not np.isfinite(D.astype(np.float32)).all():
        D = np.where(np.isfinite(D), D, np.float16(0))
    info = {"dir": str(d), "stride": int(stride), "frames": len(names), "kept": len(got_n),
            "order": names, "depth_wh": [int(D.shape[2]), int(D.shape[1])], "dtype": "float16"}
    if in_wh[0] > 0 and (D.shape[2], D.shape[1]) != in_wh:
        info["note"] = f"깊이 크기 {D.shape[2]}x{D.shape[1]} != input_wh {in_wh[0]}x{in_wh[1]} (비율로 맞춤)"
    return DepthSet([got_n[i] for i in order], D, np.stack([got_c[i] for i in order]),
                    in_wh if in_wh[0] > 0 else (int(D.shape[2]), int(D.shape[1])), wh, info)


def depth_to_image_px(u, v, image_wh: tuple[int, int], input_wh: tuple[int, int],
                      depth_wh: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """깊이 화소 번호 (u, v) (처리 크기, 정수 = 화소) -> 원래 사진 좌표 (COLMAP: 화소 모서리 기준, 화소 가운데 = i + 0.5).
    덮기 크기 바꿈 + 가운데 자르기를 되돌림: 원래 x = (처리 x + left) / sx, 처리 x = u + 0.5.
    (LingBot 의 자체 역투영은 u 를 그대로 쓰고 cx = W/2: 처리 화소 반 칸 차이 = 4K 에서 약 3.75 px, 0.1° 미만)"""
    sx, sy, left, top = cover_crop(image_wh, input_wh)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    if depth_wh and tuple(depth_wh) != tuple(input_wh):
        u = (u + 0.5) * input_wh[0] / depth_wh[0] - 0.5
        v = (v + 0.5) * input_wh[1] / depth_wh[1] - 0.5
    return (u + 0.5 + left) / sx, (v + 0.5 + top) / sy


def image_to_depth_px(x, y, image_wh: tuple[int, int], input_wh: tuple[int, int],
                      depth_wh: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """depth_to_image_px 의 반대: 원래 사진 좌표 -> 깊이 화소 번호 (실수, 쌍선형 보간용)."""
    sx, sy, left, top = cover_crop(image_wh, input_wh)
    u = np.asarray(x, float) * sx - left - 0.5
    v = np.asarray(y, float) * sy - top - 0.5
    if depth_wh and tuple(depth_wh) != tuple(input_wh):
        u = (u + 0.5) * depth_wh[0] / input_wh[0] - 0.5
        v = (v + 0.5) * depth_wh[1] / input_wh[1] - 0.5
    return u, v
