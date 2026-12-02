"""바깥 자세(외부 SLAM·학습 모델이 낸 카메라 자세) 읽기. numpy 만 (사진 크기 읽을 때 PIL 또는 OpenCV).

지금 읽는 형식 두 가지 (read_external 이 알아서 고름):
1) LingBot-Map 2.0 (Robbyant, github.com/Robbyant/lingbot-map-v2, 가중치 robbyant/lingbot-map-v2-base-streaming)
   `infer.py --images <폴더> --output <새 폴더>` 출력 폴더. **CC BY-NC 4.0 (비상업)**: 연구·시험용으로만.
   출력 형식 (lingbot_map2/utils/cli.py, load_fn.py, pose_enc.py 를 읽어 확인, 2026-12-02 클론):
   - manifest.json: status ("running" | "failed" | "complete"), image_paths (입력 순서 = 파일 이름 자연 순서),
     input_wh [w, h] (처리 크기, 기본 512x288), pose_convention "C2W", scene_scale "arbitrary", completed_outputs [npz 이름]
   - <start:06d>_<end:06d>.npz: poses_c2w [N,4,4], intrinsics [N,3,3] (처리 크기 기준, 주점 = 가운데 W/2·H/2),
     raw_indices [N] (image_paths 번호), (depth, depth_conf, frame_indices, pose_enc 는 안 읽음)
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
