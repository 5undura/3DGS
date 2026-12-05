"""여러 구간 정합을 건물 좌표의 COLMAP 모델 하나로 묶기 (12-05 PLAN_FIX_ALL 1번 J1: 복도 1·2 같이 학습).

각 구간 data (images + sparse/0, PINHOLE) 를 merged/layout.json 의 구간 행렬 M = [s R | t] (구간 -> 건물) 로 옮겨 합침.
  점: X' = M X.  자세 (cam_from_world R_c, t_c): R' = R_c R^T, t' = s t_c - R' t  (카메라 좌표를 s 배 = 투영 같음).
  사진 이름은 "<접두어>_<원래 이름>" (하위 폴더도 그대로), 카메라·사진·점 번호는 구간마다 겹치지 않게 다시 매김.
  카메라는 구간마다 따로 (내부값 다름). frames/rigs 는 안 씀 (학습기는 cameras/images/points 만 읽음).
사진은 복사 (원본은 읽기만). 결과 폴더가 이미 있으면 멈춤.

공개 API
  join_models(parts, out_dir, log) -> dict      parts = [(접두어, data 폴더, 4x4)]
  read_layout_matrices(layout_json) -> {구간: 4x4}
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from .. import plyio, schemas
from . import model as cmodel
from .pair_verify import rot2qvec


def read_layout_matrices(path: Path) -> dict[str, np.ndarray]:
    """merge 가 쓴 merged/layout.json (sections: {구간: {matrix_4x4}}) 의 최종 행렬."""
    d = schemas.read_json(Path(path))
    secs = d.get("sections")
    if not isinstance(secs, dict):
        raise ValueError(f"{path}: merge 가 쓴 layout.json 이 아님 (sections 표 없음)")
    return {n: np.asarray(e["matrix_4x4"], float) for n, e in secs.items() if isinstance(e, dict) and "matrix_4x4" in e}


def transform_model(m: cmodel.Model, M: np.ndarray) -> None:
    """m 을 제자리에서 건물 좌표로 (닮음 변환 M)."""
    s, R, t = plyio.similarity_parts(M)
    for im in m.images.values():
        Rc = cmodel.qvec2rot(im.q)
        Rn = Rc @ R.T
        im.q = rot2qvec(Rn)
        im.t = s * np.asarray(im.t, float) - Rn @ t
    for p in m.points.values():
        p.xyz = s * (R @ np.asarray(p.xyz, float)) + t


def join_models(parts: list[tuple[str, Path, np.ndarray]], out_dir: Path, log=lambda m: None,
                copy_images: bool = True) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} 가 이미 있음 (새 폴더를 줄 것)")
    prefixes = [p for p, _, _ in parts]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"접두어가 겹침: {prefixes}")
    cams, imgs, pts = {}, {}, {}
    cid0 = iid0 = pid0 = 0
    rec = {"parts": []}
    todo = []
    for prefix, data, M in parts:
        data = Path(data)
        mdir, _ = cmodel.find_model(data / "sparse")
        m = cmodel.read_model(mdir)
        kinds = {cmodel.CAM_NAMES.get(c.model, str(c.model)) for c in m.cameras.values()}
        if not kinds <= {"SIMPLE_PINHOLE", "PINHOLE"}:
            raise ValueError(f"{data}: 왜곡 보정 안 된 카메라 {sorted(kinds)} (data_clean/data 처럼 PINHOLE 폴더를 줄 것)")
        transform_model(m, M)
        cmap = {c: cid0 + k + 1 for k, c in enumerate(sorted(m.cameras))}
        imap = {i: iid0 + k + 1 for k, i in enumerate(sorted(m.images))}
        pmap = {p: pid0 + k + 1 for k, p in enumerate(sorted(m.points))}
        for c, cam in m.cameras.items():
            cam.id = cmap[c]
            cams[cam.id] = cam
        for i, im in m.images.items():
            src = data / "images" / im.name
            im.id, im.camera_id = imap[i], cmap[im.camera_id]
            im.name = f"{prefix}_{im.name}"
            pid = np.asarray(im.pid, np.int64)
            if len(pid):
                im.pid = np.array([pmap.get(int(x), -1) if x >= 0 else -1 for x in pid], np.int64)
            imgs[im.id] = im
            todo.append((src, out_dir / "images" / im.name))
        for p, pt in m.points.items():
            pt.id = pmap[p]
            tr = np.asarray(pt.track, np.uint32).copy()
            if len(tr):
                tr[:, 0] = [imap[int(x)] for x in tr[:, 0]]
            pt.track = tr
            pts[pt.id] = pt
        s, _, _ = plyio.similarity_parts(M)
        rec["parts"].append({"prefix": prefix, "data": str(data), "images": len(m.images), "points": len(m.points),
                             "cameras": len(m.cameras), "scale": round(s, 5)})
        log(f"{prefix}: 사진 {len(m.images)}장, 점 {len(m.points):,}개, 카메라 {len(m.cameras)}, 축척 x{s:.4f} <- {data}")
        cid0, iid0, pid0 = max(cams), max(imgs), max(pts) if pts else pid0
    missing = [str(s) for s, _ in todo if not s.is_file()]
    if missing:
        raise FileNotFoundError(f"사진 {len(missing)}장 없음 (예: {missing[0]})")
    cmodel.write_model(cmodel.Model(cams, imgs, pts), out_dir / "sparse" / "0")
    if copy_images:
        for src, dst in todo:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    rec.update(images=len(imgs), points=len(pts), cameras=len(cams), out=str(out_dir),
               plan_coords=True)   # merge layout 행렬 = 도면(건물) 좌표 -> 가져오면 walls·fill 이 도면 기준으로 돎
    schemas.write_json(out_dir / "joint.json", rec)
    log(f"묶음: 사진 {len(imgs)}장, 점 {len(pts):,}개, 카메라 {len(cams)} -> {out_dir}")
    return rec
