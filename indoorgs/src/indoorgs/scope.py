"""구간 촬영 범위 (이 영상이 찍은 방). CONTRACT.md 4절 sections/<name>/scope.json.

한 프로젝트에 도면(plan.json) 하나, 구간마다 영상 하나. 영상이 도면 일부(방 하나, 복도 하나)만 찍을 수 있어서
구간마다 "찍은 방"을 정한다.
- 수동: sections/<name>/scope.json {"version": 1, "rooms": ["b117"]} (GUI 동선 탭이 씀)
  또는 project.yaml sections[].rooms. 둘 다 적혀 있고 다르면 오류 (덮어쓰기 규칙 없음, 한 곳에만 적을 것).
- 빈 목록·파일 없음 = 자동: 카메라가 들어 있는 방 (walls/planes.rooms_for_cameras).
쓰는 곳: walls(면 만들 방), merge(겹치는 곳 자르기), GUI.

공개 API
  manual_rooms(sec, paths)                   -> (방 목록, 출처 "scope.json"|"project.yaml"|None)  ScopeError
  check_rooms(plan, rooms)                   -> (도면에 있는 것, 없는 것)
  resolve(plan, sec, paths, centers, log)    -> (방, "manual"|"auto", 기록)
  path_rooms(plan, path_json)                동선 선이 지나는 방 (GUI 자동 미리보기)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import schemas


class ScopeError(ValueError):
    pass


def scope_json(paths) -> Path:
    return paths.scope_json


def parse_scope(d: dict) -> list[str]:
    schemas._check_version(d, "scope.json")
    rooms = d.get("rooms", [])
    if not isinstance(rooms, list) or not all(isinstance(r, str) and r for r in rooms):
        raise schemas.SchemaError("scope.json: rooms 는 방 id 글자 목록")
    if len(set(rooms)) != len(rooms):
        raise schemas.SchemaError(f"scope.json: rooms 에 같은 방이 두 번 {rooms}")
    return list(rooms)


def read_scope(paths) -> list[str]:
    f = scope_json(paths)
    return parse_scope(schemas.read_json(f)) if f.exists() else []


def manual_rooms(sec, paths) -> tuple[list[str], str | None]:
    yaml_rooms = list(getattr(sec, "rooms", None) or []) if sec is not None else []
    try:
        file_rooms = read_scope(paths)
    except (schemas.SchemaError, ValueError) as e:
        raise ScopeError(f"{scope_json(paths)} 읽기 실패: {e}") from e
    if yaml_rooms and file_rooms and sorted(yaml_rooms) != sorted(file_rooms):
        raise ScopeError(f"구간 {sec.name}: 촬영 범위가 project.yaml rooms {yaml_rooms} 와 scope.json {file_rooms} 두 곳에 "
                         "다르게 적혀 있음. 한 곳만 쓸 것 (GUI 는 scope.json)")
    if file_rooms:
        return file_rooms, "scope.json"
    if yaml_rooms:
        return yaml_rooms, "project.yaml"
    return [], None


def check_rooms(plan, rooms) -> tuple[list[str], list[str]]:
    ids = {r.id for r in plan.rooms}
    return [r for r in rooms if r in ids], [r for r in rooms if r not in ids]


def resolve(plan, sec, paths, centers=None, log=lambda m: None) -> tuple[list[str], str, dict]:
    """수동 범위가 있으면 그것(도면에 없는 id 는 경고하고 뺌, 하나도 안 남으면 ScopeError),
    없으면 카메라 위치로 자동. 기록: {"rooms_source", "origin", "rooms_auto", "unknown"}"""
    from .walls.planes import rooms_for_cameras
    auto = rooms_for_cameras(plan, centers) if centers is not None and len(centers) else []
    rooms, origin = manual_rooms(sec, paths)
    rec: dict = {"rooms_auto": auto}
    if rooms:
        ok, bad = check_rooms(plan, rooms)
        name = sec.name if sec is not None else "?"
        if bad:
            log(f"경고: 구간 {name} 촬영 범위({origin})의 방 {bad} 이 plan.json 에 없음 (뺌)")
            rec["unknown"] = bad
        if not ok:
            raise ScopeError(f"구간 {name} 촬영 범위({origin}) {rooms}: plan.json 에 있는 방이 하나도 없음 "
                             f"(있는 방: {[r.id for r in plan.rooms]})")
        rec.update(rooms_source="manual", origin=origin)
        return ok, "manual", rec
    rec.update(rooms_source="auto", origin=None)
    return auto, "auto", rec


def path_rooms(plan, path_json: Path, step: float = 0.25) -> list[str]:
    """path.json 선(없으면 고정점 점들)을 step 간격으로 찍어 rooms_for_cameras. 정합 전 자동 미리보기."""
    from .walls.planes import rooms_for_cameras
    if not Path(path_json).exists():
        return []
    try:
        cp = schemas.parse_path(schemas.read_json(path_json))
    except (schemas.SchemaError, KeyError, TypeError, ValueError):
        return []
    pts = cp.stroke or [a.point for a in cp.anchors if a.point is not None]
    if not pts:
        return []
    P = np.asarray(pts, float)
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    Q = np.concatenate(out)
    return rooms_for_cameras(plan, np.c_[Q, np.zeros(len(Q))])


def camera_centers(paths) -> np.ndarray | None:
    """구간 정합 모델(data_clean, 없으면 data)의 카메라 중심 (N, 3). 모델이 없으면 None. images 만 읽음."""
    from .colmap import model as cmodel
    for src in (paths.data_clean, paths.data):
        try:
            d, ext = cmodel.find_model(src / "sparse" / "0")
        except FileNotFoundError:
            continue
        imgs = cmodel._read_images_bin(d / "images.bin") if ext == "bin" else cmodel.read_model(d).images
        return np.array([im.center for im in imgs.values()]) if imgs else np.zeros((0, 3))
    return None
