"""Section capture scope (rooms this video covers). CONTRACT.md section 4, sections/<name>/scope.json.

One floor plan (plan.json) per project, one video per section. A video may cover only part of the plan
(one room, one corridor), so each section sets its "captured rooms".
- Manual: sections/<name>/scope.json {"version": 1, "rooms": ["b117"]} (written by the GUI route tab)
    or project.yaml sections[].rooms. Both set and different = error (no override rule; set only one).
- Empty list / no file = auto: rooms containing cameras (walls/planes.rooms_for_cameras).
Used by: walls (rooms to build planes for), merge (overlap crop), GUI.

Public API
  manual_rooms(sec, paths)                   -> (rooms, source "scope.json"|"project.yaml"|None)  ScopeError
  check_rooms(plan, rooms)                   -> (in plan, not in plan)
  resolve(plan, sec, paths, centers, log)    -> (rooms, "manual"|"auto", record)
  path_rooms(plan, path_json)                rooms the route line passes through (GUI auto preview)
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
        raise schemas.SchemaError("scope.json: rooms must be a list of room id strings")
    if len(set(rooms)) != len(rooms):
        raise schemas.SchemaError(f"scope.json: duplicate room in rooms {rooms}")
    return list(rooms)


def read_scope(paths) -> list[str]:
    f = scope_json(paths)
    return parse_scope(schemas.read_json(f)) if f.exists() else []


def manual_rooms(sec, paths) -> tuple[list[str], str | None]:
    yaml_rooms = list(getattr(sec, "rooms", None) or []) if sec is not None else []
    try:
        file_rooms = read_scope(paths)
    except (schemas.SchemaError, ValueError) as e:
        raise ScopeError(f"{scope_json(paths)}: read failed: {e}") from e
    if yaml_rooms and file_rooms and sorted(yaml_rooms) != sorted(file_rooms):
        raise ScopeError(f"section {sec.name}: capture scope differs: project.yaml rooms {yaml_rooms}, "
                         f"scope.json {file_rooms}. Set only one (GUI uses scope.json)")
    if file_rooms:
        return file_rooms, "scope.json"
    if yaml_rooms:
        return yaml_rooms, "project.yaml"
    return [], None


def check_rooms(plan, rooms) -> tuple[list[str], list[str]]:
    ids = {r.id for r in plan.rooms}
    return [r for r in rooms if r in ids], [r for r in rooms if r not in ids]


def resolve(plan, sec, paths, centers=None, log=lambda m: None) -> tuple[list[str], str, dict]:
    """Manual scope if set (ids not in the plan are warned and dropped; ScopeError if none remain),
    else auto from camera positions. Record: {"rooms_source", "origin", "rooms_auto", "unknown"}"""
    from .walls.planes import rooms_for_cameras
    auto = rooms_for_cameras(plan, centers) if centers is not None and len(centers) else []
    rooms, origin = manual_rooms(sec, paths)
    rec: dict = {"rooms_auto": auto}
    if rooms:
        ok, bad = check_rooms(plan, rooms)
        name = sec.name if sec is not None else "?"
        if bad:
            log(f"warning: section {name} capture scope ({origin}): rooms {bad} not in plan.json, dropped")
            rec["unknown"] = bad
        if not ok:
            raise ScopeError(f"section {name} capture scope ({origin}) {rooms}: no room in plan.json "
                             f"(plan rooms: {[r.id for r in plan.rooms]})")
        rec.update(rooms_source="manual", origin=origin)
        return ok, "manual", rec
    rec.update(rooms_source="auto", origin=None)
    return auto, "auto", rec


def path_rooms(plan, path_json: Path, step: float = 0.25) -> list[str]:
    """rooms_for_cameras on the path.json line (else anchor points) sampled every step. Auto preview before registration."""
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
    """Camera centers (N, 3) of the section registration model (data_clean, else data), or None. Reads images only."""
    from .colmap import model as cmodel
    for src in (paths.data_clean, paths.data):
        try:
            d, ext = cmodel.find_model(src / "sparse" / "0")
        except FileNotFoundError:
            continue
        imgs = cmodel._read_images_bin(d / "images.bin") if ext == "bin" else cmodel.read_model(d).images
        return np.array([im.center for im in imgs.values()]) if imgs else np.zeros((0, 3))
    return None
