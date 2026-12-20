"""register.mode self: Register._self_poses with a fake COLMAP mapper that writes two overlapping sub-models.

The pieces are joined through their shared images, written as self_pass1/poses.json, and a second call with the same
settings reads the cached poses without running the mapper again (review: _self_poses barely executed before)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing

from indoorgs.colmap import external_poses as xp, model as cm
from indoorgs.colmap.runner import ToolResult
from indoorgs.stages import register as R
from a_fixtures import ctx_of, make_model, make_project


def _db(path, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path))) as c, c:
        c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, camera_id INTEGER)")
        c.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        c.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, "
                  "data BLOB, config INTEGER)")
        c.executemany("INSERT INTO images VALUES (?, ?, 1)", [(i + 1, n) for i, n in enumerate(names)])


def _sub_model(full: cm.Model, keep: set[int]) -> cm.Model:
    images = {i: im for i, im in full.images.items() if i in keep}
    points = {k: p for k, p in full.points.items() if all(int(t[0]) in keep for t in p.track)}
    frames = [f for f in full.frames if f.id in keep]
    return cm.Model(full.cameras, images, points, frames, full.rigs_bytes)


def test_self_pass_joins_two_models_writes_poses_and_reuses_cache(tmp_path):
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: self}\n")
    ctx, logs = ctx_of(root)
    frames = sorted(ctx.paths.frames.glob("*.jpg"))
    _db(ctx.paths.db, [f.name for f in frames])
    full = make_model(30)
    calls = []

    def colmap(*args):
        calls.append(str(args[0]))
        assert args[0] == R.CMD_MAPPER
        out = args[list(args).index("--output_path") + 1]
        cm.write_model(_sub_model(full, set(range(1, 19))), out / "0")     # images 1-18
        cm.write_model(_sub_model(full, set(range(13, 31))), out / "1")    # images 13-30: 6 shared
        return ToolResult(0, [])

    col = ctx.paths.colmap
    mk = {R.SELF_DONE: col / R.SELF_DONE}
    ep = R.Register()._self_poses(ctx, colmap, mk, frames)
    assert isinstance(ep, xp.ExternalPoses), getattr(ep, "message", ep)
    assert calls == [R.CMD_MAPPER]
    assert len(ep.c2w) == 30 and ep.source == "self"
    sd = col / R.SELF_DIR
    assert (sd / xp.POSE_JSON).is_file() and (sd / "join.json").is_file()
    assert not (sd / "db_self.db").exists()                        # the database copy is removed afterwards
    join = json.loads((sd / "join.json").read_text(encoding="utf-8"))
    assert join["models"] == 2 and join["groups_left"] == []      # one joined group
    assert [(j["by"], j["shared"]) for j in join["joins"]] == [("shared images", 6)]
    assert any("2 model(s)" in m for m in logs), logs
    assert mk[R.SELF_DONE].read_text(encoding="utf-8").strip() == json.dumps(R._self_tag(ctx.project.cfg.register))
    # same settings -> cached poses, no second mapper run
    ep2 = R.Register()._self_poses(ctx, colmap, mk, frames)
    assert calls == [R.CMD_MAPPER]
    assert isinstance(ep2, xp.ExternalPoses) and sorted(ep2.c2w) == sorted(ep.c2w)


def test_self_pass_mapper_failure_is_a_stage_failure(tmp_path):
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: self}\n")
    ctx, _ = ctx_of(root)
    frames = sorted(ctx.paths.frames.glob("*.jpg"))
    _db(ctx.paths.db, [f.name for f in frames])
    res = R.Register()._self_poses(ctx, lambda *a: ToolResult(3, []), {R.SELF_DONE: ctx.paths.colmap / R.SELF_DONE},
                                   frames)
    assert not res.ok and "code 3" in res.message
    assert not (ctx.paths.colmap / R.SELF_DONE).exists()
