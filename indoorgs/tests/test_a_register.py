import json

import pytest

from indoorgs.colmap import database, model as cm, runner
from indoorgs.project import Project
from indoorgs.stages.base import StageContext
from indoorgs.stages.register import Register
from a_fixtures import FakeRunner, arg, colmap_handlers, make_project


def ctx_of(root):
    p = Project(root)
    sec, paths = p.sections()[0]
    logs = []
    return StageContext(p, sec, paths, logs.append), logs


def test_register_plain(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    ctx, logs = ctx_of(root)
    res = Register().run(ctx)
    assert res.ok, res.message
    assert fake.names() == ["feature_extractor", "sequential_matcher", "mapper", "image_undistorter"]
    # 4.2.1 default quadratic_overlap=1 only makes pairs 2^k frames apart -> always 0
    assert arg(fake.calls[1], "--SequentialMatching.quadratic_overlap") == "0"
    fe = fake.calls[0]
    assert arg(fe, "--ImageReader.single_camera") == "1" and arg(fe, "--ImageReader.camera_model") == "OPENCV"
    # the largest model (0) was used
    assert arg(fake.calls[3], "--input_path").endswith("0")
    assert cm.count_images(ctx.paths.data_model) == 30
    assert json.loads((ctx.paths.colmap / "register.json").read_text())["mapper"] == "mapper"
    assert Register().is_done(ctx)


def test_register_plain_passes_mapper_args_and_reruns_on_change(tmp_path, monkeypatch):
    """register.mapper_args reach the plain-path mapper, and changing them redoes mapping (12-17: the exp_map
    ratio 1.3 run went through the plain path and never got the options)."""
    root = make_project(tmp_path / "p", extra_yaml='register: {pair_verify: false, mapper_args: ["--Mapper.ba_global_frames_ratio", "1.3"]}\n')
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    ctx, logs = ctx_of(root)
    assert Register().run(ctx).ok
    mp = [c for c in fake.calls if "mapper" in fake.names()[fake.calls.index(c)]][0]
    assert arg(mp, "--Mapper.ba_global_frames_ratio") == "1.3"
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace('"1.3"', '"1.5"'), encoding="utf-8")
    ctx2, _ = ctx_of(root)
    fake.calls.clear()
    assert Register().run(ctx2).ok
    mp = [c for c in fake.calls if "mapper" in fake.names()[fake.calls.index(c)]]
    assert mp and arg(mp[0], "--Mapper.ba_global_frames_ratio") == "1.5"


def test_register_prior_fallback(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {matcher: exhaustive, pair_verify: false}\n")
    ctx, logs = ctx_of(root)
    names = sorted(f.name for f in ctx.paths.frames.glob("*.jpg"))
    ctx.paths.colmap.mkdir(parents=True)
    ctx.paths.priors.write_text(json.dumps({"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": n, "xyz": [0.1 * i, 0, 1.4], "sigma": [0.5, 0.5, 0.3]} for i, n in enumerate(names)]}))
    h = colmap_handlers()
    seen = {}

    def ppm(cmd):
        seen["priors"] = database.count_pose_priors(arg(cmd, "--database_path"))
        return 1                                          # pose_prior_mapper fails
    h["pose_prior_mapper"] = ppm
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    res = Register().run(ctx)
    assert res.ok, res.message
    assert fake.names() == ["feature_extractor", "exhaustive_matcher", "pose_prior_mapper", "mapper",
                            "image_undistorter"]
    assert seen["priors"] == 30
    assert any("pose_prior_mapper failed" in m for m in logs)
    assert json.loads((ctx.paths.colmap / "register.json").read_text())["mapper"] == "mapper"


def test_register_prior_ok(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pair_verify: false}\n")
    ctx, _ = ctx_of(root)
    ctx.paths.colmap.mkdir(parents=True)
    ctx.paths.priors.write_text(json.dumps({"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": "f_00001_000000.jpg", "xyz": [0, 0, 1.4], "sigma": [0.5, 0.5, 0.3]}]}))
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    assert Register().run(ctx).ok
    assert "mapper" not in fake.names()
    assert json.loads((ctx.paths.colmap / "register.json").read_text())["mapper"] == "pose_prior_mapper"


def test_register_failure_moves_aside_and_resumes(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, _ = ctx_of(root)
    h = colmap_handlers()
    h["mapper"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    res = Register().run(ctx)
    assert not res.ok and "could not build a model" in res.message and "TROUBLESHOOTING.md" in res.message
    assert any(p.name.startswith("sparse_failed_") for p in ctx.paths.colmap.iterdir())
    assert (ctx.paths.colmap / "matching.done").exists()
    # rerun skips matching
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    assert Register().run(ctx).ok
    assert fake2.names() == ["mapper", "image_undistorter"]


def test_register_feature_fail(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, _ = ctx_of(root)
    fake = FakeRunner({"feature_extractor": lambda c: 3})
    monkeypatch.setattr(runner, "run", fake)
    res = Register().run(ctx)
    assert not res.ok and "feature_extractor" in res.message
    assert fake.names() == ["feature_extractor"]


def test_register_no_colmap(tmp_path):
    root = make_project(tmp_path / "p", colmap=False)
    ctx, _ = ctx_of(root)
    assert "COLMAP not found" in Register().run(ctx).message


def test_register_loop_detection_offline_fallback(tmp_path, monkeypatch):
    """If the vocabulary tree can't be downloaded (offline), retry once with loop_detection 0."""
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    h = colmap_handlers()
    h["sequential_matcher"] = lambda cmd: 1 if arg(cmd, "--SequentialMatching.loop_detection") == "1" else 0
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    assert Register().run(ctx).ok
    assert fake.names()[:3] == ["feature_extractor", "sequential_matcher", "sequential_matcher"]
    assert arg(fake.calls[2], "--SequentialMatching.loop_detection") == "0"
    assert arg(fake.calls[2], "--SequentialMatching.quadratic_overlap") == "0"
    assert "--SequentialMatching.vocab_tree_path" not in fake.calls[1]
    assert any("loop_detection 0" in m for m in logs)


def test_register_vocab_tree_path(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {vocab_tree: C:/tools/vocab.bin}\n")
    ctx, _ = ctx_of(root)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    assert Register().run(ctx).ok
    assert arg(fake.calls[1], "--SequentialMatching.vocab_tree_path") == "C:/tools/vocab.bin"


# ------------------------------------------------------- two-pass registration + pair verification (pair_verify)
import numpy as np  # noqa: E402

from indoorgs.colmap import pair_verify  # noqa: E402
from indoorgs.stages.diagnose import paths_in_plan_coords  # noqa: E402

MATCHERS = {"sequential_matcher", "exhaustive_matcher", "spatial_matcher"}


def _write_priors(ctx, n=30):
    names = sorted(f.name for f in ctx.paths.frames.glob("*.jpg"))[:n]
    ctx.paths.colmap.mkdir(parents=True, exist_ok=True)
    ctx.paths.priors.write_text(json.dumps({"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": nm, "xyz": [0.1 * i, 0, 1.4], "sigma": [0.5, 0.5, 0.3]} for i, nm in enumerate(names)]}))
    return names


def _patch_verify(monkeypatch, names, fake, n_ref=None):
    """Fake load_reference / verify_pairs / align: record when called (after how many commands) and the DB path."""
    seen = {}

    def load_ref(sparse_dir, priors, max_far_m=1.5, min_model=10, level=True, **kw):
        seen["ref_kw"] = kw
        seen["ref_dir"] = str(sparse_dir)
        poses = {nm: (np.eye(3), np.zeros(3)) for nm in names[:len(names) if n_ref is None else n_ref]}
        return pair_verify.Reference(poses, np.eye(3), np.zeros(4), {"models": [30], "poses": len(poses),
                                     "far_dropped": 0, "unfit_models": 0, "leveled_deg": [1.0]})

    def verify(db_path, ref, **kw):
        seen["verify_db"] = str(db_path)
        seen["verify_at"] = len(fake.calls)
        seen["verify_kw"] = kw
        return {"pairs": 100, "kept_sequential": 50, "kept": 40, "drop_rot": 6, "drop_dir": 3, "drop_unknown": 1,
                "drop_no_pose": 0, "dropped": 10, "ref_poses": len(ref.poses)}

    def align(model, priors, level=True):
        seen["align_level"] = level
        return model, {"scale": 1.0, "yaw_deg": 0.0, "resid_median_m": 0.1, "n_priors": 30, "leveled_deg": 2.0,
                       "level": level, "far_1m": 0, "transform": {}}
    monkeypatch.setattr(pair_verify, "load_reference", load_ref)
    monkeypatch.setattr(pair_verify, "verify_pairs", verify)
    monkeypatch.setattr(pair_verify, "align_model_to_priors", align)
    return seen


def test_register_pair_verify_flow(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    seen = _patch_verify(monkeypatch, names, fake)
    res = Register().run(ctx)
    assert res.ok, res.message
    assert fake.names() == ["feature_extractor", "sequential_matcher", "pose_prior_mapper", "spatial_matcher",
                            "pose_prior_mapper", "image_undistorter"]
    col = ctx.paths.colmap
    seq, p1, spa, p2, und = fake.calls[1:]
    assert arg(seq, "--SequentialMatching.quadratic_overlap") == "0"
    assert arg(seq, "--SequentialMatching.loop_detection") == "0"
    assert arg(seq, "--SequentialMatching.overlap") == "20"
    # pass 1: db.db -> sparse_pass1
    assert arg(p1, "--database_path").endswith("db.db") and arg(p1, "--output_path").endswith("sparse_pass1")
    assert arg(p1, "--overwrite_priors_covariance") == "0"
    # candidate pairs: same db.db, spatial 12 m, 300 neighbors, ignore_z
    assert arg(spa, "--database_path").endswith("db.db")
    assert float(arg(spa, "--SpatialMatching.max_distance")) == 12.0
    assert arg(spa, "--SpatialMatching.max_num_neighbors") == "300"
    assert arg(spa, "--SpatialMatching.ignore_z") == "1"
    # verification: after adding candidates, on the copy. No matchers run on the copy afterwards
    assert seen["ref_dir"].endswith("sparse_pass1")
    assert seen["verify_db"].endswith("db_verified.db") and (col / "db_verified.db").exists()
    assert seen["verify_at"] == 4
    assert not any(fake.key(c) in MATCHERS for c in fake.calls[seen["verify_at"]:])
    kw = dict(seen["verify_kw"])
    loose = kw.pop("ref_loose")
    assert len(kw.pop("prior_pos")) == 30 and kw.pop("unknown_max_m") == 0.0     # route-distance keep is off by default
    assert len(kw.pop("route_yaw")) == 30                                          # + heading check
    assert kw == {"seq_keep": 10, "rot_tol_deg": 30.0, "dir_tol_deg": 45.0, "drop_unknown": True}
    assert loose is not None                                    # verify_unknown loose (default)
    # pass 2: db_verified.db -> sparse, pose_prior_mapper (pass2_priors true by default), no seed on first attempt
    assert arg(p2, "--database_path").endswith("db_verified.db")
    assert arg(p2, "--output_path") == str(ctx.paths.sparse)
    assert arg(p2, "--overwrite_priors_covariance") == "0" and "--Mapper.random_seed" not in p2
    # undistort the directly fitted model
    assert arg(und, "--input_path").replace("\\", "/").endswith("sparse_aligned/0")
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "pose_prior_mapper" and info["aligned"] is True and info["mode"] == "pair_verify"
    assert info["pass2_priors"] is True and info["folded"] is False
    assert len(info["pass2_attempts"]) == 1 and info["pass2_attempts"][0]["chosen"] is True
    assert info["pair_verify"]["dropped"] == 10 and info["pair_verify"]["reference"]["poses"] == 30
    assert info["model"] == "sparse_aligned/0"
    assert seen["align_level"] is True
    for f in ("matching.done", "pass1.done", "candidates.done", "verify.done", "mapper.done"):
        assert (col / f).exists(), f
    assert paths_in_plan_coords(ctx.paths)
    assert "pair verification removed 10" in res.message


def test_register_pair_verify_exhaustive_candidates(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {matcher: exhaustive, gimbal_level: false}\n")
    ctx, _ = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    seen = _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    # pass-1 matching is sequential regardless of matcher; candidates are added with exhaustive
    assert fake.names()[:4] == ["feature_extractor", "sequential_matcher", "pose_prior_mapper", "exhaustive_matcher"]
    assert seen["align_level"] is False


def test_register_pair_verify_pass2_falls_back_to_mapper(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass2_priors: true}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    ok_mapper = h["pose_prior_mapper"]
    h["pose_prior_mapper"] = lambda cmd: 1 if arg(cmd, "--database_path").endswith("db_verified.db") else ok_mapper(cmd)
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    assert fake.names()[4:] == ["pose_prior_mapper", "mapper", "image_undistorter"]
    assert arg(fake.calls[5], "--database_path").endswith("db_verified.db")
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "mapper" and info["aligned"] is True
    assert paths_in_plan_coords(ctx.paths)          # floor plan coords even with mapper if fitted directly
    assert any(p.name.startswith("sparse_prior_failed_") for p in ctx.paths.colmap.iterdir())


def test_register_pair_verify_small_reference_uses_pass1(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    seen = _patch_verify(monkeypatch, names, fake, n_ref=10)          # 10 of 30 images < half
    assert Register().run(ctx).ok
    # pass 1 saw every 3rd image only (pass1_stride default 3): all images are mapped on db.db (no verification)
    assert fake.names() == ["feature_extractor", "sequential_matcher", "pose_prior_mapper", "spatial_matcher",
                            "pose_prior_mapper", "image_undistorter"]
    assert "--Mapper.image_list_path" not in fake.calls[4] and arg(fake.calls[4], "--database_path").endswith("db.db")
    assert "verify_db" not in seen and not (ctx.paths.colmap / "db_verified.db").exists()
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["pair_verify"]["skipped"] and info["aligned"] is True
    assert any("under half" in m for m in logs)


def test_register_pair_verify_resume_after_candidate_failure(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, _ = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    h["spatial_matcher"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    res = Register().run(ctx)
    assert not res.ok and "candidate pair" in res.message
    col = ctx.paths.colmap
    assert (col / "pass1.done").exists() and (col / "sparse_pass1").is_dir() and ctx.paths.db.exists()
    # rerun: features·pass 1 skipped, resumes from adding candidates
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert fake2.names() == ["spatial_matcher", "pose_prior_mapper", "image_undistorter"]


def test_register_pair_verify_pass1_failure_plain_mapper(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    h["pose_prior_mapper"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    assert fake.names() == ["feature_extractor", "sequential_matcher", "pose_prior_mapper", "mapper",
                            "image_undistorter"]
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "mapper" and info["aligned"] is False
    assert not paths_in_plan_coords(ctx.paths)


def test_register_mode_change_rematches(tmp_path, monkeypatch):
    """A DB matched only with the old method (plain) is moved aside and rematched when switching to pair_verify."""
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    h = colmap_handlers()
    h["mapper"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    assert not Register().run(ctx).ok                       # plain matching done, registration fails
    assert (ctx.paths.colmap / "matching.done").read_text() == "plain"
    names = _write_priors(ctx)
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert fake2.names()[:2] == ["feature_extractor", "sequential_matcher"]
    assert any(p.name.startswith("db_failed_") for p in ctx.paths.colmap.iterdir())
    assert any("matching method changed" in m for m in logs)


def test_register_pair_verify_priors_changed_restarts(tmp_path, monkeypatch):
    """If the route is edited after pass 1 (failed at candidates) and priors.json changes, stale pass-1 poses·DB
    are not reused."""
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    h["spatial_matcher"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert not Register().run(ctx).ok
    col = ctx.paths.colmap
    assert (col / "pass1.done").read_text(encoding="utf-8").strip()
    d = json.loads(ctx.paths.priors.read_text(encoding="utf-8"))
    for f in d["frames"]:
        f["xyz"][1] += 2.0
    ctx.paths.priors.write_text(json.dumps(d), encoding="utf-8")
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert fake2.names() == ["feature_extractor", "sequential_matcher", "pose_prior_mapper", "spatial_matcher",
                            "pose_prior_mapper", "image_undistorter"]
    assert any("priors.json" in m and "changed" in m for m in logs)
    # stale intermediates are moved aside, not deleted
    assert any(x.name.startswith("db_failed_") for x in col.iterdir())
    assert any(x.name.startswith("sparse_pass1_failed_") for x in col.iterdir())


def test_register_rerun_does_not_resume_unfinished(tmp_path, monkeypatch):
    """--rerun (e.g. from extract) with an unfinished register: stale DB·pass-1 results are not reused."""
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    h["spatial_matcher"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert not Register().run(ctx).ok
    ctx.rerun = True
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert fake2.names()[:3] == ["feature_extractor", "sequential_matcher", "pose_prior_mapper"]
    assert any(x.name.startswith("db_failed_") for x in ctx.paths.colmap.iterdir())


def test_register_pair_verify_mapper_fallback_without_level_not_aligned(tmp_path, monkeypatch):
    """Pass 2 switched to plain mapper with gimbal_level off: up direction unknown, so not floor plan coords."""
    root = make_project(tmp_path / "p", extra_yaml="register: {gimbal_level: false}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    ok_mapper = h["pose_prior_mapper"]
    h["pose_prior_mapper"] = lambda cmd: 1 if arg(cmd, "--database_path").endswith("db_verified.db") else ok_mapper(cmd)
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    seen = _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "mapper" and info["aligned"] is False and "align_level" not in seen
    assert not paths_in_plan_coords(ctx.paths)
    assert arg(fake.calls[-1], "--input_path").replace("\\", "/").endswith("colmap/sparse/0")


def test_register_pair_verify_settings_changed_reverifies(tmp_path, monkeypatch):
    """Pair verification settings changed after stopping before pass 2: old verify.done·db_verified.db not reused."""
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    ok_prior = h["pose_prior_mapper"]
    calls = {"n": 0}

    def prior(cmd):
        calls["n"] += 1
        return ok_prior(cmd) if calls["n"] == 1 else 1
    h["pose_prior_mapper"] = prior
    h["mapper"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert not Register().run(ctx).ok
    col = ctx.paths.colmap
    assert (col / "verify.done").exists() and (col / "db_verified.db").exists()
    ctx.project.cfg.register.verify_rot_tol_deg = 20.0
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    seen = _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert seen["verify_kw"]["rot_tol_deg"] == 20.0
    assert fake2.names() == ["pose_prior_mapper", "image_undistorter"]
    assert any("pair verification settings" in m for m in logs)
    assert any(x.name.startswith("db_verified_failed_") for x in col.iterdir())
    st = json.loads((col / "verify.done").read_text(encoding="utf-8"))
    assert st["settings"]["rot_tol_deg"] == 20.0


# ---------------------------------------------------------------- speed: pass1_stride, pass2_mapper (e2e_v4/SPEED.md)
from indoorgs.stages import register as reg_mod  # noqa: E402


def _global_handlers():
    h = colmap_handlers()
    h["view_graph_calibrator"] = lambda cmd: None
    h["global_mapper"] = h["mapper"]
    return h


def test_pass1_image_list():
    names = [f"f_{i:05d}.jpg" for i in range(1, 11)]
    assert reg_mod.pass1_image_list(names, 1) == names
    assert reg_mod.pass1_image_list(list(reversed(names)), 3) == [names[i] for i in (0, 3, 6, 9)]
    assert reg_mod.pass1_image_list(names, 4) == [names[i] for i in (0, 4, 8, 9)]     # last image always included
    assert reg_mod.pass1_image_list([], 4) == []


def test_register_pass1_stride_image_list_and_interpolation(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass1_stride: 3}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    seen = _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    assert fake.names() == ["feature_extractor", "sequential_matcher", "pose_prior_mapper", "spatial_matcher",
                            "pose_prior_mapper", "image_undistorter"]
    col = ctx.paths.colmap
    p1, p2 = fake.calls[2], fake.calls[4]
    lst = arg(p1, "--Mapper.image_list_path")
    assert lst == str(col / "pass1_images.txt")
    assert (col / "pass1_images.txt").read_text(encoding="utf-8").split() == names[::3] + [names[-1]]
    assert "--Mapper.image_list_path" not in p2                      # pass 2 uses all
    assert arg(p1, "--database_path").endswith("db.db")
    assert seen["ref_kw"] == {"order": names, "interp_max_gap": 6}
    assert (col / "pass1.done").read_text(encoding="utf-8").endswith("|stride=3")
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["pass1_stride"] == 3 and info["pass2_mapper"] == "incremental"
    assert json.loads((col / "verify.done").read_text(encoding="utf-8"))["settings"]["pass1_stride"] == 3


def test_register_pass1_stride_1_keeps_old_markers(tmp_path, monkeypatch):
    """1 is the same as before: no image list option, no interpolation, pass1.done·verify fingerprints unchanged."""
    root = make_project(tmp_path / "p", extra_yaml="register: {pass1_stride: 1}\n")
    ctx, _ = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    seen = _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    col = ctx.paths.colmap
    assert "--Mapper.image_list_path" not in fake.calls[2] and not (col / "pass1_images.txt").exists()
    assert seen["ref_kw"] == {}
    assert (col / "pass1.done").read_text(encoding="utf-8") == reg_mod._priors_tag(ctx.paths.priors)
    assert "pass1_stride" not in json.loads((col / "verify.done").read_text(encoding="utf-8"))["settings"]


def test_register_pass1_stride_changed_before_candidates_redoes_pass1_only(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass1_stride: 1}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    h["spatial_matcher"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert not Register().run(ctx).ok
    ctx.project.cfg.register.pass1_stride = 4
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert fake2.names() == ["pose_prior_mapper", "spatial_matcher", "pose_prior_mapper", "image_undistorter"]
    assert "--Mapper.image_list_path" in fake2.calls[0]
    assert any("redo from pass 1" in m for m in logs)
    assert any(x.name.startswith("sparse_pass1_failed_") for x in ctx.paths.colmap.iterdir())   # old pass 1 moved aside


def test_register_pass1_stride_changed_after_candidates_rematches(tmp_path, monkeypatch):
    """If candidates are already in db.db, pass 1 can't be rerun (fake pairs would mix in) -> redo from matching."""
    root = make_project(tmp_path / "p", extra_yaml="register: {pass1_stride: 1}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    ok_prior = h["pose_prior_mapper"]
    h["pose_prior_mapper"] = lambda cmd: 1 if arg(cmd, "--database_path").endswith("db_verified.db") else ok_prior(cmd)
    h["mapper"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert not Register().run(ctx).ok
    assert (ctx.paths.colmap / "candidates.done").exists()
    ctx.project.cfg.register.pass1_stride = 4
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert fake2.names()[0] == "feature_extractor"
    assert any("redo from matching" in m for m in logs)
    assert any(x.name.startswith("db_failed_") for x in ctx.paths.colmap.iterdir())             # old db.db moved aside


def test_register_pass2_global(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass2_mapper: global}\n")
    ctx, _ = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(_global_handlers())
    monkeypatch.setattr(runner, "run", fake)
    seen = _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    assert fake.names() == ["feature_extractor", "sequential_matcher", "pose_prior_mapper", "spatial_matcher",
                            "view_graph_calibrator", "global_mapper", "image_undistorter"]
    col = ctx.paths.colmap
    vgc, glo = fake.calls[4], fake.calls[5]
    # on a copy of the verified copy (db_global.db). db_verified.db is kept
    assert arg(vgc, "--database_path").endswith("db_global.db") and arg(glo, "--database_path").endswith("db_global.db")
    assert arg(glo, "--output_path") == str(ctx.paths.sparse) and arg(glo, "--image_path") == str(ctx.paths.frames)
    assert (col / "db_verified.db").exists() and (col / "db_global.db").exists()
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "global_mapper" and info["aligned"] is True and info["pass2_mapper"] == "global"
    assert info["model"] == "sparse_aligned/0" and seen["align_level"] is True
    assert paths_in_plan_coords(ctx.paths)
    assert arg(fake.calls[-1], "--input_path").replace("\\", "/").endswith("sparse_aligned/0")


def test_register_pass2_global_without_level_not_plan(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass2_mapper: global, gimbal_level: false}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(_global_handlers())
    monkeypatch.setattr(runner, "run", fake)
    seen = _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "global_mapper" and info["aligned"] is False and "align_level" not in seen
    assert not paths_in_plan_coords(ctx.paths)
    assert any("global_mapper result with gimbal_level" in m for m in logs)


def test_register_pass2_global_failure_falls_back_to_prior_mapper(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass2_mapper: global, pass2_priors: true}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = _global_handlers()
    h["global_mapper"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    assert fake.names()[4:] == ["view_graph_calibrator", "global_mapper", "pose_prior_mapper", "image_undistorter"]
    assert arg(fake.calls[6], "--database_path").endswith("db_verified.db")
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "pose_prior_mapper" and info["aligned"] is True
    assert any(p.name.startswith("sparse_global_failed_") for p in ctx.paths.colmap.iterdir())


def test_register_pass2_mapper_change_reruns_pass2_only(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    ctx.project.cfg.register.pass2_mapper = "global"
    fake2 = FakeRunner(_global_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert fake2.names() == ["view_graph_calibrator", "global_mapper", "image_undistorter"]
    assert any("pass-2 mapper changed" in m for m in logs)
    col = ctx.paths.colmap
    assert any(x.name.startswith("sparse_failed_") for x in col.iterdir())          # old pass 2 moved aside
    assert json.loads((col / "register.json").read_text(encoding="utf-8"))["mapper"] == "global_mapper"
    # same settings again: registration skipped
    fake3 = FakeRunner(_global_handlers())
    monkeypatch.setattr(runner, "run", fake3)
    _patch_verify(monkeypatch, names, fake3)
    assert Register().run(ctx).ok
    assert fake3.names() == ["image_undistorter"]


def test_config_pass1_stride_and_pass2_mapper_checked(tmp_path):
    from indoorgs.config import ConfigError, parse
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    assert parse({**base, "register": {"pass1_stride": 4, "pass2_mapper": "global"}}).register.pass1_stride == 4
    for bad in ({"pass1_stride": 0}, {"pass1_stride": 2.5}, {"pass1_stride": True}, {"pass2_mapper": "glomap"}):
        with pytest.raises(ConfigError):
            parse({**base, "register": bad})


# ------------------------------------- pass 2 plain mapper (pass2_priors) + fold check·retry (SPEED.md section 4)
def _patch_align_seq(monkeypatch, stats_list):
    """Each align_model_to_priors call returns the next stats from stats_list (the last one repeats)."""
    calls = {"n": 0}

    def align(model, priors, level=True):
        st = dict(stats_list[min(calls["n"], len(stats_list) - 1)])
        calls["n"] += 1
        n_mv, dist = st.pop("_move", (0, 0.0))
        # fold check measures each image's distance to priors -> model with the first n_mv images moved by dist in y
        if n_mv:
            ims = dict(model.images)
            for iid in sorted(ims)[:n_mv]:
                im = ims[iid]
                ims[iid] = cm.Image(im.id, im.q, im.t - np.array([0.0, dist, 0.0]), im.camera_id, im.name, im.xy, im.pid)
            model = cm.Model(model.cameras, ims, model.points, model.frames, model.rigs_bytes)
        return model, {"scale": 1.0, "yaw_deg": 0.0, "n_priors": 30, "leveled_deg": 2.0, "level": level,
                       "transform": {}, **st}
    monkeypatch.setattr(pair_verify, "align_model_to_priors", align)
    return calls


GOOD = {"resid_median_m": 0.2, "far_1m": 1}
FOLD = {"resid_median_m": 0.5, "far_1m": 12, "_move": (12, 5.0)}   # 12/30 = 40% are 5 m off > 20%


def test_register_pass2_priors_change_reruns_pass2_only(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    col = ctx.paths.colmap
    # old register.json (no pass2_priors = finished with pose_prior_mapper) equals the default (true), not rerun
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    info.pop("pass2_priors")
    (col / "register.json").write_text(json.dumps(info), encoding="utf-8")
    fake1 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake1)
    _patch_verify(monkeypatch, names, fake1)
    assert Register().run(ctx).ok
    assert fake1.names() == ["image_undistorter"]
    # switching to false reruns pass 2 only, with plain mapper
    ctx.project.cfg.register.pass2_priors = False
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert fake2.names() == ["mapper", "image_undistorter"]
    assert arg(fake2.calls[0], "--database_path").endswith("db_verified.db")
    assert "--overwrite_priors_covariance" not in fake2.calls[0]
    assert any("pass2_priors" in m and "redo from pass 2" in m for m in logs)
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "mapper" and info["pass2_priors"] is False and info["aligned"] is True
    # back to true reruns pass 2 only, with pose_prior_mapper
    ctx.project.cfg.register.pass2_priors = True
    fake3 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake3)
    _patch_verify(monkeypatch, names, fake3)
    assert Register().run(ctx).ok
    assert fake3.names() == ["pose_prior_mapper", "image_undistorter"]
    assert arg(fake3.calls[0], "--database_path").endswith("db_verified.db")
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "pose_prior_mapper" and info["pass2_priors"] is True and info["aligned"] is True
    assert sum(x.name.startswith("sparse_failed_") for x in col.iterdir()) == 2       # old pass 2 results moved aside
    # same settings: skipped
    fake4 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake4)
    _patch_verify(monkeypatch, names, fake4)
    assert Register().run(ctx).ok
    assert fake4.names() == ["image_undistorter"]


def test_register_pass2_plain_mapper_failure_falls_back_to_prior_mapper(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass2_priors: false}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    h["mapper"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    assert fake.names()[4:] == ["mapper", "pose_prior_mapper", "image_undistorter"]
    assert arg(fake.calls[5], "--overwrite_priors_covariance") == "0"
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "pose_prior_mapper" and info["aligned"] is True
    assert any(p.name.startswith("sparse_mapper_failed_") for p in ctx.paths.colmap.iterdir())


def test_register_pass2_global_failure_falls_back_to_plain_mapper(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass2_mapper: global, pass2_priors: false}\n")
    ctx, _ = ctx_of(root)
    names = _write_priors(ctx)
    h = _global_handlers()
    h["global_mapper"] = lambda cmd: 1
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    assert fake.names()[4:] == ["view_graph_calibrator", "global_mapper", "mapper", "image_undistorter"]
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "mapper" and info["aligned"] is True


def test_register_fold_retry_with_new_seed(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass2_priors: false}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    _patch_align_seq(monkeypatch, [FOLD, GOOD])
    assert Register().run(ctx).ok
    assert fake.names()[4:] == ["mapper", "mapper", "image_undistorter"]
    assert "--Mapper.random_seed" not in fake.calls[4] and arg(fake.calls[5], "--Mapper.random_seed") == "1"
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    att = info["pass2_attempts"]
    assert [a["seed"] for a in att] == [None, 1] and [a["folded"] for a in att] == [True, False]
    assert att[1]["chosen"] and not att[0].get("chosen") and info["folded"] is False
    assert att[0]["fold"]["far_frac"] == 0.4 and "3 m" in att[0]["why"][0]     # 75% folded -> far_m capped at 3 m
    assert att[0]["fold"]["segments"][0]["range"] == "#1~#12"                          # where the problem is
    assert info["align"]["far_1m"] == 1 and info["model"] == "sparse_aligned/0" and info["aligned"] is True
    # folded attempts moved aside (not deleted), names in register.json
    assert (col / att[0]["moved"]["sparse"]).is_dir() and att[0]["moved"]["sparse"].startswith("sparse_fold1_")
    assert (col / att[0]["moved"]["aligned"]).is_dir()
    assert (col / "sparse_aligned" / "0").is_dir()
    assert any("looks folded" in m for m in logs)


def test_register_fold_all_attempts_keeps_lowest_residual(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass2_priors: false, fold_retries: 2}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    # 16/30 images 3·2·4 m off -> median residual 3·2·4 m > 1.25 m (= 2.5 x sigma 0.5): all folded, all different
    _patch_align_seq(monkeypatch, [{"resid_median_m": 0.6, "far_1m": 10, "_move": (16, 3.0)},
                                   {"resid_median_m": 0.4, "far_1m": 10, "_move": (16, 2.0)},
                                   {"resid_median_m": 0.9, "far_1m": 10, "_move": (16, 4.0)}])
    assert Register().run(ctx).ok
    assert fake.names()[4:] == ["mapper", "mapper", "mapper", "image_undistorter"]      # fold_retries 2
    assert [arg(c, "--Mapper.random_seed") for c in fake.calls[5:7]] == ["1", "2"]
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    att = info["pass2_attempts"]
    assert [a.get("chosen", False) for a in att] == [False, True, False]
    assert info["folded"] is True and info["align"]["resid_median_m"] == 0.4
    assert "moved" not in att[1] and att[0]["moved"]["sparse"].startswith("sparse_fold1_")
    assert att[2]["moved"]["sparse"].startswith("sparse_fold3_")
    for a in (att[0], att[2]):
        assert (col / a["moved"]["sparse"]).is_dir() and (col / a["moved"]["aligned"]).is_dir()
    assert (col / "sparse").is_dir() and (col / "sparse_aligned" / "0").is_dir()
    assert sum(x.name.startswith("sparse_fold") for x in col.iterdir()) == 2
    assert any("using attempt 2" in m and "all folded" in m for m in logs)


def test_register_fold_retry_mapper_failure_restores_first(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {fold_retries: 1, pass2_priors: false}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    ok_mapper, ok_prior = h["mapper"], h["pose_prior_mapper"]
    h["mapper"] = lambda cmd: 1 if "--Mapper.random_seed" in cmd else ok_mapper(cmd)
    h["pose_prior_mapper"] = lambda cmd: 1 if "--Mapper.random_seed" in cmd else ok_prior(cmd)
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    _patch_align_seq(monkeypatch, [FOLD])
    assert Register().run(ctx).ok
    assert fake.names()[4:] == ["mapper", "mapper", "pose_prior_mapper", "image_undistorter"]
    col = ctx.paths.colmap
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    att = info["pass2_attempts"]
    assert len(att) == 2 and att[0]["chosen"] and "failed" in att[1]
    assert info["folded"] is True and info["aligned"] is True
    assert (col / "sparse_aligned" / "0").is_dir()
    assert arg(fake.calls[-1], "--input_path").replace("\\", "/").endswith("sparse_aligned/0")


def test_register_fold_retries_zero_only_checks(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {fold_retries: 0, pass2_priors: false}\n")
    ctx, _ = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    _patch_align_seq(monkeypatch, [FOLD])
    assert Register().run(ctx).ok
    assert fake.names()[4:] == ["mapper", "image_undistorter"]
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["folded"] is True and len(info["pass2_attempts"]) == 1


def test_config_pass2_priors_and_fold_retries(tmp_path):
    from indoorgs.config import ConfigError, parse
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    c = parse(base).register
    assert c.pass2_priors is True and c.fold_retries is None
    assert parse({**base, "register": {"pass2_priors": False, "fold_retries": 0}}).register.pass2_priors is False
    for bad in ({"fold_retries": -1}, {"fold_retries": True}, {"fold_retries": 1.5}):
        with pytest.raises(ConfigError):
            parse({**base, "register": bad})


def test_register_fold_retry_default_prior_mapper_gets_seed(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {fold_retries: 1}\n")     # default pass2_priors true
    ctx, _ = ctx_of(root)
    names = _write_priors(ctx)
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    _patch_align_seq(monkeypatch, [FOLD, GOOD])
    assert Register().run(ctx).ok
    assert fake.names()[4:] == ["pose_prior_mapper", "pose_prior_mapper", "image_undistorter"]
    p2b = fake.calls[5]
    assert arg(p2b, "--Mapper.random_seed") == "1" and arg(p2b, "--overwrite_priors_covariance") == "0"
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "pose_prior_mapper" and [a["folded"] for a in info["pass2_attempts"]] == [True, False]


def test_register_feature_args_passthrough(tmp_path, monkeypatch):
    """register.extract_args·match_args appended as-is to feature_extractor·all matchers; change -> redo matching."""
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    rc = ctx.project.cfg.register
    rc.extract_args, rc.match_args = ["--X.type", "A"], ["--Y.type", "B"]
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    by = {fake.key(c): c for c in fake.calls}
    assert arg(by["feature_extractor"], "--X.type") == "A"
    assert "--Y.type" not in by["feature_extractor"]
    for m in ("sequential_matcher", "spatial_matcher"):
        assert arg(by[m], "--Y.type") == "B"
    assert "feat=" in (ctx.paths.colmap / "matching.done").read_text()
    # changing options moves the old DB aside and redoes features
    rc.match_args = ["--Y.type", "C"]
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    ctx2 = StageContext(ctx.project, ctx.section, ctx.paths, logs.append)
    Register().run(ctx2)
    assert fake2.names()[0] == "feature_extractor"
    assert any("matching method changed" in m for m in logs)


def test_mapper_args_reach_the_plain_and_global_paths(tmp_path):
    """register.mapper_args go to every incremental mapper call, also the plain (no verification) path; with
    mapper: global they wait for the incremental fallback (P11-3)."""
    from a_fixtures import make_project as mk
    from indoorgs.colmap.runner import ToolResult
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.register import Register
    root = mk(tmp_path / "p", extra_yaml="register:\n  mapper: global\n"
              "  mapper_args: ['--Mapper.ba_global_max_num_iterations', '20']\n")
    pr = Project(root)
    sec, paths = pr.sections()[0]
    calls = []

    def colmap(cmd, *args):
        calls.append((cmd, [str(a) for a in args]))
        return ToolResult(1)
    ctx = StageContext(pr, sec, paths, lambda s: None)
    (tmp_path / "sp").mkdir()
    (tmp_path / "db.db").write_bytes(b"")
    Register()._map(ctx, None, colmap, tmp_path / "db.db", tmp_path / "sp")
    by = {c: a for c, a in calls}
    assert "--Mapper.ba_global_max_num_iterations" in by["mapper"]
    assert "--Mapper.ba_global_max_num_iterations" not in by.get("global_mapper", [])


def test_stale_settings_named_when_register_is_skipped(tmp_path):
    """P13-4: changing register args after a finished run is reported (run skips the done stage)."""
    import json as _json
    from a_fixtures import make_project as mk
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.register import INFO, Register
    root = mk(tmp_path / "p", extra_yaml="register:\n  mapper_args: ['--Mapper.ba_global_frames_ratio', '1.3']\n")
    pr = Project(root)
    sec, paths = pr.sections()[0]
    ctx = StageContext(pr, sec, paths, lambda s: None)
    assert Register().stale_settings(ctx) is None                     # nothing ran yet
    paths.data_model.mkdir(parents=True, exist_ok=True)
    paths.colmap.mkdir(parents=True, exist_ok=True)
    (paths.colmap / INFO).write_text(_json.dumps({"mode": "plain", "matcher": pr.cfg.register.matcher}))
    assert Register().stale_settings(ctx) == "register.mapper_args"
    (paths.colmap / INFO).write_text(_json.dumps(
        {"mode": 'plain|map=["--Mapper.ba_global_frames_ratio", "1.3"]', "matcher": "nope"}))
    assert Register().stale_settings(ctx) == "register.matcher"
    (paths.colmap / INFO).write_text(_json.dumps({"mode": "import"}))
    assert Register().stale_settings(ctx) is None
    ma = 'plain|map=["--Mapper.ba_global_frames_ratio", "1.3"]'
    (paths.colmap / INFO).write_text(_json.dumps({"mode": ma.replace("plain", "external")}))
    assert Register().stale_settings(ctx) == "register.mode"          # review 12-17: mode switch was not reported
    pr.cfg.register.mode = "self"
    (paths.colmap / INFO).write_text(_json.dumps({"mode": ma}))
    assert Register().stale_settings(ctx) == "register.mode"
    pr.cfg.register.mode = "anchored"                                 # may fall back to the default flow: not stale
    assert Register().stale_settings(ctx) is None


def test_registered_cover_pieces(tmp_path):
    """P14-1: model sizes under sparse; split only when the model used leaves other real models out."""
    from indoorgs.colmap import model as cm
    from indoorgs.stages.register import registered_cover
    sp = tmp_path / "sparse"
    for d, n in (("0", 60), ("1", 25), ("2", 3)):
        (sp / d).mkdir(parents=True)
        (sp / d / "images.bin").write_bytes(int(n).to_bytes(8, "little"))
        for f in ("cameras.bin", "points3D.bin"):
            (sp / d / f).write_bytes(b"\0" * 8)
    (sp / "junk").mkdir()
    c = registered_cover(sp, 60, 100)
    assert c["pieces"] == [60, 25, 3] and c["pieces_10"] == 2 and c["split"] and c["frac"] == 0.6
    merged = registered_cover(sp, 88, 100)      # recover / fold brought the pieces in
    assert not merged["split"]
    assert registered_cover(tmp_path / "none", 5, 0)["frac"] == 0.0


def test_min_registered_frac_config():
    import pytest
    from indoorgs.config import ConfigError, parse
    base = {"sections": [{"name": "a", "video": "x"}]}
    assert parse(base).register.min_registered_frac == 0.7
    assert parse({**base, "register": {"min_registered_frac": 0}}).register.min_registered_frac == 0
    for bad in (-0.1, 1.5, True, "x"):
        with pytest.raises(ConfigError):
            parse({**base, "register": {"min_registered_frac": bad}})


def test_partly_registered_rule():
    from indoorgs.stages.register import partly_registered
    assert partly_registered({"frac": 0.5, "split": False}, 0.7)
    assert partly_registered({"frac": 0.9, "split": True}, 0.7)
    assert not partly_registered({"frac": 0.9, "split": False}, 0.7)
    assert not partly_registered({"frac": 0.1, "split": True}, 0)                  # 0 = never warn
    assert not partly_registered(None, 0.7)
