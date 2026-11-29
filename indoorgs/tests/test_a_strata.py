"""colmap/strata.py + register.candidates strata (거리 띠별 후보 짝 -> matches_importer)."""
import json

import numpy as np
import pytest

from indoorgs.colmap import runner, strata
from indoorgs.stages.register import Register
from a_fixtures import FakeRunner, arg, colmap_handlers, make_project
from test_a_register import _patch_verify, _write_priors, ctx_of


def _line(n, step):
    return np.stack([np.arange(n) * step, np.zeros(n), np.full(n, 1.4)], 1)


def test_strata_pairs_bands_and_sequential_skip():
    P = _line(200, 0.1)                     # 20 m 직선, 0.1 m 간격
    pairs, st = strata.strata_pairs(P, seq_overlap=5, near_m=2.0, band_m=2.0, max_distance=6.0, every=3)
    assert all(j - i > 5 for i, j in pairs) and pairs == sorted(set(pairs))
    d = {(i, j): abs(P[j, 0] - P[i, 0]) for i, j in pairs}
    assert max(d.values()) <= 6.0 + 1e-9
    near = [(i, j) for (i, j), v in d.items() if v <= 2.0]
    # near 는 모두 (2 m 안, 앞뒤 5장 밖)
    assert len(near) == sum(1 for i in range(200) for j in range(i + 6, 200) if abs(P[j, 0] - P[i, 0]) <= 2.0)
    assert st["per_band"]["near"] == len(near)
    # 먼 띠는 약 1/3 만
    for b in ("band1", "band2"):
        assert st["per_band"][b] == pytest.approx(st["candidates_per_band"][b] / 3, rel=0.05)
    assert st["pairs"] == len(pairs)


def test_strata_pairs_every_one_equals_radius_all_and_ignores_z():
    P = _line(60, 0.25)
    P[::2, 2] = 50.0                         # 높이는 안 봄 (spatial ignore_z 1 과 같음)
    pairs, _ = strata.strata_pairs(P, seq_overlap=2, near_m=1.0, band_m=1.5, max_distance=5.0, every=1)
    exp = [(i, j) for i in range(60) for j in range(i + 3, 60) if abs(P[j, 0] - P[i, 0]) <= 5.0 + 1e-9]
    assert pairs == exp


def test_strata_pairs_missing_positions():
    P = _line(40, 0.2)
    P[10] = np.nan
    pairs, _ = strata.strata_pairs(P, 3, 2.0, 2.0, 4.0, 2)
    assert not any(10 in p for p in pairs)


def test_register_candidates_strata(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {candidates: strata, strata_near_m: 0.5, "
                                                   "strata_band_m: 0.5, strata_every: 2, verify_max_distance: 3.0}\n")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)                # 0.1 m 간격 30장
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert Register().run(ctx).ok
    assert fake.names() == ["feature_extractor", "sequential_matcher", "pose_prior_mapper", "matches_importer",
                            "pose_prior_mapper", "image_undistorter"]
    col = ctx.paths.colmap
    mi = fake.calls[3]
    assert arg(mi, "--match_type") == "pairs" and arg(mi, "--database_path").endswith("db.db")
    lst = (col / "strata_pairs.txt").read_text(encoding="utf-8").split("\n")
    assert arg(mi, "--match_list_path") == str(col / "strata_pairs.txt")
    got = [tuple(ln.split()) for ln in lst if ln]
    idx = {n: k for k, n in enumerate(names)}
    assert got and all(idx[b] - idx[a] > 20 for a, b in got)      # seq_overlap 20 안은 뺌
    assert (col / "candidates.done").read_text(encoding="utf-8").startswith("sequential|strata|3.0|0.5|0.5|2|20")
    info = json.loads((col / "register.json").read_text(encoding="utf-8"))
    assert info["candidates"]["method"] == "strata" and info["candidates"]["pairs"] == len(got)


def test_register_candidates_strata_change_rematches(tmp_path, monkeypatch):
    """2차 전에 멈춘 뒤 후보 방식을 spatial -> strata 로 바꾸면 db.db 매칭부터 다시 (짝이 이미 DB 에 들어감)."""
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _write_priors(ctx)
    h = colmap_handlers()
    h["mapper"] = h["pose_prior_mapper"] = (lambda cmd: 1 if arg(cmd, "--database_path").endswith("db_verified.db")
                                            else colmap_handlers()["mapper"](cmd))
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    _patch_verify(monkeypatch, names, fake)
    assert not Register().run(ctx).ok
    ctx.project.cfg.register.candidates = "strata"
    fake2 = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake2)
    _patch_verify(monkeypatch, names, fake2)
    assert Register().run(ctx).ok
    assert fake2.names()[0] == "feature_extractor" and "matches_importer" in fake2.names()
    assert any("후보 짝 설정이 바뀜" in m for m in logs)


def test_config_candidates_checked():
    from indoorgs.config import ConfigError, parse
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    assert parse(base).register.candidates == "spatial"
    assert parse({**base, "register": {"candidates": "strata"}}).register.strata_every == 6
    for bad in ({"candidates": "knn"}, {"strata_every": 0}, {"strata_band_m": 0}, {"strata_every": 1.5}):
        with pytest.raises(ConfigError):
            parse({**base, "register": bad})
