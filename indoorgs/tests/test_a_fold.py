"""colmap/fold.py: pass-2 registration fold judgment."""
import numpy as np

from indoorgs.colmap import fold
from a_fixtures import make_model


def test_fold_metrics_good_model():
    m = make_model(30)
    ref = {im.name: (np.eye(3), im.center) for im in m.images.values()}
    r = fold.fold_metrics(m, {"far_1m": 1, "n_priors": 30, "resid_median_m": 0.2}, ref)
    assert r["images"] == 30 and r["far_frac"] == round(1 / 30, 4) and r["teleports"] == 0
    assert r["rot_checked"] == 30 and r["rot_bad"] == 0
    assert fold.judge(r, 0.2, 1.0, 5, 0.2) == []


def test_fold_metrics_teleports_and_rotation():
    m = make_model(30, teleport_at=10)
    flip = np.diag([-1.0, -1.0, 1.0])                      # yaw 180° (placed reversed)
    ref = {im.name: (flip, im.center) for im in list(m.images.values())[:20]}
    r = fold.fold_metrics(m, {"far_1m": 2, "n_priors": 30, "resid_median_m": 0.3}, ref)
    assert r["teleports"] >= 2 and r["rot_bad"] == 20 and r["rot_frac"] == 1.0
    why = fold.judge(r, 0.2, 1.0, 2, 0.2)
    assert any("teleport" in w for w in why) and any("rotated" in w for w in why)
    assert not any("teleport" in w for w in fold.judge(r, 0.2, 1.0, 0, 0.2))     # 0 = not checked


def test_fold_judge_far_and_resid():
    assert fold.judge({"far_frac": 0.38, "resid_median_m": 0.47, "teleports": 0}, 0.2, 1.0, 5, 0.2)
    assert fold.judge({"far_frac": 0.07, "resid_median_m": 5.5, "teleports": 0}, 0.2, 1.0, 5, 0.2)
    assert not fold.judge({"far_frac": 0.07, "resid_median_m": 0.28, "teleports": 0}, 0.2, 1.0, 5, 0.2)


def test_fold_score_order():
    a = {"aligned": True, "folded": False, "fold": {"resid_median_m": 0.5, "images": 200}}
    b = {"aligned": True, "folded": True, "fold": {"resid_median_m": 0.1, "images": 255}}
    c = {"aligned": False, "folded": None, "fold": None}
    d = {"aligned": True, "folded": False, "fold": {"resid_median_m": 0.5, "images": 250}}
    assert sorted([b, c, a, d], key=fold.score) == [d, a, b, c]
