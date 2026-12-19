"""Build estimate scales whole-building stages with the frame count (newcomer test 12-19: two short clips were
quoted 2.7 h~14 h)."""
from types import SimpleNamespace

from indoorgs.gui import workspace as ws


def _proj(mode="two_pass"):
    return SimpleNamespace(cfg=SimpleNamespace(register=SimpleNamespace(mode=mode)))


def test_link_scales_with_frames():
    full = ws.stage_minutes(_proj(), "link", None)
    small = ws.stage_minutes(_proj(), "link", 40)
    assert small[1] < full[1] / 10
    assert ws.stage_minutes(_proj(), "link", 2 * ws.REF_IMAGES) == full


def test_train_does_not_scale():
    assert ws.stage_minutes(_proj(), "train", 40) == ws.STAGE_MINUTES["train"]
