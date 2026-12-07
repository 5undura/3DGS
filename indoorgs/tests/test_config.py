from pathlib import Path

import pytest

from indoorgs import config

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


def test_demo_loads():
    cfg = config.load(DEMO / "project.yaml")
    assert [s.name for s in cfg.sections] == ["corridor1", "room_b117"]
    assert cfg.train.trainer == "brush" and cfg.fill.holes_only


@pytest.mark.parametrize("bad, msg", [
    ({"sections": []}, "empty"),
    ({"sections": [{"name": "복도", "video": "a"}]}, "ASCII"),
    ({"sections": [{"name": "a", "video": "x"}, {"name": "a", "video": "y"}]}, "duplicate"),
    ({"sections": [{"name": "a", "video": "x"}], "train": {"trainer": "postshot"}}, "train.trainer"),
    ({"sections": [{"name": "a", "video": "x"}], "trian": {}}, "unknown top-level"),
    ({"sections": [{"name": "a", "video": "x"}], "extract": {"min_dif": 3}}, "unknown key"),
])
def test_bad_configs(bad, msg):
    with pytest.raises(config.ConfigError, match=msg):
        config.parse(bad)
