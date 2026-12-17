from pathlib import Path

import pytest

from indoorgs import config

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


def test_demo_loads():
    cfg = config.load(DEMO / "project.yaml")
    assert [s.name for s in cfg.sections] == ["corridor1", "room_r101"]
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


def test_yaml_bare_off_for_string_choices(tmp_path):
    """YAML 1.1 reads a bare `off` as false: every string choice that offers "off" takes it (merge.layout_to_plan used
    to fail with "one of ['auto', 'off']")."""
    import yaml
    from indoorgs import config
    text = ("sections: [{name: a, video: x}]\nmerge: {layout_to_plan: off, split: off}\nwalls: {detect: off}\n"
            "fill: {walls: off}\n")
    cfg = config.parse(yaml.safe_load(text))
    assert cfg.merge.layout_to_plan == "off" and cfg.merge.split == "off"
    assert cfg.walls.detect == "off" and cfg.fill.walls == "off"
    import pytest
    with pytest.raises(config.ConfigError):            # a choice without "off" still refuses false
        config.parse(yaml.safe_load("sections: [{name: a, video: x}]\nregister: {matcher: off}\n"))
