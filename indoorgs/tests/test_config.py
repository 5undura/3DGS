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
    ({"sections": [{"name": "a", "video": "x"}], "trian": {}}, "unknown setting \"trian\" \\(did you mean \"train\""),
    ({"sections": [{"name": "a", "video": "x"}], "extract": {"min_dif": 3}}, "unknown setting \"extract.min_dif\""),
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


def test_wrong_value_types_fail_at_load():
    """A wrong type in project.yaml fails when the file is read, with the key named,
    not later inside a stage as a traceback."""
    import pytest
    from indoorgs import config
    base = {"sections": [{"name": "a", "video": "a.mp4"}]}
    for sec, key, val in [("qa", "max_splats", "3M"), ("register", "seq_overlap", 2.5),
                          ("extract", "max_frames", "two"), ("register", "self_stride", True),
                          ("train", "lichtfeld_overrides", [1]), ("extract", "sharp_ratio", "0.8")]:
        with pytest.raises(config.ConfigError, match=f"{sec}.{key}"):
            config.parse({**base, sec: {key: val}})
    with pytest.raises(config.ConfigError, match="must be a table"):
        config.parse({**base, "train": ["x"]})
    cfg = config.parse({**base, "finetune": {"lr_mean": "2e-6"}})   # YAML reads 2e-6 as text
    assert cfg.finetune.lr_mean == 2e-6
    assert config.parse({**base, "extract": {"max_frames": None}}).extract.max_frames == \
        config.ExtractCfg().max_frames                                 # `max_frames:` left empty = default
