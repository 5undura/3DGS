"""docs/SETTINGS.md is generated from config.py; it must not drift from it."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _gen():
    spec = importlib.util.spec_from_file_location("settings_reference", ROOT / "scripts" / "settings_reference.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_settings_reference_is_up_to_date():
    m = _gen()
    assert m.main(["--check"]) == 0, "run: python scripts/settings_reference.py"


def test_every_config_key_is_documented():
    import dataclasses
    from indoorgs import config
    text = (ROOT / "docs" / "SETTINGS.md").read_text(encoding="utf-8")
    for key, cname in _gen().BLOCKS:
        if cname is None:
            assert f"## `{key}`" in text
            continue
        for f in dataclasses.fields(getattr(config, cname)):
            row = next((ln for ln in text.split(f"## `{key}`", 1)[1].splitlines() if ln.startswith(f"| `{f.name}` |")),
                       None)
            assert row is not None, f"{key}.{f.name} missing"
            assert not row.rstrip().endswith("|  |"), f"{key}.{f.name} has no note (add a comment in config.py)"
    top = {f.name for f in dataclasses.fields(config.ProjectConfig)}
    assert top == {"sections" if k == "sections[]" else k for k, _ in _gen().BLOCKS}
