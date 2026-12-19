"""scripts/export_public.py (neither it nor this test file is exported)."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_public.py"
pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="export script is not part of the public copy")


def test_export_only_flags_pending_credits(tmp_path):
    """P22-4: the export flags no personal or site-specific string; a new one anywhere in the exported files fails
    here instead of at publishing time (team members are credited in README by GitHub ID, P22-3)."""
    spec = importlib.util.spec_from_file_location("export_public", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.main([str(tmp_path / "pub")]) == 0
    assert not (tmp_path / "pub" / "scripts" / "export_public.py").exists()
    assert not (tmp_path / "pub" / "tests" / "test_export_public.py").exists()
    readme = (tmp_path / "pub" / "experiments" / "README.md").read_text(encoding="utf-8")
    assert "not supported" in readme                  # P35 d: copied research scripts are marked as such
    for name in ("seethrough/run.py", "room_place/learned_reloc.py"):
        if name in readme:
            assert (tmp_path / "pub" / "experiments" / name).is_file(), name   # README names only copied files
    # R1 / P39: the public copy is FloorSplat; nothing names the old product except the cited CVPR paper
    pub = tmp_path / "pub"
    assert (pub / "src" / "floorsplat" / "legacy.py").is_file() and not (pub / "src" / "indoorgs").exists()
    assert (pub / "windows" / "FloorSplat.bat").read_bytes().count(b"\r\n") > 3        # CRLF kept
    assert m.rename_product(pub, "floorsplat") == (0, [])
    assert "IndoorGS, CVPR" in (pub / "src" / "floorsplat" / "trainers" / "prep.py").read_text(encoding="utf-8")
    assert 'OLD_NAME = "indoor" + "gs"' in (pub / "src" / "floorsplat" / "legacy.py").read_text(encoding="utf-8")
    assert "name = \"floorsplat\"" in (pub / "pyproject.toml").read_text(encoding="utf-8")
    qs = (pub / "docs" / "QUICKSTART.md").read_text(encoding="utf-8")
    assert "branch" not in qs.split("## 2")[0]                         # review 21: no research-repo branch hint
    cl = (pub / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "an FloorSplat" not in cl and "cited IndoorGS (CVPR" in cl
    hits = m.scan(tmp_path / "pub")
    assert hits == [], hits


def test_export_rewrites_install_lines_and_lists_dead_links(tmp_path):
    """Review 12-17: the export still sent users to the research repo (`cd 3DGS/indoorgs` does not exist there)."""
    spec = importlib.util.spec_from_file_location("exp", SCRIPT)
    exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp)
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("git clone -b indoorgs https://github.com/5undura/3DGS.git && cd 3DGS/indoorgs"
                                        "   # the package lives on the indoorgs branch\n[x](docs/missing.md) [y](README.md)\n",
                                        encoding="utf-8")
    exp.rewrite_clone(tmp_path, "https://github.com/someone/indoorgs.git")  # (name kept: rename is a later step)
    t = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "git clone https://github.com/someone/indoorgs.git && cd indoorgs" in t and "3DGS" not in t
    assert exp.dead_links(tmp_path) == [("README.md", "docs/missing.md")]


def test_rename_edge_cases(tmp_path):
    spec = importlib.util.spec_from_file_location("exp2", SCRIPT)
    exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp)
    (tmp_path / "a.md").write_text("an IndoorGS run. IndoorGS 는 됨. IndoorGS 로그. IndoorGS (CVPR 2025)\n", encoding="utf-8")
    assert exp.rename_product(tmp_path, "floorsplat") == (1, [])
    assert (tmp_path / "a.md").read_text(encoding="utf-8") == \
        "a FloorSplat run. FloorSplat 은 됨. FloorSplat 로그. IndoorGS (CVPR 2025)\n"
    with pytest.raises(ValueError):
        exp.rename_product(tmp_path, "Floor-Splat")
    (tmp_path / "indoorgs_x.txt").write_text("1")
    (tmp_path / "floorsplat_x.txt").write_text("2")
    with pytest.raises(FileExistsError):
        exp.rename_product(tmp_path, "floorsplat")

