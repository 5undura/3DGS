"""scripts/export_public.py (neither it nor this test file is exported)."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_public.py"
pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="export script is not part of the public copy")


def test_export_only_flags_pending_credits(tmp_path):
    """P22-4: after the clean-up the only strings the export flags are the credits waiting on P22-3 (teammate); a new
    site-specific string anywhere in the exported files fails here instead of at publishing time."""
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
    hits = m.scan(tmp_path / "pub")
    assert all("teammate" in line for _, _, line in hits), [h for h in hits if "teammate" not in h[2]]


def test_export_rewrites_install_lines_and_lists_dead_links(tmp_path):
    """Review 12-17: the export still sent users to the research repo (`cd 3DGS/indoorgs` does not exist there)."""
    spec = importlib.util.spec_from_file_location("exp", SCRIPT)
    exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp)
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("git clone -b indoorgs https://github.com/5undura/3DGS.git && cd 3DGS/indoorgs"
                                        "   # the package lives on the indoorgs branch\n[x](docs/missing.md) [y](README.md)\n",
                                        encoding="utf-8")
    exp.rewrite_clone(tmp_path, "https://github.com/someone/indoorgs.git")
    t = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "git clone https://github.com/someone/indoorgs.git && cd indoorgs" in t and "3DGS" not in t
    assert exp.dead_links(tmp_path) == [("README.md", "docs/missing.md")]
