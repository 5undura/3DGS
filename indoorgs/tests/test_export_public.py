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
    hits = m.scan(tmp_path / "pub")
    assert all("teammate" in line for _, _, line in hits), [h for h in hits if "teammate" not in h[2]]
