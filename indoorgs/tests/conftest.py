"""Shared test setup."""
from __future__ import annotations


def pytest_configure(config):
    # trust.py writes ~/.indoorgs/trusted.json on `indoorgs init`; keep tests out of the real home folder
    import os
    import tempfile
    os.environ.setdefault("INDOORGS_HOME", tempfile.mkdtemp(prefix="indoorgs_home_"))
    config.addinivalue_line("markers", "slow: takes ~20 s; skip with -m 'not slow'")
    # FastAPI's TestClient sends Host: testserver; the GUI answers only local hosts (gui/server.py LOCAL_HOSTS)
    try:
        from indoorgs.gui import server
    except ImportError:          # fastapi not installed: GUI tests are skipped anyway
        return
    server.LOCAL_HOSTS.add("testserver")
