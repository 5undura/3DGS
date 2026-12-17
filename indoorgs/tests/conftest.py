"""Shared test setup."""
from __future__ import annotations


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes ~20 s; skip with -m 'not slow'")
    # FastAPI's TestClient sends Host: testserver; the GUI answers only local hosts (gui/server.py LOCAL_HOSTS)
    try:
        from indoorgs.gui import server
    except ImportError:          # fastapi not installed: GUI tests are skipped anyway
        return
    server.LOCAL_HOSTS.add("testserver")
