"""Shared test setup: no test reads or writes this PC's real per-user folder or finds its real tools."""
from __future__ import annotations

import os

import pytest

# this PC's values when the test run started: the tool search must not see them (tests set their own)
_MACHINE_KEYS = ("HOME", "USERPROFILE", "SystemDrive", "LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)",
                 "INDOORGS_TOOLS", "INDOOR" + "GS_TOOLS")
_MACHINE_ENV = {k: os.environ.get(k) for k in _MACHINE_KEYS}


def _norm(d: str) -> str:
    return os.path.normcase(os.path.realpath(d.strip().strip('"'))) if d.strip() else ""


_MACHINE_PATH = {_norm(d) for d in os.environ.get("PATH", "").split(os.pathsep)} - {""}


def pytest_configure(config):
    # FastAPI's TestClient sends Host: testserver; the GUI answers only local hosts (gui/server.py LOCAL_HOSTS)
    try:
        from indoorgs.gui import server
    except ImportError:          # fastapi not installed: GUI tests are skipped anyway
        return
    server.LOCAL_HOSTS.add("testserver")


@pytest.fixture(scope="session", autouse=True)
def _private_home(tmp_path_factory):
    """trust.py writes <home>/trusted.json on `indoorgs init`, the GUI its token: always a fresh folder for the run,
    even when the developer has INDOORGS_HOME set (their real trust list is never touched)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("INDOORGS_HOME", str(tmp_path_factory.mktemp("indoorgs_home")))
        yield


def _test_env() -> dict:
    """os.environ without this PC's tool locations: PATH entries and home/program folders present when the run
    started are dropped; anything a test set itself (monkeypatch.setenv) is kept."""
    env = dict(os.environ)
    for k, v in _MACHINE_ENV.items():
        if v is not None and env.get(k) == v:
            env.pop(k)
    env["PATH"] = os.pathsep.join(d for d in env.get("PATH", "").split(os.pathsep)
                                  if d.strip() and _norm(d) not in _MACHINE_PATH)
    return env


@pytest.fixture(autouse=True)
def _hide_machine_tools(request, monkeypatch):
    """`indoorgs init`, `check` and the GUI's new project search PATH, ~/tools, C:/tools, Program Files and the
    LingBot folders. Without this, ~40 CLI tests scanned the real machine and passed or failed by what is installed.
    Calls that pass their own env are unchanged. Opt out with @pytest.mark.machine_tools."""
    if request.node.get_closest_marker("machine_tools"):
        return
    try:
        from indoorgs import lingbot
        from indoorgs import tools_detect as td
    except ImportError:
        return
    find, common, lb_roots = td.find_tools, td.common_roots, lingbot.default_roots

    def find_tools(search_roots=(), env=None, *a, **k):
        return find(search_roots, _test_env() if env is None else env, *a, **k)

    monkeypatch.setattr(td, "find_tools", find_tools)
    monkeypatch.setattr(td, "common_roots", lambda env=None: common(_test_env() if env is None else env))
    monkeypatch.setattr(lingbot, "default_roots", lambda env=None: lb_roots(_test_env() if env is None else env))


@pytest.fixture(autouse=True)
def _cli_trusts_test_projects(request, monkeypatch):
    """Most CLI tests write project.yaml with fake tool paths and call `check` / `run` (no terminal to answer the
    trust y/N): the CLI treats those projects as trusted. The gate itself is tested with @pytest.mark.trust_gate
    (tests/test_z_security.py). The GUI and trust.py are unchanged by this."""
    if request.node.get_closest_marker("trust_gate"):
        return
    try:
        from indoorgs import cli
    except ImportError:
        return
    monkeypatch.setattr(cli, "project_trusted", lambda p: True)
