"""Smoke test of an installed wheel (CI): the command runs, a project can be made, and the GUI serves its page and the
bundled three.js from the installed package data (a missing package-data pattern only shows up here, not in an
editable install).

    python wheel_smoke.py            # run from outside the source tree, in a venv with the wheel[gui] and httpx

Exits non-zero on the first problem.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

NAME = "indoorgs"


def main() -> int:
    pkg = importlib.import_module(NAME)
    where = Path(pkg.__file__).resolve()
    if "site-packages" not in where.parts:
        print(f"{NAME} was imported from {where}, not from the installed wheel: run this outside the source tree")
        return 1
    out = subprocess.run([NAME, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    print(out)
    if pkg.__version__ not in out:
        print(f"--version printed {out!r}, package says {pkg.__version__}")
        return 1
    with tempfile.TemporaryDirectory() as d:
        os.environ[NAME.upper() + "_HOME"] = str(Path(d) / "home")       # trust list, GUI token: not the runner's
        proj = Path(d) / "proj"
        subprocess.run([NAME, "init", str(proj)], check=True)
        from fastapi.testclient import TestClient
        server = importlib.import_module(f"{NAME}.gui.server")
        server.LOCAL_HOSTS.add("testserver")                                # TestClient's Host header
        c = TestClient(server.create_app(proj, token="smoke-token"))
        checks = [("/api/project", 401, "no token: refused"),
                  ("/?token=smoke-token", 200, "token page sets the cookie, then the GUI page"),
                  ("/", 200, "GUI page with the cookie"),
                  ("/api/project", 200, "API with the cookie"),
                  ("/static/app.js", 200, "GUI script"),
                  ("/static/vendor/three/build/three.module.js", 200, "bundled three.js"),
                  ("/static/vendor/three/examples/jsm/controls/OrbitControls.js", 200, "three.js addon")]
        bad = 0
        for path, want, what in checks:
            r = c.get(path)
            ok = r.status_code == want
            bad += not ok
            print(f"{'ok ' if ok else 'BAD'} {r.status_code} {path} ({what})")
        if "javascript" not in c.get("/static/vendor/three/build/three.module.js").headers.get("content-type", ""):
            print("BAD three.module.js is not served as JavaScript")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
