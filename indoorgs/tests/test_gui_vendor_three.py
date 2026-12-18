"""The 3D view's three.js is shipped with the package (works offline), and its import map points at it."""
import hashlib
import json
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "src" / "indoorgs" / "gui" / "static"


def test_import_map_is_local_and_files_exist():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    imports = json.loads(re.search(r'<script type="importmap">(.*?)</script>', html, re.S).group(1))["imports"]
    assert all(v.startswith("/static/vendor/three/") for v in imports.values())
    assert "cdn." not in html
    for v in imports.values():
        p = STATIC / v[len("/static/"):]
        assert p.exists(), p
    for js in STATIC.glob("*.js"):
        for m in re.findall(r"from '(three/addons/[^']+)'", js.read_text(encoding="utf-8")):
            assert (STATIC / "vendor" / "three" / "examples" / "jsm" / m[len("three/addons/"):]).exists(), m
    assert (STATIC / "vendor" / "three" / "LICENSE").read_text(encoding="utf-8").startswith("The MIT License")


def test_served_by_the_gui(tmp_path):
    import shutil
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    root = tmp_path / "demo"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "demo", root)
    c = TestClient(create_app(root))
    r = c.get("/static/vendor/three/build/three.module.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert hashlib.sha256(r.content).hexdigest() == hashlib.sha256(
        (STATIC / "vendor/three/build/three.module.js").read_bytes()).hexdigest()
