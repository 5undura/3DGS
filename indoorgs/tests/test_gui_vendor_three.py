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


def test_vendor_files_are_the_npm_originals():
    """NOTICE says unmodified: pin the bytes (a CRLF checkout or an edit would change them; see .gitattributes)."""
    want = {"build/three.module.js": "76dea8151bc9352aef3528b4262e249b2604f62543828328db978d060d61a495",
            "examples/jsm/controls/OrbitControls.js": "5a44a9e86a2a0fb11933eed69bc2cd33c76a496854c1aed6ed776efa87d7b064"}
    for rel, h in want.items():
        assert hashlib.sha256((STATIC / "vendor" / "three" / rel).read_bytes()).hexdigest() == h, rel


def test_served_by_the_gui(tmp_path):
    import shutil

    import pytest
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    root = tmp_path / "demo"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "demo", root)
    c = TestClient(create_app(root))
    r = c.get("/static/vendor/three/build/three.module.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert hashlib.sha256(r.content).hexdigest() == hashlib.sha256(
        (STATIC / "vendor/three/build/three.module.js").read_bytes()).hexdigest()
