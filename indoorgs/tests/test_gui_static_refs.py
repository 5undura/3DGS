"""GUI static files: every relative import points at a shipped file, every element id the scripts look up exists
(in index.html or in markup the scripts build), and every script parses (node --check)."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "src" / "indoorgs" / "gui" / "static"
JS = sorted(STATIC.glob("*.js"))

IMPORT = re.compile(r"""(?:\bfrom\s*|\bimport\s*\(\s*|^\s*import\s+)['"](\.{1,2}/[^'"]+)['"]""", re.MULTILINE)
BY_SELECTOR = re.compile(r"""(?:\$|querySelector)\(\s*['"`]#([A-Za-z][\w-]*)['"`]\s*\)""")
BY_ID = re.compile(r"""getElementById\(\s*['"`]([A-Za-z][\w-]*)['"`]\s*\)""")
ID_LITERAL = re.compile(r"""\bid=["']([A-Za-z][\w-]*)["']""")
ID_TEMPLATE = re.compile(r"""\bid=["']([A-Za-z][\w-]*)\$\{""")        # id="pt-${k}": any id with that prefix


def _lookups(text: str) -> set[str]:
    """Ids looked up by $('#id') (util.js: $ = querySelector) or getElementById('id')."""
    return set(BY_SELECTOR.findall(text)) | set(BY_ID.findall(text))


def test_relative_imports_exist():
    seen = 0
    for js in JS:
        for rel in IMPORT.findall(js.read_text(encoding="utf-8")):
            seen += 1
            assert (js.parent / rel).resolve().is_file(), f"{js.name} imports missing {rel}"
    assert seen >= 10                                     # the pattern still matches the code's import style


def test_looked_up_ids_exist():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    texts = {js.name: js.read_text(encoding="utf-8") for js in JS}
    known = set(ID_LITERAL.findall(html))
    prefixes = set(ID_TEMPLATE.findall(html))
    for t in texts.values():                               # markup the scripts build (dialogs, panels)
        known |= set(ID_LITERAL.findall(t))
        prefixes |= set(ID_TEMPLATE.findall(t))
    assert "pt-" in prefixes                               # settings.js: id="pt-${k}" (one input per program)
    used = _lookups(texts["app.js"])
    assert len(used) > 30
    for name, t in texts.items():
        missing = sorted(i for i in _lookups(t) if i not in known and not any(i.startswith(p) for p in prefixes))
        assert not missing, f"{name} looks up ids that nothing creates: {missing}"


def test_lookup_pattern():
    """Only id lookups count (not class or tag selectors), so the check above sees a typo in an id."""
    assert _lookups("$('#run-btn'); document.getElementById('dlg'); $('.cls'); $('div'); $(`#x-y`)") == {"run-btn", "dlg", "x-y"}


@pytest.mark.parametrize("js", [p.name for p in JS])
def test_js_syntax(js):
    if shutil.which("node") is None:
        if os.environ.get("CI"):                            # GitHub runners ship node: missing there is a CI fault
            pytest.fail("node not found on CI: the GUI scripts were not syntax-checked")
        pytest.skip("node not found")
    r = subprocess.run(["node", "--check", str(STATIC / js)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
