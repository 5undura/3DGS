"""indoorgs get-tools: pinned downloads are hash-checked, never unpacked when wrong, and nothing is overwritten."""
import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from indoorgs import get_tools as gt


def _zip(files: dict[str, bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, data in files.items():
            z.writestr(n, data)
    return b.getvalue()


def _tar(files: dict[str, bytes], link: str | None = None) -> bytes:
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:xz") as t:
        for n, data in files.items():
            ti = tarfile.TarInfo(n)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
        if link:
            ti = tarfile.TarInfo(link)
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            t.addfile(ti)
    return b.getvalue()


class Opener:
    def __init__(self, blobs: dict[str, bytes]):
        self.blobs, self.calls = blobs, []

    def __call__(self, url, timeout=None):
        self.calls.append(url)
        if url not in self.blobs:
            raise OSError("no network")
        return io.BytesIO(self.blobs[url])


def _pin(monkeypatch, platform_key, items):
    """items: [(tool, filename, bytes)] -> RELEASES for that platform with the real hashes of these bytes."""
    rels, blobs = [], {}
    for tool, fname, data in items:
        url = f"https://example.invalid/{fname}"
        rels.append(gt.Release(tool, "9.9", url, hashlib.sha256(data).hexdigest(), len(data), "test"))
        blobs[url] = data
    monkeypatch.setitem(gt.RELEASES, platform_key, rels)
    return Opener(blobs)


def test_windows_zip_unpacked_and_colmap_bat_preferred(tmp_path, monkeypatch):
    colmap = _zip({"COLMAP/COLMAP.bat": b"@echo off", "COLMAP/bin/colmap.exe": b"MZ"})
    brush = _zip({"brush_app.exe": b"MZ"})
    op = _pin(monkeypatch, "win32", [("colmap", "c.zip", colmap), ("brush", "b.zip", brush)])
    got = gt.get_tools(tmp_path / "tools", platform="win32", log=lambda m: None, opener=op)
    assert Path(got["colmap"]).name == "COLMAP.bat"
    assert Path(got["brush"]).name == "brush_app.exe"
    assert (tmp_path / "tools" / "_downloads" / "c.zip").exists()        # archive kept for a rerun


def test_second_run_reuses_download_and_keeps_folder(tmp_path, monkeypatch):
    op = _pin(monkeypatch, "win32", [("brush", "b.zip", _zip({"brush_app.exe": b"MZ"}))])
    dest = tmp_path / "tools"
    gt.get_tools(dest, platform="win32", log=lambda m: None, opener=op)
    (dest / "brush-9.9" / "mine.txt").write_text("user file")
    msgs = []
    got = gt.get_tools(dest, platform="win32", log=msgs.append, opener=op)
    assert len(op.calls) == 1 and (dest / "brush-9.9" / "mine.txt").exists()
    assert any("already exists (kept)" in m for m in msgs) and "brush" in got
    # folder gone but archive still there: no second download
    (dest / "brush-9.9").rename(tmp_path / "moved")
    gt.get_tools(dest, platform="win32", log=msgs.append, opener=op)
    assert len(op.calls) == 1 and any("already downloaded" in m for m in msgs)


def test_hash_mismatch_is_not_unpacked_and_kept_aside(tmp_path, monkeypatch):
    op = _pin(monkeypatch, "win32", [("brush", "b.zip", _zip({"brush_app.exe": b"MZ"}))])
    url = next(iter(op.blobs))
    op.blobs[url] = _zip({"brush_app.exe": b"EVIL"})
    dest = tmp_path / "tools"
    with pytest.raises(gt.GetToolsError, match="SHA256"):
        gt.get_tools(dest, platform="win32", log=lambda m: None, opener=op)
    assert not (dest / "brush-9.9").exists()
    assert not (dest / "_downloads" / "b.zip").exists()
    assert any("bad" in p.name for p in (dest / "_downloads").iterdir())


def test_existing_wrong_file_moved_aside_then_redownloaded(tmp_path, monkeypatch):
    op = _pin(monkeypatch, "win32", [("brush", "b.zip", _zip({"brush_app.exe": b"MZ"}))])
    dl = tmp_path / "tools" / "_downloads"
    dl.mkdir(parents=True)
    (dl / "b.zip").write_bytes(b"half a file")
    gt.get_tools(tmp_path / "tools", platform="win32", log=lambda m: None, opener=op)
    assert len(op.calls) == 1 and any("bad" in p.name for p in dl.iterdir())


def test_download_error_leaves_no_partial_file(tmp_path, monkeypatch):
    _pin(monkeypatch, "win32", [("brush", "b.zip", b"x")])
    with pytest.raises(gt.GetToolsError, match="by hand"):
        gt.get_tools(tmp_path, platform="win32", log=lambda m: None, opener=Opener({}))
    assert list((tmp_path / "_downloads").iterdir()) == []


@pytest.mark.parametrize("bad", ["../evil.exe", "/abs/evil.exe", "C:/evil.exe", "a\\..\\..\\evil.exe"])
def test_unsafe_zip_paths_refused(tmp_path, monkeypatch, bad):
    op = _pin(monkeypatch, "win32", [("brush", "b.zip", _zip({"brush_app.exe": b"MZ", bad: b"x"}))])
    with pytest.raises(gt.GetToolsError, match="unsafe"):
        gt.get_tools(tmp_path / "t", platform="win32", log=lambda m: None, opener=op)
    assert not (tmp_path / "t" / "brush-9.9").exists() and not (tmp_path / "evil.exe").exists()


def test_linux_tar_symlink_refused_and_colmap_note(tmp_path, monkeypatch):
    op = _pin(monkeypatch, "linux", [("brush", "b.tar.xz", _tar({"brush_app": b"\x7fELF"}, link="brush_app2"))])
    with pytest.raises(gt.GetToolsError, match="unsafe"):
        gt.get_tools(tmp_path, platform="linux", log=lambda m: None, opener=op)
    op = _pin(monkeypatch, "linux", [("brush", "b2.tar.xz", _tar({"brush-app/brush_app": b"\x7fELF"}))])
    msgs = []
    got = gt.get_tools(tmp_path / "ok", platform="linux", log=msgs.append, opener=op)
    exe = Path(got["brush"])
    assert exe.name == "brush_app"
    import os
    if os.name != "nt":
        assert os.access(exe, os.X_OK)
    assert any("build it from source" in m for m in msgs)


def test_unknown_platform_and_only(tmp_path):
    with pytest.raises(gt.GetToolsError, match="no pinned release"):
        gt.get_tools(tmp_path, platform="darwin", log=lambda m: None)
    assert [r.tool for r in gt.releases_for("win32", "colmap")] == ["colmap"]
    assert gt.releases_for("linux", "colmap") == []


def test_pins_match_tools_pin_doc():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "TOOLS_PIN.md").read_text(encoding="utf-8").lower()
    for rs in gt.RELEASES.values():
        for r in rs:
            assert r.sha256 in doc, f"{r.file}: SHA256 not in docs/TOOLS_PIN.md"
