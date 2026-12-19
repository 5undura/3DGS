"""indoorgs get-tools: pinned downloads are hash-checked, never unpacked when wrong, and nothing is overwritten."""
import hashlib
import http.client
import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from indoorgs import get_tools as gt


@pytest.fixture(autouse=True)
def _x86(monkeypatch):
    monkeypatch.setattr(gt._platform, "machine", lambda: "x86_64")      # pinned builds are x86-64; tests run anywhere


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
        return Resp(self.blobs[url])


class Resp(io.BytesIO):
    def __init__(self, data, length=None, fail_at=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}
        self.fail_at = fail_at

    def read(self, n=-1):
        if self.fail_at is not None and self.tell() >= self.fail_at:
            raise self.fail_exc
        return super().read(n if self.fail_at is None else min(n, self.fail_at - self.tell()) or n)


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
    with pytest.raises(gt.GetToolsError, match="no pinned tool release"):
        gt.get_tools(tmp_path, platform="darwin", log=lambda m: None)
    assert [r.tool for r in gt.releases_for("win32", "colmap")] == ["colmap"]
    assert gt.releases_for("linux", "colmap") == []


def test_pins_match_tools_pin_doc():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "TOOLS_PIN.md").read_text(encoding="utf-8").lower()
    for rs in gt.RELEASES.values():
        for r in rs:
            assert r.sha256 in doc, f"{r.file}: SHA256 not in docs/TOOLS_PIN.md"


# --- review 15 (12-18) ---

def test_cut_off_download_is_not_called_tampering(tmp_path, monkeypatch):
    data = _zip({"brush_app.exe": b"MZ" * 1000})
    op = _pin(monkeypatch, "win32", [("brush", "b.zip", data)])
    url = next(iter(op.blobs))
    short = lambda u, timeout=None: Resp(data[:100], length=len(data))      # connection dropped, no exception
    with pytest.raises(gt.GetToolsError, match="cut off"):
        gt.get_tools(tmp_path, platform="win32", log=lambda m: None, opener=short)
    assert list((tmp_path / "_downloads").iterdir()) == []                   # no 'bad' copy piling up
    assert "brush" in gt.get_tools(tmp_path, platform="win32", log=lambda m: None, opener=op)


@pytest.mark.parametrize("exc", [http.client.IncompleteRead(b"x"), KeyboardInterrupt()])
def test_non_oserror_during_download_leaves_no_part(tmp_path, monkeypatch, exc):
    data = _zip({"brush_app.exe": b"MZ" * 1000})
    _pin(monkeypatch, "win32", [("brush", "b.zip", data)])

    def opener(u, timeout=None):
        r = Resp(data, fail_at=50)
        r.fail_exc = exc
        return r
    want = KeyboardInterrupt if isinstance(exc, KeyboardInterrupt) else gt.GetToolsError
    with pytest.raises(want):
        gt.get_tools(tmp_path, platform="win32", log=lambda m: None, opener=opener)
    assert list((tmp_path / "_downloads").iterdir()) == []


def test_interrupted_unpack_never_looks_like_a_tool(tmp_path, monkeypatch):
    from indoorgs import tools_detect as td
    op = _pin(monkeypatch, "win32", [("colmap", "c.zip", _zip({"COLMAP/COLMAP.bat": b"x", "COLMAP/bin/colmap.exe": b"MZ"}))])
    real = zipfile.ZipFile.extractall

    def boom(self, path=None, *a, **k):
        (Path(path) / "COLMAP" / "bin").mkdir(parents=True)
        (Path(path) / "COLMAP" / "bin" / "colmap.exe").write_bytes(b"half")
        raise KeyboardInterrupt
    monkeypatch.setattr(zipfile.ZipFile, "extractall", boom)
    with pytest.raises(KeyboardInterrupt):
        gt.get_tools(tmp_path, platform="win32", log=lambda m: None, opener=op)
    found = td.find_tools([tmp_path], env={"PATH": ""}, use_path=False, use_common=False)
    assert found["colmap"] == [] and not (tmp_path / "colmap-9.9").exists()
    # a leftover from a hard kill (no cleanup ran) is inside _downloads, which tool search skips, and is replaced
    (tmp_path / "_downloads" / "colmap-9.9.unpacking" / "COLMAP").mkdir(parents=True)
    (tmp_path / "_downloads" / "colmap-9.9.unpacking" / "COLMAP" / "COLMAP.bat").write_bytes(b"half")
    assert td.find_tools([tmp_path], env={"PATH": ""}, use_path=False, use_common=False)["colmap"] == []
    monkeypatch.setattr(zipfile.ZipFile, "extractall", real)
    got = gt.get_tools(tmp_path, platform="win32", log=lambda m: None, opener=op)
    assert Path(got["colmap"]).name == "COLMAP.bat" and len(op.calls) == 1
    assert list((tmp_path / "_downloads").iterdir()) == [tmp_path / "_downloads" / "c.zip"]


def test_corrupt_archive_and_refusal_leave_nothing(tmp_path, monkeypatch):
    op = _pin(monkeypatch, "linux", [("brush", "b.tar.xz", b"not a tar at all")])
    for _ in range(2):
        with pytest.raises(gt.GetToolsError, match="cannot read"):
            gt.get_tools(tmp_path, platform="linux", log=lambda m: None, opener=op, machine="x86_64")
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["_downloads", "b.tar.xz"]


def test_init_picks_what_get_tools_printed(tmp_path, monkeypatch):
    """bin/colmap.exe newer than COLMAP.bat (zip order) must not win in init either."""
    import os
    from indoorgs import tools_detect as td
    op = _pin(monkeypatch, "win32", [("colmap", "c.zip", _zip({"COLMAP/COLMAP.bat": b"x", "COLMAP/bin/colmap.exe": b"MZ"}))])
    got = gt.get_tools(tmp_path, platform="win32", log=lambda m: None, opener=op)
    exe = tmp_path / "colmap-9.9" / "COLMAP" / "bin" / "colmap.exe"
    os.utime(exe, (exe.stat().st_mtime + 100,) * 2)
    best = td.best(td.find_tools([tmp_path], env={"PATH": ""}, use_path=False, use_common=False))
    assert best["colmap"] == got["colmap"]


def test_linux_only_colmap_says_build_it(tmp_path):
    msgs = []
    with pytest.raises(gt.GetToolsError, match="no pinned colmap release"):
        gt.get_tools(tmp_path, only="colmap", platform="linux", log=msgs.append)
    assert any("build it from source" in m for m in msgs)


def test_existing_empty_folder_is_an_error(tmp_path, monkeypatch):
    op = _pin(monkeypatch, "win32", [("brush", "b.zip", _zip({"brush_app.exe": b"MZ"}))])
    (tmp_path / "brush-9.9").mkdir()
    with pytest.raises(gt.GetToolsError, match="move that folder aside"):
        gt.get_tools(tmp_path, platform="win32", log=lambda m: None, opener=op)
    assert op.calls == []


def test_arm_machine_refused(tmp_path, monkeypatch):
    op = _pin(monkeypatch, "win32", [("brush", "b.zip", b"x")])
    with pytest.raises(gt.GetToolsError, match="x86-64"):
        gt.get_tools(tmp_path, platform="win32", log=lambda m: None, opener=op, machine="ARM64")
    assert op.calls == []


def test_default_dest_follows_system_drive():
    assert gt.default_dest("win32", {"SystemDrive": "D:"}) == Path("D:/tools")


def test_cli_get_tools(tmp_path, monkeypatch, capsys):
    from indoorgs import cli
    monkeypatch.setattr(gt, "get_tools", lambda dest, only=None: {"brush": str(tmp_path / "b" / "brush_app")})
    assert cli.main(["get-tools", "--dest", str(tmp_path)]) == 0
    assert "brush" in capsys.readouterr().out

    def fail(dest, only=None):
        raise gt.GetToolsError("nope")
    monkeypatch.setattr(gt, "get_tools", fail)
    assert cli.main(["get-tools", "--only", "brush"]) == 1
    assert "error: nope" in capsys.readouterr().err


def test_init_hint_names_get_tools_only_where_it_helps():
    from indoorgs.cli import missing_tool_hint
    assert "get-tools" in missing_tool_hint("colmap", "win32")
    assert "get-tools" in missing_tool_hint("brush", "linux")
    linux = missing_tool_hint("colmap", "linux")
    assert "get-tools" not in linux and "build it from source" in linux


def test_init_hint_no_get_tools_on_arm():
    from indoorgs.cli import missing_tool_hint
    assert "get-tools" in missing_tool_hint("colmap", "win32", "AMD64")
    assert "get-tools" not in missing_tool_hint("colmap", "win32", "ARM64")
    assert "get-tools" not in missing_tool_hint("brush", "linux", "aarch64")
