"""`indoorgs get-tools`: download the pinned COLMAP / Brush builds (docs/TOOLS_PIN.md) from their official release pages,
check the SHA256 and unpack them where `indoorgs init` looks for tools (Windows C:/tools, Linux ~/tools).

Nothing is installed system-wide and nothing existing is overwritten: an unpacked folder that is already there is kept
and reused; a downloaded archive is kept in <dest>/_downloads (a second run reuses it when its hash matches). A
download whose hash differs is never unpacked. COLMAP for Linux has no release binary (build it, docs/TOOLS_PIN.md).
"""
from __future__ import annotations

import hashlib
import http.client
import os
import platform as _platform
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class Release:
    tool: str
    version: str
    url: str
    sha256: str
    size: int | None
    license: str

    @property
    def file(self) -> str:
        return self.url.rsplit("/", 1)[1]

    @property
    def folder(self) -> str:
        return f"{self.tool}-{self.version}"


# keep in sync with docs/TOOLS_PIN.md (zip / tar SHA256 = GitHub's release asset digest)
RELEASES: dict[str, list[Release]] = {
    "win32": [
        Release("colmap", "4.2.1", "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip",
                "e9c5cbd84c2ea986d2e970a2473fc2d2e6b34a2cdcf5d3df2765c319a63af881", 414_666_626, "BSD-3-Clause"),
        Release("brush", "0.3.0",
                "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-x86_64-pc-windows-msvc.zip",
                "b68e3e9cf052d51bf3ee30776fa5a364de7f2ba13b58443128ff797bb7bcfcd6", 158_791_348, "Apache-2.0"),
    ],
    "linux": [
        Release("brush", "0.3.0",
                "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/"
                "brush-app-x86_64-unknown-linux-gnu.tar.xz",
                "4f0f9a8785d1951c62df26aae247c02c5bba32b00f40b06df4e1c9b867399e20", None, "Apache-2.0"),
    ],
}
NOTES = {"linux": "COLMAP 4.2.1 has no Linux release binary: build it from source (docs/TOOLS_PIN.md, Linux)."}


class GetToolsError(RuntimeError):
    pass


def default_dest(platform: str = sys.platform, env=None) -> Path:
    """Where tools_detect.common_roots looks first: %SystemDrive%/tools on Windows, ~/tools elsewhere."""
    env = os.environ if env is None else env
    return Path(env.get("SystemDrive", "C:") + "/tools") if platform == "win32" else Path.home() / "tools"


def releases_for(platform: str = sys.platform, only: str | None = None) -> list[Release]:
    key = "win32" if platform == "win32" else "linux" if platform.startswith("linux") else platform
    rs = RELEASES.get(key, [])
    return [r for r in rs if only in (None, r.tool)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(r: Release, dl_dir: Path, log=print, opener=urllib.request.urlopen) -> Path:
    """The release archive in dl_dir, checked. Reused if already there with the right hash; a file with a wrong hash
    is moved aside (never deleted) and downloaded again. A cut-off download is removed (our own partial file)."""
    from .colmap.runner import move_aside
    dl_dir.mkdir(parents=True, exist_ok=True)
    out = dl_dir / r.file
    if out.exists():
        if _sha256(out) == r.sha256:
            log(f"{r.file}: already downloaded (SHA256 ok)")
            return out
        log(f"{r.file}: existing file has another SHA256 -> {move_aside(out, 'bad').name}")
    tmp = out.with_name(out.name + ".part")
    size = f" ({r.size / 1e6:,.0f} MB)" if r.size else ""
    log(f"downloading {r.url}{size}")
    h, got, step, expect = hashlib.sha256(), 0, 0, r.size
    try:
        with opener(r.url, timeout=60) as resp, open(tmp, "wb") as f:
            try:
                expect = int(resp.headers["Content-Length"]) if getattr(resp, "headers", None) and \
                    resp.headers.get("Content-Length") else r.size
            except (TypeError, ValueError):
                expect = r.size
            for b in iter(lambda: resp.read(1 << 20), b""):
                f.write(b)
                h.update(b)
                got += len(b)
                if r.size and got * 10 // r.size > step:
                    step = got * 10 // r.size
                    log(f"  {step * 10}%")
    except (OSError, http.client.HTTPException) as e:
        tmp.unlink(missing_ok=True)       # our own partial download
        raise GetToolsError(f"{r.file}: download failed ({e!r}). Run get-tools again, or download it by hand from "
                            f"{r.url} into {dl_dir}") from e
    except BaseException:                 # Ctrl-C: no half file left behind
        tmp.unlink(missing_ok=True)
        raise
    if expect and got < expect:           # urllib returns short reads without an error when the connection drops
        tmp.unlink(missing_ok=True)
        raise GetToolsError(f"{r.file}: download cut off ({got:,} of {expect:,} bytes). Run get-tools again")
    if h.hexdigest() != r.sha256:
        bad = move_aside(tmp, "bad")
        raise GetToolsError(f"{r.file}: SHA256 {h.hexdigest()} is not the pinned {r.sha256} (kept as {bad.name}; "
                            "not unpacked). The release file changed or the download was altered")
    tmp.replace(out)
    log(f"{r.file}: SHA256 ok")
    return out


def _safe(name: str) -> bool:
    p = PurePosixPath(name.replace("\\", "/"))
    return bool(p.parts) and not p.is_absolute() and ".." not in p.parts and ":" not in p.parts[0]


def _check(archive: Path) -> None:
    """Refuse archives with entries that could land outside the target folder, or links/devices."""
    name = archive.name.lower()
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                bad = [n for n in z.namelist() if not _safe(n)]
        elif name.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar")):
            with tarfile.open(archive) as t:
                bad = [m.name for m in t.getmembers()
                       if not _safe(m.name) or m.issym() or m.islnk() or m.isdev()]
        else:
            raise GetToolsError(f"{archive.name}: unknown archive type")
    except (zipfile.BadZipFile, tarfile.TarError, EOFError, OSError) as e:
        raise GetToolsError(f"{archive.name}: cannot read the archive ({e})") from e
    if bad:
        raise GetToolsError(f"{archive.name}: unsafe entries in the archive ({bad[:3]}); not unpacked")


def unpack(archive: Path, dest: Path, work: Path | None = None) -> None:
    """Unpack into dest (a new folder) via <work>/<dest name>.unpacking. work defaults to the archive's folder
    (_downloads, which tool search skips), so a cut-off unpack never looks like a tool. That folder is only ever our
    own intermediate, so a leftover one from a failed run is removed."""
    _check(archive)
    work = work or archive.parent
    tmp = work / (dest.name + ".unpacking")
    if tmp.exists():
        shutil.rmtree(tmp)                # left by an earlier cut-off unpack of ours
    tmp.mkdir(parents=True)
    try:
        if archive.name.lower().endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
        else:
            with tarfile.open(archive) as t:
                if hasattr(tarfile, "data_filter"):   # 3.12+ (and patched 3.10/3.11): also strips odd modes
                    t.extractall(tmp, filter="data")
                else:
                    t.extractall(tmp)                 # links, devices and unsafe names were refused above
    except BaseException as e:
        shutil.rmtree(tmp, ignore_errors=True)
        if isinstance(e, (OSError, zipfile.BadZipFile, tarfile.TarError, EOFError)):
            raise GetToolsError(f"{archive.name}: unpacking failed ({e})") from e
        raise
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(5):                    # Windows: a virus scanner may hold the fresh .exe files for a moment
        try:
            tmp.rename(dest)              # same drive: work is dest/_downloads by default
            return
        except PermissionError as e:
            if i == 4:
                raise GetToolsError(f"cannot move {tmp} to {dest} ({e}). Close programs using it and run again") \
                    from e
            time.sleep(2)


def get_tools(dest: Path | None = None, only: str | None = None, platform: str = sys.platform, log=print,
              opener=urllib.request.urlopen, machine: str | None = None) -> dict[str, str]:
    """Download, check and unpack the pinned tools. Returns {tool: program path} for what is now under dest.
    Raises GetToolsError when a requested tool is not there afterwards."""
    from . import tools_detect as td
    dest = (Path(dest) if dest else default_dest(platform)).expanduser().resolve()
    linux = platform.startswith("linux")
    if linux and only in (None, "colmap"):
        log(NOTES["linux"])
    rs = releases_for(platform, only)
    if not rs:
        raise GetToolsError(f"no pinned {only or 'tool'} release for this platform ({platform}). See docs/TOOLS_PIN.md")
    arch = (machine or _platform.machine()).lower()
    if arch and arch not in ("amd64", "x86_64", "x64"):
        raise GetToolsError(f"the pinned builds are for x86-64; this machine is {arch}. See docs/TOOLS_PIN.md")
    for r in rs:
        target = dest / r.folder
        if target.exists():
            log(f"{r.tool} {r.version}: {target} already exists (kept)")
            continue
        log(f"{r.tool} {r.version} ({r.license}) -> {target}")
        unpack(download(r, dest / "_downloads", log=log, opener=opener), target)
    found = td.find_tools([dest], env={"PATH": ""}, use_path=False, use_common=False)
    out, missing = {}, []
    for r in rs:
        names = [n.lower() for n in td.TOOL_FILES[r.tool]]       # COLMAP.bat before bin/colmap.exe
        under = sorted((c for c in found.get(r.tool, []) if Path(c.path).is_relative_to(dest / r.folder)),
                       key=lambda c: names.index(Path(c.path).name.lower()))
        if not under:
            missing.append(f"{r.tool}: no {' / '.join(td.TOOL_FILES[r.tool])} under {dest / r.folder} (move that "
                           "folder aside and run get-tools again)")
            continue
        exe = under[0].path
        if platform != "win32" and Path(exe).exists():
            p = Path(exe)
            p.chmod(p.stat().st_mode | 0o111)
        out[r.tool] = exe
    if missing:
        raise GetToolsError("; ".join(missing))
    return out
