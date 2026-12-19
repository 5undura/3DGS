"""runner.run: timeout works even while output keeps coming, and kills children (grandchildren) too."""
import os
import sys
import time

from indoorgs.colmap import runner

CHATTY = "import time,sys\nwhile True:\n    print('x', flush=True)\n    time.sleep(0.05)\n"
SILENT = "import time\ntime.sleep(60)\n"


def test_timeout_kills_chatty_process(tmp_path):
    t0 = time.monotonic()
    r = runner.run([sys.executable, "-c", CHATTY], log_file=tmp_path / "log.txt", timeout=1.0)
    dt = time.monotonic() - t0
    assert dt < 10, dt
    assert r.code == -9 and not r.ok and not r.cancelled
    assert r.tail[-1] == "stopped: timeout"
    assert "x" in r.tail                       # output before stopping is kept
    log = (tmp_path / "log.txt").read_text(encoding="utf-8")
    assert "stopped: timeout" in log and "[exit code -9]" in log


def test_timeout_kills_silent_process():
    t0 = time.monotonic()
    r = runner.run([sys.executable, "-c", SILENT], timeout=0.5)
    assert time.monotonic() - t0 < 10
    assert r.code == -9


def test_timeout_kills_grandchild(tmp_path):
    # child spawns a grandchild that holds the pipe and keeps writing -> killing only the child never ends reading
    pidf = tmp_path / "gc.pid"
    code = ("import subprocess,sys\n"
            f"g=subprocess.Popen([sys.executable,'-c',{CHATTY!r}])\n"
            f"open({str(pidf)!r},'w').write(str(g.pid))\n"
            "g.wait()\n")
    t0 = time.monotonic()
    r = runner.run([sys.executable, "-c", code], timeout=1.5)
    assert time.monotonic() - t0 < 15
    assert r.code == -9
    gpid = int(pidf.read_text())
    # the kill is asynchronous: poll (generous limit for slow runners) instead of one fixed sleep
    if os.name == "nt":                        # runner uses taskkill /T: the grandchild must be gone too
        import subprocess

        def alive():
            out = subprocess.run(["tasklist", "/FI", f"PID eq {gpid}", "/NH", "/FO", "CSV"], capture_output=True).stdout
            return f'"{gpid}"'.encode() in out            # bytes: the "no tasks" line is in the console code page
    else:
        def alive():
            st = f"/proc/{gpid}/status"
            if os.path.exists(st):             # orphan zombie (Z) stays until init reaps it = finished
                try:
                    state = [ln for ln in open(st).read().splitlines() if ln.startswith("State:")]
                except OSError:
                    return False
                return bool(state) and "Z" not in state[0]
            try:
                os.kill(gpid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            return True
    t1 = time.monotonic()
    while alive() and time.monotonic() - t1 < 20:
        time.sleep(0.05)
    assert not alive(), f"grandchild {gpid} still running"


def test_no_timeout_normal_exit():
    r = runner.run([sys.executable, "-c", "print('hi')"], timeout=30)
    assert r.ok and r.tail == ["hi"]


def test_which_on_path_skips_current_folder(tmp_path, monkeypatch):
    """Review 12-17: nvidia-smi / taskkill must not be taken from the folder the user stands in."""
    import os
    import stat

    from indoorgs.colmap.runner import which_on_path
    here, real = tmp_path / "here", tmp_path / "bin"
    here.mkdir()
    real.mkdir()
    name = "nvidia-smi.exe" if os.name == "nt" else "nvidia-smi"
    for d in (here, real):
        f = d / name
        f.write_text("x")
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    monkeypatch.chdir(here)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(here), str(real)]))
    assert which_on_path("nvidia-smi") == str(real / name)
    monkeypatch.setenv("PATH", ".")
    assert which_on_path("nvidia-smi") is None
