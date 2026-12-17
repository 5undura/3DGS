"""runner.run: timeout works even while output keeps coming, and kills children (grandchildren) too."""
import os
import sys
import time

import pytest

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
    time.sleep(0.3)
    if os.name == "nt":                        # runner uses taskkill /T: the grandchild must be gone too
        import subprocess
        out = subprocess.run(["tasklist", "/FI", f"PID eq {gpid}", "/NH", "/FO", "CSV"], capture_output=True).stdout
        assert f'"{gpid}"'.encode() not in out, out     # bytes: the "no tasks" line is in the console code page
        return
    st = f"/proc/{gpid}/status"
    if os.path.exists(st):                     # orphan zombie (Z) stays until init reaps it = finished
        state = [ln for ln in open(st).read().splitlines() if ln.startswith("State:")][0]
        assert "Z" in state, state
    else:
        with pytest.raises(ProcessLookupError):
            os.kill(gpid, 0)


def test_no_timeout_normal_exit():
    r = runner.run([sys.executable, "-c", "print('hi')"], timeout=30)
    assert r.ok and r.tail == ["hi"]
