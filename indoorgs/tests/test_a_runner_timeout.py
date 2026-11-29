"""runner.run: timeout 이 출력이 계속 나와도 먹는지, 자식(손자) 프로세스까지 끝내는지."""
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
    assert r.tail[-1] == "시간 초과로 멈춤"
    assert "x" in r.tail                       # 멈추기 전 출력은 그대로 받음
    log = (tmp_path / "log.txt").read_text(encoding="utf-8")
    assert "시간 초과로 멈춤" in log and "[종료 코드 -9]" in log


def test_timeout_kills_silent_process():
    t0 = time.monotonic()
    r = runner.run([sys.executable, "-c", SILENT], timeout=0.5)
    assert time.monotonic() - t0 < 10
    assert r.code == -9


@pytest.mark.skipif(os.name == "nt", reason="손자 pid 확인은 POSIX 로만 (Windows 는 taskkill /T, TODO(PC))")
def test_timeout_kills_grandchild(tmp_path):
    # 자식이 손자를 띄우고 손자가 파이프를 잡은 채 계속 출력 -> 자식만 죽이면 읽기가 안 끝남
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
    st = f"/proc/{gpid}/status"
    if os.path.exists(st):                     # 고아 좀비(Z)는 init 이 거둘 때까지 남음 = 끝난 것
        state = [ln for ln in open(st).read().splitlines() if ln.startswith("State:")][0]
        assert "Z" in state, state
    else:
        with pytest.raises(ProcessLookupError):
            os.kill(gpid, 0)


def test_no_timeout_normal_exit():
    r = runner.run([sys.executable, "-c", "print('hi')"], timeout=30)
    assert r.ok and r.tail == ["hi"]
