"""외부 프로그램(COLMAP, Brush, LichtFeld) 실행은 전부 이 run() 하나로.

테스트는 이 모듈의 run 을 가짜로 바꿔(monkeypatch) 명령 순서·인자·실패 처리를 확인한다.
호출하는 쪽은 `from ..colmap import runner` 후 `runner.run(...)` 처럼 모듈 이름으로 부를 것
(그래야 monkeypatch 가 먹음).
"""
from __future__ import annotations

import collections
import contextlib
import datetime as dt
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class ToolResult:
    code: int
    tail: list[str] = field(default_factory=list)   # 출력 마지막 줄들 (stdout+stderr 합침)
    cancelled: bool = False                          # 취소(cancel_scope 의 Event)로 멈춤

    @property
    def ok(self) -> bool:
        return self.code == 0

    @property
    def text(self) -> str:
        return "\n".join(self.tail)


# 취소: run_all 이 cancel_scope 로 Event 를 걸어 두면, 실행 중인 run() 이 Event 가 켜질 때 프로세스를 끝냄.
# (단계 코드가 runner.run 에 인자를 넘기지 않아도 되게 모듈 전역. 실행은 한 번에 하나라 충분)
_cancel: threading.Event | None = None


@contextlib.contextmanager
def cancel_scope(ev: threading.Event | None):
    global _cancel
    old, _cancel = _cancel, ev
    try:
        yield
    finally:
        _cancel = old


def _popen_kw() -> dict:
    """자식까지 한 번에 끝낼 수 있게. POSIX: 새 세션(프로세스 그룹) -> killpg. Windows: taskkill /T 가 자식까지 찾아 끝냄
    (CREATE_NEW_PROCESS_GROUP 은 Ctrl+C 를 안 받게 해 COLMAP.bat 이 남을 수 있어 안 씀)."""
    return {} if os.name == "nt" else {"start_new_session": True}


def _kill_tree(p: subprocess.Popen) -> None:
    """프로세스 끝내기. 자식까지: Windows 는 COLMAP.bat -> colmap.exe (taskkill /T), POSIX 는 프로세스 그룹 전체.
    자식이 남으면 출력 파이프가 안 닫혀 읽기가 끝나지 않으므로 자식까지 끝내야 함."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            if p.poll() is None:
                p.kill()
        else:
            import signal
            try:
                os.killpg(p.pid, signal.SIGTERM)       # start_new_session 이라 pgid == pid
            except (ProcessLookupError, PermissionError):
                if p.poll() is None:
                    p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(p.pid, signal.SIGKILL)       # 남은 자식까지
            except (ProcessLookupError, PermissionError):
                pass
            if p.poll() is None:
                p.kill()
    except OSError:
        pass


def _watch(p: subprocess.Popen, ev: threading.Event | None, deadline: float | None, hit: list,
           done: threading.Event) -> None:
    """취소(ev) 또는 시간 초과(deadline, time.monotonic 기준)면 프로세스 트리를 끝냄. hit[0]=취소, hit[1]=시간 초과.
    done(출력 읽기 끝)까지 지켜봄: 바로 아래 프로세스가 끝나도 자식이 파이프를 잡고 있으면 읽기가 안 끝나므로."""
    while not done.is_set():
        if ev is not None and ev.is_set():
            hit[0] = True
            _kill_tree(p)
            return
        if deadline is not None and time.monotonic() >= deadline:
            hit[1] = True
            _kill_tree(p)
            return
        done.wait(0.1)


def run(cmd: list[str], log_file: Path | None = None, echo: Callable[[str], None] | None = None,
        timeout: float | None = None, keep: int = 400, env: dict | None = None,
        cwd: Path | None = None) -> ToolResult:
    """명령 실행. 출력(stdout+stderr)은 log_file 에 이어 쓰고 마지막 keep 줄을 돌려줌.
    실행 파일이 없으면 code=127. COLMAP 은 결과를 stderr(glog)로 쓰므로 합쳐서 받음.
    cancel_scope 의 Event 가 켜지면 프로세스(자식까지)를 끝내고 cancelled=True.
    timeout(초)이 지나면 출력이 계속 나와도 프로세스(자식까지)를 끝내고 code=-9 ("시간 초과로 멈춤").
    env·cwd: 주면 그대로 Popen 에 (LingBot: PYTHONPATH 에 flashinfer 대체 모듈, 저장소 폴더에서)."""
    cmd = [str(c) for c in cmd]
    ev = _cancel
    if ev is not None and ev.is_set():
        return ToolResult(-15, ["취소로 실행 안 함"], cancelled=True)
    tail: collections.deque[str] = collections.deque(maxlen=keep)
    f = None
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        # 줄 단위 버퍼(buffering=1) + 줄마다 flush: 몇 시간짜리 COLMAP 진행이 로그에 바로 보이게 (복도 1·2 실행에서
        # 기본 8 KB 버퍼라 늦게 써짐, RESULT_5070_CORRIDOR12.md 5절 7). Windows 에서도 텍스트 모드 buffering=1 은 줄 단위
        f = log_file.open("a", encoding="utf-8", buffering=1)
        f.write(f"\n[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] $ {subprocess.list2cmdline(cmd)}\n")
        f.flush()
    try:
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                 cwd=str(cwd) if cwd else None, **_popen_kw())
        except (FileNotFoundError, PermissionError, OSError) as e:
            msg = f"실행 못 함: {cmd[0]} ({e})"
            if f:
                f.write(msg + "\n")
            return ToolResult(127, [msg])
        assert p.stdout is not None
        hit = [False, False]
        done = threading.Event()
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        if ev is not None or deadline is not None:
            threading.Thread(target=_watch, args=(p, ev, deadline, hit, done), daemon=True).start()
        try:
            for raw in p.stdout:
                # Windows 콘솔 프로그램은 CP949 로 쓸 수도 있음 -> utf-8 실패하면 바꿔 읽음
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                tail.append(line)
                if f:
                    f.write(line + "\n")
                    f.flush()
                if echo:
                    echo(line)
            code = p.wait()
        except BaseException:
            _kill_tree(p)          # Ctrl+C 등: 새 세션이라 자식이 신호를 못 받음 -> 직접 끝냄
            raise
        finally:
            done.set()
        if hit[1] and not hit[0]:
            code = -9
            tail.append("시간 초과로 멈춤")
            if f:
                f.write("시간 초과로 멈춤\n")
        if hit[0]:
            tail.append("취소로 멈춤")
            if f:
                f.write("취소로 멈춤\n")
        if f:
            f.write(f"[종료 코드 {code}]\n")
        return ToolResult(code, list(tail), cancelled=hit[0])
    finally:
        if f:
            f.close()


def stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def move_aside(path: Path, tag: str = "failed") -> Path | None:
    """실패한 출력은 지우지 않고 <이름>_<tag>_<시각> 으로 옆으로 (CONTRACT 2절). 파일이면 확장자 앞에 붙임."""
    path = Path(path)
    if not path.exists():
        return None
    s = stamp()
    if path.is_file():
        new = path.with_name(f"{path.stem}_{tag}_{s}{path.suffix}")
    else:
        new = path.with_name(f"{path.name}_{tag}_{s}")
    i = 1
    while new.exists():
        new = new.with_name(new.name + f"_{i}")
        i += 1
    path.rename(new)
    return new
