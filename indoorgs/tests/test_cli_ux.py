"""CLI and error-message UX (fresh-user review, 12-19): validation, failure reporting, wording, exit codes."""
import ast
import os
import re
import time
from pathlib import Path

import pytest

from indoorgs import cli, config, preflight, videoprobe
from indoorgs.project import Project
from indoorgs.stages.base import failure_line, kept_note
from a_fixtures import make_project
from test_g_tools_detect import no_machine_tools

SRC = Path(cli.__file__).resolve().parent


def fake_video(path: Path) -> Path:
    path.write_bytes(b"this is not a video\n" * 10)
    return path


# 1 ---------------------------------------------------------------------------------------------------------------
def test_rerun_typo_lists_stages(tmp_path, capsys):
    root = make_project(tmp_path / "p")
    assert cli.main(["run", str(root), "--rerun", "bogus"]) == 2
    err = capsys.readouterr().err
    assert "--rerun bogus: unknown stage" in err and "extract" in err and "not in list" not in err


# 2 ---------------------------------------------------------------------------------------------------------------
def _fail_log(root: Path, name: str, stage: str, reason: str) -> Path:
    log = root / "logs" / f"{name}_{stage}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"[10:00:00] {stage}: start\n[10:00:01] {stage}: failed {reason}\n", encoding="utf-8")
    return log


def test_status_marks_failed_stage_with_reason_log_and_next(tmp_path, capsys):
    root = make_project(tmp_path / "p")
    log = _fail_log(root, "s1", "register", "COLMAP could not build a model")
    assert cli.main(["status", str(root)]) == 0
    out = capsys.readouterr().out
    head, row = out.splitlines()[:2]
    assert row.split()[head.split().index("register")] == "FAILED"
    assert "failed register (s1): COLMAP could not build a model" in out
    assert f"log: {log}" in out and "next:" in out and "indoorgs run" in out


def test_status_ignores_a_stage_that_failed_then_passed(tmp_path, capsys):
    root = make_project(tmp_path / "p")
    log = _fail_log(root, "s1", "register", "x")
    with log.open("a", encoding="utf-8") as f:
        f.write("[10:05:00] register: start\n[10:09:00] register: done ok\n")
    assert cli.main(["status", str(root)]) == 0
    assert "FAILED" not in capsys.readouterr().out


def test_run_result_names_failed_stage_and_log(tmp_path):
    root = make_project(tmp_path / "p")
    p = Project(root)
    t0 = time.time() - 1
    log = _fail_log(root, "s1", "train", "out of memory")
    assert cli.failed_summary(p, since=t0) == f"FAILED at train (s1); log: {log}"
    os.utime(log, (t0 - 100, t0 - 100))              # an old failure is not this run's
    assert cli.failed_summary(p, since=t0).startswith("FAILED (see ")


# 3 ---------------------------------------------------------------------------------------------------------------
def test_init_stops_on_missing_video_or_empty_photo_folder(tmp_path, capsys, monkeypatch):
    no_machine_tools(monkeypatch)
    root = tmp_path / "p"
    assert cli.main(["init", str(root), "--video", str(tmp_path / "none.mp4")]) == 2
    err = capsys.readouterr().err
    assert "none.mp4 does not exist" in err and "nothing was created" in err
    assert not root.exists()
    (tmp_path / "empty").mkdir()
    assert cli.main(["init", str(root), "--images", str(tmp_path / "empty")]) == 2
    assert "no JPG/PNG photos" in capsys.readouterr().err and not root.exists()


def test_photo_matcher_note_none_for_no_photos(tmp_path):
    (tmp_path / "e").mkdir()
    assert cli.photo_matcher_note([("images", tmp_path / "e")]) is None


# 4, 5 ------------------------------------------------------------------------------------------------------------
def test_unknown_top_level_key_checked_before_empty_sections():
    with pytest.raises(config.ConfigError, match=r'unknown setting "section" \(did you mean "sections"\?\)'):
        config.parse({"section": [{"name": "a", "video": "x"}]})


def test_unknown_keys_suggest_close_names():
    base = {"sections": [{"name": "a", "video": "x"}]}
    with pytest.raises(config.ConfigError, match=r'unknown setting "extrat" \(did you mean "extract"\?\)'):
        config.parse({**base, "extrat": {}})
    with pytest.raises(config.ConfigError, match=r'"register.matchr" \(did you mean "register.matcher"\?\)'):
        config.parse({**base, "register": {"matchr": "exhaustive"}})
    with pytest.raises(config.ConfigError, match=r'unknown setting "zzz" \(allowed: '):
        config.parse({**base, "zzz": 1})


def test_cli_prefixes_config_errors_with_yaml_path(tmp_path, capsys):
    root = make_project(tmp_path / "p", extra_yaml="extrat: {}\n")
    assert cli.main(["status", str(root)]) == 2
    err = capsys.readouterr().err
    assert f"error: {root / 'project.yaml'}: unknown setting" in err


# 6 ---------------------------------------------------------------------------------------------------------------
def test_non_video_mp4_is_not_ok_in_check_and_init(tmp_path, capsys, monkeypatch):
    no_machine_tools(monkeypatch)
    v = fake_video(tmp_path / "clip.mp4")
    assert videoprobe.frame_count(v) == 0
    assert os.environ.get("OPENCV_FFMPEG_LOGLEVEL")            # FFmpeg's "moov atom not found" is silenced
    assert cli.main(["init", str(tmp_path / "p"), "--video", str(v)]) == 0     # a warning: the file exists
    assert "not a readable video" in capsys.readouterr().out
    assert cli.main(["check", str(tmp_path / "p")]) == 1
    out = capsys.readouterr().out
    assert "video clip" in out and "not a readable video" in out and "problem(s)" in out


def test_estimate_never_negative(tmp_path):
    v = fake_video(tmp_path / "v.mp4")
    assert preflight.video_frames(str(v), tmp_path) is None     # OpenCV says -1 frames
    import shutil
    root = make_project(tmp_path / "p")
    shutil.rmtree(root / "sections" / "s1" / "frames")
    (root / "v.mp4").write_bytes(v.read_bytes())
    e = preflight.estimate(Project(root), [("s1", "extract"), ("s1", "register")])
    assert e.hours >= 0 and e.gb >= 0 and not any("-" in ln.split("~")[1] for ln in e.lines)


def test_real_video_is_readable(tmp_path):
    from test_a_extract import make_video
    make_video(tmp_path / "ok.avi", n=5)
    assert videoprobe.frame_count(tmp_path / "ok.avi") == 5


# 7 ---------------------------------------------------------------------------------------------------------------
def test_run_reports_missing_input_and_tools_together(tmp_path, capsys):
    import shutil
    root = make_project(tmp_path / "p", colmap=False)
    shutil.rmtree(root / "sections" / "s1" / "frames")           # extract will run; v.mp4 was never there
    assert cli.main(["run", str(root)]) == 2
    out = capsys.readouterr().out
    assert "video of s1 not found" in out and "COLMAP not found" in out
    assert "sections: in project.yaml" in out and "tools: in project.yaml" in out


def test_missing_colmap_hint_points_to_extract_only(tmp_path, capsys):
    """Extraction does not need COLMAP: the refusal says how to run the stages before register now."""
    import shutil
    root = make_project(tmp_path / "p", colmap=False)
    shutil.rmtree(root / "sections" / "s1" / "frames")
    fake_video(root / "v.mp4")
    assert cli.main(["run", str(root)]) == 2
    out = capsys.readouterr().out
    assert "COLMAP not found" in out and f"indoorgs run {cli.shell_path(str(root))} --until extract" in out
    from indoorgs.stages.base import all_stages
    names = [st.name for st in all_stages()]
    assert names[:names.index("register")] == list(cli.NO_COLMAP_STAGES)    # the hint names every stage before it
    assert not (set(cli.NO_COLMAP_STAGES) & cli.COLMAP_STAGES)
    assert cli.colmap_free_hint(["brush not found (x)"], [("s1", "extract")], "p") == ""
    assert cli.colmap_free_hint(["COLMAP not found (x)"], [("s1", "register")], "p") == ""


def test_get_tools_next_hint_explains_search(tmp_path, capsys, monkeypatch):
    import indoorgs.get_tools as gt
    monkeypatch.setattr(gt, "get_tools", lambda dest, only=None: {"brush": "/x/brush_app"})
    assert cli.main(["get-tools"]) == 0
    out = capsys.readouterr().out
    assert "init finds tools in the default folder by itself" in out and "--search" not in out
    assert cli.main(["get-tools", "--dest", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert f"--search {cli.shell_path(str(tmp_path))}" in out and "you used --dest" in out


def test_run_refuses_trainer_with_missing_options(tmp_path, capsys, monkeypatch):
    from indoorgs.trainers import REGISTRY
    from indoorgs.trainers.base import TrainerInfo
    root = make_project(tmp_path / "p")
    monkeypatch.setattr(REGISTRY["brush"], "detect",
                        lambda exe: TrainerInfo(True, "9.9", ["--total-steps"], "brush: missing options"))
    assert cli.main(["run", str(root), "--until", "train"]) == 2
    out = capsys.readouterr().out
    assert "cannot run" in out and "lacks options --total-steps" in out


# 8 ---------------------------------------------------------------------------------------------------------------
def test_failure_line_has_no_doubled_word_and_kept_note():
    assert failure_line("extract", "failed: cannot open") == "extract: failed cannot open"
    assert failure_line("register", "COLMAP could not build a model") == "register: failed COLMAP could not build a model"
    assert kept_note(None) == "" and kept_note(Path("x/frames_failed_1")) == " (kept for inspection in frames_failed_1)"


def test_extract_failure_wording(tmp_path, capsys):
    import shutil
    root = make_project(tmp_path / "p")
    shutil.rmtree(root / "sections" / "s1" / "frames")
    fake_video(root / "v.mp4")
    assert cli.main(["run", str(root), "--until", "extract"]) == 1
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if "extract: failed" in ln)
    assert "could not read frames from the video" in line
    assert "extraction failed" not in line and "partial results" not in line
    assert "result: FAILED at extract (s1); log: " in out


# 9 ---------------------------------------------------------------------------------------------------------------
def test_no_dates_or_review_numbers_in_user_facing_strings():
    pat = re.compile(r"(?<![\d.:/-])1[0-2]-[0-3]\d(?![\d:])|\breview \d+|\bP1\d-\d")
    bad = []
    for f in SRC.rglob("*.py"):
        if "gui" in f.relative_to(SRC).parts:
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        bad += [f"{f.name}:{n.lineno}" for n in ast.walk(tree) if isinstance(n, ast.Constant)
                and isinstance(n.value, str) and id(n) not in docs and pat.search(n.value)]
    assert not bad


# 10, 11 ----------------------------------------------------------------------------------------------------------
def test_project_yaml_path_accepted_and_port_validated(tmp_path, capsys):
    root = make_project(tmp_path / "p")
    assert cli.main(["status", str(root / "project.yaml")]) == 0
    assert "s1" in capsys.readouterr().out
    for bad in ("99999", "0", "abc"):
        with pytest.raises(SystemExit) as e:
            cli.main(["gui", str(root), "--port", bad])
        assert e.value.code == 2
    assert "1-65535" in capsys.readouterr().err


def test_missing_project_says_no_project_yaml(tmp_path, capsys):
    assert cli.main(["status", str(tmp_path / "nope")]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"error: no project.yaml in {(tmp_path / 'nope').resolve()}") and "Errno" not in err


# 12 --------------------------------------------------------------------------------------------------------------
def test_debug_keeps_exit_code_and_prints_traceback(tmp_path, capsys):
    root = make_project(tmp_path / "p")
    assert cli.main(["--debug", "run", str(root), "--until", "trian"]) == 2
    err = capsys.readouterr().err
    assert "Traceback" in err and "unknown stage" in err


def test_help_lists_exit_codes(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert "exit codes:" in out and "130" in out and "not enough free disk" in out


# 13 --------------------------------------------------------------------------------------------------------------
def test_hints_quote_paths_with_spaces(tmp_path, capsys, monkeypatch):
    no_machine_tools(monkeypatch)
    assert cli.shell_path("a b") == '"a b"' and cli.shell_path("ab") == "ab"
    root = tmp_path / "my project"
    assert cli.main(["init", str(root)]) == 0
    assert f'indoorgs check "{root}"' in capsys.readouterr().out
    assert cli.main(["run", str(root)]) == 2
    assert f'indoorgs check "{root}"' in capsys.readouterr().out
    from indoorgs import get_tools as gt
    monkeypatch.setattr(gt, "get_tools", lambda dest, only=None: {})
    assert cli.main(["get-tools", "--dest", str(tmp_path / "my tools")]) == 0
    assert f'--search "{tmp_path / "my tools"}"' in capsys.readouterr().out


# 14 --------------------------------------------------------------------------------------------------------------
def test_progress_line_has_one_timestamp():
    lines = []
    cli.progress_echo(1, lines.append)("[21:24:36] extract: start")
    assert re.fullmatch(r"\[1/1 \+00:00:0\d\] extract: start", lines[0])


def test_until_a_stage_that_is_off_says_so(tmp_path, capsys):
    root = make_project(tmp_path / "p", colmap=False)
    cli.main(["run", str(root), "--until", "snap"])        # snap is off by default (walls.snap)
    assert "snap is off for this project" in capsys.readouterr().out


# 15 --------------------------------------------------------------------------------------------------------------
def test_run_help_describes_stages_and_folder_args(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    out = capsys.readouterr().out
    assert "stages, in run order:" in out and "COLMAP: find where every frame was taken" in out
    assert "project folder (holds project.yaml)" in out
    assert set(cli.STAGE_HELP) == {st.name for st in cli.all_stages()}


def test_section_name_message_is_ascii():
    with pytest.raises(config.ConfigError) as e:
        config.parse({"sections": [{"name": "a b", "video": "x"}]})
    assert str(e.value).isascii() and "letters, digits, _ and -" in str(e.value)


def test_closed_pipe_exits_quietly(tmp_path):
    """`indoorgs check <p> | head`: the reader is gone before the output is written. No traceback and no
    "unexpected error: BrokenPipeError", exit 1 (Python docs recipe)."""
    import subprocess
    import sys
    root = make_project(tmp_path / "p")
    r_fd, w_fd = os.pipe()
    os.close(r_fd)                                   # every write to stdout now fails with EPIPE
    try:
        r = subprocess.run([sys.executable, "-m", "indoorgs", "check", str(root)], stdout=w_fd,
                           stderr=subprocess.PIPE, text=True, timeout=120)
    finally:
        os.close(w_fd)
    assert "BrokenPipe" not in r.stderr and "Traceback" not in r.stderr and "unexpected error" not in r.stderr
    assert r.returncode == 1


def test_broken_pipe_in_a_command_is_not_unexpected(tmp_path, capsys, monkeypatch):
    def boom(a):
        raise BrokenPipeError(32, "Broken pipe")
    monkeypatch.setattr(cli, "cmd_status", boom)
    monkeypatch.setattr(cli, "quiet_broken_pipe", lambda: 1)   # keep pytest's own stdout
    assert cli.main(["status", str(make_project(tmp_path / "p"))]) == 1
    assert "unexpected error" not in capsys.readouterr().err


def test_windows_closed_pipe_einval_is_quiet(monkeypatch):
    """Windows reports a write to a closed pipe as OSError(EINVAL), not BrokenPipeError."""
    import errno

    class Dead:
        def flush(self):
            raise OSError(errno.EINVAL, "Invalid argument")
    monkeypatch.setattr(cli.sys, "stdout", Dead())
    assert cli.stdout_closed(OSError(errno.EINVAL, "Invalid argument"))
    assert not cli.stdout_closed(OSError(errno.ENOENT, "missing"))


def test_einval_with_a_working_stdout_is_not_a_closed_pipe():
    import errno
    assert not cli.stdout_closed(OSError(errno.EINVAL, "bad seek"))
