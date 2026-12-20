"""Shared A test helpers: synthetic COLMAP model, fake runner, small project."""
from __future__ import annotations

import importlib
import importlib.util
import struct
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from indoorgs.colmap import model as cm
from indoorgs.colmap.runner import ToolResult


def import_experiment(folder: Path, name: str, also=(), path=(), as_name: str | None = None):
    """Import experiments/<folder>/<name>.py with folder (and path) on sys.path only while importing, then restore
    sys.path (the research scripts insert their own folders too). also: modules the script imports lazily later, loaded
    now while the folders are on the path. as_name: load the file under this module name instead (by file path)."""
    saved = list(sys.path)
    try:
        sys.path[:0] = [str(folder), *map(str, path)]
        if as_name:
            spec = importlib.util.spec_from_file_location(as_name, Path(folder) / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        else:
            mod = importlib.import_module(name)
        for a in also:
            importlib.import_module(a)
        return mod
    finally:
        sys.path[:] = saved


def make_model(n=30, teleport_at=None, start=(0.0, 0.0, 1.4), step=0.1, frame_step=10) -> cm.Model:
    """n cameras walking steadily along x (no rotation). Image teleport_at jumps far away."""
    cams = {1: cm.Camera(1, 1, 64, 48, np.array([50.0, 50.0, 32.0, 24.0]))}
    images, points = {}, {}
    for i in range(n):
        c = np.array([start[0] + step * i, start[1], start[2]])
        if teleport_at is not None and i == teleport_at:
            c = c + np.array([0.0, 50.0, 0.0])
        name = f"f_{i + 1:05d}_{i * frame_step:06d}.jpg"
        # R = I, t = -C
        images[i + 1] = cm.Image(i + 1, np.array([1.0, 0, 0, 0]), -c, 1, name,
                                 np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), np.array([-1, -1, -1], np.int64))
    # each point seen by 3 consecutive images
    pid = 1
    for i in range(1, n - 1):
        tr = np.array([[i, 0], [i + 1, 1], [i + 2, 2]], np.uint32)
        points[pid] = cm.Point3D(pid, np.array([0.1 * i, 2.0, 1.0]), np.array([10, 20, 30], np.uint8), 0.5, tr)
        images[i].pid[0] = pid
        images[i + 1].pid[1] = pid
        images[i + 2].pid[2] = pid
        pid += 1
    frames = [cm.Frame(i, 1, (1.0, 0, 0, 0, 0, 0, 0), [(0, 1, i)]) for i in images]
    rigs = struct.pack("<QIIiI", 1, 1, 1, 0, 1)
    return cm.Model(cams, images, points, frames, rigs)


def write_brush_ply(path: Path, n=100, opacity_logit=0.0, scales=(-3.0, -3.0, -3.0)):
    """PLY with xyz last, like Brush."""
    names = ["f_dc_0", "f_dc_1", "f_dc_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3",
             "scale_0", "scale_1", "scale_2", "x", "y", "z"]
    a = np.zeros((n, len(names)), np.float32)
    a[:, 3] = opacity_logit
    a[:, 8:11] = scales
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    hdr += "".join(f"property float {k}\n" for k in names) + "end_header\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr.encode() + a.tobytes())


class FakeRunner:
    """Replaces runner.run. handlers[command name](cmd) -> ToolResult|int|None. Called commands collected in calls."""

    def __init__(self, handlers=None, default=0):
        self.calls: list[list[str]] = []
        self.handlers = handlers or {}
        self.default = default

    def key(self, cmd):
        return cmd[1] if len(cmd) > 1 else cmd[0]

    def __call__(self, cmd, log_file=None, echo=None, timeout=None, keep=400):
        cmd = [str(c) for c in cmd]
        self.calls.append(cmd)
        h = self.handlers.get(self.key(cmd))
        r = h(cmd) if h else None
        if isinstance(r, ToolResult):
            return r
        return ToolResult(self.default if r is None else r, [])

    def names(self):
        return [self.key(c) for c in self.calls]


def arg(cmd, name):
    return cmd[cmd.index(name) + 1]


def make_project(root: Path, n_frames=30, colmap=True, trainer_exe=True, extra_yaml="") -> Path:
    """Project with one section s1, n frames (empty files) and done.json."""
    import json
    root.mkdir(parents=True, exist_ok=True)
    tools = root / "tools"
    tools.mkdir(exist_ok=True)
    (tools / "colmap.bat").write_text("x")
    (tools / "brush.exe").write_text("x")
    (root / "project.yaml").write_text(
        "tools:\n"
        f"  colmap: {(tools / 'colmap.bat').as_posix() if colmap else 'null'}\n"
        f"  brush: {(tools / 'brush.exe').as_posix() if trainer_exe else 'null'}\n"
        "sections:\n  - name: s1\n    video: " + (root / "v.mp4").as_posix() + "\n" + extra_yaml,
        encoding="utf-8")
    fr = root / "sections" / "s1" / "frames"
    fr.mkdir(parents=True)
    for i in range(n_frames):
        (fr / f"f_{i + 1:05d}_{i * 10:06d}.jpg").write_bytes(b"jpg")
    (fr / "done.json").write_text(json.dumps({"version": 1, "fps": 10.0, "count": n_frames}), encoding="utf-8")
    return root


def colmap_handlers(n_images=30, teleport_at=None, start=(0.0, 0.0, 1.4)):
    """Fake COLMAP: each command creates files like the real one."""
    import shutil
    import sqlite3

    def feat(cmd):
        db, imgs = Path(arg(cmd, "--database_path")), Path(arg(cmd, "--image_path"))
        with closing(sqlite3.connect(str(db))) as c, c:
            c.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,"
                      " name TEXT NOT NULL UNIQUE, camera_id INTEGER NOT NULL)")
            for f in sorted(imgs.glob("*.jpg")):
                c.execute("INSERT INTO images (name, camera_id) VALUES (?, 1)", (f.name,))
        c.close()

    def mapper(cmd):
        out = Path(arg(cmd, "--output_path"))
        assert out.is_dir()
        cm.write_model(make_model(n_images, teleport_at, start), out / "0")
        cm.write_model(make_model(5), out / "1")          # small fragment model

    def undist(cmd):
        src, out = Path(arg(cmd, "--input_path")), Path(arg(cmd, "--output_path"))
        shutil.copytree(arg(cmd, "--image_path"), out / "images")
        cm.write_model(cm.read_model(src), out / "sparse")

    return {"feature_extractor": feat, "mapper": mapper, "pose_prior_mapper": mapper,
            "image_undistorter": undist}


# ---------------- helpers shared by several test modules (were imported from other test_*.py files) ----------------
def ctx_of(root):
    """StageContext of the first section of the project at root, and the list its log lines go to."""
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    p = Project(root)
    sec, paths = p.sections()[0]
    logs = []
    return StageContext(p, sec, paths, logs.append), logs


def make_video(path, n=60, fps=10.0, size=(160, 120)):
    """MJPG video of a pattern moving sideways; frame 30 is blurred."""
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert w.isOpened()
    rng = np.random.default_rng(1)
    base = (rng.random((size[1] * 2, size[0] * 4)) * 255).astype(np.uint8)
    for i in range(n):
        x = i * 4                                    # pattern moving sideways
        fr = cv2.cvtColor(base[:size[1], x:x + size[0]].copy(), cv2.COLOR_GRAY2BGR)
        if i == 30:
            fr = cv2.GaussianBlur(fr, (15, 15), 5)   # blurred frame
        w.write(fr)
    w.release()


def brush_help() -> str:
    """--help text a fake Brush prints: every option the Brush trainer requires (same as test_a_train.BRUSH_HELP)."""
    from indoorgs.trainers import REGISTRY
    return " ".join(REGISTRY["brush"].required_options) + " brush 0.3.0"


def train_setup(tmp_path, preset="fast", eval_split=True):
    """Project ready for the train stage (copy of test_a_train.setup): data_clean model of 10 images + JPEGs."""
    import cv2
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    root = make_project(tmp_path / "p", extra_yaml=f"train: {{trainer: brush, preset: {preset}, "
                                                   f"eval_split: {str(eval_split).lower()}}}\n")
    p = Project(root)
    sec, paths = p.sections()[0]
    cm.write_model(make_model(10), paths.data_clean / "sparse" / "0")
    img = np.dstack([np.tile(np.linspace(0, 255, 64), (48, 1))] * 3).astype(np.uint8)   # smooth image (little JPEG loss)
    (paths.data_clean / "images").mkdir()
    for i in range(10):
        cv2.imencode(".jpg", img)[1].tofile(str(paths.data_clean / "images" / f"f_{i + 1:05d}_{i * 10:06d}.jpg"))
    return p, StageContext(p, sec, paths, lambda m: None), img


def done_until_train(ctx):
    """Mark register and diagnose done (data model = data_clean model, nothing excluded)."""
    import json
    ps = ctx.paths
    cm.write_model(cm.read_model(ps.data_clean / "sparse" / "0"), ps.data / "sparse" / "0")
    ps.diagnose.write_text(json.dumps({"version": 1, "excluded": []}), encoding="utf-8")


def fake_brush(monkeypatch, steps):
    """runner.run -> a fake Brush that writes a PLY per run and appends the output folder name to steps."""
    from indoorgs.colmap import runner

    def brush(cmd):
        if "--help" in cmd:
            return ToolResult(0, [brush_help()])
        out = Path(arg(cmd, "--export-path"))
        steps.append(out.name)
        write_brush_ply(out / "export_5000.ply", 10 + len(steps), opacity_logit=2.0)
        return 0
    fake = FakeRunner()
    fake.key = lambda cmd: "brush"
    fake.handlers = {"brush": brush}
    monkeypatch.setattr(runner, "run", fake)
    return fake
