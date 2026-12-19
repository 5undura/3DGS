"""Retake the GUI screenshots in docs/img (README and USAGE) from a synthetic project, so they can be redone after any
UI change: no real building, no GPU, no COLMAP. Needs ffmpeg, Node and Playwright for Node (Chromium).

    python scripts/gui_screenshots.py [--out docs/img] [--keep <folder>]

Builds a project from the synthetic "hall" floor plan (space/plan_synth.py: a corridor with rooms on both sides), one
dummy walkthrough video with a drawn route, and a stand-in merged result (points on the room walls), starts the local
GUI on it and saves gui_1_start.png (a project with only the video), gui_2_plan_route.png (plan + route) and
gui_3_result.png (result view). Run it from the exported public copy to get the public name in the top bar.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PKG = "indoorgs"

from indoorgs import plyio  # noqa: E402
from indoorgs.space import plan_synth  # noqa: E402

ROUTE = [(6.0, 11.5), (20.0, 11.5), (25.5, 11.5), (25.5, 17.0)]
VIDEO_S = 30


def plan_json(lay: plan_synth.Layout) -> dict:
    rooms, boxes = [], []
    for it in lay.items:
        if it.kind not in ("room", "corridor"):
            continue
        for k, (x0, y0, x1, y1) in enumerate(it.rects):
            rid = it.id if len(it.rects) == 1 else f"{it.id}_{k}"
            name = "Corridor" if it.kind == "corridor" else (it.label or it.id)
            rooms.append({"id": rid, "name": name, "floor": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                          "floor_z": 0, "ceiling_z": 2.7})
            boxes.append((rid, x0, y0, x1, y1))

    def at(x, y):
        return next((r for r, x0, y0, x1, y1 in boxes if x0 < x < x1 and y0 < y < y1), None)

    doors = []
    for i, d in enumerate(lay.doors):
        a, b = ((at(d.x, d.y - 0.3), at(d.x, d.y + 0.3)) if d.horizontal_wall
                else (at(d.x - 0.3, d.y), at(d.x + 0.3, d.y)))
        if a and b and a != b:
            doors.append({"id": f"d{i + 1}", "rooms": [a, b], "center": [d.x, d.y], "width": d.width, "height": 2.1})
    return {"version": 1, "units": "m", "rooms": rooms, "doors": doors, "source": {"kind": "boxes"}}


def path_json() -> dict:
    seg = [float(np.hypot(*np.subtract(b, a))) for a, b in zip(ROUTE, ROUTE[1:])]
    t = np.concatenate([[0], np.cumsum(seg)]) / sum(seg) * (VIDEO_S - 1)
    return {"version": 1, "camera_height": 1.4, "sigma_xy": 0.5, "sigma_z": 0.3, "stroke": [list(p) for p in ROUTE],
            "anchors": [{"t": round(float(ti), 1), "point": list(p)} for ti, p in zip(t, ROUTE)]}


def wall_points(plan: dict, per_m2: float = 60.0, seed: int = 0) -> np.ndarray:
    """Stand-in result: points on every room's walls and floor (what a merged building looks like from afar)."""
    rng = np.random.default_rng(seed)
    out = []
    for r in plan["rooms"]:
        f = np.array(r["floor"], float)
        h = r["ceiling_z"]
        for a, b in zip(f, np.roll(f, -1, 0)):
            n = int(np.linalg.norm(b - a) * h * per_m2)
            u, z = rng.random(n), rng.random(n) * h
            out.append(np.c_[a + np.outer(u, b - a), z])
        lo, hi = f.min(0), f.max(0)
        n = int(np.prod(hi - lo) * per_m2 * 0.3)
        out.append(np.c_[lo + rng.random((n, 2)) * (hi - lo), np.zeros(n)])
    return np.concatenate(out)


def write_ply(path: Path, xyz: np.ndarray) -> None:
    ply = plyio.make(len(xyz), plyio.brush_names(0))
    d = ply.data
    d["x"], d["y"], d["z"] = xyz.T
    for c in ("f_dc_0", "f_dc_1", "f_dc_2"):
        d[c] = 1.2
    d["opacity"] = 3.0
    for c in ("scale_0", "scale_1", "scale_2"):
        d[c] = np.log(0.02)
    d["rot_0"] = 1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    plyio.write(path, ply)


def make_project(root: Path, video: Path, with_plan: bool, with_result: bool) -> None:
    sec = "hall_walk"
    root.mkdir(parents=True)
    text = (ROOT / "examples" / "demo" / "project.yaml").read_text(encoding="utf-8")
    text = re.sub(r"(?ms)^sections:\n.*?(?=^\S)", f"sections:\n  - name: {sec}\n    video: {video.as_posix()}\n", text)
    text = re.sub(r"(?m)^# Format example.*\n", "", text)
    (root / "project.yaml").write_text(text, encoding="utf-8")
    if with_plan:
        plan = plan_json(plan_synth.layout("hall"))
        (root / "floorplan").mkdir()
        (root / "floorplan" / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
        (root / "sections" / sec).mkdir(parents=True)
        (root / "sections" / sec / "path.json").write_text(json.dumps(path_json(), indent=1), encoding="utf-8")
        if with_result:
            write_ply(root / "merged" / "building.ply", wall_points(plan))


def gui(root: Path, port: int, home: Path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), f"{PKG.upper()}_HOME": str(home)}
    p = subprocess.Popen([sys.executable, "-c", f"import sys; from {PKG}.cli import main; sys.exit(main())",
                          "gui", str(root), "--port", str(port)], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while time.time() - t0 < 30:
        line = p.stdout.readline()
        m = re.search(r"(http://127\.0\.0\.1:\d+/\?token=\S+)", line)
        if m:
            return p, m.group(1)
    p.kill()
    raise RuntimeError("GUI did not start")


SHOOT_JS = """
const {chromium} = require('playwright');
(async () => {
  const [url, out, w, h, steps] = [process.argv[2], process.argv[3], +process.argv[4], +process.argv[5], JSON.parse(process.argv[6])];
  const b = await chromium.launch();
  const page = await b.newPage({viewport: {width: w, height: h}, deviceScaleFactor: 2});
  await page.goto(url, {waitUntil: 'networkidle'});
  await page.waitForTimeout(1500);
  for (const s of steps) {
    if (s.key) await page.keyboard.press(s.key);
    if (s.text) for (const t of s.text) { const l = page.getByText(t, {exact: true}); if (await l.count()) { await l.first().click(); break; } }
    await page.waitForTimeout(1200);
  }
  await page.screenshot({path: out});
  await b.close();
})().catch(e => { console.error(e); process.exit(1); });
"""


def shoot(url: str, out: Path, steps: list[dict], size=(1280, 800)) -> None:
    """Playwright through Node (the Python package is not a dependency)."""
    js = out.parent / "_shoot.js"
    js.write_text(SHOOT_JS, encoding="utf-8")
    try:
        subprocess.run(["node", str(js), url, str(out), str(size[0]), str(size[1]), json.dumps(steps)], check=True)
    finally:
        js.unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "img"))
    ap.add_argument("--keep", help="build the projects here and keep them (default: a temporary folder)")
    ap.add_argument("--port", type=int, default=8791)
    a = ap.parse_args(argv)
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found", file=sys.stderr)
        return 1
    work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="gui_shots_"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    video = work / "hall_walk.mp4"
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"color=c=0x3a4049:size=640x360:rate=10:duration={VIDEO_S}",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    shots = [("gui_1_start.png", work / "start", False, False, []),
             ("gui_2_plan_route.png", work / "hall", True, False, ["fit", "section"]),
             ("gui_3_result.png", work / "hall_done", True, True, ["result"])]
    for name, root, plan, result, steps in shots:
        if root.exists():
            shutil.rmtree(root)
        make_project(root, video, plan, result)
        p, url = gui(root, a.port, work / "home")
        try:
            shoot(url, out / name, [STEPS[s] for s in steps])
        finally:
            p.terminate()
            p.wait(10)
        print(f"saved {out / name}")
    return 0


STEPS = {"fit": {"key": "f"}, "section": {"text": ["hall_walk"]}, "result": {"text": ["Result", "Results"]}}

if __name__ == "__main__":
    sys.exit(main())
