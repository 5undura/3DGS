"""GUI server (FastAPI). Reads and writes plan.json and path.json directly and checks them with schemas.

API (all under /api)
  GET  project                      settings summary, section list
  GET  plan / PUT plan              floorplan/plan.json (400 + readable message if invalid)
  GET  plan/image                   floorplan/plan.png
  POST plan/import                  floor plan upload (.dxf .svg photo) -> draft (does not write plan.json)
  POST plan/wand                    one point on a photo draft -> box of that region (magic wand, does not write plan.json)
  GET  plan/validate / POST         check the saved (or sent) plan -> issues
  GET  sections/{name}/path / PUT   sections/<name>/path.json
  GET  sections/{name}/scope / PUT  capture scope sections/<name>/scope.json {"rooms": [...]} (empty list = auto)
                                    GET adds source(manual|auto), origin, auto_rooms, auto_basis, unknown
  GET  sections/{name}/video        the video from project.yaml (Range supported)
  GET  status                       section x stage (done/todo/skip/running/fail)
  GET  run/plan?section=&until=     pre-run check: stages to run, stages redone from scratch, rough time (workspace.run_plan)
       run/plan?section=&realign=1  "Re-align this section only" check (realign.plan: + ok, reason)
  POST run/realign {section}        redo that section only from prior + pair verification / 2nd registration (matches kept, realign.py), later stages too
  GET  sections/{name}/offset / PUT  manual position sections/<name>/manual_offset.json {dx, dy, yaw_deg, pivot} (merge applies it before auto alignment)
  POST run  {section?, until?}      run_all in the background (one at a time)
  POST project/trust                confirm the program paths project.yaml names (trust.py; run/probe answer 403 until then)
  POST run/cancel                   cancel the run (between stages + stops the running external program)
  GET  run/state
  GET  logs                         list of logs/*.log
  GET  logs/{file}?n=200            last n lines
  GET  report?rebuild=1             report.html
  GET  walls/{section}?run=         wall/cleanup results (planes.json, walls.json, clean.json, repair.json, face texture list)
  GET  walls/{section}/tex/{file}   only PNGs inside walls/tex (face textures, .src.png source masks)
  GET  settings/post / PUT          GUI items of walls/cleanup in project.yaml (comments and other lines kept, checked by config.parse)
  POST project/switch {path, create}  open another project folder / create a new one (409 while running)
  POST sections/add {video, name?}  add a section by video path (adds a line to project.yaml, video left as is)
  POST videos/upload?filename=      dropped video -> copied into videos/ (new name) + section added
  GET  notices                      plain-language notices (settings warnings, missing video, walking route warnings, diagnosis summary)
  GET  results/plys                 list of viewable result PLYs
  GET  results/points?path=&n=      n PLY points (binary: u32 count, f32 xyz, u8 rgba)
  GET  sections/{name}/cameras      registered camera positions on the floor plan (thinned)
"""
from __future__ import annotations

import datetime as dt
import mimetypes
import os
import re
import threading
import sys
from collections import deque
from pathlib import Path

import json

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import schemas, trust
from ..project import Project
from ..stages.base import all_stages, run_all, status
from . import plan_import, post, workspace

STATIC = Path(__file__).parent / "static"
LOG_NAME = re.compile(r"^[A-Za-z0-9_\-]+\.log$")
CHUNK = 1 << 20
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}       # tests add "testserver" (tests/conftest.py)
TOKEN_COOKIE = "indoorgs_token"
JSON_MAX = 20 << 20              # P18-6: request body caps (JSON settings / plans, floor plan upload)
PLAN_MAX = 100 << 20
DISK_SPARE = 2 << 30             # video upload stops while this much disk would still be left


def body_cap(path: str) -> int | None:
    """Largest body accepted on this /api/ path (None = video upload, limited by free disk instead)."""
    if path == "/api/videos/upload":
        return None
    return PLAN_MAX if path == "/api/plan/import" else JSON_MAX
LOCKED_PAGE = ("<!doctype html><meta charset=utf-8><title>IndoorGS</title><body style='font-family:sans-serif'>"
               "<h3>IndoorGS GUI</h3><p>Open the address printed in the terminal where <code>indoorgs gui</code> "
               "runs (it ends with <code>?token=...</code>). This keeps other programs and other accounts on this PC "
               "out of the GUI.</p>")


def gui_token(old: Path | None = None) -> str:
    """Secret for this GUI launch (P18-3): another account or program on this PC can reach 127.0.0.1 but does not know
    it, so it cannot drive /api/. New on every `indoorgs gui` and never written to disk (12-20 security review: a
    year-long cookie that never changed reached every other service on 127.0.0.1, cookies ignore ports). A token file
    an older version kept (~/.indoorgs/gui_token, or old) is removed."""
    import secrets
    from .. import legacy
    old = old or legacy.home_dir() / "gui_token"
    try:
        old.unlink()
    except OSError:
        pass
    return secrets.token_urlsafe(32)


TOKEN_HEADER = "x-indoorgs-token"
# writes that run programs or confirm them: the cookie and the header (from the page's own script) are both needed
STRICT_PATHS = ("/api/project/trust", "/api/run", "/api/settings/lingbot/probe")
VIDEO_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
               ".mkv": "video/x-matroska", ".avi": "video/x-msvideo", ".mts": "video/mp2t", ".m2ts": "video/mp2t",
               ".ts": "video/mp2t", ".wmv": "video/x-ms-wmv", ".mpg": "video/mpeg", ".mpeg": "video/mpeg",
               ".3gp": "video/3gpp", ".flv": "video/x-flv"}
# the GUI page: own scripts only (three.js is in static/vendor), the import map is the one inline script (hashed)
INDEX_CSP = ("default-src 'self'; script-src 'self' {hashes}; style-src 'self' 'unsafe-inline'; img-src 'self' data: "
             "blob:; media-src 'self' blob:; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; "
             "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def _inline_script_hashes(html: str) -> str:
    """'sha256-...' sources for the inline <script> blocks of index.html (the import map), for script-src."""
    import base64
    import hashlib
    out = []
    for m in re.finditer(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S | re.I):
        out.append("'sha256-" + base64.b64encode(hashlib.sha256(m.group(1).encode("utf-8")).digest()).decode() + "'")
    return " ".join(out)


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _tail(path: Path, n: int) -> list[str]:
    # read only the tail, even of large logs
    with path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 256 * 1024))
        data = f.read()
    lines = data.decode("utf-8", errors="replace").splitlines()
    return lines[-n:]


class Runner:
    """run_all in a single background thread. One at a time."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.cancel_ev = threading.Event()
        self.lines: deque[str] = deque(maxlen=500)
        self.state: dict = {"running": False}

    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, section: str | None, until: str | None, project: Project | None = None) -> dict:
        # the Project the caller checked (trust, blockers): re-reading here could pick up another project or
        # changed program paths in between (review 12-19)
        project = project or Project(self.root)
        if section:
            project.section(section)            # KeyError if missing
        names = [s.name for s in all_stages()]
        if until and until not in names:
            raise HTTPException(400, f"unknown stage {until} (allowed: {names})")
        return self._launch({"section": section, "until": until},
                            lambda: run_all(project, only_section=section, until=until, echo=self.lines.append,
                                            cancel=self.cancel_ev))

    def start_realign(self, section: str, project: Project | None = None) -> dict:
        """Re-align this section only (realign.run). 400 + reason if not possible. project: the one the caller checked
        (trust), as in start."""
        from .. import realign
        project = project or Project(self.root)
        project.section(section)
        c = realign.check(project, section)
        if not c["ok"]:
            raise HTTPException(400, c["reason"])
        return self._launch({"section": section, "until": None, "realign": True},
                            lambda: realign.run(project, section, echo=self.lines.append, cancel=self.cancel_ev))

    def _launch(self, state: dict, job) -> dict:
        with self.lock:
            if self.busy():
                raise HTTPException(409, "already running")
            self.lines.clear()
            self.state = {"running": True, **state, "started": dt.datetime.now().isoformat(timespec="seconds"),
                          "finished": None, "ok": None, "error": None}
            self.cancel_ev = threading.Event()
            self.thread = threading.Thread(target=self._work, args=(job,), daemon=True)
            self.thread.start()
            return dict(self.state)

    def _work(self, job):
        try:
            ok = job()
            self.state["ok"] = ok
        except Exception as e:                  # show errors outside stages on screen too
            self.state["ok"] = False
            self.state["error"] = f"{type(e).__name__}: {e}"
        finally:
            self.state["running"] = False
            self.state["finished"] = dt.datetime.now().isoformat(timespec="seconds")

    def snapshot(self) -> dict:
        return dict(self.state) | {"lines": list(self.lines)}

    def cancel(self) -> dict:
        """Cancel request (F). run_all stops between stages and also ends the running external program."""
        if not self.busy():
            raise HTTPException(409, "not running")
        self.cancel_ev.set()
        self.state["cancel_requested"] = True
        return dict(self.state)


def clean_path(d: dict) -> dict:
    """path.json as the GUI reads it: checked by schemas.parse_path and rebuilt from the parsed values only, so a
    hand-edited file cannot hand the page strings where it expects numbers (review 12-19: stored XSS through
    anchors[].t). Raises ValueError (SchemaError) for a file that does not parse or holds non-finite numbers."""
    import math
    if not isinstance(d, dict):
        raise schemas.SchemaError("path.json must be a JSON object")
    cp = schemas.parse_path(d)

    def fin(v: float, where: str) -> float:
        if not math.isfinite(v):
            raise schemas.SchemaError(f"path.json {where}: not a finite number")
        return v

    anchors = []
    for i, a in enumerate(cp.anchors):
        o: dict = {"t": fin(a.t, f"anchors[{i}].t")}
        if a.point is not None:
            o["point"] = [fin(a.point[0], f"anchors[{i}].point"), fin(a.point[1], f"anchors[{i}].point")]
        else:
            o["s"] = fin(a.s, f"anchors[{i}].s")
        if a.auto:
            o["auto"] = True
        anchors.append(o)
    stroke = None if cp.stroke is None else [[fin(x, "stroke"), fin(y, "stroke")] for x, y in cp.stroke]
    return {"version": schemas.VERSION, "camera_height": fin(cp.camera_height, "camera_height"),
            "sigma_xy": fin(cp.sigma_xy, "sigma_xy"), "sigma_z": fin(cp.sigma_z, "sigma_z"),
            "stroke": stroke, "anchors": anchors}


# ---------- floor plan / route edits: revisions and captured-room upkeep (editor review 12-20) ----------
REV_HEADER = "X-IndoorGS-Rev"            # GET answers carry the file's revision, PUTs send back the one they edited
CONFLICT_HEADER = "X-IndoorGS-Conflict"  # set on the 409 of a stale revision (the page offers a reload)
ROOM_ID = re.compile(r"[A-Za-z0-9_\-]+")  # same rule as space/model.py SpaceModel._check_id
_write_lock = threading.Lock()


def file_rev(path: Path) -> str:
    """Revision of a file the editor writes: a hash of its bytes ("none" while it does not exist). A hash, not
    mtime: a file rewritten within the clock's resolution still reads as changed."""
    import hashlib
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except FileNotFoundError:
        return "none"


def check_rev(path: Path, rev: str | None, name: str) -> None:
    """409 when the page edited another version of the file than the one on disk (two tabs, or a hand edit).
    rev None = a caller that does not send one (scripts, older pages): no check."""
    if rev is None:
        return
    cur = file_rev(path)
    if rev != cur:
        raise HTTPException(409, f"{name} was changed elsewhere (another tab or program) since this page loaded it: "
                                 f"reload to see the latest version", headers={CONFLICT_HEADER: "1", REV_HEADER: cur})


def unique_aside(path: Path, tag: str = "skip") -> Path:
    """floorplan/plan.json -> floorplan/plan_skip.json, plan_skip_2.json, ... (never an existing file)."""
    n, dst = 1, path.with_name(f"{path.stem}_{tag}{path.suffix}")
    while dst.exists():
        n += 1
        dst = path.with_name(f"{path.stem}_{tag}_{n}{path.suffix}")
    return dst


def _floors(plan) -> dict:
    return {r.id: tuple((round(float(x), 3), round(float(y), 3)) for x, y in r.floor) for r in plan.rooms} if plan else {}


def room_id_changes(old_plan, new_plan, hint: dict | None = None) -> tuple[dict, set]:
    """Rooms renamed (old id -> new id) and removed between two plans. hint: the page's own record of renames;
    a room whose id vanished while a new id with the very same outline appeared counts as renamed too (a rename
    the page could not tell, e.g. undo of a saved rename)."""
    old, new = _floors(old_plan), _floors(new_plan)
    gone, added = set(old) - set(new), set(new) - set(old)
    ren = {}
    for a, b in (hint or {}).items():
        if a in gone and b in added and b not in ren.values():
            ren[a] = b
    for a in sorted(gone - set(ren)):
        same = [b for b in sorted(added - set(ren.values())) if new[b] == old[a]]
        if len(same) == 1:
            ren[a] = same[0]
    return ren, gone - set(ren)


def fix_scopes(p, ren: dict, removed: set) -> list[dict]:
    """Follow room renames / removals in every section's scope.json (review 12-20: a deleted or renamed captured
    room left scope.json pointing at nothing and the walls stage failed late). Sections whose rooms are set in
    project.yaml are not written (the GUI never edits them); they are listed with "yaml": True."""
    from .. import scope
    out = []
    if not ren and not removed:
        return out
    for s, sp in p.sections():
        yaml_rooms = list(getattr(s, "rooms", None) or [])
        hit = [r for r in yaml_rooms if r in ren or r in removed]
        if hit:
            out.append({"section": s.name, "yaml": True, "rooms": yaml_rooms, "renamed": {r: ren[r] for r in hit if r in ren},
                        "removed": [r for r in hit if r in removed], "now_auto": False})
            continue
        try:
            rooms = scope.read_scope(sp)
        except Exception:  # noqa: BLE001  (a damaged scope.json is reported by the project warnings)
            continue
        if not any(r in ren or r in removed for r in rooms):
            continue
        new = []
        for r in rooms:
            if r in removed:
                continue
            r = ren.get(r, r)
            if r not in new:
                new.append(r)
        schemas.write_json(sp.scope_json, {"version": schemas.VERSION, "rooms": new})
        out.append({"section": s.name, "yaml": False, "rooms": new, "renamed": {r: ren[r] for r in rooms if r in ren},
                    "removed": [r for r in rooms if r in removed], "now_auto": not new})
    return out


def stale_scope(p, sections: set | None) -> str:
    """Why the walls / merge stages would stop on a section's captured rooms ('' = they would not): rooms that are
    all missing from plan.json, or project.yaml and scope.json disagreeing. sections None = every section."""
    from .. import scope
    if not p.has_space:
        return ""
    try:
        plan = schemas.load_plan(p.plan_json)
    except Exception:  # noqa: BLE001  (plan errors are reported by the plan checks)
        return ""
    for s, sp in p.sections():
        if sections is not None and s.name not in sections:
            continue
        try:
            rooms, origin = scope.manual_rooms(s, sp)
        except scope.ScopeError as e:
            return f"cannot run: {e}"
        if rooms and not scope.check_rooms(plan, rooms)[0]:
            fix = ("edit sections[].rooms in project.yaml" if origin == "project.yaml"
                   else "pick them again with the Captured rooms tool (S), or press Back to auto")
            return f"cannot run: section {s.name}: captured rooms {rooms} are not in the floor plan any more. {fix}"
    return ""


def create_app(project_root: str | Path, token: str | None = None, trust_store: Path | None = None) -> FastAPI:
    """token: required on /api/ (SameSite=Strict cookie set by opening /?token=..., or X-IndoorGS-Token header).
    None (tests, embedding) = no token check; `indoorgs gui` always passes one.
    trust_store: ~/.indoorgs/trusted.json (trust.py). Set = runs and the LingBot probe wait until the user confirms the
    program paths of a project this PC has not seen (P18-2). None (tests, embedding) = no check."""
    # some Windows PCs map .js to text/plain in the registry; browsers then refuse the GUI's module scripts
    mimetypes.add_type("text/javascript", ".js")
    holder = {"root": Path(project_root).resolve()}      # may change via File > Open
    Project(holder["root"])                      # settings errors surface right at startup
    app = FastAPI(title="IndoorGS")

    @app.middleware("http")
    async def _nosniff(request: Request, call_next):
        """Every answer (refusals included) with nosniff: a file served from the project is never run as a script or
        page because its bytes look like one. Registered first = outermost."""
        r = await call_next(request)
        r.headers["X-Content-Type-Options"] = "nosniff"
        return r

    @app.middleware("http")
    async def _local_only(request: Request, call_next):
        """Local tool: answer only requests addressed to this machine (blocks DNS rebinding) and refuse writes sent
        from other web pages (cross-site Origin). TestClient's host "testserver" is allowed for the tests."""
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if host not in LOCAL_HOSTS:
            return JSONResponse({"detail": "IndoorGS answers only on 127.0.0.1 / localhost"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and request.method not in ("GET", "HEAD", "OPTIONS"):
            from urllib.parse import urlparse
            # the whole origin (host and port) must be this server: another local web app on a different port is
            # another site
            if urlparse(origin).netloc.lower() != (request.headers.get("host") or "").lower():
                return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
        # API calls (some GETs start work: report?rebuild) only from this page; browsers mark
        # requests from other sites with Sec-Fetch-Site
        if request.url.path.startswith("/api/") and \
                request.headers.get("sec-fetch-site", "same-origin") in ("cross-site", "same-site"):
            return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
        if request.url.path.startswith("/api/") and request.method in ("POST", "PUT", "PATCH"):
            cap = body_cap(request.url.path)
            if cap is not None:
                n = request.headers.get("content-length")
                if n is None and request.headers.get("transfer-encoding"):
                    return JSONResponse({"detail": "send the body with a Content-Length"}, status_code=411)
                if n is not None and (not n.isdigit() or int(n) > cap):
                    return JSONResponse({"detail": f"request too large (limit {cap >> 20} MB)"}, status_code=413)
        if request.url.path.startswith("/api/") and request.method in ("POST", "PUT", "PATCH", "DELETE"):
            ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
            # a plain HTML form (e.g. in a crafted report.html) can only send these; the GUI's own uploads send
            # the file's type, multipart only to plan/import (review 12-19)
            if ctype in ("application/x-www-form-urlencoded", "text/plain") or \
                    (ctype == "multipart/form-data" and request.url.path != "/api/plan/import"):
                return JSONResponse({"detail": "form posts are refused"}, status_code=415)
            # a tab still showing the project that another tab switched away from must not write into the new one
            from urllib.parse import unquote
            want = request.headers.get("x-indoorgs-root")
            if want and request.url.path != "/api/project/switch" and unquote(want) != str(holder["root"]):
                return JSONResponse({"detail": "another tab opened a different project: reload this page"},
                                    status_code=409)
        if token is not None and request.url.path.startswith("/api/"):
            import hmac
            path = request.url.path
            cookie, header = request.cookies.get(TOKEN_COOKIE) or "", request.headers.get(TOKEN_HEADER) or ""

            def ok(v: str) -> bool:
                return bool(v) and hmac.compare_digest(v.encode(), token.encode())
            write = request.method not in ("GET", "HEAD", "OPTIONS")
            strict = write and any(path == x or path.startswith(x + "/") for x in STRICT_PATHS)
            good = (ok(cookie) and ok(header)) if strict else ok(header) if write else (ok(cookie) or ok(header))
            if not good:
                return JSONResponse({"detail": "GUI token missing: open the address printed by `indoorgs gui` "
                                               "(reload the page after a restart)"}, status_code=401)
        return await call_next(request)

    runner = Runner(holder["root"])
    app.state.runner = runner

    def busy() -> bool:
        """A build runs: in this GUI, or `indoorgs run` in a terminal on the same project (logs/run.lock)
        (review 12-19: rename/remove moved section folders under a terminal run)."""
        if runner.busy():
            return True
        from ..stages.base import lock_holder
        try:
            return bool(lock_holder(Project(holder["root"])))
        except Exception:  # noqa: BLE001  (unreadable project.yaml: the endpoint itself reports it)
            return False

    def proj() -> Project:
        try:
            return Project(holder["root"])
        except Exception as e:
            raise HTTPException(500, f"failed to read project.yaml: {e}")

    def section_paths(p: Project, name: str):
        try:
            return p.section(name)
        except KeyError:
            raise HTTPException(404, f"no such section: {name}")

    def put_json(path: Path, data, parse, name: str, rev: str | None = None, before=None):
        """Validate and write one editor file. rev: the revision the page edited (409 if the file changed since).
        before(parsed): runs after validation, before the write (may raise HTTPException)."""
        if busy():
            raise HTTPException(409, f"cannot change {name} while running")
        if not isinstance(data, dict):
            raise HTTPException(400, f"{name}: must be a JSON object")
        data = dict(data)
        data.setdefault("version", schemas.VERSION)
        try:
            parsed = parse(data)
        except schemas.SchemaError as e:
            raise HTTPException(400, str(e))
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(400, f"{name}: format error ({type(e).__name__}: {e})")
        with _write_lock:
            check_rev(path, rev, name)
            extra = before(parsed) if before else None
            schemas.write_json(path, data)
            return {"ok": True, "path": str(path), "rev": file_rev(path)} | (extra or {})

    @app.exception_handler(KeyError)
    async def _key_error(request: Request, exc: KeyError):
        return JSONResponse({"detail": str(exc).strip("'\"")}, status_code=404)

    def _route_free(p, s, sp):
        """Proceed without a route: "import" | "external" | None (stages.register.route_free)."""
        from types import SimpleNamespace
        from ..stages.register import route_free
        try:
            return route_free(SimpleNamespace(project=p, section=s, paths=sp))
        except Exception:  # noqa: BLE001
            return None

    def trusted(p) -> bool:
        return trust_store is None or trust.is_trusted(p.root, p.cfg, trust_store)

    def need_trust(p) -> None:
        if not trusted(p):
            raise HTTPException(403, "this project sets program paths this PC has not confirmed yet: "
                                     "check them in the notice bar and press Trust")

    # ---------- project ----------
    @app.post("/api/project/trust")
    def post_trust(body: dict | None = Body(default=None)):
        p = proj()
        # only what the page showed: another tab may have opened another project, or project.yaml changed since
        fp = (body or {}).get("fingerprint")
        if fp != trust.fingerprint(p.root, p.cfg) or (body or {}).get("root") != str(p.root):
            raise HTTPException(409, "the project or its program paths changed since this page loaded: reload")
        if trust.shipped_programs(p.cfg, p.root) and (body or {}).get("shipped_ok") is not True:
            raise HTTPException(400, "some programs are inside the project folder you received: tick the separate "
                                     "box that confirms them too")
        if trust_store is not None:
            trust.mark(p.root, p.cfg, trust_store)
        return {"ok": True, "trusted": True}

    @app.get("/api/project")
    def get_project():
        p = proj()
        c = p.cfg
        secs = []
        for s, sp in p.sections():
            v = Path(s.video)
            if not v.is_absolute():
                v = p.root / v
            secs.append({"name": s.name, "video": s.video, "video_exists": bool(str(s.video).strip()) and v.is_file(),
                         "placeholder": workspace.is_placeholder(s), "rooms": list(s.rooms),
                         "has_path": sp.path_json.exists(), "has_frames": sp.frames_done.exists(),
                         "import_model": getattr(s, "import_model", None), "images": getattr(s, "images", None),
                         "route_free": _route_free(p, s, sp)})
        return {"root": str(p.root), "name": p.root.name, "has_space": p.has_space,
                "has_plan_image": p.plan_image.exists(), "warnings": p.warnings(),
                "gpu_profile": c.gpu_profile, "tools": vars(c.tools),
                "train": vars(c.train), "register": vars(c.register),
                "extract": vars(c.extract), "fill": vars(c.fill),
                "stages": [s.name for s in all_stages()], "sections": secs,
                "has_report": p.report.exists(), "has_building": p.building_ply.exists(),
                "trusted": trusted(p), "programs": trust.program_paths(c, p.root),
                "trust_fp": trust.fingerprint(p.root, c), "shipped": trust.shipped_programs(c, p.root),
                "run_block": run_blockers(p, None, None), "demo": workspace.is_demo(p),
                "scale": vars(c.scale) if hasattr(c, "scale") else {}}

    @app.post("/api/project/switch")
    def switch_project(body: dict = Body(...)):
        if busy():
            raise HTTPException(409, "cannot open another project while running")
        raw = str(body.get("path") or "").strip().strip('"')
        if not raw:
            raise HTTPException(400, "enter a folder path")
        folder = Path(raw).expanduser()
        if not folder.is_absolute():
            folder = holder["root"].parent / folder
        try:
            if body.get("create"):
                made = not (folder / "project.yaml").exists()
                workspace.new_project(folder)
                if made and trust_store is not None:      # made here by this user: its tool paths came from this PC
                    trust.mark_quiet(folder, trust_store)
            elif not (folder / "project.yaml").is_file():
                raise HTTPException(404, f"folder has no project.yaml: {folder}")
            Project(folder)
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e))
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"could not open project: {e}")
        holder["root"] = folder.resolve()
        runner.root = holder["root"]
        return {"ok": True, "root": str(holder["root"])}

    def _add_section(video: str, name: str | None = None, images: bool = False) -> dict:
        p = proj()
        try:
            out = workspace.add_section(p.config_path, video, name, p.root, images=images)
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e))
        (p.root / "sections" / out["name"]).mkdir(parents=True, exist_ok=True)
        return out

    @app.post("/api/sections/add")
    def add_section(body: dict = Body(...)):
        """Write the video path (or photo folder: sections[].images) into project.yaml (no copy, left as is)."""
        if busy():
            raise HTTPException(409, "cannot add a section while running")
        video = str(body.get("video") or "").strip().strip('"')
        if video and Path(video).is_dir():
            from ..stages.extract import list_photos
            try:
                photos = list_photos(Path(video))
            except OSError as e:
                raise HTTPException(400, f"cannot read the folder {video}: {e}")
            if not photos:
                raise HTTPException(400, f"no .jpg/.jpeg/.png photos directly in {video}")
            return _add_section(Path(video).as_posix(), body.get("name") or None, images=True)
        if not video:
            raise HTTPException(400, "enter the path of a video file or a photo folder")
        if not Path(video).is_file():
            raise HTTPException(400, f"no video file or photo folder at {video}: check the path")
        if Path(video).suffix.lower() not in workspace.VIDEO_EXT:
            raise HTTPException(400, "video files only (.mp4 .mov etc.)")
        return _add_section(Path(video).as_posix(), body.get("name") or None)

    @app.post("/api/sections/{name}/remove")
    def remove_section(name: str):
        """Take a section out of the project. Its video is untouched; sections/<name> moves to sections/<name>_skip."""
        if busy():
            raise HTTPException(409, "cannot remove a section while a build is running")
        p = proj()
        try:
            return workspace.remove_section(p.config_path, p.root, name)
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/sections/{name}/rename")
    def rename_section(name: str, body: dict = Body(...)):
        if busy():
            raise HTTPException(409, "cannot rename a section while a build is running")
        p = proj()
        try:
            return workspace.rename_section(p.config_path, p.root, name, str((body or {}).get("name") or ""))
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/folders")
    def get_folders(path: str = ""):
        """Folder picker for Open / New project (folders only, this PC)."""
        try:
            return workspace.list_folders(path.strip().strip('"') or None)
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/open-folder")
    def open_folder(body: dict = Body(...)):
        """Show a result folder in the file manager. Only folders inside the project."""
        p = proj()
        rel = str((body or {}).get("path") or "")
        f = (p.root / rel).resolve()
        if not f.is_relative_to(p.root.resolve()):
            raise HTTPException(400, "only folders inside the project")
        if f.is_file():
            f = f.parent
        if not f.is_dir():
            raise HTTPException(404, f"folder not found: {f}")
        import subprocess
        import sys
        try:
            if sys.platform == "win32":
                os.startfile(str(f))  # noqa: S606  (a local folder the user asked to see)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(f)])
            else:
                subprocess.Popen(["xdg-open", str(f)])
        except OSError as e:
            raise HTTPException(500, f"could not open the file manager: {e}. The folder is {f}")
        return {"ok": True, "path": str(f)}

    uploading: set[str] = set()                    # .part files this server is writing now

    @app.post("/api/videos/upload")
    async def upload_video(request: Request, filename: str):
        """Body = the raw video file. Copied fresh to videos/<ASCII name> (existing files untouched), then a section is added."""
        if busy():
            raise HTTPException(409, "cannot add a section while running")
        if Path(filename).suffix.lower() not in workspace.VIDEO_EXT:
            raise HTTPException(400, "video files only (.mp4 .mov etc.)")
        p = proj()
        d = p.root / "videos"
        d.mkdir(parents=True, exist_ok=True)
        dst = workspace.unique_path(d, workspace.safe_file_name(filename))
        part = dst.with_name(dst.name + ".part")
        size = 0
        import shutil
        room = shutil.disk_usage(d).free - DISK_SPARE
        n = request.headers.get("content-length")
        if n and n.isdigit() and int(n) > room:
            raise HTTPException(507, f"not enough disk space for {int(n) >> 20} MB (keeps {DISK_SPARE >> 30} GB free)")
        if part.exists() and str(part) not in uploading:
            try:
                part.unlink()                     # left by a server that stopped mid-copy (review 12-19), not user data
            except OSError:
                pass
        try:
            f = part.open("xb")                   # another upload of the same name -> refused, never shared
        except FileExistsError:
            raise HTTPException(409, f"{dst.name} is being uploaded already") from None
        uploading.add(str(part))
        try:
            with f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > room:
                        raise HTTPException(507, f"disk almost full: upload stopped (keeps {DISK_SPARE >> 30} GB free)")
                    f.write(chunk)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        finally:
            uploading.discard(str(part))
        if size == 0:
            part.unlink(missing_ok=True)
            raise HTTPException(400, "empty file")
        try:
            os.link(part, dst)                    # fails if dst appeared meanwhile: never overwrite a video
            linked = True
        except FileExistsError:
            part.unlink(missing_ok=True)
            raise HTTPException(409, f"{dst.name} appeared meanwhile; upload again") from None
        except OSError:                           # no hard links on this drive
            linked = False
        if linked:
            try:
                part.unlink()                     # dst is complete; a leftover .part is cleaned up next time
            except OSError:
                pass
        else:
            if dst.exists():
                part.unlink(missing_ok=True)
                raise HTTPException(409, f"{dst.name} appeared meanwhile; upload again") from None
            part.rename(dst)
        try:
            out = _add_section(dst.as_posix(), workspace.section_name_from(filename, {s.name for s in p.cfg.sections}))
        except HTTPException:
            dst.unlink(missing_ok=True)           # remove only the copy just made
            raise
        return out | {"copied_to": dst.relative_to(p.root).as_posix(), "bytes": size}

    @app.get("/api/notices")
    def get_notices():
        return {"notices": workspace.notices(proj())}

    @app.get("/api/results/plys")
    def get_plys():
        p = proj()
        out = []
        for x in workspace.result_plys(p):
            f = p.root / x["path"]
            out.append(x | {"abs": str(f), "bytes": f.stat().st_size if f.is_file() else None})
        return {"plys": out}

    @app.get("/api/results/points")
    def get_points(path: str, n: int = 150000):
        try:
            data = workspace.ply_points(proj(), path, max(1000, min(n, 600000)))
        except workspace.WorkspaceError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, f"could not read PLY: {e}")
        return Response(data, media_type="application/octet-stream")

    @app.get("/api/sections/{name}/cameras")
    def get_cameras(name: str):
        p = proj()
        sp = section_paths(p, name)
        return {"section": name, "plan_coords": p.has_space, "xy": workspace.cameras_xy(sp) if p.has_space else []}

    @app.get("/api/sections/{name}/offset")
    def get_offset(name: str):
        sp = section_paths(proj(), name)
        return {"section": name} | workspace.read_offset(sp)

    @app.put("/api/sections/{name}/offset")
    def put_offset(name: str, data: dict = Body(...)):
        if busy():
            raise HTTPException(409, "cannot change position while running")
        sp = section_paths(proj(), name)
        try:
            return {"ok": True, "section": name} | workspace.write_offset(sp, data)
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e))

    # ---------- space ----------
    @app.get("/api/plan")
    def get_plan():
        p = proj()
        if not p.plan_json.exists():
            raise HTTPException(404, "no plan.json (you can create a new space)", headers={REV_HEADER: "none"})
        raw = p.plan_json.read_bytes()
        import hashlib
        return JSONResponse(json.loads(raw.decode("utf-8")), headers={REV_HEADER: hashlib.sha256(raw).hexdigest()[:16]})

    @app.put("/api/plan")
    def put_plan(request: Request, data: dict = Body(...)):
        """Save plan.json. Header X-IndoorGS-Rev: the revision the page loaded (409 if it changed since). Body key
        _renames {old id: new id}: the page's room renames since its last save. Captured rooms (scope.json) follow
        renames and drop removed rooms; the answer's "scope" lists the sections changed."""
        p = proj()
        data = dict(data)
        hint = data.pop("_renames", None)
        hint = {a: b for a, b in hint.items() if isinstance(a, str) and isinstance(b, str)} if isinstance(hint, dict) else {}
        try:
            old = schemas.load_plan(p.plan_json) if p.plan_json.exists() else None
        except Exception:  # noqa: BLE001  (a broken file is replaced by a valid one)
            old = None
        known = {r.id for r in old.rooms} if old else set()
        for r in data.get("rooms") or []:
            rid = r.get("id") if isinstance(r, dict) else None
            if isinstance(rid, str) and rid not in known and not ROOM_ID.fullmatch(rid):
                raise HTTPException(400, f"room id {rid!r}: use letters, digits, _ or - only")

        def before(new):
            ren, removed = room_id_changes(old, new, hint)
            return {"scope": fix_scopes(p, ren, removed), "renamed": ren, "removed": sorted(removed)}
        out = put_json(p.plan_json, data, schemas.parse_plan, "plan.json", request.headers.get(REV_HEADER), before)
        out["issues"] = plan_import.validate_plan(data)       # does not block saving, only reports
        return out

    @app.post("/api/plan/clear")
    def clear_plan(request: Request):
        """No rooms left: plan.json is moved aside (floorplan/plan_skip.json, never deleted) and the project goes
        on without a floor plan, as before one was made. Captured rooms of every section drop the plan's rooms."""
        p = proj()
        if busy():
            raise HTTPException(409, "cannot change plan.json while running")
        with _write_lock:
            check_rev(p.plan_json, request.headers.get(REV_HEADER), "plan.json")
            if not p.plan_json.exists():
                return {"ok": True, "moved_to": None, "scope": [], "rev": "none"}
            try:
                old = schemas.load_plan(p.plan_json)
            except Exception:  # noqa: BLE001
                old = None
            dst = unique_aside(p.plan_json)
            p.plan_json.replace(dst)
            sc = fix_scopes(p, {}, set(_floors(old)))
        return {"ok": True, "moved_to": dst.relative_to(p.root).as_posix(), "scope": sc, "rev": "none"}

    @app.get("/api/plan/validate")
    def validate_saved():
        p = proj()
        if not p.plan_json.exists():
            raise HTTPException(404, "no plan.json")
        return {"issues": plan_import.validate_plan(schemas.read_json(p.plan_json))}

    @app.post("/api/plan/validate")
    def validate_body(data: dict = Body(...)):
        return {"issues": plan_import.validate_plan(data)}

    @app.post("/api/plan/import")
    async def import_plan(file: UploadFile = File(...), options: str = Form("{}")):
        """options(JSON): px_per_m, scale_m, scale_points, corners, size_m, save_png, recenter, min_area, snap_tol,
        door_gap, DXF level / layers / include_hidden_layers (gui/plan_import.run_import)"""
        try:
            opt = json.loads(options or "{}")
            if not isinstance(opt, dict):
                raise ValueError
        except ValueError:
            raise HTTPException(400, "options must be a JSON object")
        if busy():
            raise HTTPException(409, "cannot replace the floor plan while running")
        data = await file.read()
        from starlette.concurrency import run_in_threadpool
        try:      # worker thread: a large plan takes seconds and must not block other requests
            return await run_in_threadpool(plan_import.run_import, proj().plan_json.parent,
                                           file.filename or "plan", data, opt)
        except plan_import.ImportError_ as e:
            raise HTTPException(400, str(e))
        except (TypeError, ValueError) as e:
            raise HTTPException(400, f"option error: {e}")

    @app.post("/api/plan/wand")
    def plan_wand(data: dict = Body(...)):
        try:
            return plan_import.run_wand(proj().plan_json.parent, data)
        except plan_import.ImportError_ as e:
            raise HTTPException(400, str(e)) from e
        except (TypeError, ValueError) as e:
            raise HTTPException(400, f"option error: {e}") from e

    @app.get("/api/plan/image")
    def plan_image():
        p = proj()
        if not p.plan_image.exists():
            raise HTTPException(404, "no plan.png")
        return FileResponse(p.plan_image, media_type="image/png")

    # ---------- walking route ----------
    @app.get("/api/sections/{name}/path")
    def get_path(name: str):
        sp = section_paths(proj(), name)
        if not sp.path_json.exists():
            raise HTTPException(404, "no path.json")
        try:
            return JSONResponse(clean_path(schemas.read_json(sp.path_json)), headers={REV_HEADER: file_rev(sp.path_json)})
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
            # a hand-edited or damaged file: say so instead of handing the page values it would show as is
            raise HTTPException(422, f"{name}/path.json cannot be read: {e}") from e

    @app.put("/api/sections/{name}/path")
    def put_path(name: str, request: Request, data: dict = Body(...)):
        sp = section_paths(proj(), name)
        return put_json(sp.path_json, data, schemas.parse_path, "path.json", request.headers.get(REV_HEADER))

    # ---------- capture scope ----------
    def auto_rooms(plan, sp) -> tuple[list[str], str | None]:
        """Rooms to pick when auto: what walls picked from cameras (planes.json, when auto) > registered cameras > walking route line."""
        from .. import scope
        from ..walls.planes import rooms_for_cameras
        if sp.planes_json.exists():
            try:
                d = schemas.read_json(sp.planes_json)
                if d.get("rooms_source", "auto") == "auto" and d.get("rooms"):
                    return list(d["rooms"]), "cameras"
                if d.get("rooms_auto") is not None:
                    return list(d["rooms_auto"]), "cameras"
            except Exception:  # noqa: BLE001
                pass
        try:
            C = scope.camera_centers(sp)
        except Exception:  # noqa: BLE001
            C = None
        if C is not None and len(C):
            return rooms_for_cameras(plan, C), "cameras"
        if sp.path_json.exists():
            return scope.path_rooms(plan, sp.path_json), "path"
        return [], None

    @app.get("/api/sections/{name}/scope")
    def get_scope(name: str):
        from .. import scope
        p = proj()
        sp = section_paths(p, name)
        sec = next(s for s in p.cfg.sections if s.name == name)
        try:
            rooms, origin = scope.manual_rooms(sec, sp)
        except scope.ScopeError as e:
            raise HTTPException(400, str(e))
        out = {"section": name, "rooms": rooms, "source": "manual" if rooms else "auto", "origin": origin,
               "auto_rooms": [], "auto_basis": None, "unknown": [], "yaml_rooms": list(sec.rooms)}
        if p.has_space:
            plan = schemas.load_plan(p.plan_json)
            out["auto_rooms"], out["auto_basis"] = auto_rooms(plan, sp)
            out["unknown"] = scope.check_rooms(plan, rooms)[1]
        return out

    @app.put("/api/sections/{name}/scope")
    def put_scope(name: str, data: dict = Body(...)):
        from .. import scope
        if busy():
            raise HTTPException(409, "cannot change the captured rooms while running")
        p = proj()
        sp = section_paths(p, name)
        sec = next(s for s in p.cfg.sections if s.name == name)
        if sec.rooms:
            raise HTTPException(400, f"rooms {sec.rooms} are set in project.yaml, so the GUI cannot change them (remove or edit them in project.yaml)")
        if not p.has_space:
            raise HTTPException(400, "no plan.json: create the space first")
        data = dict(data)
        data.setdefault("version", schemas.VERSION)
        try:
            rooms = scope.parse_scope(data)
        except schemas.SchemaError as e:
            raise HTTPException(400, str(e))
        bad = scope.check_rooms(schemas.load_plan(p.plan_json), rooms)[1]
        if bad:
            raise HTTPException(400, f"rooms not in plan.json: {bad}")
        schemas.write_json(sp.scope_json, {"version": schemas.VERSION, "rooms": rooms})
        return {"ok": True, "path": str(sp.scope_json), "rooms": rooms, "source": "manual" if rooms else "auto"}

    @app.get("/api/sections/{name}/video")
    def get_video(name: str, request: Request):
        p = proj()
        section_paths(p, name)
        sec = next(s for s in p.cfg.sections if s.name == name)
        video = Path(sec.video)
        if not video.is_absolute():
            video = p.root / video
        # serve only the video listed in project.yaml (never the request path)
        if not video.is_file():
            raise HTTPException(404, f"video not found: {sec.video}")
        if video.suffix.lower() not in workspace.VIDEO_EXT:
            raise HTTPException(415, f"not a video file type ({video.suffix or 'no extension'}): {sec.video}")
        return _range_response(video, request.headers.get("range"))

    # ---------- run ----------
    @app.get("/api/status")
    def get_status():
        p = proj()
        rows = []
        running = runner.busy()
        st_rows = status(p)
        from ..stages.base import stale_results
        stale = {} if running else stale_results(p, st_rows)      # settings changed since a finished stage
        for sec, stage, state in st_rows:
            log = p.logs / f"{'project' if sec == '*' else sec}_{stage}.log"
            if state == "todo" and log.exists():
                last = (_tail(log, 1) or [""])[0]
                if ": failed" in last or ": 실패" in last:  # stage failure line from stages/base.py (실패 = old logs)
                    state = "fail"
                elif running and (last.endswith(": start") or last.endswith(": 시작")):  # stage start line (시작 = old logs)
                    state = "running"
            rows.append({"section": sec, "stage": stage, "state": state,
                         "log": log.name if log.exists() else None, "stale": stale.get((sec, stage))})
        # root: a tab compares it with the project it shows, and stops when another tab switched projects
        return {"rows": rows, "stages": [s.name for s in all_stages()], "running": running, "root": str(p.root)}

    @app.get("/api/run/plan")
    def get_run_plan(section: str | None = None, until: str | None = None, realign: int = 0):
        p = proj()
        if section and section not in [s.name for s, _ in p.sections()]:
            raise HTTPException(404, f"no such section: {section}")
        if realign:
            if not section:
                raise HTTPException(400, "re-align takes a single section only")
            from .. import realign as rl
            return rl.plan(p, section)
        try:
            return workspace.run_plan(p, section or None, until or None)
        except KeyError as e:
            raise HTTPException(400, str(e).strip("'\""))

    @app.post("/api/run")
    def post_run(body: dict | None = Body(default=None)):
        body = body or {}
        p = proj()
        need_trust(p)
        section, until = body.get("section") or None, body.get("until") or None
        why = "" if runner.busy() else run_blockers(p, section, until, bool(body.get("no_disk_check")))
        if why:
            raise HTTPException(400, why)
        try:
            return runner.start(section, until, p)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'\""))

    @app.post("/api/run/realign")
    def post_run_realign(body: dict = Body(...)):
        sec = str((body or {}).get("section") or "")
        if not sec:
            raise HTTPException(400, "section is required")
        p = proj()
        need_trust(p)
        try:
            return runner.start_realign(sec, p)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'\""))

    @app.post("/api/run/cancel")
    def post_run_cancel():
        return runner.cancel()

    @app.get("/api/run/state")
    def run_state():
        # busy: this GUI's build or `indoorgs run` in a terminal (logs/run.lock); the editor retries its saves after
        return runner.snapshot() | {"busy": busy()}

    @app.get("/api/logs")
    def list_logs():
        d = proj().logs
        files = sorted(d.glob("*.log"), key=lambda f: f.stat().st_mtime, reverse=True) if d.exists() else []
        return [{"name": f.name, "size": f.stat().st_size,
                 "mtime": dt.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")} for f in files]

    @app.get("/api/logs/{file}")
    def get_log(file: str, n: int = 200):
        d = proj().logs
        if not LOG_NAME.match(file):
            raise HTTPException(400, "invalid log file name")
        f = d / file
        if not _within(f, d):
            raise HTTPException(400, "outside the log folder")
        if not f.is_file():
            raise HTTPException(404, "no log")
        return {"name": file, "lines": _tail(f, max(1, min(n, 5000)))}

    # ---------- results ----------
    @app.get("/api/report", response_class=HTMLResponse)
    def get_report(rebuild: int = 0, theme: str = ""):
        p = proj()
        if rebuild or not p.report.exists():
            from ..stages.report import write_report
            write_report(p)
        text = p.report.read_text(encoding="utf-8")
        if theme in ("dark", "light"):      # the sandboxed frame cannot be styled from the GUI: the report picks it
            text = text.replace('<html lang="en">', f'<html lang="en" data-theme="{theme}">', 1)
        # no script in the report: a tampered diagnose/register json must not run code on this origin (12-17 review)
        return HTMLResponse(text,
                            headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'; sandbox"})

    @app.get("/api/walls/{name}")
    def get_walls(name: str, run: str | None = None):
        p = proj()
        sp = section_paths(p, name)
        try:
            data = post.section_walls(p, sp, run or None)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'\""))
        return {"section": name} | data

    @app.get("/api/walls/{name}/tex/{file}")
    def get_wall_tex(name: str, file: str):
        sp = section_paths(proj(), name)
        try:
            f = post.texture_file(sp, file)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except FileNotFoundError:
            raise HTTPException(404, "no texture")
        return FileResponse(f, media_type="image/png", headers={"Cache-Control": "no-cache"})

    # ---------- post-processing settings ----------
    @app.get("/api/settings/post")
    def get_post_settings():
        return post.post_settings(proj().cfg)

    @app.put("/api/settings/post")
    def put_post_settings(data: dict = Body(...)):
        if busy():
            raise HTTPException(409, "cannot change settings while running")
        p = proj()
        was = trusted(p)
        shipped_before = set(trust.shipped_programs(p.cfg, p.root).values())
        try:
            out = post.save_post_settings(p.config_path, data)
            if isinstance(data, dict) and data.get("tools") and was and trust_store is not None:
                p2 = proj()
                # paths typed here, in a project already trusted; a newly typed path inside the project folder still
                # goes through the trust bar's separate confirmation
                if set(trust.shipped_programs(p2.cfg, p2.root).values()) <= shipped_before:
                    trust.mark(p2.root, p2.cfg, trust_store)
            return out
        except post.SettingsError as e:
            raise HTTPException(400, str(e))

    # ---------- fast registration (LingBot-Map 2.0 non-commercial, or 1.0 Apache-2.0) ----------
    lingbot_cache: dict = {}            # (project, python, repo, checkpoint, config) -> lingbot.check result (torch check takes seconds, so cached for the server's lifetime)

    def lingbot_check(p: Project, probe: bool) -> dict:
        """Files only unless probe (P18-2: opening the GUI must not run the project's tools.lingbot_python; the torch
        check runs only from the 'Check torch/CUDA' button, a POST). A probed result is reused while it is cached."""
        from .. import lingbot as lb
        t = p.cfg.tools
        key = (str(p.root), t.lingbot_python, t.lingbot_repo, t.lingbot_checkpoint, t.lingbot_config,
               t.lingbot1_python, t.lingbot1_repo, t.lingbot1_checkpoint, lb.version_setting(t))
        if probe:
            ver = lb.select(t, p.root).get("version", 2)            # the python check() would probe
            why = lb.unsafe_python(getattr(t, lb.python_field(ver)), p.root)
            if why:
                raise HTTPException(400, why)
            lingbot_cache[key] = lb.check(t, run_probe=True, base=p.root)
            return lingbot_cache[key]
        return lingbot_cache.get(key) or lb.check(t, run_probe=False, base=p.root)

    @app.get("/api/settings/lingbot")
    def get_lingbot():
        p = proj()
        return post.lingbot_settings(p.cfg, lingbot_check(p, False))

    @app.post("/api/settings/lingbot/probe")
    def probe_lingbot():
        if busy():
            raise HTTPException(409, "cannot run the check while running")
        p = proj()
        need_trust(p)
        return post.lingbot_settings(p.cfg, lingbot_check(p, True))

    @app.put("/api/settings/lingbot")
    def put_lingbot(data: dict = Body(...)):
        if busy():
            raise HTTPException(409, "cannot change settings while running")
        try:
            post.save_lingbot(proj().config_path, (data or {}).get("enabled"))
        except post.SettingsError as e:
            raise HTTPException(400, str(e))
        p = proj()
        return post.lingbot_settings(p.cfg, lingbot_check(p, False))

    # ---------- UI ----------
    @app.get("/", include_in_schema=False)
    def index(request: Request):
        if token is not None:
            import hmac
            given = request.query_params.get("token")
            if given is not None:
                if not hmac.compare_digest(given.encode(), token.encode()):
                    return HTMLResponse(LOCKED_PAGE, status_code=401)
                # drop the token from the address bar (history, screenshots); the cookie carries it from now on
                # a session cookie: gone when the browser closes; a restarted server has a new token anyway
                r = Response(status_code=303, headers={"Location": "/"})
                r.set_cookie(TOKEN_COOKIE, token, httponly=True, samesite="strict", path="/")
                return r
            if not hmac.compare_digest((request.cookies.get(TOKEN_COOKIE) or "").encode(), token.encode()):
                return HTMLResponse(LOCKED_PAGE, status_code=401)
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        csp = INDEX_CSP.format(hashes=_inline_script_hashes(html))
        if token is not None:            # the page's script sends it back in a header on writes (util.js rootHeader)
            html = html.replace("<head>", f'<head>\n<meta name="indoorgs-token" content="{token}">', 1)
        return HTMLResponse(html, headers={"Cache-Control": "no-store", "Content-Security-Policy": csp,
                                           "Referrer-Policy": "no-referrer"})

    class _NoCache(StaticFiles):      # a reload picks up code edits immediately (so the browser never uses stale JS)
        def file_response(self, *a, **kw):
            r = super().file_response(*a, **kw)
            r.headers["Cache-Control"] = "no-cache"
            return r

    app.mount("/static", _NoCache(directory=STATIC), name="static")
    return app


def _range_response(path: Path, range_header: str | None) -> Response:
    size = path.stat().st_size
    # a video type only (never text/html or a script type guessed from a renamed file)
    ctype = VIDEO_TYPES.get(path.suffix.lower(), "application/octet-stream")
    headers = {"Accept-Ranges": "bytes"}
    if not range_header:
        return FileResponse(path, media_type=ctype, headers=headers)
    m = re.match(r"bytes=(\d*)-(\d*)$", range_header.strip())
    if not m or (m.group(1) == "" and m.group(2) == ""):
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    if m.group(1) == "":                      # last n bytes
        start = max(0, size - int(m.group(2)))
        end = size - 1
    else:
        start = int(m.group(1))
        end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
    if start >= size or start > end:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})

    def body():
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(CHUNK, left))
                if not chunk:
                    break
                left -= len(chunk)
                yield chunk

    headers |= {"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(end - start + 1)}
    return StreamingResponse(body(), status_code=206, media_type=ctype, headers=headers)


def run_blockers(p, section: str | None, until: str | None, no_disk_check: bool = False) -> str:
    """Why Build cannot start, as the CLI says it ('' = it can). Review 12-17: the GUI ran a whole extract before
    failing on a missing COLMAP, and never checked free disk."""
    from .. import cli, preflight
    from ..stages.base import lock_holder
    who = lock_holder(p)
    if who:
        return f"this project is already running in another IndoorGS ({who})"
    try:
        todo = cli._todo(p, section, until)
    except (KeyError, ValueError):
        return ""                                    # unknown section/stage: start() reports it
    if not todo:
        return ""
    bad_plan = p.plan_problem()                     # e.g. a plan.json 0.2.0 accepted (same message as the CLI)
    if bad_plan:
        return "cannot run: " + bad_plan
    if any(st in ("walls", "merge") for _, st in todo):        # the stages that read the captured rooms
        secs = None if any(sec == "*" for sec, _ in todo) else {sec for sec, _ in todo}
        why = stale_scope(p, secs)
        if why:
            return why
    miss = cli.missing_tools(p, {st for _, st in todo})
    if miss:
        hint = cli.colmap_free_hint(miss, todo, cli.shell_path(str(p.root)))
        return ("cannot run: " + "; ".join(miss) + ". Set the program paths in Menu > Build settings > Programs "
                "(project.yaml tools:)" + (f". Meanwhile {hint}" if hint else ""))
    try:
        est = preflight.estimate(p, todo)
    except Exception:  # noqa: BLE001  (estimate is advice only)
        return ""
    if not est.disk_ok and not no_disk_check:
        return (f"not enough disk: about {est.gb:.0f} GB needed (x{preflight.MARGIN} margin), "
                f"{est.free_gb:.0f} GB free where the project is. Free space or move the project")
    return ""


def bind_port(port: int):
    """A socket bound to 127.0.0.1:port, or None when the port is taken (review 12-17: the browser still opened on
    that port, i.e. on another project's GUI with the same token)."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        return None
    return sock


def serve(project_root: str | Path, port: int = 8765, open_browser: bool = False) -> int:
    import uvicorn
    tok = gui_token()
    app = create_app(project_root, token=tok, trust_store=trust.store_path())
    sock = bind_port(port)
    if sock is None:
        print(f"error: port {port} is in use (another IndoorGS GUI is open?). Close it, or start this one with "
              f"--port {port + 1}", file=sys.stderr)
        return 3
    url = f"http://127.0.0.1:{port}/?token={tok}"
    print(f"IndoorGS GUI: {url}  (quit: Ctrl+C)")
    if open_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])
    return 0
