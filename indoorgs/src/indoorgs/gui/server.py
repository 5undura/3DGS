"""GUI 서버 (FastAPI). plan.json · path.json 을 직접 읽고 쓰며 schemas 로 검사한다.

API (모두 /api 아래)
  GET  project                      설정 요약, 구간 목록
  GET  plan / PUT plan              floorplan/plan.json (잘못되면 400 + 한국어 메시지)
  GET  plan/image                   floorplan/plan.png
  POST plan/import                  도면 업로드(.dxf .svg 사진) -> 초안 (plan.json 은 안 씀)
  POST plan/wand                    사진 초안에서 한 점 -> 그 영역 박스 (마법봉, plan.json 은 안 씀)
  GET  plan/validate / POST         저장된(또는 보낸) plan 검사 -> issues
  GET  sections/{name}/path / PUT   sections/<name>/path.json
  GET  sections/{name}/scope / PUT  촬영 범위 sections/<name>/scope.json {"rooms": [...]} (빈 목록 = 자동)
                                    GET 은 + source(manual|auto), origin, auto_rooms, auto_basis, unknown
  GET  sections/{name}/video        project.yaml 의 영상 (Range 지원)
  GET  status                       구간 × 단계 (done/todo/skip/running/fail)
  GET  run/plan?section=&until=     만들기 전 확인: 돌 단계·처음부터 다시 할 단계·대략 시간 (workspace.run_plan)
       run/plan?section=&realign=1  "이 구간만 다시 맞추기" 확인 (realign.plan: + ok, reason)
  POST run/realign {section}        그 구간만 prior + 짝 검증·2차 정합부터 다시 (매칭 그대로, realign.py), 뒤 단계도 다시
  GET  sections/{name}/offset / PUT  손 위치 sections/<name>/manual_offset.json {dx, dy, yaw_deg, pivot} (merge 가 자동 맞춤 앞에 곱함)
  POST run  {section?, until?}      백그라운드로 run_all (동시에 하나만)
  POST run/cancel                   실행 취소 (단계 사이 + 실행 중인 외부 프로그램 종료)
  GET  run/state
  GET  logs                         logs/*.log 목록
  GET  logs/{file}?n=200            꼬리 n줄
  GET  report?rebuild=1             report.html
  GET  walls/{section}?run=         벽·정리 결과 (planes.json, walls.json, clean.json, repair.json, 면 텍스처 목록)
  GET  walls/{section}/tex/{file}   walls/tex 안 PNG 만 (면 텍스처, .src.png 출처 마스크)
  GET  settings/post / PUT          project.yaml 의 walls·cleanup 중 GUI 항목 (주석·다른 줄 유지, config.parse 검사)
  POST project/switch {path, create}  다른 프로젝트 폴더 열기 / 새로 만들기 (실행 중이면 409)
  POST sections/add {video, name?}  영상 경로로 구간 추가 (project.yaml 에 줄 추가, 영상은 그대로)
  POST videos/upload?filename=      끌어다 놓은 영상 -> videos/ 에 복사(새 이름) + 구간 추가
  GET  notices                      쉬운 말 알림 (설정 경고, 영상 없음, 동선 경고, 진단 요약)
  GET  results/plys                 볼 수 있는 결과 PLY 목록
  GET  results/points?path=&n=      PLY 점 n개 (이진: u32 개수, f32 xyz, u8 rgba)
  GET  sections/{name}/cameras      정합된 카메라 도면 위치 (솎음)
"""
from __future__ import annotations

import datetime as dt
import mimetypes
import re
import threading
from collections import deque
from pathlib import Path

import json

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import schemas
from ..project import Project
from ..stages.base import StageContext, all_stages, run_all, status
from . import plan_import, post, workspace

STATIC = Path(__file__).parent / "static"
LOG_NAME = re.compile(r"^[A-Za-z0-9_\-]+\.log$")
CHUNK = 1 << 20


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _tail(path: Path, n: int) -> list[str]:
    # 큰 로그도 끝부분만 읽음
    with path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 256 * 1024))
        data = f.read()
    lines = data.decode("utf-8", errors="replace").splitlines()
    return lines[-n:]


class Runner:
    """run_all 을 백그라운드 스레드 하나로. 동시에 하나만."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.cancel_ev = threading.Event()
        self.lines: deque[str] = deque(maxlen=500)
        self.state: dict = {"running": False}

    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, section: str | None, until: str | None) -> dict:
        project = Project(self.root)            # 설정을 새로 읽음
        if section:
            project.section(section)            # 없으면 KeyError
        names = [s.name for s in all_stages()]
        if until and until not in names:
            raise HTTPException(400, f"모르는 단계 {until} (가능: {names})")
        return self._launch({"section": section, "until": until},
                            lambda: run_all(project, only_section=section, until=until, echo=self.lines.append,
                                            cancel=self.cancel_ev))

    def start_realign(self, section: str) -> dict:
        """이 구간만 다시 맞추기 (realign.run). 못 하면 400 + 이유."""
        from .. import realign
        project = Project(self.root)
        project.section(section)
        c = realign.check(project, section)
        if not c["ok"]:
            raise HTTPException(400, c["reason"])
        return self._launch({"section": section, "until": None, "realign": True},
                            lambda: realign.run(project, section, echo=self.lines.append, cancel=self.cancel_ev))

    def _launch(self, state: dict, job) -> dict:
        with self.lock:
            if self.busy():
                raise HTTPException(409, "이미 실행 중")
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
        except Exception as e:                  # 단계 밖 오류도 화면에 보이게
            self.state["ok"] = False
            self.state["error"] = f"{type(e).__name__}: {e}"
        finally:
            self.state["running"] = False
            self.state["finished"] = dt.datetime.now().isoformat(timespec="seconds")

    def snapshot(self) -> dict:
        return dict(self.state) | {"lines": list(self.lines)}

    def cancel(self) -> dict:
        """실행 취소 요청 (F). run_all 이 단계 사이에서 멈추고 실행 중인 외부 프로그램도 끝냄."""
        if not self.busy():
            raise HTTPException(409, "실행 중이 아님")
        self.cancel_ev.set()
        self.state["cancel_requested"] = True
        return dict(self.state)


def create_app(project_root: str | Path) -> FastAPI:
    holder = {"root": Path(project_root).resolve()}      # 파일 > 열기 로 바뀔 수 있음
    Project(holder["root"])                      # 설정 오류는 시작할 때 바로
    app = FastAPI(title="IndoorGS")
    runner = Runner(holder["root"])
    app.state.runner = runner

    def proj() -> Project:
        try:
            return Project(holder["root"])
        except Exception as e:
            raise HTTPException(500, f"project.yaml 읽기 실패: {e}")

    def section_paths(p: Project, name: str):
        try:
            return p.section(name)
        except KeyError:
            raise HTTPException(404, f"구간 없음: {name}")

    def put_json(path: Path, data, parse, name: str):
        if not isinstance(data, dict):
            raise HTTPException(400, f"{name}: JSON 객체여야 함")
        data = dict(data)
        data.setdefault("version", schemas.VERSION)
        try:
            parse(data)
        except schemas.SchemaError as e:
            raise HTTPException(400, str(e))
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(400, f"{name}: 형식 오류 ({type(e).__name__}: {e})")
        schemas.write_json(path, data)
        return {"ok": True, "path": str(path)}

    @app.exception_handler(KeyError)
    async def _key_error(request: Request, exc: KeyError):
        return JSONResponse({"detail": str(exc).strip("'\"")}, status_code=404)

    def _route_free(p, s, sp):
        """길 없이 진행: "import" | "external" | None (stages.register.route_free)."""
        from types import SimpleNamespace
        from ..stages.register import route_free
        try:
            return route_free(SimpleNamespace(project=p, section=s, paths=sp))
        except Exception:  # noqa: BLE001
            return None

    # ---------- 프로젝트 ----------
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
                         "import_model": getattr(s, "import_model", None), "route_free": _route_free(p, s, sp)})
        return {"root": str(p.root), "name": p.root.name, "has_space": p.has_space,
                "has_plan_image": p.plan_image.exists(), "warnings": p.warnings(),
                "gpu_profile": c.gpu_profile, "tools": vars(c.tools),
                "train": vars(c.train), "register": vars(c.register),
                "extract": vars(c.extract), "fill": vars(c.fill),
                "stages": [s.name for s in all_stages()], "sections": secs,
                "has_report": p.report.exists(), "has_building": p.building_ply.exists(),
                "scale": vars(c.scale) if hasattr(c, "scale") else {}}

    @app.post("/api/project/switch")
    def switch_project(body: dict = Body(...)):
        if runner.busy():
            raise HTTPException(409, "실행 중에는 다른 프로젝트를 열 수 없음")
        raw = str(body.get("path") or "").strip().strip('"')
        if not raw:
            raise HTTPException(400, "폴더 경로를 넣으세요")
        folder = Path(raw).expanduser()
        if not folder.is_absolute():
            folder = holder["root"].parent / folder
        try:
            if body.get("create"):
                workspace.new_project(folder)
            elif not (folder / "project.yaml").is_file():
                raise HTTPException(404, f"project.yaml 이 없는 폴더: {folder}")
            Project(folder)
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e))
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"프로젝트를 못 엶: {e}")
        holder["root"] = folder.resolve()
        runner.root = holder["root"]
        return {"ok": True, "root": str(holder["root"])}

    def _add_section(video: str, name: str | None = None) -> dict:
        p = proj()
        try:
            out = workspace.add_section(p.config_path, video, name, p.root)
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e))
        (p.root / "sections" / out["name"]).mkdir(parents=True, exist_ok=True)
        return out

    @app.post("/api/sections/add")
    def add_section(body: dict = Body(...)):
        """영상 경로를 project.yaml 에 적음 (복사 안 함, 영상은 그대로)."""
        if runner.busy():
            raise HTTPException(409, "실행 중에는 구간을 더할 수 없음")
        video = str(body.get("video") or "").strip().strip('"')
        if not video or not Path(video).is_file():
            raise HTTPException(400, f"영상 파일이 없음: {video}")
        if Path(video).suffix.lower() not in workspace.VIDEO_EXT:
            raise HTTPException(400, "영상 파일(.mp4 .mov 등)만")
        return _add_section(Path(video).as_posix(), body.get("name") or None)

    @app.post("/api/videos/upload")
    async def upload_video(request: Request, filename: str):
        """본문 = 영상 파일 그대로. videos/<영문 이름> 에 새로 복사 (기존 파일은 안 건드림) 후 구간 추가."""
        if runner.busy():
            raise HTTPException(409, "실행 중에는 구간을 더할 수 없음")
        if Path(filename).suffix.lower() not in workspace.VIDEO_EXT:
            raise HTTPException(400, "영상 파일(.mp4 .mov 등)만")
        p = proj()
        d = p.root / "videos"
        d.mkdir(parents=True, exist_ok=True)
        dst = workspace.unique_path(d, workspace.safe_file_name(filename))
        part = dst.with_name(dst.name + ".part")
        size = 0
        try:
            with part.open("wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
                    size += len(chunk)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        if size == 0:
            part.unlink(missing_ok=True)
            raise HTTPException(400, "빈 파일")
        part.replace(dst)
        try:
            out = _add_section(dst.as_posix(), workspace.section_name_from(filename, {s.name for s in p.cfg.sections}))
        except HTTPException:
            dst.unlink(missing_ok=True)           # 방금 만든 복사본만 치움
            raise
        return out | {"copied_to": dst.relative_to(p.root).as_posix(), "bytes": size}

    @app.get("/api/notices")
    def get_notices():
        return {"notices": workspace.notices(proj())}

    @app.get("/api/results/plys")
    def get_plys():
        return {"plys": workspace.result_plys(proj())}

    @app.get("/api/results/points")
    def get_points(path: str, n: int = 150000):
        try:
            data = workspace.ply_points(proj(), path, max(1000, min(n, 600000)))
        except workspace.WorkspaceError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, f"PLY 를 못 읽음: {e}")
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
        if runner.busy():
            raise HTTPException(409, "실행 중에는 위치를 바꿀 수 없음")
        sp = section_paths(proj(), name)
        try:
            return {"ok": True, "section": name} | workspace.write_offset(sp, data)
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e))

    # ---------- 공간 ----------
    @app.get("/api/plan")
    def get_plan():
        p = proj()
        if not p.plan_json.exists():
            raise HTTPException(404, "plan.json 없음 (공간을 새로 만들 수 있음)")
        return schemas.read_json(p.plan_json)

    @app.put("/api/plan")
    def put_plan(data: dict = Body(...)):
        out = put_json(proj().plan_json, data, schemas.parse_plan, "plan.json")
        out["issues"] = plan_import.validate_plan(data)       # 저장은 막지 않고 알려만 줌
        return out

    @app.get("/api/plan/validate")
    def validate_saved():
        p = proj()
        if not p.plan_json.exists():
            raise HTTPException(404, "plan.json 없음")
        return {"issues": plan_import.validate_plan(schemas.read_json(p.plan_json))}

    @app.post("/api/plan/validate")
    def validate_body(data: dict = Body(...)):
        return {"issues": plan_import.validate_plan(data)}

    @app.post("/api/plan/import")
    async def import_plan(file: UploadFile = File(...), options: str = Form("{}")):
        """options(JSON): px_per_m, scale_m, scale_points, corners, size_m, save_png, recenter, min_area, snap_tol"""
        try:
            opt = json.loads(options or "{}")
            if not isinstance(opt, dict):
                raise ValueError
        except ValueError:
            raise HTTPException(400, "options 는 JSON 객체여야 함")
        data = await file.read()
        try:
            return plan_import.run_import(proj().plan_json.parent, file.filename or "plan", data, opt)
        except plan_import.ImportError_ as e:
            raise HTTPException(400, str(e))
        except (TypeError, ValueError) as e:
            raise HTTPException(400, f"옵션 오류: {e}")

    @app.post("/api/plan/wand")
    def plan_wand(data: dict = Body(...)):
        try:
            return plan_import.run_wand(proj().plan_json.parent, data)
        except plan_import.ImportError_ as e:
            raise HTTPException(400, str(e)) from e
        except (TypeError, ValueError) as e:
            raise HTTPException(400, f"옵션 오류: {e}") from e

    @app.get("/api/plan/image")
    def plan_image():
        p = proj()
        if not p.plan_image.exists():
            raise HTTPException(404, "plan.png 없음")
        return FileResponse(p.plan_image, media_type="image/png")

    # ---------- 동선 ----------
    @app.get("/api/sections/{name}/path")
    def get_path(name: str):
        sp = section_paths(proj(), name)
        if not sp.path_json.exists():
            raise HTTPException(404, "path.json 없음")
        return schemas.read_json(sp.path_json)

    @app.put("/api/sections/{name}/path")
    def put_path(name: str, data: dict = Body(...)):
        sp = section_paths(proj(), name)
        return put_json(sp.path_json, data, schemas.parse_path, "path.json")

    # ---------- 촬영 범위 ----------
    def auto_rooms(plan, sp) -> tuple[list[str], str | None]:
        """자동이면 고를 방: walls 가 카메라로 고른 것(planes.json, 자동일 때) > 정합 카메라 > 동선 선."""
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
        p = proj()
        sp = section_paths(p, name)
        sec = next(s for s in p.cfg.sections if s.name == name)
        if sec.rooms:
            raise HTTPException(400, f"project.yaml 에 rooms {sec.rooms} 가 적혀 있어 GUI 로 못 바꿈 (project.yaml 에서 지우거나 고칠 것)")
        if not p.has_space:
            raise HTTPException(400, "plan.json 없음: 공간을 먼저 만들 것")
        data = dict(data)
        data.setdefault("version", schemas.VERSION)
        try:
            rooms = scope.parse_scope(data)
        except schemas.SchemaError as e:
            raise HTTPException(400, str(e))
        bad = scope.check_rooms(schemas.load_plan(p.plan_json), rooms)[1]
        if bad:
            raise HTTPException(400, f"plan.json 에 없는 방: {bad}")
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
        # project.yaml 에 적힌 영상만 보냄 (요청 경로를 쓰지 않음)
        if not video.is_file():
            raise HTTPException(404, f"영상 없음: {sec.video}")
        return _range_response(video, request.headers.get("range"))

    # ---------- 실행 ----------
    @app.get("/api/status")
    def get_status():
        p = proj()
        rows = []
        running = runner.busy()
        for sec, stage, state in status(p):
            log = p.logs / f"{'project' if sec == '*' else sec}_{stage}.log"
            if state == "todo" and log.exists():
                last = (_tail(log, 1) or [""])[0]
                if ": 실패" in last:
                    state = "fail"
                elif running and last.endswith(": 시작"):
                    state = "running"
            rows.append({"section": sec, "stage": stage, "state": state,
                         "log": log.name if log.exists() else None})
        return {"rows": rows, "stages": [s.name for s in all_stages()], "running": running}

    @app.get("/api/run/plan")
    def get_run_plan(section: str | None = None, until: str | None = None, realign: int = 0):
        p = proj()
        if section and section not in [s.name for s, _ in p.sections()]:
            raise HTTPException(404, f"구간 없음: {section}")
        if realign:
            if not section:
                raise HTTPException(400, "다시 맞추기는 구간 하나만")
            from .. import realign as rl
            return rl.plan(p, section)
        try:
            return workspace.run_plan(p, section or None, until or None)
        except KeyError as e:
            raise HTTPException(400, str(e).strip("'\""))

    @app.post("/api/run")
    def post_run(body: dict | None = Body(default=None)):
        body = body or {}
        try:
            return runner.start(body.get("section") or None, body.get("until") or None)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'\""))

    @app.post("/api/run/realign")
    def post_run_realign(body: dict = Body(...)):
        sec = str((body or {}).get("section") or "")
        if not sec:
            raise HTTPException(400, "section 이 필요함")
        try:
            return runner.start_realign(sec)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'\""))

    @app.post("/api/run/cancel")
    def post_run_cancel():
        return runner.cancel()

    @app.get("/api/run/state")
    def run_state():
        return runner.snapshot()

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
            raise HTTPException(400, "로그 파일 이름이 잘못됨")
        f = d / file
        if not _within(f, d):
            raise HTTPException(400, "로그 폴더 밖")
        if not f.is_file():
            raise HTTPException(404, "로그 없음")
        return {"name": file, "lines": _tail(f, max(1, min(n, 5000)))}

    # ---------- 결과 ----------
    @app.get("/api/report", response_class=HTMLResponse)
    def get_report(rebuild: int = 0):
        p = proj()
        if rebuild or not p.report.exists():
            from ..stages.report import write_report
            write_report(p)
        return HTMLResponse(p.report.read_text(encoding="utf-8"))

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
            raise HTTPException(404, "텍스처 없음")
        return FileResponse(f, media_type="image/png", headers={"Cache-Control": "no-cache"})

    # ---------- 후처리 설정 ----------
    @app.get("/api/settings/post")
    def get_post_settings():
        return post.post_settings(proj().cfg)

    @app.put("/api/settings/post")
    def put_post_settings(data: dict = Body(...)):
        if runner.busy():
            raise HTTPException(409, "실행 중에는 설정을 바꿀 수 없음")
        try:
            return post.save_post_settings(proj().config_path, data)
        except post.SettingsError as e:
            raise HTTPException(400, str(e))

    # ---------- 빠른 정합 (LingBot-Map 2.0, 비상업) ----------
    lingbot_cache: dict = {}            # (python, repo, checkpoint) -> lingbot.check 결과 (torch 점검이 몇 초라 서버 동안 보관)

    def lingbot_check(p: Project, refresh: bool) -> dict:
        from .. import lingbot as lb
        t = p.cfg.tools
        key = (t.lingbot_python, t.lingbot_repo, t.lingbot_checkpoint, t.lingbot_config)
        if refresh or key not in lingbot_cache:
            lingbot_cache[key] = lb.check(t, run_probe=True)
        return lingbot_cache[key]

    @app.get("/api/settings/lingbot")
    def get_lingbot(refresh: int = 0):
        p = proj()
        return post.lingbot_settings(p.cfg, lingbot_check(p, bool(refresh)))

    @app.put("/api/settings/lingbot")
    def put_lingbot(data: dict = Body(...)):
        if runner.busy():
            raise HTTPException(409, "실행 중에는 설정을 바꿀 수 없음")
        try:
            post.save_lingbot(proj().config_path, (data or {}).get("enabled"))
        except post.SettingsError as e:
            raise HTTPException(400, str(e))
        p = proj()
        return post.lingbot_settings(p.cfg, lingbot_check(p, False))

    # ---------- 화면 ----------
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    class _NoCache(StaticFiles):      # 코드를 고친 뒤 새로 고침하면 바로 반영 (브라우저가 옛 JS 를 쓰지 않게)
        def file_response(self, *a, **kw):
            r = super().file_response(*a, **kw)
            r.headers["Cache-Control"] = "no-cache"
            return r

    app.mount("/static", _NoCache(directory=STATIC), name="static")
    return app


def _range_response(path: Path, range_header: str | None) -> Response:
    size = path.stat().st_size
    ctype = mimetypes.guess_type(path.name)[0] or "video/mp4"
    headers = {"Accept-Ranges": "bytes"}
    if not range_header:
        return FileResponse(path, media_type=ctype, headers=headers)
    m = re.match(r"bytes=(\d*)-(\d*)$", range_header.strip())
    if not m or (m.group(1) == "" and m.group(2) == ""):
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    if m.group(1) == "":                      # 끝에서 n 바이트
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


def serve(project_root: str | Path, port: int = 8765, open_browser: bool = False) -> None:
    import uvicorn
    app = create_app(project_root)
    url = f"http://127.0.0.1:{port}/"
    print(f"IndoorGS GUI: {url}  (끄기: Ctrl+C)")
    if open_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
