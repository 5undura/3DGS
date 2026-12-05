"""GUI 한 화면(포토샵식) 용 도우미: 영상 추가(구간 만들기), 새 프로젝트, 알림 모음, 결과 PLY 점, 정합 카메라.

- 영상은 읽기만 한다. 끌어다 놓은 영상은 <project>/videos/ 에 **복사**(새 이름, 덮어쓰기 없음),
  경로로 추가하면 그 경로를 project.yaml 에 적기만 함 (원본 그대로).
- project.yaml 은 sections 블록에 줄을 덧붙이는 식으로 고쳐 다른 줄·주석을 그대로 두고, config.parse 로 검사한 뒤 원자적으로 씀.
- 새 프로젝트는 영상이 아직 없어서 자리 표시 구간(video: "") 하나로 만든다 (config 는 구간이 하나 이상 필요).
  첫 영상을 넣으면 그 자리 표시 구간을 바꿈.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import yaml

from .. import config as config_mod
from .. import schemas

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".mts", ".m2ts", ".webm"}
PLACEHOLDER = "video1"

NEW_TEMPLATE = """\
# IndoorGS 프로젝트 설정 (GUI 에서 만듦). 형식은 indoorgs/CONTRACT.md
tools:
  colmap: C:/tools/colmap/COLMAP.bat
  brush: C:/tools/brush/brush_app.exe
  lichtfeld: null
gpu_profile: 8gb
sections:
  - name: video1             # 자리 표시: 첫 영상을 넣으면 바뀜
    video: ""
extract: {min_diff: 4, sharp_ratio: 0.8}
register: {matcher: sequential, mapper: incremental, use_floorplan_prior: true}
train: {trainer: brush, preset: default}
fill: {holes_only: true}
"""


class WorkspaceError(ValueError):
    """사용자에게 보일 오류 (400)."""


# ---------- 이름 ----------
def section_name_from(filename: str, taken: set[str]) -> str:
    """파일 이름 -> 구간 이름 (영문·숫자·_·-). '1.MP4' -> 'video1', '복도 1.mp4' -> 'video1', 'corridor A.mp4' -> 'corridor_A'."""
    stem = Path(str(filename).replace("\\", "/")).stem
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_-")
    s = re.sub(r"_+", "_", s)[:40]
    if not s or s.isdigit() or not re.search(r"[A-Za-z]", s):
        digits = "".join(ch for ch in stem if ch.isdigit())[:6]
        s = f"video{digits}" if digits else "video"
    base, n, out = s, 2, s
    while out in taken:
        out = f"{base}_{n}"
        n += 1
    return out


def safe_file_name(filename: str) -> str:
    """영상 복사본 이름: 영문 경로 권장 (COLMAP·OpenCV)."""
    p = Path(str(filename).replace("\\", "/"))
    ext = p.suffix.lower() if p.suffix.lower() in VIDEO_EXT else ".mp4"
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", p.stem).strip("_-") or "video"
    return stem[:60] + ext


def unique_path(d: Path, name: str) -> Path:
    f = d / name
    n = 2
    while f.exists():
        f = d / f"{Path(name).stem}_{n}{Path(name).suffix}"
        n += 1
    return f


def is_placeholder(sec) -> bool:
    return not str(sec.video or "").strip() and not getattr(sec, "import_model", None)


# ---------- project.yaml 에 구간 더하기 ----------
def _yaml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)        # JSON 문자열 = YAML 따옴표 문자열


def add_section(config_path: Path, video: str, name: str | None = None, root: Path | None = None) -> dict:
    """project.yaml sections 에 {name, video} 추가 (자리 표시 구간이 있으면 그것을 바꿈). 돌려줌 {name, video, replaced}."""
    text = config_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise WorkspaceError("project.yaml 최상위가 표가 아님")
    secs = list(raw.get("sections") or [])
    taken = {str(s.get("name")) for s in secs if isinstance(s, dict)}
    ph = next((i for i, s in enumerate(secs) if isinstance(s, dict) and not str(s.get("video") or "").strip()
               and not (root and (root / "sections" / str(s.get("name")) / "frames").exists())), None)
    if ph is not None:
        taken.discard(str(secs[ph].get("name")))
    nm = name or section_name_from(video, taken)
    if nm in taken:
        raise WorkspaceError(f"구간 이름이 이미 있음: {nm}")
    item = {"name": nm, "video": video}
    want = dict(raw)
    if ph is not None:
        secs[ph] = {**secs[ph], **item}
    else:
        secs.append(item)
    want["sections"] = secs
    try:
        config_mod.parse(want)
    except config_mod.ConfigError as e:
        raise WorkspaceError(str(e))
    new = _edit_sections(text, want["sections"], ph, item)
    if new is None or yaml.safe_load(new) != want:
        new = _rewrite_sections(text, want["sections"])
        if yaml.safe_load(new) != want:
            raise WorkspaceError("project.yaml 을 안전하게 고치지 못함 (sections 를 직접 고쳐 주세요)")
    config_mod.parse(yaml.safe_load(new))
    tmp = config_path.with_suffix(config_path.suffix + ".tmp")
    tmp.write_text(new, encoding="utf-8")
    tmp.replace(config_path)
    return {"name": nm, "video": video, "replaced": ph is not None}


def _sections_block(lines: list[str]) -> tuple[int, int] | None:
    s = next((i for i, ln in enumerate(lines) if re.match(r"^sections\s*:\s*(#.*)?$", ln)), None)
    if s is None:
        return None
    e = s + 1
    while e < len(lines) and (lines[e].strip() == "" or lines[e][:1] in (" ", "\t", "-")):
        e += 1
    while e > s + 1 and lines[e - 1].strip() == "":
        e -= 1
    return s, e


def _edit_sections(text: str, secs: list, ph: int | None, item: dict) -> str | None:
    """블록 형식 sections 에 항목 줄 덧붙이기 (또는 자리 표시 항목 줄 바꾸기). 모르는 모양이면 None."""
    lines = text.splitlines()
    blk = _sections_block(lines)
    if blk is None:
        return None
    s, e = blk
    items = [i for i in range(s + 1, e) if re.match(r"^\s*-\s", lines[i])]
    if not items:
        return None
    ind = re.match(r"^(\s*)-\s", lines[items[0]]).group(1)
    new_item = [f"{ind}- name: {item['name']}", f"{ind}  video: {_yaml_str(item['video'])}"]
    if ph is not None:
        if ph >= len(items):
            return None
        a = items[ph]
        b = items[ph + 1] if ph + 1 < len(items) else e
        old = yaml.safe_load("\n".join(x[len(ind):] if x.startswith(ind) else x for x in lines[a:b])) or [{}]
        extra = {k: v for k, v in (old[0] if isinstance(old, list) and old and isinstance(old[0], dict) else {}).items()
                 if k not in ("name", "video")}
        new_item += [f"{ind}  {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in extra.items()]
        lines[a:b] = new_item
    else:
        lines[e:e] = new_item
    return "\n".join(lines) + "\n"


def _rewrite_sections(text: str, secs: list) -> str:
    lines = text.splitlines()
    body = ["sections:"]
    for sc in secs:
        first = True
        for k, v in sc.items():
            body.append(f"  {'- ' if first else '  '}{k}: {json.dumps(v, ensure_ascii=False)}")
            first = False
    blk = _sections_block(lines)
    if blk is None:
        s = next((i for i, ln in enumerate(lines) if re.match(r"^sections\s*:", ln)), None)
        if s is None:
            return "\n".join(lines + body) + "\n"
        blk = (s, s + 1)
    lines[blk[0]:blk[1]] = body
    return "\n".join(lines) + "\n"


# ---------- 새 프로젝트 ----------
def new_project(folder: Path) -> Path:
    folder = Path(folder)
    cfg = folder / "project.yaml"
    if cfg.exists():
        return cfg
    if folder.exists() and any(folder.iterdir()):
        raise WorkspaceError(f"폴더가 비어 있지 않고 project.yaml 도 없음: {folder}")
    for d in ("floorplan", "sections", "merged", "logs", "videos"):
        (folder / d).mkdir(parents=True, exist_ok=True)
    text = NEW_TEMPLATE
    try:                                   # 도구 자동 찾기 (cli init 과 같은 방식)
        from .. import tools_detect as td
        found = td.best(td.find_tools([]))
        for name, line in (("colmap", "  colmap: C:/tools/colmap/COLMAP.bat"),
                           ("brush", "  brush: C:/tools/brush/brush_app.exe"), ("lichtfeld", "  lichtfeld: null")):
            if found.get(name):
                text = text.replace(line, f"  {name}: {td.yaml_path(found[name])}", 1)
        from .. import lingbot as lb
        text = lb.add_to_yaml(text, lb.discover())
    except Exception:  # noqa: BLE001  (못 찾으면 기본값)
        pass
    cfg.write_text(text, encoding="utf-8")
    return cfg


# ---------- 알림 모음 ----------
STAGE_KO = {"extract": "사진 뽑기", "prior": "길 계산", "poses": "빠른 위치 추정 (LingBot)", "register": "사진 위치 맞추기", "diagnose": "잘못 맞은 사진 빼기",
            "walls": "벽 맞추기", "train": "3D 만들기", "snap": "벽에 붙이기", "cleanup": "정리", "repair": "구멍 메우기",
            "fill": "빈 곳 채우기", "finetune": "마무리", "merge": "합치기", "report": "보고서"}


def _last_line(f: Path) -> str:
    with f.open("rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 4096))
        lines = fh.read().decode("utf-8", errors="replace").splitlines()
    return lines[-1] if lines else ""


def notices(project) -> list[dict]:
    """쉬운 말 알림 목록: {level: info|warn|error, text, section?}."""
    out = [{"level": "warn", "text": w} for w in project.warnings()]
    if project.logs.is_dir():                    # 실패한 단계 (기록 마지막 줄)
        for f in sorted(project.logs.glob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True):
            sec, _, stage = f.stem.rpartition("_")
            if stage not in STAGE_KO:
                continue
            m = re.search(rf"{stage}: 실패\s*(.*)$", _last_line(f))
            if m:
                who = "전체" if sec == "project" else sec
                out.append({"level": "error", "section": sec, "text": f"{who}: {STAGE_KO[stage]} 실패 — {m.group(1).strip() or '기록을 보세요'}"})
    for s, sp in project.sections():
        if is_placeholder(s):
            continue
        v = Path(s.video)
        if not v.is_absolute():
            v = project.root / v
        if not v.is_file():
            out.append({"level": "error", "section": s.name, "text": f"{s.name}: 영상 파일을 찾을 수 없어요 ({s.video})"})
        pw = sp.colmap / "priors_warnings.json"
        if pw.is_file():
            try:
                for w in (schemas.read_json(pw).get("warnings") or [])[:5]:
                    out.append({"level": "warn", "section": s.name, "text": f"{s.name}: {w}"})
            except Exception:  # noqa: BLE001
                pass
        if sp.diagnose.is_file():
            try:
                d = schemas.read_json(sp.diagnose)
                reg, tot = d.get("registered"), d.get("total")
                if reg is not None and tot:
                    lvl = "warn" if reg / tot < 0.8 else "info"
                    out.append({"level": lvl, "section": s.name,
                                "text": f"{s.name}: 사진 {tot}장 중 {reg}장 위치를 찾음" + (" (적어요. 영상을 천천히 다시 찍으면 좋아요)" if lvl == "warn" else "")})
                n_tp = len(d.get("teleports") or [])
                if n_tp:
                    out.append({"level": "warn", "section": s.name, "text": f"{s.name}: 사진 위치가 갑자기 튄 곳 {n_tp}군데 (자동으로 뺐어요)"})
                for w in (d.get("warnings") or [])[:3]:
                    out.append({"level": "warn", "section": s.name, "text": f"{s.name}: {w}"})
            except Exception:  # noqa: BLE001
                pass
    out += fix_notices(project)
    return out


# ---------- 사람이 고칠 곳 (12-02): 접힌 구간 -> 체크포인트 더, 이음부 못 맞춤 -> 위치 손보기 ----------
RANGE = re.compile(r"#?(\d+)\s*~\s*#?(\d+)")


def _fps(sp) -> float | None:
    try:
        return float(schemas.read_json(sp.frames_done)["fps"]) or None
    except Exception:  # noqa: BLE001
        return None


def frame_time(sp, name: str | None = None, seq: int | None = None) -> float | None:
    """프레임 -> 영상 시간(초). 이름 f_<순번 5자리>_<원본 프레임 번호 6자리>.jpg (stages/extract.py), 시간 = 원본 번호 / fps.
    이름이 없으면 순번(#)으로 frames/ 에서 찾음."""
    fps = _fps(sp)
    if not fps:
        return None
    if not name and seq is not None and sp.frames.is_dir():
        hit = sorted(sp.frames.glob(f"f_{int(seq):05d}_*.jpg"))
        name = hit[0].name if hit else None
    if not name:
        return None
    a = Path(str(name)).stem.split("_")
    try:
        return round(int(a[2]) / fps, 2)
    except (IndexError, ValueError):
        return None


def _chosen_fold(rj: dict) -> tuple[dict | None, bool | None]:
    """register.json 에서 고른 2차 시도의 접힘 기록 (+ 접힘 판정). 최상위 fold 가 있으면 그것."""
    if isinstance(rj.get("fold"), dict):
        return rj["fold"], rj.get("folded", True)
    atts = [a for a in (rj.get("pass2_attempts") or []) if isinstance(a, dict) and "failed" not in a]
    att = next((a for a in atts if a.get("chosen")), atts[-1] if atts else None)
    if not att:
        return None, None
    return att.get("fold"), att.get("folded")


def _seg_fix(sp, sec: str, kind: str, rng: str, name0=None, name1=None, **extra) -> dict | None:
    m = RANGE.search(str(rng or ""))
    a, b = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    t0 = frame_time(sp, name0, a)
    t1 = frame_time(sp, name1, b)
    path_changed = bool(sp.path_json.exists() and (sp.colmap / "register.json").exists()
                        and sp.path_json.stat().st_mtime > (sp.colmap / "register.json").stat().st_mtime)
    return {"kind": kind, "section": sec, "range": f"#{a}~#{b}" if m else str(rng), "first": a, "last": b,
            "t0": t0, "t1": t1, "path_changed": path_changed, **extra}


def fix_items(project) -> list[dict]:
    """사람이 고칠 곳: 접힌 구간(register.json 고른 시도 fold.segments, 접힘 판정일 때),
    재방문 어긋남(diagnose.json revisit.blocks, warn 일 때, 뒤 묶음), 이음부를 못 맞춘 구간(layout.json seam.shift)."""
    out = []
    for s, sp in project.sections():
        rjf = sp.colmap / "register.json"
        if rjf.exists():
            try:
                fm, folded = _chosen_fold(schemas.read_json(rjf))
            except Exception:  # noqa: BLE001
                fm, folded = None, None
            if folded and fm:
                for g in (fm.get("segments") or [])[:3]:
                    it = _seg_fix(sp, s.name, "fold", g.get("range"), g.get("from"), g.get("to"),
                                  resid_m=g.get("resid_median_m"), images=g.get("images"))
                    if it:
                        out.append(it)
        if sp.diagnose.exists():
            try:
                rv = schemas.read_json(sp.diagnose).get("revisit") or {}
            except Exception:  # noqa: BLE001
                rv = {}
            if rv.get("warn"):
                for b in (rv.get("blocks") or [])[:2]:
                    it = _seg_fix(sp, s.name, "revisit", b.get("b"), other=b.get("a"), off_m=b.get("off_median_m"))
                    if it:
                        out.append(it)
    if project.layout_json.exists():
        try:
            lay = schemas.read_json(project.layout_json).get("sections") or {}
        except Exception:  # noqa: BLE001
            lay = {}
        t_lay = project.layout_json.stat().st_mtime
        for n, e in lay.items():
            sh = ((e or {}).get("seam") or {}).get("shift") or {}
            mo = project.root / "sections" / n / OFFSET_FILE
            if mo.exists() and mo.stat().st_mtime > t_lay:      # 손 위치를 저장함 -> 합치기를 다시 할 때까지 안 알림
                continue
            if sh and not sh.get("applied") and "2 cm" not in str(sh.get("reason", "")):
                out.append({"kind": "seam", "section": n, "reason": sh.get("reason")})
    return out


def fix_notices(project) -> list[dict]:
    out = []
    for f in fix_items(project):
        n = f["section"]
        if f["kind"] == "fold":
            t = f"{n}: 사진 {f['range']} 구간 위치가 이상해요 → 그 구간에 체크포인트 하나 더 찍어 주세요"
        elif f["kind"] == "revisit":
            t = f"{n}: 사진 {f['range']} 가 {f.get('other')} 와 같은 곳인데 어긋나요 → {f['range']} 구간에 체크포인트 하나 더 찍어 주세요"
        else:
            t = f"{n}: 합칠 때 앞 구간과 이음부를 자동으로 못 맞췄어요 → 어긋나 보이면 \"위치 손보기\"로 옮겨 주세요"
        out.append({"level": "warn", "section": n, "text": t, "fix": f})
    return out


# ---------- 손 위치 (sections/<구간>/manual_offset.json, merge 가 자동 맞춤 앞에 곱함) ----------
OFFSET_FILE = "manual_offset.json"
OFFSET_MAX_M = 50.0


def read_offset(sp) -> dict:
    f = sp.root / OFFSET_FILE
    d = schemas.read_json(f) if f.exists() else {}
    return {"dx": float(d.get("dx", 0.0)), "dy": float(d.get("dy", 0.0)), "yaw_deg": float(d.get("yaw_deg", 0.0)),
            "pivot": [float(v) for v in (d.get("pivot") or [0.0, 0.0])[:2]], "exists": f.exists()}


def write_offset(sp, data: dict) -> dict:
    """0.1 m · 1° 로 반올림해 씀. 잘못되면 WorkspaceError."""
    try:
        dx, dy, yaw = (float(data.get(k, 0.0)) for k in ("dx", "dy", "yaw_deg"))
        piv = [float(v) for v in (data.get("pivot") or [0.0, 0.0])]
    except (TypeError, ValueError, AttributeError):
        raise WorkspaceError("dx, dy, yaw_deg, pivot 는 숫자여야 함")
    if len(piv) != 2 or not all(np.isfinite([dx, dy, yaw, *piv])):
        raise WorkspaceError("pivot 은 [x, y], 값은 유한한 숫자")
    if abs(dx) > OFFSET_MAX_M or abs(dy) > OFFSET_MAX_M:
        raise WorkspaceError(f"이동은 {OFFSET_MAX_M:g} m 까지")
    yaw = ((yaw + 180.0) % 360.0) - 180.0
    out = {"version": schemas.VERSION, "dx": round(dx, 1) + 0.0, "dy": round(dy, 1) + 0.0, "yaw_deg": round(yaw) + 0.0,
           "pivot": [round(v, 3) for v in piv]}
    sp.root.mkdir(parents=True, exist_ok=True)
    schemas.write_json(sp.root / OFFSET_FILE, out)
    return out


# ---------- 결과 PLY ----------
def result_plys(project) -> list[dict]:
    """볼 수 있는 결과 PLY: 합친 것 먼저, 그다음 구간별 최신 학습 폴더의 가장 다듬은 것."""
    out = []
    if project.building_ply.is_file():
        out.append({"id": "building", "label": "완성본 (전체 합침)", "path": "merged/building.ply"})
    from . import post
    for s, sp in project.sections():
        runs = post.train_runs(sp)
        for run in reversed(runs):
            for f, lbl in (("finetune/splat_ft.ply", "다듬음"), ("splat_repaired.ply", "메움"), ("splat_clean.ply", "정리"),
                           ("splat_walls.ply", "벽 붙임"), ("splat.ply", "학습")):
                if (run / f).is_file():
                    out.append({"id": f"{s.name}:{run.name}:{f}", "label": f"{s.name} ({lbl})",
                                "path": (run / f).relative_to(project.root).as_posix()})
                    break
            else:
                continue
            break
    return out


def ply_points(project, path_rel: str, n: int = 150_000) -> bytes:
    """PLY -> 점 n개 (float32 x,y,z + uint8 r,g,b,pad) 이진. 경로는 result_plys 목록에 있는 것만."""
    allowed = {p["path"] for p in result_plys(project)}
    if path_rel not in allowed:
        raise WorkspaceError("결과 목록에 없는 파일")
    from ..stages.train import read_ply_fields
    f = project.root / path_rel
    names = ["x", "y", "z"]
    d = read_ply_fields(f, names)
    try:
        c = read_ply_fields(f, ["f_dc_0", "f_dc_1", "f_dc_2", "opacity"])
        rgb = np.clip(0.5 + 0.28209479 * np.stack([c["f_dc_0"], c["f_dc_1"], c["f_dc_2"]], 1), 0, 1)
        keep = 1 / (1 + np.exp(-c["opacity"])) > 0.3
    except ValueError:
        try:
            c = read_ply_fields(f, ["red", "green", "blue"])
            rgb = np.stack([c["red"], c["green"], c["blue"]], 1) / 255.0
        except ValueError:
            rgb = np.full((len(d["x"]), 3), 0.8)
        keep = np.ones(len(d["x"]), bool)
    xyz = np.stack([d[k] for k in names], 1)
    idx = np.flatnonzero(keep & np.isfinite(xyz).all(1))
    if len(idx) > n:
        idx = np.random.default_rng(0).choice(idx, n, replace=False)
    pts = xyz[idx].astype("<f4")
    col = np.zeros((len(idx), 4), np.uint8)
    col[:, :3] = (rgb[idx] * 255).astype(np.uint8)
    return len(idx).to_bytes(4, "little") + pts.tobytes() + col.tobytes()


def cameras_xy(sp, n: int = 400) -> list[list[float]]:
    """정합된 카메라 위치 (도면 x, y), 많으면 솎음. 모델이 없으면 []."""
    from .. import scope
    try:
        c = scope.camera_centers(sp)
    except Exception:  # noqa: BLE001
        return []
    if c is None or not len(c):
        return []
    step = max(1, len(c) // n)
    return [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in c[::step]]


# ---------- 만들기 전 확인 (12-01: 정합이 중단된 구간에서 만들기를 누르면 몇 시간짜리 정합이 말없이 다시 시작) ----------
# 단계별 대략 시간 (분, 최소~최대). RTX 5070 실제 영상 1100장 기준 (docs/RESULT_5070_CORRIDOR12.md): 추출 17분,
# 정합 2.5~6.6시간 (2차 정합 한 번 약 3시간 + 접힘 재시도), 학습 Brush 21~24분 / LichtFeld 46~52분.
STAGE_MINUTES = {"extract": (10, 30), "prior": (0, 1), "poses": (3, 15), "register": (120, 420), "diagnose": (1, 10), "walls": (1, 10),
                 "train": (20, 60), "snap": (1, 5), "cleanup": (1, 5), "repair": (1, 10), "fill": (2, 15),
                 "finetune": (5, 20), "merge": (1, 10), "report": (0, 2)}
LONG_STAGES = ("register", "train")
# register.mode external (빠른 정합): LingBot 5090 1,100장 3~5분 (poses) + 정합·진단 40분 (12-04 복도 1, experiments/lingbot/README.md 4절).
# 느린 GPU·재방문 보정이 길면 늘어남
REGISTER_MINUTES_EXTERNAL = (30, 90)


def stage_minutes(project, stage: str) -> tuple[float, float]:
    """단계 대략 시간 (분). register 는 정합 방식 따라."""
    if stage == "register" and project.cfg.register.mode == "external":
        return REGISTER_MINUTES_EXTERNAL
    return STAGE_MINUTES.get(stage, (1, 10))


def _fmt_minutes(lo: float, hi: float) -> str:
    def one(m):
        return f"{m / 60:.0f}시간" if m >= 90 else f"{m:.0f}분"
    if hi < 5:
        return "몇 분"
    return f"{one(lo)}~{one(hi)}" if one(lo) != one(hi) else one(hi)


def run_plan(project, section: str | None = None, until: str | None = None) -> dict:
    """만들기를 누르면 돌 단계 (stages.base.status 의 todo) 와 대략 시간. 기록(logs/<구간>_<단계>.log)이 있는데 안 끝난
    단계는 '처음부터 다시' 로 표시 (정합은 이어 하지 않음). 돌려줌 {sections: [{section, stages: [{stage, label, again,
    minutes}], minutes, text}], minutes, long, text}."""
    from ..stages.base import all_stages, status
    names = [s.name for s in all_stages()]
    if until and until not in names:
        raise KeyError(f"모르는 단계 {until}")
    upto = names[: names.index(until) + 1] if until else names
    by: dict[str, list] = {}
    for sec, stage, state in status(project):
        if state != "todo" or stage not in upto or (section and sec not in (section, "*")):
            continue
        if section and sec == "*":
            continue                              # 구간 하나만 돌리면 합치기·보고서는 안 돎 (run_all)
        log = project.logs / f"{'project' if sec == '*' else sec}_{stage}.log"
        again = log.is_file() and log.stat().st_size > 0
        lo, hi = stage_minutes(project, stage)
        by.setdefault(sec, []).append({"stage": stage, "label": STAGE_KO.get(stage, stage), "again": again,
                                       "minutes": [lo, hi]})
    out, tlo, thi, long_ = [], 0, 0, False
    for sec, rows in by.items():
        lo, hi = sum(r["minutes"][0] for r in rows), sum(r["minutes"][1] for r in rows)
        tlo, thi = tlo + lo, thi + hi
        parts = []
        for r in rows:
            if r["stage"] in LONG_STAGES or r["again"]:
                parts.append(f"{r['label']} {'처음부터 다시' if r['again'] else '처음부터'} "
                             f"({_fmt_minutes(*r['minutes'])})")
        short = [r["label"] for r in rows if not (r["stage"] in LONG_STAGES or r["again"])]
        if short:
            parts.append(", ".join(short) + " (몇 분씩)")
        long_ |= any(r["stage"] == "register" for r in rows)
        who = "전체" if sec == "*" else sec
        out.append({"section": sec, "stages": rows, "minutes": [lo, hi], "text": f"{who}: " + "; ".join(parts)})
    head = f"대략 {_fmt_minutes(tlo, thi)}" if out else "할 일 없음 (모두 끝남)"
    return {"sections": out, "minutes": [tlo, thi], "long": long_,
            "text": "\n".join([o["text"] for o in out] + [head])}
