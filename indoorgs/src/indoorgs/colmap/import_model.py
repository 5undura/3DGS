"""예전 정합 가져오기 (12-05, project.yaml sections[].import_model). 다시 정합하지 않고 이미 있는 COLMAP 모델을 구간 data/ 로.

예: 4차 방 3~6 은 예전 COLMAP 파이프라인으로 잘 정합됨 (F:/Sample/4차/2_정합데이터/<N>b/data = images + sparse/0, 왜곡 보정된 PINHOLE).
배치는 merged/layout.json (tools/layout_v4.json + section_keys, merge 가 읽음).

source 찾기 (상대 경로는 프로젝트 기준, {section} = 구간 이름):
  <폴더>/images + <폴더>/sparse/0 (또는 sparse, 폴더 바로 아래 모델)  = 학습 입력 폴더 (권장)
  모델 폴더만 주면 사진은 <모델>/images, <모델>/../images, <모델>/../../images 순으로 찾음
가져오기:
  카메라가 모두 PINHOLE·SIMPLE_PINHOLE (왜곡 보정됨) -> 모델 파일을 data/sparse/0 으로 복사(txt 면 bin 으로 씀),
  사진은 모델에 있는 것만 data/images 로 하드 링크 (안 되면 복사). 원본은 읽기만.
  왜곡 카메라(OPENCV 등) -> COLMAP image_undistorter (register 와 같은 옵션) 로 data/ 를 만듦 (tools.colmap 필요).
  사진이 없는 모델 사진은 모델에서 빼고 기록 (90% 미만만 있으면 실패).

공개 API
  resolve_source(spec, project_root, section) -> (model_dir, image_dir)     ImportError_
  import_model(spec, project_root, section, data_dir, exe=None, log)  -> 기록 dict (register.json "import")
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from . import model as cmodel, runner

UNDISTORTED = {"SIMPLE_PINHOLE", "PINHOLE"}
MIN_FRAC = 0.9


class ImportError_(RuntimeError):
    pass


def resolve_source(spec: str, project_root: Path, section: str) -> tuple[Path, Path]:
    src = Path(str(spec).replace("{section}", section))
    if not src.is_absolute():
        src = Path(project_root) / src
    if not src.exists():
        raise ImportError_(f"import_model 폴더 없음: {src}")
    try:
        mdir, _ = cmodel.find_model(src)
    except FileNotFoundError as e:
        raise ImportError_(f"{src} 에 COLMAP 모델(images.bin/txt) 없음 (sparse/0 까지 찾음)") from e
    for cand in (src / "images", mdir / "images", mdir.parent / "images", mdir.parent.parent / "images",
                 mdir.parent.parent.parent / "images"):
        if cand.is_dir():
            return mdir, cand
    raise ImportError_(f"{src} 근처에 images 폴더 없음 (images 와 sparse/0 이 같이 든 폴더를 줄 것)")


def _link(src: Path, dst: Path, hardlink: bool = False) -> str:
    """기본은 복사 (원본 데이터는 읽기 전용, CLAUDE.md: 하드 링크는 같은 파일이라 제자리 수정이 원본까지 바꿈).
    hardlink=True (register.import_hardlink) 면 하드 링크 먼저, 안 되면 복사."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not hardlink:
        shutil.copy2(src, dst)
        return "copied"
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def import_model(spec: str, project_root: Path, section: str, data_dir: Path, exe: str | None = None,
                 log=lambda m: None, tool_log: Path | None = None, hardlink: bool = False) -> dict:
    """data_dir (구간 data/) 를 만듦. 이미 있으면 ImportError_ (register 가 끊긴 것은 먼저 옆으로 치움)."""
    t0 = time.time()
    mdir, idir = resolve_source(spec, project_root, section)
    data_dir = Path(data_dir)
    if data_dir.exists():
        raise ImportError_(f"{data_dir} 가 이미 있음")
    m = cmodel.read_model(mdir)
    if not m.images:
        raise ImportError_(f"{mdir}: 사진 0장")
    names = [im.name for im in m.images.values()]
    missing = {n for n in names if not (idir / n).is_file()}
    have = len(names) - len(missing)
    if have < MIN_FRAC * len(names):
        ex = sorted(missing)[0]
        raise ImportError_(f"모델 사진 {len(names)}장 중 {have}장만 {idir} 에 있음 (예: {ex} 없음)")
    kinds = sorted({cmodel.CAM_NAMES.get(c.model, str(c.model)) for c in m.cameras.values()})
    rec = {"source": str(spec), "model_dir": str(mdir), "image_dir": str(idir), "images": len(names),
           "missing": len(missing), "missing_examples": sorted(missing)[:5], "points": m.num_points,
           "camera_models": kinds, "cameras": len(m.cameras)}
    if missing:
        m, _ = cmodel.remove_images(m, missing)
        log(f"경고: 사진이 없는 {len(missing)}장은 모델에서 뺌 (예: {sorted(missing)[0]})")
    if set(kinds) <= UNDISTORTED:
        out = data_dir / "sparse" / "0"
        if missing or not mdir.joinpath("images.bin").is_file():
            cmodel.write_model(m, out)
        else:
            out.mkdir(parents=True)
            for f in ("cameras.bin", "images.bin", "points3D.bin", "frames.bin", "rigs.bin"):
                if (mdir / f).is_file():
                    shutil.copy2(mdir / f, out / f)
        cnt = {"linked": 0, "copied": 0}
        for im in m.images.values():
            cnt[_link(idir / im.name, data_dir / "images" / im.name, hardlink)] += 1
        rec.update(undistorted=False, **cnt)
        log(f"가져옴: {len(m.images)}장 (하드 링크 {cnt['linked']}, 복사 {cnt['copied']}), 점 {m.num_points:,}개, "
            f"카메라 {kinds} <- {mdir}")
    else:
        if not exe or not Path(exe).exists():
            raise ImportError_(f"카메라가 왜곡 모델 {kinds} 라 왜곡 보정(COLMAP image_undistorter)이 필요한데 COLMAP 없음 "
                               "(project.yaml tools.colmap). 또는 이미 보정된 data 폴더(images + sparse/0)를 줄 것")
        src_model = mdir
        if missing:
            src_model = data_dir.parent / "colmap" / "import_model"
            if src_model.exists():
                runner.move_aside(src_model, "prev")
            cmodel.write_model(m, src_model)
        r = runner.run([exe, "image_undistorter", "--image_path", idir, "--input_path", src_model,
                        "--output_path", data_dir, "--output_type", "COLMAP"], log_file=tool_log)
        dsp = data_dir / "sparse"
        if not r.ok or not any((dsp / f"images.{e}").exists() for e in ("bin", "txt")):
            old = runner.move_aside(data_dir)
            raise ImportError_(f"image_undistorter 실패 (코드 {r.code}, 중간 결과 {old.name if old else '-'})")
        tmp = data_dir / "sparse_0_tmp"
        tmp.mkdir()
        for f in [f for f in dsp.iterdir() if f.is_file()]:
            shutil.move(str(f), str(tmp / f.name))
        tmp.rename(dsp / "0")
        rec.update(undistorted=True)
        log(f"가져옴 (왜곡 보정): {len(m.images)}장, 카메라 {kinds} <- {mdir}")
    rec["registered"] = len(m.images)
    # build_joint 묶음 (colmap/joint.py) 은 이미 도면(건물) 좌표 -> register.json aligned (walls·fill·merge 가 도면 기준)
    for j in (Path(spec_dir) / "joint.json" for spec_dir in {idir.parent, mdir.parent.parent}):
        if j.is_file():
            try:
                import json
                rec["plan_coords"] = bool(json.loads(j.read_text(encoding="utf-8")).get("plan_coords"))
            except (OSError, ValueError):
                pass
            break
    rec["seconds"] = round(time.time() - t0, 2)
    return rec
