"""보정한 자세로 학습할 수 있게 새 프로젝트(corridor_c1_refine)를 채움. 학습에 쓰는 사진은 보정 전과 같음(942장).
원본 프로젝트는 읽기만. 1_refine_poses.py finalize 뒤에 한 번 실행.

  python 2_setup_retrain.py
  indoorgs run <corridor_c1_refine> --section corridor1 --until fill     (walls -> train -> cleanup -> fill)
"""
import json
import shutil
import _winapi

import paths
from indoorgs.colmap import model as cm
from indoorgs.colmap import runner

SRC, DST = paths.P_C1_FOLD, paths.P_C1_NEW
S, D = SRC / "sections" / "corridor1", DST / "sections" / "corridor1"
FINAL = D / "colmap" / "refine" / "final"


def main():
    if (DST / "project.yaml").exists():
        raise SystemExit("이미 채웠음 -> 멈춤")
    text = (SRC / "project.yaml").read_text(encoding="utf-8")
    (DST / "project.yaml").write_text(
        "# corridor_fold1_check 의 복도 1 자세를 보정한 사본. 학습기 설정은 같음. register/diagnose 를 다시 돌리지 말 것.\n"
        + "\n".join(l for l in text.splitlines() if not l.startswith("#")) + "\n", encoding="utf-8")
    shutil.copytree(SRC / "floorplan", DST / "floorplan")
    shutil.copy2(S / "path.json", D / "path.json")
    shutil.copytree(S / "frames", D / "frames")
    for n in ("priors.json", "priors_warnings.json", "verify.done"):
        shutil.copy2(S / "colmap" / n, D / "colmap" / n)
    info = json.loads((S / "colmap" / "register.json").read_text(encoding="utf-8"))
    info["model"] = "refine/final"
    info["note"] = "fold1 자세를 다시 고른 짝으로 point_triangulator + bundle_adjuster 6번 보정, 원래 좌표에 맞춤"
    (D / "colmap" / "register.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (DST / "logs").mkdir()

    data = D / "data"
    r = runner.run([paths.COLMAP, "image_undistorter", "--image_path", D / "frames", "--input_path", FINAL,
                    "--output_path", data, "--output_type", "COLMAP"], log_file=DST / "logs" / "undistort.log")
    dsp = data / "sparse"
    if not r.ok or not (dsp / "images.bin").exists():
        raise SystemExit(f"undistort 실패 {r.code}")
    (dsp / "0").mkdir()
    for f in [f for f in dsp.iterdir() if f.is_file()]:
        shutil.move(str(f), str(dsp / "0" / f.name))

    # 보정 전 data_clean 과 같은 사진만 (비교가 되게), 진단은 다시 하지 않음
    full = cm.read_model(dsp / "0")
    keep = {i.name for i in cm.read_model(S / "data_clean" / "sparse" / "0").images.values()}
    clean, n = cm.remove_images(full, {i.name for i in full.images.values()} - keep)
    (D / "data_clean" / "sparse").mkdir(parents=True)
    cm.write_model(clean, D / "data_clean" / "sparse" / "0")
    _winapi.CreateJunction(str(data / "images"), str(D / "data_clean" / "images"))
    diag = json.loads((S / "diagnose.json").read_text(encoding="utf-8"))
    diag["note"] = "보정 전 진단 결과를 그대로 씀 (같은 사진을 학습에 쓰려고). 보정한 모델로 다시 진단하지 않음"
    (D / "diagnose.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    assert {i.name for i in clean.images.values()} == keep
    print(f"data {len(full.images)}장, data_clean {len(clean.images)}장 (뺌 {n}), 점 {len(clean.points)}")


if __name__ == "__main__":
    main()
