"""두 프로젝트에 나뉜 복도 1·2 를 파이프라인의 merge 로직으로 합침 (구간별 도면 벽 변환과 크기를 구함).
원본 두 프로젝트는 읽기만. 두 구간 모두 fill 까지 끝나 있어야 함.

  python 3_merge_two_projects.py

결과 (--out, 기본 corridor_merge2):
  merged/building.ply, merged/layout.json      구간별 4x4 변환은 layout.json 에
  upload/corridor1.ply, upload/corridor2.ply   배치·방 밖 자르기를 적용한 것. **3D 에서 벽이 상해 최종에는 안 씀**
                                               (4 에서 벽 맞춤의 기준으로만 씀)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

import paths
from indoorgs import plyio
from indoorgs.project import Project, SectionPaths
from indoorgs.stages import merge
from indoorgs.stages.base import StageContext

SRC = {"corridor1": paths.P_C1_NEW, "corridor2": paths.P_C2}


class Joined(Project):
    def section(self, name):
        return SectionPaths(SRC[name] / "sections" / name)


def main(new: Path):
    if new.exists():
        raise SystemExit(f"{new} 가 이미 있음")
    cfg = yaml.safe_load((SRC["corridor2"] / "project.yaml").read_text(encoding="utf-8"))
    new.mkdir()
    (new / "project.yaml").write_text(
        "# 복도 1(corridor_c1_refine) + 복도 2(corridor_test) 합치기 전용. 구간 폴더는 원래 프로젝트 것을 읽기만 함.\n"
        "# indoorgs run 이나 GUI 만들기를 이 폴더에서 돌리지 말 것 (구간 단계가 처음부터 시작됨).\n"
        + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    shutil.copytree(SRC["corridor2"] / "floorplan", new / "floorplan")

    pr = Joined(new)
    res = merge.Merge().run(StageContext(pr, None, None, print))
    print(res)
    if not pr.layout_json.exists():
        raise SystemExit("merge 실패")
    layout = json.loads(pr.layout_json.read_text(encoding="utf-8"))
    up = new / "upload"
    up.mkdir()
    data = plyio.read(pr.building_ply)
    start = 0
    for name, s in layout["sections"].items():
        n = s["count"]
        plyio.write(up / f"{name}.ply", plyio.GaussianPly(data.data[start:start + n], list(data.comments)))
        start += n
    assert start == data.n
    for name, s in layout["sections"].items():
        print(name, s["source"], s["count"])
        print(np.round(np.array(s["matrix_4x4"]), 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.P_MERGE)
    main(ap.parse_args().out)
