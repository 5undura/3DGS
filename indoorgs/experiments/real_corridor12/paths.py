"""이 폴더 스크립트가 쓰는 경로. 다른 PC 에서는 환경 변수로 바꿈."""
import os
from pathlib import Path

# IndoorGS 프로젝트들이 있는 폴더
PROJECTS = Path(os.environ.get("INDOORGS_PROJECTS", Path.home() / "IndoorGS_projects"))
COLMAP = os.environ.get("COLMAP_EXE", r"C:\tools\colmap\COLMAP.bat")
LICHTFELD = os.environ.get("LICHTFELD_EXE", r"C:\tools\LichtFeld-Studio\build\LichtFeld-Studio.exe")

# 복도 1·2 보정에 쓴 프로젝트 이름
P_C1_FOLD = PROJECTS / "corridor_fold1_check"     # 복도 1: 접힘 판정 받은 첫 정합 (보정의 출발점)
P_C1_NEW = PROJECTS / "corridor_c1_refine"        # 복도 1: 자세 보정 후 재학습
P_C2 = PROJECTS / "corridor_test"                 # 복도 2 (복도 1 의 원래 DB 도 여기)
P_MERGE = PROJECTS / "corridor_merge2"            # 합치기
