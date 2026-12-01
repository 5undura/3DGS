"""merge.far_crop: 촬영한 곳 바깥 멀리 뜬 스플랫 빼기 (12-01 실제 복도 1·2)."""
import numpy as np

from indoorgs import schemas
from indoorgs.stages.merge import far_mask


def _plan():
    r1 = schemas.Room(id="c1", name="c1", floor=[(0, 0), (20, 0), (20, 2.5), (0, 2.5)], floor_z=0.0, ceiling_z=2.8)
    r2 = schemas.Room(id="r1", name="r1", floor=[(5, 2.5), (10, 2.5), (10, 8), (5, 8)], floor_z=0.0, ceiling_z=2.8)
    return schemas.Plan(rooms=[r1, r2], doors=[])


def test_far_mask_plan_keeps_walls_drops_far():
    P = np.array([[10, 1, 1.4],     # 복도 안
                  [10, 2.9, 1.0],   # 벽 0.4 m 밖 (벽 색 만드는 것) -> 남김
                  [3, 6, 1.0],      # 복도 옆 방 아닌 곳 3.5 m 밖 -> 뺌
                  [10, 30, 1.0],    # 저 멀리 -> 뺌
                  [7, 5, 4.0],      # 천장 위 1.2 m -> 뺌
                  [7, 5, -0.3]])    # 바닥 아래 0.3 m -> 남김 (z_pad 0.5)
    keep, how = far_mask(P, _plan(), margin=1.0, z_pad=0.5)
    assert keep.tolist() == [True, True, False, False, False, True]
    assert "도면" in how


def test_far_mask_cameras_without_plan():
    cams = np.array([[0, 0, 1.4], [5, 0, 1.4]])
    P = np.array([[2, 3, 1.0], [2, 20, 1.0], [2, 0, 9.0]])
    keep, how = far_mask(P, None, cams, cam_m=8.0, cam_z=3.0)
    assert keep.tolist() == [True, False, False]
    keep2, why = far_mask(P, None, None)
    assert keep2 is None
