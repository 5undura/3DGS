"""manual_offset.json "scale" (12-09): uniform scale about (pivot, floor z=0), then yaw, then shift."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from indoorgs.stages import merge


def _mm(tmp_path, d):
    (tmp_path / merge.MANUAL_OFFSET).write_text(json.dumps(d), encoding="utf-8")
    return merge.manual_matrix(SimpleNamespace(root=tmp_path))


def test_scale_keeps_pivot_and_floor(tmp_path):
    M, rec = _mm(tmp_path, {"dx": 0.5, "dy": -0.2, "yaw_deg": 90.0, "pivot": [2.0, 3.0], "scale": 1.1})
    assert rec["scale"] == 1.1
    p = M @ np.array([2.0, 3.0, 0.0, 1.0])          # pivot on the floor: only the shift
    assert np.allclose(p[:3], [2.5, 2.8, 0.0])
    q = M @ np.array([3.0, 3.0, 1.0, 1.0])          # 1 m east of pivot -> 1.1 m north (yaw 90), z 1.1
    assert np.allclose(q[:3], [2.5, 3.0 + 1.1 - 0.2, 1.1])


def test_scale_only_is_not_identity(tmp_path):
    M, _ = _mm(tmp_path, {"scale": 0.9, "pivot": [1.0, 1.0]})
    assert M is not None and np.isclose(np.cbrt(np.linalg.det(M[:3, :3])), 0.9)


def test_scale_out_of_range(tmp_path):
    with pytest.raises(ValueError):
        _mm(tmp_path, {"scale": 3.0})
