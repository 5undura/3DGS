"""Required checkpoints at bends · fitting the automatic end checkpoint to the video length."""
from indoorgs import schemas
from indoorgs.pathing import fit_end_to_video, missing_bend_checkpoints, path_to_json, required_bends


def _path(stroke, anchors):
    return schemas.parse_path({"version": 1, "stroke": stroke, "anchors": anchors})


L_STROKE = [[0, 0], [5, 0.1], [10, 0], [10.1, 5], [10, 10]]          # 10 m, then a 90° left turn, then 10 m


def test_l_shape_has_one_bend():
    b = required_bends(_path(L_STROKE, [{"t": 0, "s": 0}, {"t": 20, "s": 20}]))
    assert len(b) == 1 and abs(b[0]["s"] - 10) < 0.2 and b[0]["angle"] > 80


def test_wiggle_and_gentle_turn_are_not_bends():
    wiggle = [[x * 0.5, 0.15 * (-1) ** x] for x in range(21)]         # hand shake ±0.15 m
    assert required_bends(_path(wiggle, [{"t": 0, "s": 0}, {"t": 10, "s": 5}])) == []
    gentle = [[0, 0], [10, 0], [20, 5]]                                  # about 27°
    assert required_bends(_path(gentle, [{"t": 0, "s": 0}, {"t": 10, "s": 5}])) == []


def test_u_turn_merges_into_one():
    u = [[0, 0], [10, 0], [10, 0.6], [0, 0.6]]                         # 0.6 m wide U-turn = two 90° turns
    b = required_bends(_path(u, [{"t": 0, "s": 0}, {"t": 30, "s": 20}]))
    assert len(b) == 1 and b[0]["angle"] >= 170


def test_missing_until_checkpoint_near_bend():
    a = [{"t": 0, "s": 0, "auto": True}, {"t": 20, "s": 20, "auto": True}]
    assert len(missing_bend_checkpoints(_path(L_STROKE, a))) == 1
    a.insert(1, {"t": 8.0, "point": [10.05, 0.6]})                      # 0.6 m from the bend
    assert missing_bend_checkpoints(_path(L_STROKE, a)) == []


def test_auto_end_snaps_to_video_and_roundtrips():
    p = _path(L_STROKE, [{"t": 0, "s": 0, "auto": True}, {"t": 39.75, "s": 20, "auto": True}])
    assert path_to_json(p)["anchors"][1]["auto"] is True
    q, notes = fit_end_to_video(p, 52.5)
    assert q.anchors[-1].t == 52.5 and notes
    manual = _path(L_STROKE, [{"t": 0, "s": 0}, {"t": 39.75, "s": 20}])
    assert fit_end_to_video(manual, 52.5)[0].anchors[-1].t == 39.75    # a user-placed end is kept
