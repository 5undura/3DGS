"""재방문 보정 시작 허용 오차 자동 (실습실 5090 복도 2: 411 px 묶음이 80 px 시작으로는 안 묶임)."""
from indoorgs import config
from indoorgs.stages.register import _refine_settings, refine_schedule_for

BASE = [80.0, 40.0, 20.0, 10.0, 4.0]


def test_small_misalignment_keeps_schedule():
    assert refine_schedule_for(BASE, None) == BASE
    assert refine_schedule_for(BASE, 21.8) == BASE          # 복도 1 최대 묶음
    assert refine_schedule_for(BASE, 60.0) == BASE          # 60 x 1.25 = 75 < 80


def test_large_misalignment_prepends_halving_steps():
    s = refine_schedule_for(BASE, 411.2)                     # 복도 2 #650~699 <-> #750~799
    assert s[-5:] == BASE and s[0] == 514 and s[:3] == [514, 257, 128]
    assert all(a > b for a, b in zip(s, s[1:]))
    assert refine_schedule_for(BASE, 97.4) == [122] + BASE   # 복도 2 #50~99 묶음


def test_cap_and_off():
    assert refine_schedule_for(BASE, 5000.0, start_max=640.0)[0] == 640
    assert refine_schedule_for(BASE, 411.2, auto=False) == BASE


def test_defaults_parse_and_settings_change():
    cfg = config.parse({"sections": [{"name": "a", "video": "a.mp4"}]})
    assert cfg.register.refine_auto_start is True
    st = _refine_settings(cfg.register)
    assert st["auto_start"] is True and st["start_max_px"] == 640.0
    off = config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "register": {"refine_auto_start": False}})
    assert _refine_settings(off.register) != st                # 바꾸면 보정만 다시
