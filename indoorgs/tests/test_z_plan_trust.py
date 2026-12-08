from indoorgs.space import plan_scale


def test_only_dxf_is_exact():
    assert plan_scale.plan_trust({"kind": "dxf", "scale_m": 0.001}) == "exact"
    for src in ({"kind": "image", "px_per_m": 29.3}, {"kind": "boxes"}, {"kind": "svg", "px_per_m": 10}, None, {}):
        assert plan_scale.plan_trust(src) == "weak"
    assert plan_scale.SEARCH_WEAK > plan_scale.SEARCH_EXACT
