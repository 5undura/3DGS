"""Review 12-20 of building assembly (merge / link): synthetic, no COLMAP.

- layout.json read back: only hand placements ("source": "manual") and user/older entries; auto_*, room_hint,
  floorplan*, single recomputed; a manual edit of matrix_4x4 wins over input_matrix_4x4
- model_identity per entry: a re-registered section's old matrix is not reused silently
- an edited layout.json makes merge not done; a failed merge puts the previous building.ply back
- auto placement next to hand-placed sections (new section, other auto_beside section keeps its source)
- hand-placed sections are not moved by seam image alignment or link
- link contacts: long shared stretches give several contacts on real cameras; other floors are no contact
- link start.json holds model identities; a section without contacts is a note, not a qa link failure
"""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from indoorgs import config, plyio, schemas
from indoorgs.colmap import model as cm, seam_register as sr, sfm_link
from indoorgs.project import Project
from indoorgs.stages import merge as mg
from indoorgs.stages.base import StageContext

I4 = np.eye(4).tolist()


def _write(tmp_path, d):
    f = tmp_path / "layout.json"
    f.write_text(json.dumps(d), encoding="utf-8")
    return f


def _project(tmp_path, names=("a", "b")):
    import test_p_merge_seams as tp
    root = tmp_path / "p"
    root.mkdir(parents=True, exist_ok=True)
    (root / "project.yaml").write_text("tools: {colmap: colmap}\nsections:\n" + "".join(
        f"  - {{name: {n}, video: {n}.mp4}}\n" for n in names), encoding="utf-8")
    pr = Project(root)
    rng = np.random.default_rng(5)
    for k, n in enumerate(names):
        sp = pr.section(n)
        schemas.write_json(sp.colmap / "register.json", {"version": 1, "mapper": "mapper"})
        C, F = tp.track("A" if k == 0 else "B")
        tp.write_cams(sp.data_clean / "sparse" / "0", C + [0.0, 3.0 * k, 0.0], F)
        plyio.write(sp.train_run("brush", "default") / "splat.ply",
                    tp.splats(tp.scene(rng, **(dict(ymax=6) if k == 0 else dict(xmin=14)))))
    return Project(root)


def _no_overlap(monkeypatch):
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "no overlap"}))


def _merge(pr, logs=None):
    return mg.Merge().run(StageContext(Project(pr.root), None, None, (logs if logs is not None else []).append))


# ---------------------------------------------------------------- read_layout
@pytest.mark.parametrize("src", ["single", "floorplan", "floorplan+walls+seam", "auto_frame", "auto_beside",
                                 "auto_images+seamimg", "room_hint"])
def test_merge_made_entries_are_recomputed(tmp_path, src):
    out, _ = mg.read_layout(_write(tmp_path, {"version": 1, "sections": {
        "a": {"matrix_4x4": I4, "source": src}, "b": {"matrix_4x4": I4, "source": "manual"}}}), ["a", "b"])
    assert list(out) == ["b"]


@pytest.mark.parametrize("src,kind,pinned", [("manual", "manual", True), ("manual+manual", "manual", True),
                                             ("layout.json+seamimg", "layout", False), (None, "layout", False)])
def test_hand_and_older_entries_are_read(tmp_path, src, kind, pinned):
    e = {"matrix_4x4": I4}
    if src:
        e["source"] = src
    info = {}
    out, _ = mg.read_layout(_write(tmp_path, {"version": 1, "sections": {"a": e}}), ["a"], info)
    assert list(out) == ["a"] and info["a"]["kind"] == kind and info["a"]["pinned"] is pinned


def test_manual_pin_false_is_not_pinned(tmp_path):
    info = {}
    mg.read_layout(_write(tmp_path, {"version": 1, "sections": {"a": {"matrix_4x4": I4, "source": "manual",
                                                                      "pin": False}}}), ["a"], info)
    assert info["a"]["pinned"] is False


def _written(e):
    e = dict(e)
    e["written_sha1"] = {"entry": mg.entry_sha1(e), "matrix": mg._mat_sha1(e["matrix_4x4"])}
    return e


def test_edited_matrix_wins_over_input(tmp_path):
    M = np.eye(4); M[0, 3] = 5.0
    e = _written({"matrix_4x4": M.tolist(), "input_matrix_4x4": I4, "source": "manual"})
    out, _ = mg.read_layout(_write(tmp_path, {"version": 1, "sections": {"a": e}}), ["a"])
    assert out["a"][0, 3] == 0.0                      # untouched: start placement = input_matrix_4x4
    e["matrix_4x4"][0][3] = 7.0                        # the user moves it
    out, notes = mg.read_layout(_write(tmp_path, {"version": 1, "sections": {"a": e}}), ["a"])
    assert out["a"][0, 3] == 7.0 and any("matrix_4x4 edited" in n for n in notes)
    e2 = _written({"matrix_4x4": [[1, 0, 0, 2.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "source": "manual"})
    e2["matrix_4x4"] = [[1.0, 0.0, -0.0, 2.0000000001], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]   # reformatted only
    assert mg.edited_entries({"sections": {"a": e2}}) == []


def test_model_identity_change(tmp_path):
    old, new = {"n_images": 3, "images_bin_sha1": "x"}, {"n_images": 4, "images_bin_sha1": "y"}
    lay = _written({"matrix_4x4": I4, "source": "layout.json", "model_identity": old})
    man = _written({"matrix_4x4": I4, "source": "manual", "model_identity": old})
    out, notes = mg.read_layout(_write(tmp_path, {"version": 1, "sections": {"a": lay}}), ["a"], identity={"a": new})
    assert out == {} and any("placed again automatically" in n for n in notes)
    with pytest.raises(ValueError, match="set \"source\" back to \"manual\""):
        mg.read_layout(_write(tmp_path, {"version": 1, "sections": {"a": man}}), ["a"], identity={"a": new})
    out, _ = mg.read_layout(_write(tmp_path, {"version": 1, "sections": {"a": man}}), ["a"], identity={"a": old})
    assert list(out) == ["a"]                         # same model: fine
    for confirm in ("source", "identity"):
        e = dict(man)
        if confirm == "source":
            e["source"] = "manual+checked"
        else:
            del e["model_identity"]
        out, _ = mg.read_layout(_write(tmp_path, {"version": 1, "sections": {"a": e}}), ["a"], identity={"a": new})
        assert list(out) == ["a"]


# ---------------------------------------------------------------- merge runs
def test_manual_section_keeps_auto_ones_recomputed_and_places_new(tmp_path, monkeypatch):
    _no_overlap(monkeypatch)
    pr = _project(tmp_path, ("a", "b", "c"))
    assert _merge(pr).ok
    d = schemas.read_json(pr.layout_json)
    first = {n: np.array(e["matrix_4x4"]) for n, e in d["sections"].items()}
    assert [d["sections"][n]["source"] for n in "abc"] == ["auto_frame", "auto_beside", "auto_beside"]
    assert all(e.get("model_identity") and e.get("written_sha1") for e in d["sections"].values())
    ctx = StageContext(Project(pr.root), None, None, lambda m: None)
    assert mg.Merge().is_done(ctx)
    d["sections"]["b"]["source"] = "manual"
    d["sections"]["b"]["matrix_4x4"][1][3] += 4.0
    schemas.write_json(pr.layout_json, d)
    assert not mg.Merge().is_done(ctx)                # review 12-20 #7: an edited layout.json reruns merge
    assert "edited by hand (b)" in mg.Merge._inputs_changed(ctx, pr.building_ply.stat().st_mtime)
    res = _merge(pr)
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)["sections"]
    assert lay["a"]["source"] == "auto_frame" and np.allclose(lay["a"]["matrix_4x4"], first["a"])
    assert lay["b"]["source"] == "manual" and lay["b"]["pinned"] is True
    assert np.allclose(np.array(lay["b"]["matrix_4x4"])[1, 3], first["b"][1, 3] + 4.0)
    assert lay["b"]["seam_image_align"]["reason"].startswith("placed by hand")
    assert lay["c"]["source"] == "auto_beside"         # #6: the other beside section keeps its source (qa gate)
    from indoorgs.stages import qa
    r = {"gates": {}, "warnings": []}
    qa._placement(Project(pr.root), r)
    assert r["gates"]["placement"] is False and r["warnings"][0].startswith("c:")
    # a merge that reads its own result changes nothing
    assert _merge(pr).ok
    lay2 = schemas.read_json(pr.layout_json)["sections"]
    for n in "abc":
        assert np.allclose(lay2[n]["matrix_4x4"], lay[n]["matrix_4x4"]) and lay2[n]["source"] == lay[n]["source"]


def test_new_section_after_manual_edit_is_placed(tmp_path, monkeypatch):
    """#3: adding a section after one was set to manual failed with "need plan registration"."""
    _no_overlap(monkeypatch)
    pr = _project(tmp_path, ("a", "b"))
    assert _merge(pr).ok
    d = schemas.read_json(pr.layout_json)
    d["sections"]["b"]["source"] = "manual"
    schemas.write_json(pr.layout_json, d)
    pr3 = _project(tmp_path, ("a", "b", "c"))
    res = _merge(pr3)
    assert res.ok, res.message
    lay = schemas.read_json(pr3.layout_json)["sections"]
    assert lay["b"]["source"] == "manual" and lay["c"]["source"] == "auto_beside"
    xb = np.array(lay["b"]["matrix_4x4"])[0, 3]
    assert np.array(lay["c"]["matrix_4x4"])[0, 3] > xb          # beside the hand-placed one too, not on it


def test_auto_place_attaches_to_a_hand_placed_section(tmp_path, monkeypatch):
    pr = _project(tmp_path, ("a", "b"))
    S_true = np.eye(4); S_true[:3, 3] = [1.0, 2.0, 0.0]
    calls = []

    def fake(exe, a, b, MA, MB, work, opts, log, ea=(), ma=(), doors=None, b_scale_guess=False):
        calls.append((a.name, b.name, opts.select))
        return (S_true, {"ref": a.name, "applied": True, "registered_b": 20, "inliers": 18, "resid_cm": {"rms": 1.0}}) \
            if opts.select == "ends" else (None, {"applied": False, "reason": "x"})
    monkeypatch.setattr(sr, "align_pair", fake)
    M = np.eye(4); M[:3, 3] = [30.0, 0, 0]
    pr.merged.mkdir(parents=True, exist_ok=True)
    schemas.write_json(pr.layout_json, {"version": 1, "sections": {"a": {"matrix_4x4": M.tolist(), "source": "manual"}}})
    res = _merge(pr)
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)["sections"]
    assert ("a", "b", "ends") in calls and lay["b"]["source"].startswith("auto_images")
    assert np.allclose(lay["b"]["matrix_4x4"], M @ S_true) and np.allclose(lay["a"]["matrix_4x4"], M)


def test_failed_merge_restores_previous_building(tmp_path, monkeypatch):
    _no_overlap(monkeypatch)
    pr = _project(tmp_path, ("a", "b"))
    assert _merge(pr).ok
    before = pr.building_ply.read_bytes()
    d = schemas.read_json(pr.layout_json)
    d["sections"]["b"]["source"] = "manual"
    d["sections"]["b"]["model_identity"] = {"n_images": 1, "images_bin_sha1": "old"}
    d["sections"]["b"]["written_sha1"]["entry"] = mg.entry_sha1(d["sections"]["b"])   # as if merge wrote it
    schemas.write_json(pr.layout_json, d)
    res = _merge(pr)
    assert not res.ok and "registration model changed" in res.message
    assert pr.building_ply.read_bytes() == before
    assert not list(pr.merged.glob("building_prev_*"))


def test_unplaced_message_says_cause_and_fix():
    m = mg.unplaced_reason(["b"], False, False, [])
    assert "merge.auto_place: false" in m and "\"source\": \"manual\"" in m
    assert "sparse/0 missing" in mg.unplaced_reason(["b"], False, True, ["b"])
    assert "Which room is this video" in mg.unplaced_reason(["b"], True, True, [])


def test_close_cameras_needs_same_floor():
    A = np.c_[np.linspace(0, 5, 20), np.zeros(20), np.full(20, 1.4)]
    assert mg.close_cameras(A, A + [0.5, 0, 0], 3.0) == 20
    assert mg.close_cameras(A, A + [0.5, 0, 3.2], 3.0) == 0
    assert mg.close_cameras(A, A + [0.5, 0, 1.0], 3.0) == 20


# ---------------------------------------------------------------- link contacts
def _old_camera_contacts(cams, contact_m):
    """The camera-contact part of find_contacts before review 12-20 (2D, one contact per group at its mean)."""
    out, names = [], list(cams)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = cams[a][:, :2], cams[b][:, :2]
            dd = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1)
            near = A[dd <= contact_m]
            got = []
            for G in sfm_link._clusters(near, 2 * contact_m):
                c = G.mean(0)
                if any(np.hypot(*(np.array(g["xy"]) - c)) <= 2 * contact_m for g in got):
                    continue
                got.append({"a": a, "b": b, "xy": [round(float(c[0]), 3), round(float(c[1]), 3)], "kind": "cameras",
                            "n": int(len(G))})
            out += got
    return out


def test_small_contact_groups_unchanged():
    rng = np.random.default_rng(2)
    for _ in range(20):
        cams = {}
        for k, n in enumerate("abc"):
            c0 = rng.uniform(-6, 6, 2)
            P = c0 + rng.normal(0, 0.8, (30, 2))
            cams[n] = np.c_[P, np.full(len(P), 1.4)]
        new = [{k: v for k, v in c.items() if k != "z"} for c in sfm_link.find_contacts(cams, 2.5)]
        old = _old_camera_contacts(cams, 2.5)
        if all(float(np.ptp(cams[c["a"]][:, :2], 0).max()) <= 5 for c in old):
            assert new == old


def test_long_shared_stretch_gives_contacts_on_cameras():
    s = np.linspace(0, 20, 400)
    L = np.r_[np.c_[s, 0 * s, 0 * s + 1.4], np.c_[0 * s, s, 0 * s + 1.4]]
    C = sfm_link.find_contacts({"a": L, "b": L + [0.1, 0.1, 0]}, 2.5)
    assert len(C) >= 4
    for c in C:
        d = np.hypot(L[:, 0] - c["xy"][0], L[:, 1] - c["xy"][1])
        assert d.min() < 0.2 and (d <= 2.5).sum() > 10, c       # images for cross pairs near every contact
        assert c["z"] == pytest.approx(1.4)


def test_other_floor_is_not_a_contact():
    t = np.linspace(0, 10, 200)
    f1, f2 = np.c_[t, 0 * t, 0 * t + 1.4], np.c_[t, 0 * t, 0 * t + 4.4]
    st = np.c_[10 + 2 * t / 10, 0 * t, 1.4 + 3 * t / 10]
    C = sfm_link.find_contacts({"f1": f1, "f2": f2, "stairs": st}, 2.5)
    assert {(c["a"], c["b"]) for c in C} == {("f1", "stairs"), ("f2", "stairs")}
    P = {f"i{k}": (np.eye(3), c) for k, c in enumerate(np.r_[f1[::10][:5], f2[::10][:5]])}
    assert len(sfm_link.near_images(P, (0.1, 0.0), 2.5, 50, z=1.4)) == 5


# ---------------------------------------------------------------- link stage
def test_link_warnings_no_contact_is_a_note():
    from indoorgs.stages.link import warnings_for
    lc = config.parse({"sections": [{"name": "a"}]}).link
    z = {"vs_start": {"dxy": [0, 0], "yaw_deg": 0, "scale": 1}}
    rep = {"sections": {"a": z, "b": z, "c": z}, "contacts": [{"a": "a", "b": "b", "xy": [0, 0], "tracks": 9000}]}
    w, n = warnings_for(rep, lc)
    assert w == [] and any(x.startswith("c: no contact") for x in n)
    rep["contacts"].append({"a": "a", "b": "c", "xy": [1, 0], "tracks": 2})
    w, _ = warnings_for(rep, lc)
    assert len(w) == 1 and w[0].startswith("c:")


def test_link_start_record():
    from indoorgs.stages.link import same_start
    new = {"version": 2, "start": {"a": I4}, "models": {"a": {"n_images": 1}}, "pinned": []}
    assert same_start({"a": I4}, new)                  # start.json from before: matrices compared
    assert not same_start({"a": (np.eye(4) * 2).tolist()}, new)
    assert not same_start({**new, "models": {"a": {"n_images": 2}}}, new)
    assert same_start(json.loads(json.dumps(new)), new) and not same_start(None, new)


def test_link_keeps_hand_placed_section_and_restarts_on_model_change(tmp_path, monkeypatch):
    import test_q_link_joint as tq
    from indoorgs.stages.link import Link
    pr = tq.make_two_sections(tmp_path / "p")
    lay = json.loads(pr.layout_json.read_text())
    lay["sections"]["room"]["pinned"] = True
    pr.layout_json.write_text(json.dumps(lay))
    calls = []
    monkeypatch.setattr("indoorgs.colmap.runner.run", tq.fake_colmap(pr, calls))
    ctx = StageContext(pr, None, None, lambda m: None)
    res = Link().run(ctx)
    assert res.ok, res.message
    rep = json.loads(pr.link_json.read_text())
    assert np.allclose(rep["sections"]["room"]["matrix_4x4"], tq.START_ROOM, atol=1e-8)
    assert rep["sections"]["room"]["pinned"]
    room = cm.read_model(pr.section("room").data_clean / "sparse" / "0")
    P = sfm_link.poses(room, tq.START_ROOM)
    for im in cm.read_model(pr.link_model).images.values():
        if im.name.startswith("room__"):
            assert np.allclose(im.center, P[im.name.split("__", 1)[1]][1], atol=1e-6)
    sj = json.loads((pr.link / "start.json").read_text())
    assert sj["version"] == 2 and sj["models"]["room"]["n_images"] == 12 and sj["pinned"] == ["room"]
    # unfinished work + the room registered again (same placement): starts fresh, old work moved aside
    pr.link_json.unlink()
    m = cm.read_model(pr.section("room").data_clean / "sparse" / "0")
    del m.images[max(m.images)]
    time.sleep(0.01)
    cm.write_model(m, pr.section("room").data_clean / "sparse" / "0")
    calls.clear()
    assert Link().run(ctx).ok
    assert "feature_extractor" in calls and list(pr.root.glob("link_prev_*"))
