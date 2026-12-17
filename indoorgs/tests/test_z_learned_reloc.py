"""learned_reloc.py: pairs -> (synthetic matches instead of RoMa) -> solve on a synthetic corridor + room."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from indoorgs.colmap import model as cm
from indoorgs.colmap.pair_verify import rot2qvec

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("learned_reloc", HERE.parent / "experiments/room_place/learned_reloc.py")
lr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr)

W, H, F = 1280, 720, 600.0
K = [F, F, W / 2, H / 2]


def look(yaw_deg, pitch_deg=0.0):
    """R_wc for a camera looking horizontally at heading yaw (x right, y down, z forward)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    f = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), math.sin(p)])
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.c_[r, d, f]


def write_model(dirpath: Path, Rw, C):
    cams = {1: cm.Camera(1, 1, W, H, np.array(K, float))}
    ims = {}
    for i, (R, c) in enumerate(zip(Rw, C), 1):
        Rcw = R.T
        ims[i] = cm.Image(i, rot2qvec(Rcw), -Rcw @ c, 1, f"{i - 1:04d}.jpg")
    cm.write_model(cm.Model(cams, ims, {}), dirpath)


def scene_points(rng):
    n = 6000
    x = rng.uniform(0, 24, n)
    side = rng.integers(0, 4, n)
    y = np.where(side == 0, -1.6, np.where(side == 1, 1.6, rng.uniform(-1.6, 1.6, n)))
    z = np.where(side == 2, 0.0, np.where(side == 3, 2.6, rng.uniform(0, 2.6, n)))
    return np.c_[x, y, z]


def project(Rw, C, X):
    Xc = (X - C) @ Rw            # camera coords = R_cw (X - C), R_cw = Rw^T
    ok = Xc[:, 2] > 0.2
    uv = Xc[:, :2] / Xc[:, 2:3] * F + [W / 2, H / 2]
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv, ok


def build(tmp: Path, cands, fake_shift=2.8, seed=0):
    rng = np.random.default_rng(seed)
    proj = tmp / "proj"
    # corridor (building = corridor model coordinates)
    xs = np.arange(1.0, 23.0, 0.12)
    heads = [0, 180, 35, -35, 145, -145]
    RA = np.array([look(heads[i % 6]) for i in range(len(xs))])
    CA = np.c_[xs, np.zeros(len(xs)), np.full(len(xs), 1.2)]
    # room video: corridor in front of the door at x 12 (start), inside the room, corridor again (end)
    hb = [20, 160, 0, 180, 40, 140, -20, -160]
    RB = [look(hb[i % 8]) for i in range(60)]
    CB = []
    for i in range(60):
        if i < 30:
            CB.append([11.0 + i * 0.07, -0.4 + 0.03 * (i % 10), 1.2])
        elif i < 50:
            CB.append([12.0, 3.0 + 0.02 * i, 1.2])
        else:
            CB.append([12.6 - (i - 50) * 0.08, 0.3, 1.2])
    RB, CB = np.array(RB), np.array(CB)
    # room model coordinates = arbitrary similarity Q of building coordinates
    Q = np.eye(4)
    Q[:3, :3] = 1.3 * np.array([[math.cos(0.7), -math.sin(0.7), 0], [math.sin(0.7), math.cos(0.7), 0], [0, 0, 1]])
    Q[:3, 3] = [-5.0, 2.0, 0.3]
    RBm, CBm = lr.move_poses(Q, RB, CB)
    for n, (R, C) in {"corridor12": (RA, CA), "room4": (RBm, CBm)}.items():
        d = proj / "sections" / n / "data_clean" / "sparse" / "0"
        write_model(d, R, C)
    pivot = [12.0, 0.0]
    true = cands[0]
    G = np.linalg.inv(Q)                                         # room model -> building (truth)
    Mroom = np.linalg.inv(lr.cand_matrix(true[0], true[1], pivot)) @ G
    lay = tmp / "layout_merge1.json"
    lay.write_text(json.dumps({"sections": {"corridor12": {"matrix_4x4": np.eye(4).tolist()},
                                            "room4": {"matrix_4x4": Mroom.tolist()}}}))
    mj = tmp / "room4.json"
    mj.write_text(json.dumps({
        "runs": {"start": {"frames": [0, 29], "pivot": pivot}, "end": {"frames": [50, 59], "pivot": [12.2, 0.3]}},
        "candidates": {"run": "start", "list": [{"k": k + 1, "yaw": c[0], "t": list(c[1]), "score": 0.3}
                                                for k, c in enumerate(cands)]}}))
    out = tmp / "reloc"
    rc = lr.main(["pairs", "--project", str(proj), "--room", "room4", "--match-json", str(mj), "--layout", str(lay),
                  "--out", str(out), "--fake-shift", str(fake_shift)])
    assert rc == 0
    rec = json.loads((out / "pairs.json").read_text())
    # synthetic "RoMa": true projections + noise + 15 % outliers
    X = scene_points(rng)
    mdir = out / "matches"
    mdir.mkdir()
    names_b = {f"{i:04d}.jpg": i for i in range(60)}
    names_a = {f"{i:04d}.jpg": i for i in range(len(xs))}
    for i, (na, nb, _) in enumerate(rec["pairs"]):
        ia, ib = names_a[na], names_b[nb]
        ua, oa = project(RA[ia], CA[ia], X)
        ub, ob = project(RB[ib], CB[ib], X)
        ok = np.flatnonzero(oa & ob)[:800]
        if len(ok) < 30:
            continue
        xa = ua[ok] + rng.normal(0, 0.3, (len(ok), 2))
        xb = ub[ok] + rng.normal(0, 0.3, (len(ok), 2))
        nbad = len(ok) // 6
        xb[:nbad] = rng.uniform([0, 0], [W, H], (nbad, 2))
        np.savez(mdir / f"{i:05d}.npz", xyA=xa, xyB=xb, conf=np.full(len(ok), 0.9), a=na, b=nb)
    return out, rec


@pytest.mark.slow   # ~20 s each (931 pairs x findEssentialMat)
def test_relocalize_picks_true_door_and_recovers_move(tmp_path):
    true = (2.0, (0.5, -0.3))
    cands = [true, (2.0, (0.5 + 2.8, -0.3)), (2.0, (0.5 - 2.8, -0.3))]
    out, rec = build(tmp_path, cands)
    assert {c["k"] for c in rec["candidates"]} >= {"1", "2", "3", "fake+", "fake-"}
    rc = lr.main(["solve", "--pairs", str(out / "pairs.json")])
    res = json.loads((out / "room4_reloc.json").read_text())
    assert res["best"] == "1", res["scores"]
    assert res["ratio"] >= 1.5
    d = res["direct"]["all"]
    assert abs(d["yaw_deg"] - 2.0) < 0.3, d
    assert abs(d["t"][0] - 0.5) < 0.05 and abs(d["t"][1] + 0.3) < 0.05, d
    assert abs(d["scale_check"] - 1) < 0.02
    assert res["direct_to_candidate"]["1"] < 0.05
    assert res["start_end_diff"] < 0.1
    assert res["ok"] and rc == 0, res["problems"]


@pytest.mark.slow   # ~20 s each (931 pairs x findEssentialMat)
def test_unresolved_when_true_door_is_not_a_candidate(tmp_path):
    # the matches come from the true placement, but corridor_match only offered the neighbouring doors
    true = (2.0, (0.5, -0.3))
    cands = [true, (2.0, (0.5 + 2.8, -0.3)), (2.0, (0.5 - 2.8, -0.3))]
    out, rec = build(tmp_path, cands, fake_shift=0)
    rec["candidates"] = [c for c in rec["candidates"] if c["k"] != "1"]
    (out / "pairs.json").write_text(json.dumps(rec))
    rc = lr.main(["solve", "--pairs", str(out / "pairs.json"), "--write-manual"])
    res = json.loads((out / "room4_reloc.json").read_text())
    assert rc == 1 and not res["ok"]
    assert any("nearest candidate" in p for p in res["problems"]), res["problems"]
    assert not (tmp_path / "proj" / "sections" / "room4" / "manual_offset.json").exists()


def test_planar_fit_and_sampson():
    rng = np.random.default_rng(1)
    P = rng.uniform(-3, 3, (20, 3))
    piv = [1.0, -2.0]
    M = lr.cand_matrix(-3.0, (0.7, 0.2), piv)
    yaw, d, rms = lr.planar_fit(P, lr.apply(M, P), piv)
    assert abs(yaw + 3.0) < 1e-6 and np.allclose(d, [0.7, 0.2]) and rms < 1e-9
    Ra, Ca, Rb, Cb = look(10), np.zeros(3), look(-20), np.array([0.5, 0.3, 0.1])
    R, t = lr.rel_pose(Ra, Ca, Rb, Cb)
    X = rng.uniform([-2, -2, 3], [2, 2, 6], (50, 3))
    xa = (X - Ca) @ Ra
    xb = (X - Cb) @ Rb
    E = lr.skew(t / np.linalg.norm(t)) @ R
    assert lr.sampson(E, xa[:, :2] / xa[:, 2:], xb[:, :2] / xb[:, 2:]).max() < 1e-9
