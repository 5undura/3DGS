"""Difix probe (half-day go/no-go, no training): does Difix turn see-through splat renders into solid walls?

Why: the 4th-scan Colab try (gsplat, 960 px, T4) helped side views a little but did not fill holes and was dropped
for cost. Now: 5th scan, LichtFeld, final merged building, local GPU. Before any retraining, check the one thing
the method relies on: given a render where a wall is see-through, does Difix output a solid wall (and keep the
real content)? If not, stop here.

  views  (indoorgs venv, CPU) eyes along the walked path (camera centers, building coordinates), 6 headings x
         pitches; quick low-res pass scores see-through (1 - mean alpha); the --n worst distinct views (below
         --max-see, so not views out of the scanned space) are rendered
         at --res with a black background (what Difix sees) and a pink one (where it is see-through), plus the
         nearest real training photo looking the same way (Difix reference image). -> <out>/views.json, *.png
  fix    (Difix venv, GPU) nvidia/difix_ref (or nvidia/difix with --no-ref), prompt "remove degradation", one step
         at timestep 199 (Difix3D README) -> <out>/fixed/*.png and <out>/sheet_*.png: render | see-through (pink) |
         Difix | reference photo. Numbers: mean change inside see-through pixels vs solid pixels (Difix should
         change the first a lot and the second little).

Renderer: experiments/seethrough/splat_render.py (CPU, DC color only - view-dependent color is not drawn).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "seethrough"))


# ---------------------------------------------------------------- views (CPU)
def cmd_views(a) -> int:
    from scipy.spatial import cKDTree
    from indoorgs import plyio
    from indoorgs.colmap import joint, model as cm
    import pixel_holes as ph
    import splat_render as sr

    mats = joint.read_layout_matrices(a.layout)
    secs = [s for s in (a.sections.split(",") if a.sections else mats) if s in mats]
    cams = []                                   # (section, name, image path, center, forward) in building coords
    for s in secs:
        root = next((a.project / "sections" / s / d for d in ("data_clean", "data")
                     if (a.project / "sections" / s / d / "sparse" / "0").exists()), None)
        if root is None:
            print(f"  {s}: no data_clean/data model, skipped")
            continue
        m = cm.read_model(cm.find_model(root / "sparse" / "0")[0])
        sc, R, t = plyio.similarity_parts(mats[s])
        for im in sorted(m.images.values(), key=lambda i: i.name):
            Rc = cm.qvec2rot(im.q)
            cams.append((s, im.name, str(root / "images" / im.name), sc * R @ (-Rc.T @ im.t) + t, R @ Rc[2]))
    C = np.array([c[3] for c in cams])
    Fw = np.array([c[4] for c in cams])
    eyes = ph.eye_points(C, a.spacing, a.eyes)
    print(f"{len(cams)} cameras in {secs}, {len(eyes)} eyes")
    ply = plyio.read(a.ply)
    d = ply.data
    xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    tree = cKDTree(xyz)
    yaws = [float(v) for v in a.yaws.split(",")]
    pitches = [float(v) for v in a.pitches.split(",")]
    rows, t0 = [], time.time()
    for k, e in enumerate(eyes):
        keep = np.zeros(len(xyz), bool)
        keep[tree.query_ball_point(e, a.radius)] = True
        for p in pitches:
            for y in yaws:
                _, al = sr.render(ply, ph.make_view(e, y, p), 120, 68, a.hfov, keep=keep)
                rows.append({"eye": k, "yaw": y, "pitch": p, "see": float(1 - al.mean()),
                             "pink": float((al < 0.5).mean())})
        if k % 10 == 0:
            print(f"  scored eye {k + 1}/{len(eyes)} ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: -r["see"])
    pick, per_eye = [], {}
    for r in rows:
        if r["see"] > a.max_see / 100:          # mostly empty: looking out of the scanned space, not through a wall
            continue
        if per_eye.get(r["eye"], 0) < a.per_eye:
            pick.append(r)
            per_eye[r["eye"]] = per_eye.get(r["eye"], 0) + 1
        if len(pick) >= a.n:
            break
    a.out.mkdir(parents=True, exist_ok=True)
    import cv2
    w, h = a.res, int(round(a.res * 9 / 16 / 8)) * 8
    views = []
    for i, r in enumerate(pick):
        e = eyes[r["eye"]]
        v = ph.make_view(e, r["yaw"], r["pitch"])
        keep = np.zeros(len(xyz), bool)
        keep[tree.query_ball_point(e, a.radius)] = True
        rgb, al = sr.render(ply, v, w, h, a.hfov, bg=(0.0, 0.0, 0.0), keep=keep)
        pink = rgb + (1 - al)[..., None] * np.array([1.0, 0.0, 1.0])          # same render on pink
        ang = np.degrees(np.arccos(np.clip(Fw @ v["fwd"], -1, 1)))
        dist = np.linalg.norm(C - e, axis=1)
        j = int(np.argmin(dist + 0.03 * ang + np.where(ang > 60, 1e3, 0)))
        stem = f"v{i:02d}"
        for name, img in (("render", rgb), ("pink", pink)):
            cv2.imwrite(str(a.out / f"{stem}_{name}.png"), (np.clip(img[..., ::-1], 0, 1) * 255).astype(np.uint8))
        cv2.imwrite(str(a.out / f"{stem}_alpha.png"), (np.clip(al, 0, 1) * 255).astype(np.uint8))
        views.append({"id": stem, "eye": [round(float(x), 3) for x in e], "yaw": r["yaw"], "pitch": r["pitch"],
                      "see_pct": round(100 * float(1 - al.mean()), 2), "pink_pct": round(100 * float((al < 0.5).mean()), 2),
                      "ref": {"section": cams[j][0], "name": cams[j][1], "path": cams[j][2],
                              "dist": round(float(dist[j]), 2), "angle": round(float(ang[j]), 1)}})
        print(f"  {stem}: see-through {views[-1]['see_pct']}%, pink {views[-1]['pink_pct']}%, ref {cams[j][0]}/"
              f"{cams[j][1]} ({dist[j]:.1f}, {ang[j]:.0f} deg)", flush=True)
    (a.out / "views.json").write_text(json.dumps({"ply": str(a.ply), "layout": str(a.layout), "res": [w, h],
                                                  "hfov": a.hfov, "views": views}, indent=1), encoding="utf-8")
    print(f"-> {a.out / 'views.json'} ({(time.time() - t0) / 60:.1f} min)")
    return 0


# ---------------------------------------------------------------- fix (GPU)
def cmd_fix(a) -> int:
    from PIL import Image, ImageDraw
    import torch
    sys.path.insert(0, str(a.difix_src))
    try:
        from pipeline_difix import DifixPipeline
    except ImportError as e:
        print(f"ERROR: {e} - --difix-src must be the Difix3D repo's src folder")
        return 2
    rec = json.loads((a.views / "views.json").read_text(encoding="utf-8"))
    w, h = rec["res"]
    model = a.model or ("nvidia/difix" if a.no_ref else "nvidia/difix_ref")
    pipe = DifixPipeline.from_pretrained(model, trust_remote_code=True)
    pipe.to("cuda")
    print(f"{model} on {torch.cuda.get_device_name(0)}, {len(rec['views'])} views", flush=True)
    tag = "_noref" if a.no_ref else ""
    fx = a.views / f"fixed{tag}"
    fx.mkdir(exist_ok=True)
    rows, stats = [], []
    t0 = time.time()
    for v in rec["views"]:
        img = Image.open(a.views / f"{v['id']}_render.png").convert("RGB")
        kw = dict(image=img, num_inference_steps=1, timesteps=[199], guidance_scale=0.0)
        ref = None
        if not a.no_ref and Path(v["ref"]["path"]).exists():
            ref = Image.open(v["ref"]["path"]).convert("RGB").resize((w, h))
            kw["ref_image"] = ref
        out = pipe("remove degradation", **kw).images[0].resize((w, h))
        out.save(fx / f"{v['id']}_difix.png")
        r = np.asarray(img, float) / 255
        o = np.asarray(out, float) / 255
        al = np.asarray(Image.open(a.views / f"{v['id']}_alpha.png"), float) / 255
        see, solid = al < 0.9, al >= 0.99
        ch = np.abs(o - r).mean(2)
        s = {"id": v["id"], "see_pct": v["see_pct"],
             "change_in_see": round(float(ch[see].mean()) if see.any() else 0.0, 4),
             "change_in_solid": round(float(ch[solid].mean()) if solid.any() else 0.0, 4),
             "dark_left_in_see": round(float((o[see].mean(1) < 0.08).mean()) if see.any() else 0.0, 4)}
        stats.append(s)
        pink = Image.open(a.views / f"{v['id']}_pink.png").convert("RGB")
        row = Image.new("RGB", (w * 4, h + 22), (30, 30, 30))
        for k, (im, lab) in enumerate(((img, "render"), (pink, f"see-through {v['see_pct']}%"),
                                       (out, "Difix"), (ref or Image.new("RGB", (w, h)), "reference photo"))):
            row.paste(im, (k * w, 22))
            ImageDraw.Draw(row).text((k * w + 6, 4), f"{v['id']} {lab}", fill=(255, 255, 0))
        rows.append(row)
        print(f"  {v['id']}: change in see-through px {s['change_in_see']:.3f}, in solid px {s['change_in_solid']:.3f}, "
              f"still dark in see-through {100 * s['dark_left_in_see']:.0f}%", flush=True)
    for k in range(0, len(rows), 5):
        part = rows[k:k + 5]
        sheet = Image.new("RGB", (part[0].width, sum(r.height for r in part)))
        y = 0
        for r in part:
            sheet.paste(r, (0, y))
            y += r.height
        sheet.save(a.views / f"sheet{tag}_{k // 5 + 1}.png")
    summ = {"model": model, "views": len(stats), "seconds": round(time.time() - t0, 1),
            "mean_change_in_see": round(float(np.mean([s["change_in_see"] for s in stats])), 4),
            "mean_change_in_solid": round(float(np.mean([s["change_in_solid"] for s in stats])), 4),
            "mean_dark_left_in_see": round(float(np.mean([s["dark_left_in_see"] for s in stats])), 4), "per_view": stats}
    (a.views / f"difix_stats{tag}.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(f"-> change in see-through {summ['mean_change_in_see']:.3f} vs solid {summ['mean_change_in_solid']:.3f}, "
          f"dark left {100 * summ['mean_dark_left_in_see']:.0f}%; sheets {a.views / f'sheet{tag}_*.png'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("views")
    p.add_argument("--ply", required=True, type=Path, help="building.ply (building coordinates)")
    p.add_argument("--layout", required=True, type=Path, help="merged/layout.json that made it")
    p.add_argument("--project", required=True, type=Path, help="for section cameras and photos")
    p.add_argument("--sections", default=None, help="comma list (default: all in the layout)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--eyes", type=int, default=40)
    p.add_argument("--spacing", type=float, default=1.5)
    p.add_argument("--yaws", default="0,60,120,180,240,300")
    p.add_argument("--pitches", default="10,-15")
    p.add_argument("--hfov", type=float, default=90.0)
    p.add_argument("--radius", type=float, default=15.0)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--per-eye", type=int, default=2)
    p.add_argument("--max-see", type=float, default=50.0,
                   help="skip views more see-through than this %% (looking out of the scan, not through a wall)")
    p.add_argument("--res", type=int, default=768, help="render width (height 9:16, multiple of 8)")
    p = sub.add_parser("fix")
    p.add_argument("--views", required=True, type=Path)
    p.add_argument("--difix-src", required=True, type=Path, help="Difix3D repo src folder (pipeline_difix.py)")
    p.add_argument("--model", default=None)
    p.add_argument("--no-ref", action="store_true")
    a = ap.parse_args(argv)
    return {"views": cmd_views, "fix": cmd_fix}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
