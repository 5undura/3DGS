"""joint (project scope, after link): train the whole building at once (Brush).

Why (5th scan, experiments/final_v3/NIGHT_joint*.md, NIGHT_sfmjoint.md): sections trained apart each paint the view
through a door as a membrane in the wall and leave walls semi-transparent where the other section owns them; tuning
the merge split for that had diminishing returns. Training all images together in building coordinates gave
+5~10 dB held-out in the rooms over the best merged result.

Data (joint/data/)
  images      every image, named <section>__<image> (hard links to each section's data_clean)
  sparse/0    link/building/sparse/0 (link placement), or the section models moved by merge's layout (joint.layout:
              merge, or link off / not done)
  init.ply    joint.init parts: merged/parts/<section>.ply moved by D = M_link @ inv(M_merge) per section, opacity
              logit clamped to joint.max_opacity_logit (joint7: logits up to 1e9 -> NaN/inf; joint9: clamp 15 -> 0).
              Starting from SfM points instead (joint.init: points) gave 98.7% semi-transparent splats and a dark smear.
Training: Brush, joint.width / sh / iters, --max-splats = max(joint.max_splats or the GPU budget, initial count) (Brush crashes with a
cap below the initial count: joint8). Result: joint/building.ply + joint/joint.json.
Held-out check (joint.holdout_frac > 0): one more training first without contiguous trajectory chunks
(trainers/chunksplit.py), scored on them -> joint/holdout.json (read by qa). Doubles the GPU time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import gpu, plyio, schemas
from ..fsutil import replace_retry
from ..colmap import model as cm
from ..colmap import runner, sfm_link
from ..colmap.runner import move_aside
from ..trainers import REGISTRY, chunksplit, evalsplit
from .base import Stage, StageContext, StageResult, settings_diff, settings_record
from .link import plan_doors, section_data
from .qa import ply_health
from .train import link_or_copy

BRUSH_MAX = 65535 * 256      # Brush 0.3.0 wgpu dispatch limit (16,776,960 splats)
BRUSH_COMMENTS = ["comment Exported from Brush", "comment Vertical axis: y"]   # merged headers are misread by Brush


def placement(pr, log=lambda m: None) -> tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(source, final matrices, merge matrices). source = link | merge."""
    lay = schemas.read_json(pr.layout_json)
    mats_merge = {n: np.array(e["matrix_4x4"], float) for n, e in lay["sections"].items()}
    jc = pr.cfg.joint
    if jc.layout == "link":
        if pr.cfg.link.enabled and pr.link_json.exists() and (pr.link_model / "images.bin").exists():
            rep = json.loads(pr.link_json.read_text(encoding="utf-8"))
            return "link", {n: np.array(r["matrix_4x4"], float) for n, r in rep["sections"].items()}, mats_merge
        log("joint.layout link: no link result (link off or not run) -> merge's placement")
    return "merge", dict(mats_merge), mats_merge


def combined_model(pr, mats: dict[str, np.ndarray]) -> cm.Model:
    """Section models moved by mats into one model (ids renumbered, names <section>__<image>)."""
    cams, imgs, pts = {}, {}, {}
    for s, p in pr.sections():
        m = cm.read_model(section_data(p) / "sparse" / "0")
        sfm_link.move_model(m, mats[s.name])
        cmap = {}
        for cid, c in m.cameras.items():
            cmap[cid] = len(cams) + 1
            cams[cmap[cid]] = cm.Camera(cmap[cid], c.model, c.width, c.height, c.params)
        imap = {}
        for iid, im in m.images.items():
            imap[iid] = len(imgs) + 1
            imgs[imap[iid]] = cm.Image(imap[iid], im.q, im.t, cmap[im.camera_id], sfm_link.bname(s.name, im.name))
        for p_ in m.points.values():
            tr = np.asarray(p_.track).copy()
            if not len(tr):
                continue
            tr[:, 0] = [imap[int(i)] for i in tr[:, 0]]
            k = len(pts) + 1
            pts[k] = cm.Point3D(k, p_.xyz, p_.rgb, p_.error, tr)
    for im in imgs.values():           # 2D observations dropped (ids renumbered); trainers read poses + points only
        im.xy, im.pid = np.zeros((0, 2)), np.zeros(0, np.int64)
    return cm.Model(cams, imgs, pts)


def section_deltas(final: dict[str, np.ndarray], merge: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """D_s = M_final @ inv(M_merge): moves splats already placed by merge to the final placement."""
    return {n: final[n] @ np.linalg.inv(merge[n]) for n in final}


def clamp_opacity(path: Path, max_logit: float) -> int:
    h = plyio.read_header(path)
    mm = np.memmap(path, dtype=h.dtype, mode="r+", offset=h.data_offset, shape=(h.count,))
    n = 0
    for k in range(0, h.count, 2_000_000):
        op = mm["opacity"][k:k + 2_000_000]
        bad = ~(op <= max_logit)                  # also NaN
        n += int(bad.sum())
        op[bad] = max_logit
    mm.flush()
    del mm
    return n


def cap_count(path: Path, max_n: int) -> int:
    """Keep the max_n most opaque splats (rewrites path). Returns the number dropped. Brush 0.3.0 dies above
    65535 x 256 = 16,776,960 splats (wgpu dispatch limit, 4th scan 16.4M init: 'dispatch group size 66165')."""
    h = plyio.read_header(path)
    if h.count <= max_n:
        return 0
    mm = np.memmap(path, dtype=h.dtype, mode="r", offset=h.data_offset, shape=(h.count,))
    op = np.asarray(mm["opacity"], np.float32)
    op = np.where(np.isfinite(op), op, -np.inf)
    thr = np.partition(op, h.count - max_n)[h.count - max_n]
    keep = op > thr
    ties = np.flatnonzero(op == thr)[: max_n - int(keep.sum())]
    keep[ties] = True
    with open(path, "rb") as f:
        head = f.read(h.data_offset)
    tmp = path.with_name(path.name + ".cap")
    with open(tmp, "wb") as g:
        g.write(head.replace(f"element vertex {h.count}".encode(), f"element vertex {max_n}".encode(), 1))
        for k in range(0, h.count, 2_000_000):
            g.write(np.asarray(mm[k:k + 2_000_000])[keep[k:k + 2_000_000]].tobytes())
    del mm
    replace_retry(tmp, path)
    return h.count - max_n


def bounds_keep(pr, name: str, ply: Path, M_merge: np.ndarray):
    """Fallback init without merged/parts: the same cut merge.split_bounds makes (splats centered outside the
    section's own region in merge placement dropped; no squash, joint training reshapes the edges). None when
    merge.split_bounds is off or the section has no region in it (kept whole).
    final_v3 run 5: unsplit section PLYs (rooms 3.0M instead of 1.6M) -> door fog +59% after joint."""
    from .merge import bounds_distances, read_bounds
    from ..fillcore import align
    bp = str(getattr(pr.cfg.merge, "split_bounds", "") or "")
    if not bp:
        return None
    p = Path(bp) if Path(bp).is_absolute() else Path(pr.root) / bp
    if not p.is_file():
        p = pr.merged / Path(bp).name                  # merge copies the bounds file next to its result
        if not p.is_file():
            return None
    b = read_bounds(p)
    if name != b["hub"] and name not in b["rects"]:
        return None
    P = align.apply(M_merge, plyio.read_xyz(ply))
    return (bounds_distances(P, name, b) > 0).all(1)


def build_init(pr, final: dict[str, np.ndarray], merge: dict[str, np.ndarray], out: Path, max_logit: float,
               max_n: int, log=lambda m: None) -> dict:
    """merged/parts/<s>.ply moved by D = M_final inv(M_merge). A section without parts (merge before write_parts)
    falls back to its own PLY (merged/layout.json "ply", else the section result) cut at merge.split_bounds like
    merge does (bounds_keep), placed by M_final."""
    parts = pr.merged / "parts"
    lay = schemas.read_json(pr.layout_json)["sections"]
    items, src, masks = [], {}, {}
    for s, _ in pr.sections():
        f = parts / f"{s.name}.ply"
        if f.exists():
            D = final[s.name] @ np.linalg.inv(merge[s.name])
            src[s.name] = "parts"
        else:
            f = Path(lay[s.name].get("ply") or "")
            if not f.is_file():
                # layout.json copied from another project / merge intermediate deleted (final_v3 run 4:
                # merged/bounds_after_ft/ gone) -> this project's own current section result
                from .merge import section_ply
                g = section_ply(pr, s, pr.section(s.name))
                if not g.is_file():
                    raise FileNotFoundError(f"{parts / (s.name + '.ply')}, layout ply ({f}) and section PLY ({g}) "
                                            "missing")
                log(f"joint init: layout.json ply {f} missing -> {g}")
                f = g
            D = final[s.name]
            keep = bounds_keep(pr, s.name, f, merge[s.name])
            masks[len(items)] = keep
            if keep is None:
                src[s.name] = "section_ply (unsplit)"
                log(f"joint init: no merged/parts/{s.name}.ply -> {f.name} (not split at the boundaries; joint "
                    "training cleans the overlap, but it starts with more splats)")
            else:
                src[s.name] = "section_ply (cut at merge bounds)"
                log(f"joint init: no merged/parts/{s.name}.ply -> {f.name} cut at merge bounds: kept "
                    f"{int(keep.sum()):,}, cut {int((~keep).sum()):,} centered outside")
        items.append((f, None if np.allclose(D, np.eye(4), atol=1e-9) else D))
    if (parts / "_curtain.ply").exists():
        log("joint init: merged/parts/_curtain.ply left out (merge boundary splats; joint training sees the walls)")
    sh = plyio.sh_degree(plyio.read_header(items[0][0]).names)
    res = plyio.merge_files(out, items, comments=BRUSH_COMMENTS + [f"comment SH degree: {sh}"], warn_sh=False,
                            masks=[masks.get(i) for i in range(len(items))] if masks else None)
    k = clamp_opacity(out, max_logit)
    dropped = cap_count(out, max_n)
    if dropped:
        log(f"joint init: {res['count']:,} splats > {max_n:,} -> dropped the {dropped:,} least opaque")
    moves = {}
    for (s, _), (_, D) in zip(pr.sections(), items):
        if D is None:
            moves[s.name] = "identity"
        else:
            sc, yaw, t = sfm_link.yaw_scale(D)
            moves[s.name] = {"scale": round(sc, 5), "yaw_deg": round(yaw, 3), "t": np.round(t, 4).tolist()}
    return {"count": res["count"] - dropped, "parts": dict(zip([s.name for s, _ in pr.sections()], res["parts"])),
            "source": src, "clamped_opacity": k, "capped_dropped": dropped, "moves": moves}


def build_data(pr, model: cm.Model, out: Path) -> int:
    (out / "images").mkdir(parents=True)
    src = {s.name: section_data(p) / "images" for s, p in pr.sections()}
    for im in model.images.values():
        sec, name = sfm_link.split_bname(im.name)
        dst = out / "images" / im.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy(src[sec] / name, dst)
    cm.write_model(model, out / "sparse" / "0")
    return len(model.images)


def holdout_names(pr, model: cm.Model, frac: float, chunks: int) -> tuple[list[str], list[dict]]:
    lay = schemas.read_json(pr.layout_json)
    contacts = plan_doors(pr, lay)
    if pr.link_json.exists():
        contacts += [tuple(c["xy"]) for c in json.loads(pr.link_json.read_text(encoding="utf-8")).get("contacts", [])]
    by = {}
    for im in model.images.values():
        sec, _ = sfm_link.split_bname(im.name)
        by.setdefault(sec, []).append((im.name, im.center))
    held, recs = [], []
    for sec, rows in by.items():
        h, r = chunksplit.pick(rows, contacts, frac, chunks)
        held += h
        recs += [{"section": sec, **x} for x in r]
    return held, recs


def joint_settings(pr) -> dict:
    return {**settings_record(pr.cfg.joint, "joint", skip=("enabled",)), "gpu_profile": pr.cfg.gpu_profile}


class Joint(Stage):
    name = "joint"
    scope = "project"
    uses_gpu = True
    invalidate_when_skipped = True

    def applies(self, ctx: StageContext) -> bool:
        cfg = ctx.project.cfg
        return bool(cfg.joint.enabled) and len(cfg.sections) > 1

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.joint_ply, ctx.project.joint / "joint.json"]

    def stale_settings(self, ctx: StageContext) -> str | None:
        try:
            old = json.loads((ctx.project.joint / "joint.json").read_text(encoding="utf-8")).get("settings")
        except (OSError, ValueError, AttributeError):
            return None
        return settings_diff(old, joint_settings(ctx.project))

    def is_done(self, ctx: StageContext) -> bool:
        pr = ctx.project
        if not super().is_done(ctx):
            return False
        t = pr.joint_ply.stat().st_mtime
        deps = [pr.layout_json, pr.link_json]
        return not any(f.exists() and f.stat().st_mtime > t for f in deps)

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.joint]

    def _brush(self, ctx, data: Path, run: Path, cap: int, eval_every: int | None) -> tuple[Path | None, str]:
        cfg = ctx.project.cfg
        jc = cfg.joint
        exe = cfg.tools.brush
        cmd = [exe, str(data), "--sh-degree", str(jc.sh), "--max-resolution", str(jc.width),
               "--total-steps", str(jc.iters), "--max-splats", str(cap),
               "--export-every", str(jc.iters), "--export-path", str(run)]
        if eval_every:
            cmd += ["--eval-split-every", str(eval_every), "--eval-every", str(jc.iters), "--eval-save-to-disk"]
        from .train import override_args
        cmd = override_args(cmd, [str(a) for a in jc.extra_args])
        run.mkdir(parents=True)
        ctx.log(f"joint: brush {data.name} cap {cap:,}" + (f", eval every {eval_every}" if eval_every else ""))
        r = runner.run(cmd, log_file=run / "train_log.txt")
        res = REGISTRY["brush"].find_result(run)
        if not r.ok or res is None:
            return None, f"code {r.code}: {' / '.join(r.tail[-3:])}"
        return res, ""

    def run(self, ctx: StageContext) -> StageResult:
        pr, cfg = ctx.project, ctx.project.cfg
        jc = cfg.joint
        ad = REGISTRY["brush"]
        info = ad.detect(cfg.tools.brush)
        if not info.found:
            return StageResult(False, f"joint training uses Brush: {info.message}")
        if not pr.layout_json.exists():
            return StageResult(False, "no merged/layout.json (run merge first)")
        if pr.joint.exists():
            old = move_aside(pr.joint, "prev")
            ctx.log(f"joint: previous folder -> {old.name if old else '-'}")
        pr.joint.mkdir(parents=True)
        src, final, mats_merge = placement(pr, ctx.log)
        rec: dict = {"version": 1, "layout": src}
        if src == "link":
            model = cm.read_model(pr.link_model)
        else:
            model = combined_model(pr, final)
        data = pr.joint / "data"
        if jc.exposure:                 # trainers/prep.py: per-image gains from the joint model's tracks
            from ..trainers import prep
            raw = pr.joint / "data_raw"
            rec["images"] = build_data(pr, model, raw)
            try:
                rec["prep"] = prep.summary(prep.build(raw, data, {"exposure": True, "exposure_mode": jc.exposure_mode,
                                                         "max_size": jc.width}, log=ctx.log))
            except (OSError, ValueError) as e:
                return StageResult(False, f"joint.exposure: {e}")
        else:
            rec["images"] = build_data(pr, model, data)
        budget, used = gpu.joint_budget(cfg.gpu_profile)
        max_splats = jc.max_splats if jc.max_splats else budget
        max_init = jc.max_init if jc.max_init else (max_splats if not jc.max_splats else 16_000_000)
        rec["gpu"] = {"profile": used, "budget": budget, "max_splats": max_splats, "max_init": max_init}
        ctx.log(f"joint: GPU profile {used} -> splat budget {max_splats:,}"
                + ("" if jc.max_splats else " (set joint.max_splats to override)"))
        if jc.init == "parts":
            try:
                rec["init"] = build_init(pr, final, mats_merge, data / "init.ply", jc.max_opacity_logit,
                                         min(max_init, BRUSH_MAX), ctx.log)
            except (FileNotFoundError, KeyError) as e:
                return StageResult(False, f"joint init: {e}")
            cap = max(max_splats, rec["init"]["count"])
            if cap > BRUSH_MAX:
                ctx.log(f"joint: max_splats {cap:,} > Brush limit {BRUSH_MAX:,} -> {BRUSH_MAX:,}")
                cap = BRUSH_MAX
        else:
            rec["init"] = {"points": len(model.points)}
            cap = max_splats
        rec["max_splats"] = cap
        ctx.log(f"joint: {rec['images']:,} images ({src} placement), init {rec['init'].get('count', 'points')}")

        if jc.holdout_frac > 0:
            held, chunks = holdout_names(pr, model, jc.holdout_frac, jc.holdout_chunks)
            if not held:
                return StageResult(False, "joint held-out: no images picked (sections too small?)")
            # slot spacing from the real count (chunks round up on small sections): every eval image gets a slot
            every = max(2, len(model.images) // len(held))
            hd = pr.joint / "data_holdout"
            split = evalsplit.build(data, hd, held, every, log=ctx.log)
            res, err = self._brush(ctx, hd, pr.joint / "holdout", cap, every)
            if res is None:
                return StageResult(False, f"joint held-out training failed ({err})")
            only = {Path(new).stem for new, old in split["rename"].items() if old in set(split["eval_stable"])}
            ev = ad.evaluate(pr.joint / "holdout", hd, only=only) or {"psnr": None}
            ho = {"version": 1, "frac": jc.holdout_frac, "held_out": len(held), "chunks": chunks, **ev,
                  "eval_dropped": len(split["eval_dropped"]), "eval_extra": len(split["eval_extra"])}
            if ev.get("worst"):
                ho["worst"] = [evalsplit.original_name(split, w) or w for w in ev["worst"]]
            (pr.joint / "holdout.json").write_text(json.dumps(ho, indent=1), encoding="utf-8")
            ctx.log(f"joint held-out: PSNR {ev.get('psnr')} on {ev.get('n_eval', 0)} images ({len(held)} held out)")
            rec["holdout_psnr"] = ev.get("psnr")

        res, err = self._brush(ctx, data, pr.joint / "train", cap, None)
        if res is None:
            return StageResult(False, f"joint training failed ({err}); data kept in {data}")
        link_or_copy(res, pr.joint_ply)
        rec["health"] = ply_health(pr.joint_ply)
        rec["settings"] = joint_settings(pr)
        (pr.joint / "joint.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        H = rec["health"]
        return StageResult(True, f"{H['count']:,} splats, semi-transparent {100 * H['translucent_ratio']:.1f}%, "
                                 f"NaN {H['nan_rows']} ({src} placement)", [pr.joint_ply])
