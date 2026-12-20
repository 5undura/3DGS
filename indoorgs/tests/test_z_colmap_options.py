"""Every --Section.option the code passes to COLMAP exists in COLMAP 4.2.1 (the pinned version, docs/TOOLS_PIN.md).

A misspelled option makes COLMAP exit with "unrecognised option" only on a real run; the fake runner accepts anything.

Source of KNOWN (each name checked against the AddDefaultOption / AddDefaultEnumOption calls, 2026-12-20):
https://github.com/colmap/colmap/blob/4.2.1/src/colmap/controllers/option_manager.cc
When the code starts using a new option, check it in that file (for the pinned tag) and add it here.
"""
from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

from indoorgs.colmap import runner
from indoorgs.stages.register import Register
from a_fixtures import FakeRunner, colmap_handlers, ctx_of, make_project

KNOWN = {
    "BundleAdjustment.backend", "BundleAdjustment.refine_extra_params", "BundleAdjustment.refine_focal_length",
    "BundleAdjustment.refine_principal_point", "BundleAdjustmentCeres.max_num_images_direct_sparse_cpu_solver",
    "BundleAdjustmentCeres.max_num_iterations", "BundleAdjustmentCeres.use_gpu", "FeatureExtraction.max_image_size",
    "FeatureExtraction.use_gpu", "FeatureMatching.use_gpu", "GlobalMapper.random_seed", "ImageReader.camera_model",
    "ImageReader.single_camera", "Mapper.ba_global_frames_ratio", "Mapper.ba_refine_extra_params",
    "Mapper.ba_refine_focal_length", "Mapper.ba_refine_principal_point", "Mapper.ba_use_gpu",
    "Mapper.filter_max_reproj_error", "Mapper.fix_existing_frames", "Mapper.image_list_path", "Mapper.random_seed",
    "Mapper.tri_complete_max_reproj_error", "Mapper.tri_continue_max_angle_error",
    "Mapper.tri_create_max_angle_error", "Mapper.tri_merge_max_reproj_error", "SequentialMatching.loop_detection",
    "SequentialMatching.overlap", "SequentialMatching.quadratic_overlap", "SequentialMatching.vocab_tree_path",
    "SpatialMatching.ignore_z", "SpatialMatching.max_distance", "SpatialMatching.max_num_neighbors",
}
OPT = re.compile(r"--([A-Z][A-Za-z]+\.[a-z_0-9]+)")
SRC = Path(runner.__file__).resolve().parents[1]           # the installed package folder (src/indoorgs)


def _string_options():
    """Options in string literals of src (comments are skipped: tokenize gives only real strings)."""
    found = {}
    for f in SRC.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.STRING or getattr(tokenize, "FSTRING_MIDDLE", -1) == tok.type:
                for m in OPT.findall(tok.string):
                    found.setdefault(m, f"{f.relative_to(SRC)}:{tok.start[0]}")
    return found


def test_option_strings_in_src_exist_in_colmap_421():
    found = _string_options()
    assert len(found) >= 20, found                       # the scan itself works
    unknown = {k: v for k, v in found.items() if k not in KNOWN}
    assert not unknown, f"not a COLMAP 4.2.1 option (or not yet checked, see the module docstring): {unknown}"


def test_options_passed_in_a_register_run_exist_in_colmap_421(tmp_path, monkeypatch):
    """Options assembled at run time (default settings, plain and pair-verify paths) are known too."""
    for name, yaml in (("plain", "register: {pair_verify: false}\n"), ("pv", "")):
        fake = FakeRunner(colmap_handlers())
        monkeypatch.setattr(runner, "run", fake)
        ctx, _ = ctx_of(make_project(tmp_path / name, extra_yaml=yaml))
        assert Register().run(ctx).ok
        seen = {m for c in fake.calls for a in c for m in OPT.findall(a) if a.startswith("--")}
        assert seen, fake.calls
        assert seen <= KNOWN, seen - KNOWN
