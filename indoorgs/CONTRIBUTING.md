# Contributing

Thanks for trying IndoorGS. It is alpha software validated on one building, so reports from other scenes and GPUs are
the most useful contribution.

## Reporting a problem
Open an issue with:
- `indoorgs --version` and the output of `indoorgs check <project>`
- your GPU, OS and how you filmed (camera, resolution, walking speed)
- the stage that failed and the last 50 lines of `logs/<section>_<stage>.log` (whole-building stages: `logs/project_<stage>.log`)
- for registration problems, `colmap/register.json` and `diagnose.json` of the section

Do not attach videos or frames of places you may not share. Small screenshots of the result help.

### GPU budgets
Budgets below 32 GB are estimates. If joint training ran (or ran out of memory) on your card, please report the VRAM,
`joint.max_splats`, the image count and the peak memory (`nvidia-smi --query-gpu=memory.used --format=csv -l 5`).

## Development
```
python -m venv .venv
.venv/bin/pip install -e ".[all,dev]"      # Windows: .venv\Scripts\pip
python -m pytest -q
```
A few tests read COLMAP files with pycolmap and are skipped without it; install the `dev-full` extra
(`pip install -e ".[all,dev-full]"`) to run them too.
- Tests need no GPU and no external tools; COLMAP and Brush are faked. Keep it that way for new tests.
- One change per pull request. Add a test for a fix and a line to `CHANGELOG.md`.
- Option names of external tools must come from their `--help` output, not from memory.
- Windows `.bat` files must stay ASCII with CRLF line ends (a test checks this).
- `CONTRACT_EN.md` (English) and `CONTRACT.md` (Korean) describe each stage's inputs and outputs; update both when a file name or field changes.
- New stage behaviour that changes results should be off by default until it is measured on real data.
- Code comments sometimes cite where a number or decision came from: `docs/RESULT_*.md`, `docs/REVIEW_*.md`,
  `experiments/*/RESULTS*.md` (and other `experiments/` files besides the scripts the tests load), `PC_CHECKLIST`,
  `3_train/`, `tools/fill/`, `tools/layout_v4.json`, `tools/*.py`. These are measurement notes and earlier scripts in
  the development repository and are not published; the comment itself says what was measured.

## License
By contributing you agree that your contribution is licensed under the Apache License 2.0 (see `LICENSE`).
