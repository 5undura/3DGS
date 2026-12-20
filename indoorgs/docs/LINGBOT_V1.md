# LingBot-Map 1.0 as a fallback pose backend

IndoorGS's fast registration (`register.mode: external`) gets its first camera poses from a learned model.
It uses LingBot-Map 2.0 when that is installed, otherwise LingBot-Map 1.0, and otherwise nothing: the poses stage
then fails with "LingBot unavailable", and `register.mode: two_pass` registers with COLMAP alone.
`tools.lingbot_version` (`auto` | `2` | `1`, default `auto`) picks the version; `indoorgs check` prints which one
will be used and its licence.

Research done 2026-12-20 by reading the upstream repositories and model cards. **The real 1.0 run is unverified:**
IndoorGS tests it with a fake `batch_demo.py` that writes the same files. Nobody has run it on a GPU yet.

## Licence (code and weights checked separately)

| | Code | Weights |
|---|---|---|
| LingBot-Map 2.0 | CC BY-NC 4.0 ([README, License](https://github.com/Robbyant/lingbot-map-v2#license)) | CC BY-NC 4.0 ([HF `robbyant/lingbot-map-v2-base-streaming`](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming), licence tag `cc-by-nc-4.0`) |
| LingBot-Map 1.0 | Apache-2.0 ([LICENSE.txt](https://github.com/Robbyant/lingbot-map/blob/main/LICENSE.txt), README "License") | Apache-2.0 ([HF `robbyant/lingbot-map`](https://huggingface.co/robbyant/lingbot-map): licence tag `apache-2.0`, model card "released under the Apache License 2.0") |

- The 1.0 model card says nothing about commercial use. Apache-2.0 allows it, provided you keep the licence and
  NOTICE terms.
- Per the paper (`lingbot-map_paper.pdf` in the repo, section 4.1), the 1.0 backbone is initialised from
  DINOv2-Large, which is Apache-2.0. The architecture follows VGGT, but the paper does not say VGGT weights were
  used. The `lingbot-map-stage1.pt` checkpoint "can be loaded into the VGGT model", but IndoorGS refuses to use it.
- The training data licences are not covered here. This is not legal advice: a commercial user should check the
  licences themselves.

## How IndoorGS runs 1.0

Read from [`demo_render/batch_demo.py`](https://github.com/Robbyant/lingbot-map/blob/main/demo_render/batch_demo.py)
and [`demo_render/demo.py`](https://github.com/Robbyant/lingbot-map/blob/main/demo_render/demo.py) at commit
`238d9d7` (2026-12-10). The root `demo.py` only opens an interactive viser viewer and saves nothing.

```
<venv python> <clone>/demo_render/batch_demo.py --input_folder <section>/frames
    --output_folder <section>/external/lingbot/raw --model_path <lingbot-map.pt>
    --image_extension .jpg --mode streaming --keyframe_interval <k> --no_render --save_predictions
    [--use_sdpa] [--compile]  + register.lingbot_args
```

- When `--input_folder` holds the images directly, it is one scene named after the folder. Predictions go to
  `raw/frames/frame_%06d.npz`, one file per image, in sorted path order (`*.jpg` and `*.JPG`).
- Each frame's npz holds `extrinsic` [3,4] (world-to-camera, OpenCV axes; `postprocess` inverts the camera head's
  c2w), `intrinsic` [3,3] (processing size, principal point at the centre), `depth` [h,w,1], `depth_conf`, and also
  `pose_enc`, `world_points`, `world_points_conf` and `images`. That is about 5 MB per frame, or about 6 GB for
  1,100 frames (estimated). IndoorGS keeps this raw output.
- Processing size: the width becomes 518, the height becomes round(H·518/W/14)·14, and a taller image is
  centre-cropped to 518 rows (`lingbot_map/utils/load_fn.py`, crop mode). A 4K 16:9 frame becomes 518×294 with no
  crop. This is not 2.0's cover resize. The converted manifest records `"resize": "width_crop14"`, and the K and depth
  pixel mapping use that rule.
- `--keyframe_interval`: batch_demo defaults to 1. `demo.py` uses ceil(n/320) above 320 frames, because the model
  was trained on 320 views. IndoorGS passes that rule.
- `--use_sdpa` is passed when flashinfer is missing (always on Windows). 1.0 has its own SDPA path, so no shim is
  needed. `--compile` is opt-in upstream and is passed only when `register.lingbot_compile: true`.
- Requirements: `pip install -e .` **and** `pip install -e ".[vis]"`, because batch_demo imports `lingbot_map.vis` →
  viser. With `--no_render`, open3d, Kaolin and the CUDA extensions are not needed. The README recommends
  torch 2.8.0 cu128 and FlashInfer.
- Exit code = number of failed scenes. If nothing is found, it prints "No scenes to process." and exits with 0.
  IndoorGS treats that case as a failure, because no predictions were saved.
- GPU memory: the README's "Running on Limited GPU Memory" offers `--num_scale_frames 2`. Predictions are
  offloaded to the CPU in batch_demo. A community 8 GB fork is linked from the README but was not reviewed. Memory
  use on the 3060 Ti 8 GB is not measured.
- Weights: download `lingbot-map.pt` (balanced, about 4.6 GB) from [robbyant/lingbot-map](https://huggingface.co/robbyant/lingbot-map),
  or `lingbot-map-long.pt` ("better suited for long sequences"). There is no download script in the repo; use
  `huggingface-cli download robbyant/lingbot-map lingbot-map.pt --local-dir <clone>/checkpoints` (newer huggingface_hub versions name the command `hf download`). `indoorgs init`
  finds the clone (it contains `demo_render/batch_demo.py` and `lingbot_map/`), its venv and the weights.

After the run, `lingbot_v1.convert` writes `manifest.json` and `000000_<n>.npz` (`poses_c2w`, `intrinsics`,
`raw_indices`, plus `depth`/`depth_conf` with `register.lingbot_depth`) in the 2.0 layout, so register, depth cues
and the staleness checks read both versions the same way. The pose fingerprint includes the version: switching
between 1.0 and 2.0 counts as a pose change.

## What 1.0 lacks compared with 2.0

- 1.0 has no manifest, status or input order of its own. IndoorGS rebuilds them from batch_demo's image listing,
  and the run fails if the number of predictions differs from the number of images (for example when
  `--image_stride` is used).
- 1.0 has no `persistent_raw_ids` or keyframe bookkeeping. Depth and intrinsics are available, as in 2.0.
- In auto mode, a 2.0 run that fails is not retried with 1.0. The error message says 1.0 is installed and that
  `tools.lingbot_version: 1` selects it.

## Still to verify on a GPU PC

1. `batch_demo.py --help` matches the arguments above (it is upstream `main`, which may change).
2. A real run on one section, which checks three things:
   - the output folder is `raw/frames/frame_*.npz` with the keys listed above;
   - the poses agree with COLMAP after registration;
   - the time and GPU memory use on the 3060 Ti 8 GB and the 5070 12 GB.
3. The disk use of the raw output.
4. Windows: SDPA path without flashinfer; `viser` installs and imports.

Sources: <https://github.com/Robbyant/lingbot-map>, <https://huggingface.co/robbyant/lingbot-map>,
<https://huggingface.co/api/models/robbyant/lingbot-map> (licence tag, file list), <https://github.com/Robbyant/lingbot-map-v2>,
<https://huggingface.co/api/models/robbyant/lingbot-map-v2-base-streaming>.
