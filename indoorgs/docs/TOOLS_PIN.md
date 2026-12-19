# External tool pins

IndoorGS was built and measured with these exact builds. `indoorgs check` checks the version numbers;
`indoorgs check <project> --verify` also hashes the configured `colmap.exe` / `brush_app.exe` and compares them with the
program hashes below (a warning if they differ). When `tools.colmap` is the zip's `COLMAP.bat` (what `init` and
`get-tools` set on Windows), the `bin/colmap.exe` it starts is hashed. The zip SHA256 lets you check the download itself. Hashes were taken on 2026-12-16: the zips were downloaded again from the
release pages, and each zip hash equals the `digest` GitHub shows for that release asset.
`indoorgs get-tools` downloads exactly these files and refuses to unpack one whose SHA256 differs (the pins are in
`src/indoorgs/get_tools.py`; a test checks they match this page).

| Name | Version | URL | File | SHA256 | License |
|---|---|---|---|---|---|
| COLMAP | 4.2.1 (Windows, CUDA) | https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip | `colmap-x64-windows-cuda.zip` (414,666,626 B) | `e9c5cbd84c2ea986d2e970a2473fc2d2e6b34a2cdcf5d3df2765c319a63af881` | BSD-3-Clause ("new BSD", `COPYING.txt`; dependencies have their own licenses) |
| COLMAP | 4.2.1 (Windows, CUDA) | same zip | `bin/colmap.exe` inside it | `9418a14c93d4a5eec5eb33ebf48a917403b5faa7ab5d2232f23e50c206d9e427` | same |
| Brush | 0.3.0 (Windows) | https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-x86_64-pc-windows-msvc.zip | `brush-app-x86_64-pc-windows-msvc.zip` (158,791,348 B) | `b68e3e9cf052d51bf3ee30776fa5a364de7f2ba13b58443128ff797bb7bcfcd6` | Apache-2.0 |
| Brush | 0.3.0 (Windows) | same zip | `brush_app.exe` inside it | `37e46cbf808b9983dd15a5f9a25328dbe43e7e06d53c4f59fbeaeb10e3a5b34a` | same |

The `colmap.exe` and `brush_app.exe` used for the measurements in this repository (Windows, RTX 5090) have
the same hashes as the files in these zips.

Other files on the same release pages (not used on Windows):
- COLMAP 4.2.1 `colmap-x64-windows-nocuda.zip` `c493d88cb4a43f21afba42cb55bf786e5434a0420e73db0ba1454c5d8b3686ae`
  (no GPU SIFT, much slower)
- Brush 0.3.0 Linux `brush-app-x86_64-unknown-linux-gnu.tar.xz`
  `4f0f9a8785d1951c62df26aae247c02c5bba32b00f40b06df4e1c9b867399e20`

Check a download (PowerShell):
```
Get-FileHash .\colmap-x64-windows-cuda.zip -Algorithm SHA256
```

## Linux

Not yet run end to end with real tools on Linux (the test suite runs there with fake tools). What to install:

- **COLMAP 4.2.1**: the release page has Windows zips only, and distribution packages are usually older (3.x). Build
  the `4.2.1` tag from source with CUDA, following COLMAP's own install guide (colmap.github.io/install.html, "Linux"):
  ```
  git clone --branch 4.2.1 --depth 1 https://github.com/colmap/colmap.git
  cd colmap && mkdir build && cd build
  cmake .. -GNinja -DCMAKE_CUDA_ARCHITECTURES=native
  ninja && sudo ninja install        # or set tools.colmap to build/src/colmap/exe/colmap
  ```
  The dependency list (apt packages) is on that page. COLMAP also publishes a Docker image (see its README); point
  `tools.colmap` at a small wrapper script that runs it with the project folder mounted.
- **Brush 0.3.0**: `brush-app-x86_64-unknown-linux-gnu.tar.xz` above. Unpack it; the program is `brush_app`.

Tools are found automatically on PATH and in `~/tools`, `/opt` and `~/.local/bin` (depth 4); other folders:
`indoorgs init <project> --search <folder>` or `tools:` in project.yaml.

Check a download (Linux):
```
sha256sum brush-app-x86_64-unknown-linux-gnu.tar.xz
```
