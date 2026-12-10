# 학습 시점 PSNR (joint2 때와 같은 방식): 결과 PLY 를 init 으로, 전체 7,192장 중 8장마다 1장 렌더 (학습률 1e-12, 1스텝), 구간별 PSNR
# merged PLY 머리말 'Vertical axis: see layout.json' 은 Brush 가 다른 축으로 읽어 흐린 렌더가 됨 (merge41 PSNR 13.8)
# -> 항상 Brush 머리말로 바꾼 사본을 init 으로 씀 (rehead_for_brush.py). 끝나면 사본·export 지움.
param([string]$Name, [string]$Ply)
$E = "C:\3DGS\final_v3\eval\$Name"
New-Item -ItemType Directory -Force "$E\data" | Out-Null
$env:PYTHONPATH = ''
if (-not (Test-Path "$E\data\init.ply")) { & 'C:/3DGS/repo/.venv/Scripts/python.exe' 'C:/3DGS/repo/indoorgs/experiments/final_v3/joint5/rehead_for_brush.py' $Ply "$E\data\init.ply" }
if (-not (Test-Path "$E\data\images")) { cmd /c mklink /J "$E\data\images" "C:\3DGS\final_v3\joint\data\images" | Out-Null }
if (-not (Test-Path "$E\data\sparse")) { cmd /c mklink /J "$E\data\sparse" "C:\3DGS\final_v3\joint\data\sparse" | Out-Null }
& 'C:/tools/brush/brush_app.exe' "$E\data" '--sh-degree' '2' '--max-resolution' '1920' '--total-steps' '30001' '--start-iter' '30000' '--lr-mean' '1e-12' '--lr-mean-end' '1e-12' '--lr-scale' '1e-12' '--lr-scale-end' '1e-12' '--lr-rotation' '1e-12' '--lr-opac' '1e-12' '--lr-coeffs-dc' '1e-12' '--growth-stop-iter' '0' '--refine-every' '99999' '--eval-split-every' '8' '--eval-every' '1' '--eval-save-to-disk' '--export-every' '99999' '--export-path' "$E\out" *>&1 | Out-Null
& 'C:/3DGS/lingbot/.venv/Scripts/python.exe' 'C:/3DGS/repo/indoorgs/experiments/final_v3/joint5/eval_psnr.py' "$E\out\eval_30001" 'C:\3DGS\final_v3\joint\data\images' | Tee-Object "$E\psnr.json"
Remove-Item -ErrorAction SilentlyContinue "$E\out\export_30001.ply", "$E\data\init.ply"
