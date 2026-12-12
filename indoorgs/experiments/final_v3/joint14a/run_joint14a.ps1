# joint14a: = joint10 exactly (SfM layout, SfM points start, held-out removed, 1920/SH2/30000/15M, default growth) except
# initial opacity raised to 0.5 (logit 0). Brush has no init-opacity option -> init.ply = Brush's own step-1 init export with opacity set (make_init.py).
$ErrorActionPreference='Continue'
$t0=Get-Date
$P='C:\3DGS\final_v3'
New-Item -ItemType Directory -Force "$P\joint14a_init" | Out-Null
Set-Location "$P\joint14a_init"
# 1) Brush default init from SfM points, exported after 1 step with all learning rates 1e-12, no growth/refine
& 'C:/tools/brush/brush_app.exe' "$P\joint10\data" '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '1' '--max-splats' '15000000' '--lr-mean' '1e-12' '--lr-mean-end' '1e-12' '--lr-scale' '1e-12' '--lr-scale-end' '1e-12' '--lr-rotation' '1e-12' '--lr-opac' '1e-12' '--lr-coeffs-dc' '1e-12' '--growth-stop-iter' '0' '--refine-every' '99999' '--export-every' '1' '--export-path' "$P\joint14a_init\out" *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint14a_init.log
$ex = Get-ChildItem "$P\joint14a_init\out\export_*.ply" | Select-Object -Last 1
& 'C:/3DGS/repo/.venv/Scripts/python.exe' 'C:\3DGS\repo\indoorgs\experiments\final_v3\joint14a\make_init.py' $ex.FullName "$P\joint10\data" "$P\joint14a\data" *>&1 | Tee-Object -Append C:/3DGS/final_v3/logs/joint14a_init.log
# 2) train
Set-Location "$P\joint14a"
& 'C:/tools/brush/brush_app.exe' "$P\joint14a\data" '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '30000' '--export-path' "$P\joint14a\out" *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint14a.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint14a.log
