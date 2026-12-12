# joint14b: = joint10 exactly (same data folder: SfM layout, SfM points start, held-out removed, 1920/SH2/30000/15M) except
# --growth-stop-iter 25000 (default 15000; joint10 stopped growing at 15000 with 10.57M splats).
$ErrorActionPreference='Continue'
$t0=Get-Date
$P='C:\3DGS\final_v3'
New-Item -ItemType Directory -Force "$P\joint14b" | Out-Null
Set-Location "$P\joint14b"
& 'C:/tools/brush/brush_app.exe' "$P\joint10\data" '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--growth-stop-iter' '25000' '--export-every' '30000' '--export-path' "$P\joint14b\out" *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint14b.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint14b.log
