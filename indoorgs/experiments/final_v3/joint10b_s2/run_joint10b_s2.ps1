# joint10b_s2: = joint10b exactly (same data folder), only --seed 2 (default 42). export only at 30000 (disk).
$ErrorActionPreference='Continue'
$t0=Get-Date
New-Item -ItemType Directory -Force 'C:\3DGS\final_v3\joint10b_s2' | Out-Null
Set-Location 'C:\3DGS\final_v3\joint10b_s2'
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint10b\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--seed' '2' '--export-every' '30000' '--export-path' 'C:\3DGS\final_v3\joint10b_s2\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint10b_s2.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint10b_s2.log
