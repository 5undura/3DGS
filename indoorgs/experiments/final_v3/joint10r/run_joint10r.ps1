# joint10r: = joint10 exactly (scratch from SfM points, 1920, SH2, 0 -> 30000, max-splats 15M, default growth) except poses = merge16 hand layout.
# data = make_data.py (joint9h images/poses, section SfM points moved by merged/layout.json, 2.67M). Isolates layout effect (Fable suggestion).
$ErrorActionPreference='Continue'
$t0=Get-Date
Set-Location 'C:\3DGS\final_v3\joint10r'
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint10r\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '5000' '--export-path' 'C:\3DGS\final_v3\joint10r\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint10r.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint10r.log
