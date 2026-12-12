# joint10c: = joint10b exactly (SfM layout, init = merge34 splats moved to SfM layout) but ALL 7192 images (held-out included) -> adoption candidate.
# data = joint10a/data images+sparse (hard links) + joint10b/data/init.ply.
$ErrorActionPreference='Continue'
$t0=Get-Date
Set-Location 'C:\3DGS\final_v3\joint10c'
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint10c\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '5000' '--export-path' 'C:\3DGS\final_v3\joint10c\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint10c.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint10c.log
