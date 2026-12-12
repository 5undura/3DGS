# joint10a: = joint10 exactly (SfM layout, SfM points, scratch) but ALL 7192 images (held-out included) -> adoption candidate (eval favored like joint9).
# data = sfm_export.py with empty split.
$ErrorActionPreference='Continue'
$t0=Get-Date
Set-Location 'C:\3DGS\final_v3\joint10a'
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint10a\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '5000' '--export-path' 'C:\3DGS\final_v3\joint10a\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint10a.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint10a.log
