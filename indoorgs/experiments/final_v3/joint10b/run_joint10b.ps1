# joint10b: = joint10 exactly (SfM layout, held-out removed, 1920/SH2/30000/15M) except init = joint9 init.ply (merge34 splats) moved per section to SfM layout (make_init.py).
# Combines both gains: SfM layout (+0.49) and solid splat init (+0.23 on hand layout). Fable suggested opacity loss but Brush default opac-loss-weight is 1e-9 (already ~0).
$ErrorActionPreference='Continue'
$t0=Get-Date
Set-Location 'C:\3DGS\final_v3\joint10b'
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint10b\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '5000' '--export-path' 'C:\3DGS\final_v3\joint10b\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint10b.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint10b.log
