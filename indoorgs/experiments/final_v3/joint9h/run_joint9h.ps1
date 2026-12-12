# joint9h: = joint9 exactly, only held-out (sfmjoint/eval_split.json, 720 imgs) removed (make_data.py). fair control for joint10.
# joint9: = joint7 except init.ply opacity logit clamped to <=15. 1920, SH2, 0 -> 30000, max-splats 15M, default growth/refine.
$ErrorActionPreference='Continue'
$t0=Get-Date
Set-Location 'C:\3DGS\final_v3\joint9h'
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint9h\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '5000' '--export-path' 'C:\3DGS\final_v3\joint9h\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint9h.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint9h.log
