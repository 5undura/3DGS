# joint10: SfM-joint (sfmjoint/step2: corridor12+room3-6 linked, whole-building BA x2) points as init, no splat merge / no hand boxes.
# data = sfm_export.py (held-out eval_split.json removed: 6472 train imgs, 2.52M SfM points). 1920, SH2, 0 -> 30000, max-splats 15M, default growth/refine.
$ErrorActionPreference='Continue'
$t0=Get-Date
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint10\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '5000' '--export-path' 'C:\3DGS\final_v3\joint10\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint10.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint10.log
