# joint9: = joint7 except init.ply opacity logit clamped to <=15 (joint9/clamp_init.py, 42,053 splats). images/sparse = same joint data.
# joint7: full joint1 images + merge34 start (reheaded init.ply), growth+refine default on, start-iter 0 -> 30000, 1920, SH2, max-splats 15M.
$ErrorActionPreference='Continue'
$t0=Get-Date
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint9\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '5000' '--export-path' 'C:\3DGS\final_v3\joint9\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint9.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint9.log
