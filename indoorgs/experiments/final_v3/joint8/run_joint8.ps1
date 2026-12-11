# joint8: = joint7 except --max-splats 15M -> 10M (data joint7\data reused, init.ply = merge34 reheaded 13,304,104). joint7 note: full joint1 images + merge34 start (reheaded init.ply), growth+refine default on, start-iter 0 -> 30000, 1920, SH2, max-splats 15M.
$ErrorActionPreference='Continue'
$t0=Get-Date
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint7\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '10000000' '--export-every' '5000' '--export-path' 'C:\3DGS\final_v3\joint8\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint8.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint8.log
