# joint7h: = joint7 except --eval-split-every 8 (Brush source: i%8==0 over images sorted by name go to eval only, removed from training). 899 of 7,192 held out.
# joint7: full joint1 images + merge34 start (reheaded init.ply), growth+refine default on, start-iter 0 -> 30000, 1920, SH2, max-splats 15M.
$ErrorActionPreference='Continue'
$t0=Get-Date
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint7\data' '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--eval-split-every' '8' '--export-every' '5000' '--export-path' 'C:\3DGS\final_v3\joint7h\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint7h.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint7h.log
