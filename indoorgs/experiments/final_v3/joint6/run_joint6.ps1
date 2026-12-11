# joint6: joint5 + prune only. Brush --help: refine-every = 'gaussians are replaced and densified', growth-stop-iter = 'after which splat growth stops'
# -> growth-stop-iter 30000 (= start, no growth) + refine-every default 200 (refinement/prune on). Same data (joint5/data), same lrs.
$ErrorActionPreference='Continue'
$t0=Get-Date
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint5\data' '--sh-degree' '2' '--max-resolution' '1920' '--total-steps' '33000' '--start-iter' '30000' '--lr-mean' '1e-06' '--lr-mean-end' '1e-06' '--lr-scale' '0.006' '--lr-scale-end' '0.006' '--growth-stop-iter' '30000' '--refine-every' '200' '--export-every' '33000' '--export-path' 'C:\3DGS\final_v3\joint6\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint6.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint6.log
