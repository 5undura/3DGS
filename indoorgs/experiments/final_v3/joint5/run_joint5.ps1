# joint5: merge34 building fine-tuned 3000 iters on door-near cameras only (build_joint_subset.py --near-doors 2.5), growth/prune off (= joint1 options)
$ErrorActionPreference='Continue'
$t0=Get-Date
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint5\data' '--sh-degree' '2' '--max-resolution' '1920' '--total-steps' '33000' '--start-iter' '30000' '--lr-mean' '1e-06' '--lr-mean-end' '1e-06' '--lr-scale' '0.006' '--lr-scale-end' '0.006' '--growth-stop-iter' '30000' '--refine-every' '33001' '--export-every' '33000' '--export-path' 'C:\3DGS\final_v3\joint5\out' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint5.log
"exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Tee-Object -Append C:/3DGS/final_v3/logs/joint5.log
