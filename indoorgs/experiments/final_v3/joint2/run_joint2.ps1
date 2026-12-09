# joint2: = joint1 but lr_scale 6e-3 -> 1e-3; merge31 building fine-tuned 3000 iters on ALL sections' images (building coords), growth/prune off
$ErrorActionPreference='Continue'
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint\data' '--sh-degree' '2' '--max-resolution' '1920' '--total-steps' '33000' '--start-iter' '30000' '--lr-mean' '1e-06' '--lr-mean-end' '1e-06' '--lr-scale' '0.001' '--lr-scale-end' '0.001' '--growth-stop-iter' '30000' '--refine-every' '33001' '--export-every' '33000' '--export-path' 'C:\3DGS\final_v3\joint\out2' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint2.log
"exit $LASTEXITCODE" | Tee-Object -Append C:/3DGS/final_v3/logs/joint2.log
