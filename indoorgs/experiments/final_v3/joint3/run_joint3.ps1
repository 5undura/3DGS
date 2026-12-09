# joint3: = joint1 but geometry frozen (lr mean/scale/rotation/opacity 1e-12, colour lrs default); merge31 building fine-tuned 3000 iters on ALL sections' images (building coords), growth/prune off
$ErrorActionPreference='Continue'
& 'C:/tools/brush/brush_app.exe' 'C:\3DGS\final_v3\joint\data' '--sh-degree' '2' '--max-resolution' '1920' '--total-steps' '33000' '--start-iter' '30000' '--lr-mean' '1e-12' '--lr-mean-end' '1e-12' '--lr-scale' '1e-12' '--lr-scale-end' '1e-12' '--lr-rotation' '1e-12' '--lr-opac' '1e-12' '--growth-stop-iter' '30000' '--refine-every' '33001' '--export-every' '33000' '--export-path' 'C:\3DGS\final_v3\joint\out3' *>&1 | Tee-Object C:/3DGS/final_v3/logs/joint3.log
"exit $LASTEXITCODE" | Tee-Object -Append C:/3DGS/final_v3/logs/joint3.log
