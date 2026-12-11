# sequential train-view PSNR (joint5/run_eval.ps1) for joint9 and merge45/47/48/49
for pair in "joint9 C:/3DGS/final_v3/joint9/out/export_30000.ply" "merge45 C:/3DGS/final_v3/merged_m45/building.ply" "merge48 C:/3DGS/final_v3/merged_m48/building.ply" "merge47 C:/3DGS/final_v3/merged_m47/building.ply" "merge49 C:/3DGS/final_v3/merged_m49/building.ply"; do
  set -- $pair
  powershell -NoProfile -ExecutionPolicy Bypass -File C:/3DGS/repo/indoorgs/experiments/final_v3/joint5/run_eval.ps1 -Name $1 -Ply $2 > /dev/null 2>&1
  echo "$1 $(iconv -f UTF-16LE -t UTF-8 C:/3DGS/final_v3/eval/$1/psnr.json 2>/dev/null | tr -d '\r\n' || cat C:/3DGS/final_v3/eval/$1/psnr.json)"
done
