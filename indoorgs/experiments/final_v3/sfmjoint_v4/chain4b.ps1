# chain4 retry: init capped to 13M (cap_init.py; Brush 0.3.0 dies past 65535*256 = 16.77M splats). train + eval only.
$ErrorActionPreference='Continue'
$E='C:\3DGS\repo\indoorgs\experiments\final_v3'
$PY='C:/3DGS/repo/.venv/Scripts/python.exe'
$V='C:\3DGS\v4_up'
$L="$V\chain4.log"
foreach($r in @(@('joint10b_v4','eval_sfm','4th: SfM link layout + section Brush PLYs moved (joint10b recipe), init capped 13M'), @('joint9h_v4','eval_ref','4th: layout_v4 hand layout + section Brush PLYs (control), init capped 13M'))){
  $n=$r[0]
  "== train $n (13M init) $(Get-Date)" | Out-File -Append $L
  Set-Location "$V\$n"
  $t0=Get-Date
  $env:RUST_BACKTRACE='0'
  & 'C:/tools/brush/brush_app.exe' "$V\$n\data" '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '30000' '--export-path' "$V\$n\out" *>&1 | Out-File "$V\$n\brush_b.log"
  "train $n exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Out-File -Append $L
  & $PY "$E\sfmjoint\eval_all.py" --name $n --ply "$V\$n\out\export_30000.ply" --data "$V\$($r[1])" --split "$E\sfmjoint_v4\eval_split_v4.json" --work-root "$V\eval" --out-dir "$E\sfmjoint_v4" --no-doors --note $r[2] *>&1 | Out-File -Append $L
}
"chain4b done $(Get-Date)" | Out-File -Append $L
