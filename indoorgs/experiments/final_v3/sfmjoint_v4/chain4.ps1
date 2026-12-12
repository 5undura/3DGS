# step 4 (4th round) after sfm_link_v4: export -> eval data -> init (SfM / hand) -> train joint10b_v4 / joint9h_v4 -> eval.
# 4th data only (C:\3DGS\v4_up). Brush settings = 5th joint10b (1920, SH2, 30000, 15M cap, default growth). Log: C:\3DGS\v4_up\chain4.log
$ErrorActionPreference='Continue'
$E='C:\3DGS\repo\indoorgs\experiments\final_v3'
$PY='C:/3DGS/repo/.venv/Scripts/python.exe'
$V='C:\3DGS\v4_up'
$L="$V\chain4.log"
while(-not (Select-String -Path C:/3DGS/final_v3/logs/chain3.log -Pattern 'chain3 done' -Quiet)){ Start-Sleep 60 }
if(-not (Test-Path "$V\sfmlink\result.json")){ "no result.json -> stop $(Get-Date)" | Out-File -Append $L; exit 1 }
"== export $(Get-Date)" | Out-File -Append $L
& $PY "$E\sfmjoint\sfm_export.py" "$V\sfmlink" "$V\sfmlink\building" "$V\joint10b_v4\data" --ref 2 --split "$E\sfmjoint_v4\eval_split_v4.json" --project "$V\proj" *>&1 | Out-File -Append $L
& $PY "$E\sfmjoint_v4\make_init_v4.py" "$V\sfmlink" "$V\joint10b_v4\data" *>&1 | Out-File -Append $L
& $PY "$E\sfmjoint_v4\make_init_v4.py" "$V\sfmlink" "$V\joint9h_v4\data" hand "$V\joint10b_v4\data" *>&1 | Out-File -Append $L
& $PY "$E\sfmjoint\build_eval_data.py" "$V\proj" "$E\sfmjoint_v4\eval_split_v4.json" "$V\eval_sfm" --poses "$V\sfmlink\building\sparse\0" *>&1 | Out-File -Append $L
& $PY "$E\sfmjoint\build_eval_data.py" "$V\proj" "$E\sfmjoint_v4\eval_split_v4.json" "$V\eval_ref" --poses ref *>&1 | Out-File -Append $L
foreach($r in @(@('joint10b_v4','eval_sfm','4th: SfM link layout + section Brush PLYs moved (joint10b recipe)'), @('joint9h_v4','eval_ref','4th: layout_v4 hand layout + section Brush PLYs (control)'))){
  $n=$r[0]
  "== train $n $(Get-Date)" | Out-File -Append $L
  New-Item -ItemType Directory -Force "$V\$n" | Out-Null
  Set-Location "$V\$n"
  $t0=Get-Date
  & 'C:/tools/brush/brush_app.exe' "$V\$n\data" '--sh-degree' '2' '--max-resolution' '1920' '--start-iter' '0' '--total-steps' '30000' '--max-splats' '15000000' '--export-every' '30000' '--export-path' "$V\$n\out" *>&1 | Out-File "$V\$n\brush.log"
  "train $n exit $LASTEXITCODE minutes $([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Out-File -Append $L
  & $PY "$E\sfmjoint\eval_all.py" --name $n --ply "$V\$n\out\export_30000.ply" --data "$V\$($r[1])" --split "$E\sfmjoint_v4\eval_split_v4.json" --work-root "$V\eval" --out-dir "$E\sfmjoint_v4" --no-doors --note $r[2] *>&1 | Out-File -Append $L
}
"chain4 done $(Get-Date)" | Out-File -Append $L
