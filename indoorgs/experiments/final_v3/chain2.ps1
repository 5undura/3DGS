# chain2 (after seeds_chain): evals of seed runs + joint10c_g, then joint14a / joint14b train + eval. Log: logs/chain2.log
$ErrorActionPreference='Continue'
$E='C:\3DGS\repo\indoorgs\experiments\final_v3'
$PY='C:/3DGS/repo/.venv/Scripts/python.exe'
$P='C:\3DGS\final_v3'
$L='C:/3DGS/final_v3/logs/chain2.log'
function Run-Eval($name,$ply,$data,$note){
  "== eval $name $(Get-Date)" | Out-File -Append $L
  & $PY "$E\sfmjoint\eval_all.py" --name $name --ply $ply --data "$P\sfmjoint\$data" --note $note *>&1 | Out-File -Append $L
}
Run-Eval 'joint10b_s2' "$P\joint10b_s2\out\export_30000.ply" 'eval_sfm' 'joint10b seed 2'
Run-Eval 'joint10b_s3' "$P\joint10b_s3\out\export_30000.ply" 'eval_sfm' 'joint10b seed 3'
Run-Eval 'joint9h_s2' "$P\joint9h_s2\out\export_30000.ply" 'eval_ref' 'joint9h seed 2'
Run-Eval 'joint10c_g' "$P\joint10c_g\building.ply" 'eval_sfm' 'joint10c + merge41 graft boxes moved by D_s (trained-on-heldout, favored)'
"== joint14a $(Get-Date)" | Out-File -Append $L
& "$E\joint14a\run_joint14a.ps1"
Run-Eval 'joint14a' "$P\joint14a\out\export_30000.ply" 'eval_sfm' 'joint10 but init opacity 0.5'
"== joint14b $(Get-Date)" | Out-File -Append $L
& "$E\joint14b\run_joint14b.ps1"
Run-Eval 'joint14b' "$P\joint14b\out\export_30000.ply" 'eval_sfm' 'joint10 but growth-stop-iter 25000'
"chain2 done $(Get-Date)" | Out-File -Append $L
