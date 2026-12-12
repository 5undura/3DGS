# chain3: eval joint10c_p, then step 4 (4th-round SfM link, sfmjoint_v4/sfm_link_v4.py). Logs: logs/chain3.log, C:\3DGS\v4_up\sfmlink\sfm_link.log
$ErrorActionPreference='Continue'
$E='C:\3DGS\repo\indoorgs\experiments\final_v3'
$PY='C:/3DGS/repo/.venv/Scripts/python.exe'
$L='C:/3DGS/final_v3/logs/chain3.log'
"== eval joint10c_p $(Get-Date)" | Out-File -Append $L
& $PY "$E\sfmjoint\eval_all.py" --name joint10c_p --ply 'C:\3DGS\final_v3\joint10c_p\building.ply' --data 'C:\3DGS\final_v3\sfmjoint\eval_sfm' --note 'joint10c - opacity<0.1 (merge51 recipe; trained-on-heldout, favored)' *>&1 | Out-File -Append $L
"== v4 sfm link $(Get-Date)" | Out-File -Append $L
& $PY "$E\sfmjoint_v4\sfm_link_v4.py" --src C:/3DGS/v4_up/src --work C:/3DGS/v4_up/sfmlink --ref 2 *>&1 | Out-File -Append $L
"chain3 done $(Get-Date)" | Out-File -Append $L
