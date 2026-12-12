# step 1 chain: run seed repeats one after another
foreach($r in 'joint10b_s2','joint10b_s3','joint9h_s2'){ & "$PSScriptRoot\$r\run_$r.ps1" }
"chain done $(Get-Date)" | Out-File -Append C:/3DGS/final_v3/logs/seeds_chain.log
