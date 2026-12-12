# PC_CHECKLIST 5-7/8: indoorgs link -> joint -> qa on a hardlinked copy of final_v3 (C:\3DGS\final_v3_pipe), after chain4 (4th round) ends.
$L='C:/3DGS/final_v3/logs/chain_pipe.log'
while(-not ((Test-Path C:/3DGS/v4_up/chain4.log) -and (Select-String -Path C:/3DGS/v4_up/chain4.log -Pattern 'chain4 done|no result' -Quiet))){ Start-Sleep 60 }
"== indoorgs run start $(Get-Date)" | Out-File -Append $L
Set-Location C:\3DGS\final_v3_pipe
& C:/3DGS/repo/.venv/Scripts/indoorgs.exe run C:\3DGS\final_v3_pipe *>&1 | Out-File -Append $L
"indoorgs run exit $LASTEXITCODE $(Get-Date)" | Out-File -Append $L
& C:/3DGS/repo/.venv/Scripts/indoorgs.exe status C:\3DGS\final_v3_pipe *>&1 | Out-File -Append $L
"chain_pipe done $(Get-Date)" | Out-File -Append $L
