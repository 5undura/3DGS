# merge19: merge18 + rooms grow first into doorways (door_head_m 0.25)
cd C:\3DGS\repo\indoorgs
$IG = 'C:\3DGS\repo\.venv\Scripts\indoorgs.exe'
$D = 'C:\3DGS\final_v3'; $O = 'C:\3DGS\repo\indoorgs\experiments\final_v3\merge19'
New-Item -ItemType Directory -Force $O | Out-Null
Copy-Item "$Dproject.yaml" "$Oproject.yaml" -ErrorAction SilentlyContinue; $L = "$D\logs\progress.txt"; function Log($m) { "$(Get-Date -f HH:mm:ss) $m" | Add-Content $L }
foreach ($r in 'room3','room4','room5','room6') { Copy-Item "$D\sections\$r\manual_offset.json" "$O\manual_offset_$r.json" }
Move-Item "$D\merged" "$D\merged_m18_skip"; New-Item -ItemType Directory "$D\merged" | Out-Null
& $IG run $D --rerun merge --until merge *> "$D\logs\merge19.log"
Log "merge19 (merge18 + door_head_m 0.25) exit $LASTEXITCODE"
Copy-Item "$D\merged\layout.json" "$O\layout_merge19.json"; Copy-Item "$D\logs\merge19.log" $O
