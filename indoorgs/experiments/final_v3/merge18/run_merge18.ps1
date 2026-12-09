# merge18: merge17 + owner map v2 (thin wall lines not filled, edges given back along own floor only, conflicts by walk distance + camera vote)
cd C:\3DGS\repo\indoorgs
$IG = 'C:\3DGS\repo\.venv\Scripts\indoorgs.exe'
$D = 'C:\3DGS\final_v3'; $O = 'C:\3DGS\repo\indoorgs\experiments\final_v3\merge18'
New-Item -ItemType Directory -Force $O | Out-Null
Copy-Item "$Dproject.yaml" "$Oproject.yaml" -ErrorAction SilentlyContinue; $L = "$D\logs\progress.txt"; function Log($m) { "$(Get-Date -f HH:mm:ss) $m" | Add-Content $L }
foreach ($r in 'room3','room4','room5','room6') { Copy-Item "$D\sections\$r\manual_offset.json" "$O\manual_offset_$r.json" }
Move-Item "$D\merged" "$D\merged_m17_skip"; New-Item -ItemType Directory "$D\merged" | Out-Null
& $IG run $D --rerun merge --until merge *> "$D\logs\merge18.log"
Log "merge18 (owner map v2: thin-wall holes kept, geodesic give-back, walk-distance conflicts) exit $LASTEXITCODE"
Copy-Item "$D\merged\layout.json" "$O\layout_merge18.json"; Copy-Item "$D\logs\merge18.log" $O
