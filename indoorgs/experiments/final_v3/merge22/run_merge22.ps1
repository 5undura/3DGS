# merge22: merge21 + bounds curtain (two opaque layers on room boundaries with wall on both sides, doors left open)
cd C:\3DGS\repo\indoorgs
$IG = 'C:\3DGS\repo\.venv\Scripts\indoorgs.exe'
$D = 'C:\3DGS\final_v3'; $O = 'C:\3DGS\repo\indoorgs\experiments\final_v3\merge22'
New-Item -ItemType Directory -Force $O | Out-Null
Copy-Item "$Dproject.yaml" "$Oproject.yaml" -ErrorAction SilentlyContinue; $L = "$D\logs\progress.txt"; function Log($m) { "$(Get-Date -f HH:mm:ss) $m" | Add-Content $L }
foreach ($r in 'room3','room4','room5','room6') { Copy-Item "$D\sections\$r\manual_offset.json" "$O\manual_offset_$r.json" }
Move-Item "$D\merged" "$D\merged_m21_skip"; New-Item -ItemType Directory "$D\merged" | Out-Null
& $IG run $D --rerun merge --until merge *> "$D\logs\merge22.log"
Log "merge22 (curtain) exit $LASTEXITCODE"
Copy-Item "$D\merged\layout.json" "$O\layout_merge22.json"; Copy-Item "$D\logs\merge22.log" $O
