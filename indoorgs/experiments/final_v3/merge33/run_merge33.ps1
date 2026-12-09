# merge33: merge31 + fitted wall backdrop in rooms (fill_room_walls.py writes sections/<room>/fill/holes_backdrop.ply,
# old one kept as holes_backdrop_m31.ply). Merge settings unchanged.
cd C:\3DGS\repo\indoorgs
$IG = 'C:\3DGS\repo\.venv\Scripts\indoorgs.exe'
$D = 'C:\3DGS\final_v3'; $O = 'C:\3DGS\repo\indoorgs\experiments\final_v3\merge33'
$L = "$D\logs\progress.txt"; function Log($m) { "$(Get-Date -f HH:mm:ss) $m" | Add-Content $L }
Copy-Item "$D\project.yaml" "$O\project.yaml"
Move-Item "$D\merged" "$D\merged_m31_skip"; New-Item -ItemType Directory "$D\merged" | Out-Null
& $IG run $D --rerun merge --until merge *> "$D\logs\merge33.log"
Log "merge33 (room wall backdrop) exit $LASTEXITCODE"
Copy-Item "$D\merged\layout.json" "$O\layout_merge33.json"; Copy-Item "$D\logs\merge33.log" $O
