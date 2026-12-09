# merge34: merge33 with larger wall discs (1.0 x spacing) (fill_room_walls.py writes sections/<room>/fill/holes_backdrop.ply,
# old one kept as holes_backdrop_m31.ply). Merge settings unchanged.
cd C:\3DGS\repo\indoorgs
$IG = 'C:\3DGS\repo\.venv\Scripts\indoorgs.exe'
$D = 'C:\3DGS\final_v3'; $O = 'C:\3DGS\repo\indoorgs\experiments\final_v3\merge34'
$L = "$D\logs\progress.txt"; function Log($m) { "$(Get-Date -f HH:mm:ss) $m" | Add-Content $L }
Copy-Item "$D\project.yaml" "$O\project.yaml"
Move-Item "$D\merged" "$D\merged_m33_skip"; New-Item -ItemType Directory "$D\merged" | Out-Null
& $IG run $D --rerun merge --until merge *> "$D\logs\merge34.log"
Log "merge34 (room wall backdrop) exit $LASTEXITCODE"
Copy-Item "$D\merged\layout.json" "$O\layout_merge34.json"; Copy-Item "$D\logs\merge34.log" $O
