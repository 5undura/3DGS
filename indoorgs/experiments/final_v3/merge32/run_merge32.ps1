# merge32: merge31 + flatten wall faces and split long splats on both sides of hub-shared walls
cd C:\3DGS\repo\indoorgs
$IG = 'C:\3DGS\repo\.venv\Scripts\indoorgs.exe'
$D = 'C:\3DGS\final_v3'; $O = 'C:\3DGS\repo\indoorgs\experiments\final_v3\merge32'
New-Item -ItemType Directory -Force $O | Out-Null
Copy-Item "$Dproject.yaml" "$Oproject.yaml" -ErrorAction SilentlyContinue; $L = "$D\logs\progress.txt"; function Log($m) { "$(Get-Date -f HH:mm:ss) $m" | Add-Content $L }
foreach ($r in 'room3','room4','room5','room6') { Copy-Item "$D\sections\$r\manual_offset.json" "$O\manual_offset_$r.json" }
Move-Item "$D\merged" "$D\merged_m31_skip"; New-Item -ItemType Directory "$D\merged" | Out-Null
& $IG run $D --rerun merge --until merge *> "$D\logs\merge32.log"
Log "merge32 (flatten) exit $LASTEXITCODE"
Copy-Item "$D\merged\layout.json" "$O\layout_merge32.json"; Copy-Item "$D\logs\merge32.log" $O
