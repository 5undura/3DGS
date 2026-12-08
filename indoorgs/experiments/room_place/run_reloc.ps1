# RoMa relocalization of rooms 3-6 against corridor12 (final_v3). Read-only on the project: no manual_offset is
# written (solve without --write-manual). Results -> experiments\final_v3\reloc, pushed at the end.
#   Start-Process powershell -WindowStyle Minimized -ArgumentList '-ExecutionPolicy Bypass -File experiments\room_place\run_reloc.ps1'
param(
  [string]$Py = '.venv\Scripts\python.exe',      # indoorgs venv (pairs, solve)
  [string]$V = 'C:\3DGS\venv_roma',               # RoMa venv (match only)
  [string]$D = 'C:\3DGS\final_v3',
  [string]$O = 'experiments\final_v3\reloc',
  [string[]]$Rooms = @('room6', 'room3', 'room4', 'room5')
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $O | Out-Null
$P = "$O\progress.txt"
function Log($s) { "$(Get-Date -Format HH:mm:ss) $s" | Tee-Object -Append $P }
$L = 'experiments\final_v3\layout_merge1.json'       # the layout corridor_match used (before any manual_offset)

# 1) RoMa venv (once): torch for the RTX 5090 (cu128 wheels), then romatch from PyPI
$VP = "$V\Scripts\python.exe"
if (-not (Test-Path $VP)) {
  Log "creating $V"
  & $Py -m venv $V
  & $VP -m pip install -q --upgrade pip *> "$O\pip.log"
  & $VP -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 *>> "$O\pip.log"
  Log "torch install exit $LASTEXITCODE"
  & $VP -m pip install romatch --extra-index-url https://download.pytorch.org/whl/cu128 *>> "$O\pip.log"
  Log "romatch install exit $LASTEXITCODE"
}
$chk = & $VP -c "import torch, romatch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', [n for n in dir(romatch) if n.startswith('roma')])" 2>&1
Log "venv check: $chk"
if ($chk -notmatch 'True') { Log 'STOP: torch has no CUDA in the RoMa venv (see pip.log)'; exit 2 }

# 2) per room: pairs -> match -> solve (room3/room6 = known answers, with fake +-2.8 candidates as negative control)
foreach ($r in $Rooms) {
  $out = "$O\$r"
  $fake = if ($r -in @('room3', 'room6')) { @('--fake-shift', '2.8') } else { @() }
  & $Py experiments\room_place\learned_reloc.py pairs --project $D --room $r --match-json "experiments\final_v3\match2\$r.json" --layout $L --out $out @fake *> "$O\${r}_pairs.log"
  Log "$r pairs exit $LASTEXITCODE : $(Get-Content "$O\${r}_pairs.log" | Select -First 1)"
  if ($LASTEXITCODE -ne 0) { continue }
  $t = Get-Date
  & $VP experiments\room_place\learned_reloc.py match --pairs "$out\pairs.json" *> "$O\${r}_match.log"
  Log "$r match exit $LASTEXITCODE ($([int]((Get-Date) - $t).TotalMinutes) min) : $(Get-Content "$O\${r}_match.log" | Select -Last 1)"
  & $Py experiments\room_place\learned_reloc.py solve --pairs "$out\pairs.json" *> "$O\${r}_solve.log"
  Log "$r solve exit $LASTEXITCODE : $(Get-Content "$O\${r}_solve.log" | Select -Last 1)"
}

# 3) push the small outputs (pairs.json, solve json/log, match pictures; not the npz matches)
git pull -q origin indoorgs
$files = @(Get-ChildItem "$O\*" -File -Include *.txt, *.log) + @(Get-ChildItem $O -Recurse -File -Include pairs.json, *_reloc.json, *_matches.png)
git add -f ($files | ForEach-Object { $_.FullName })
git -c user.name=5undura -c user.email=117696168+5undura@users.noreply.github.com commit -qm "final_v3 reloc: RoMa relocalization rooms 3-6 (no manual_offset written)"
git push -q origin HEAD:indoorgs
Log "pushed (exit $LASTEXITCODE)"
