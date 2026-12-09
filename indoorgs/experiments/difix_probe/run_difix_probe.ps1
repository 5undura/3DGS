# Difix probe on the final_v3 building (no training): 20 most see-through eye-level views -> Difix -> comparison sheets.
# Reads the project only. Results -> experiments\final_v3\difix_probe, pushed at the end.
#   Start-Process powershell -WindowStyle Minimized -ArgumentList '-ExecutionPolicy Bypass -File experiments\difix_probe\run_difix_probe.ps1'
param(
  [string]$Py = '.venv\Scripts\python.exe',      # indoorgs venv (views: CPU render)
  [string]$V = 'C:\3DGS\venv_difix',              # Difix venv (fix)
  [string]$Src = 'C:\3DGS\Difix3D',               # Difix3D repo clone
  [string]$D = 'C:\3DGS\final_v3',
  [string]$O = 'experiments\final_v3\difix_probe'
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $O | Out-Null
$P = "$O\progress.txt"
function Log($s) { "$(Get-Date -Format HH:mm:ss) $s" | Tee-Object -Append $P }

# 1) Difix venv (once): torch cu128 for the RTX 5090, then Difix3D requirements without torch/xformers pins
$VP = "$V\Scripts\python.exe"
if (-not (Test-Path $Src)) { git clone -q https://github.com/nv-tlabs/Difix3D.git $Src; Log "clone exit $LASTEXITCODE" }
if (-not (Test-Path $VP)) {
  Log "creating $V"
  & $Py -m venv $V
  & $VP -m pip install -q --upgrade pip *> "$O\pip.log"
  & $VP -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 *>> "$O\pip.log"
  Log "torch install exit $LASTEXITCODE"
  Get-Content "$Src\requirements.txt" | Where-Object { $_ -notmatch '^\s*(torch|torchvision|xformers)\b' } | Set-Content "$O\req_difix.txt"
  & $VP -m pip install -r "$O\req_difix.txt" --extra-index-url https://download.pytorch.org/whl/cu128 *>> "$O\pip.log"
  Log "difix requirements exit $LASTEXITCODE"
}
$chk = & $VP -c "import torch, diffusers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', diffusers.__version__)" 2>&1
Log "venv check: $chk"
if ($chk -notmatch 'True') { Log 'STOP: no CUDA torch / diffusers in the Difix venv (see pip.log)'; exit 2 }

# 2) views (CPU, ~10-30 min) and Difix (GPU, a few minutes)
& $Py experiments\difix_probe\difix_probe.py views --ply "$D\merged\building.ply" --layout "$D\merged\layout.json" --project $D --out $O *> "$O\views.log"
Log "views exit $LASTEXITCODE : $(Get-Content "$O\views.log" | Select -Last 1)"
& $VP experiments\difix_probe\difix_probe.py fix --views $O --difix-src "$Src\src" *> "$O\fix.log"
Log "fix exit $LASTEXITCODE : $(Get-Content "$O\fix.log" | Select -Last 1)"
& $VP experiments\difix_probe\difix_probe.py fix --views "$O" --difix-src "$Src\src" --no-ref *> "$O\fix_noref.log"
Log "fix (no reference) exit $LASTEXITCODE"

# 3) push sheets, numbers, logs (not the single renders)
git pull -q origin indoorgs
$files = @(Get-ChildItem "$O\*" -File -Include *.txt, *.log, *.json, sheet*.png)
git add -f ($files | ForEach-Object { $_.FullName })
git -c user.name=5undura -c user.email=117696168+5undura@users.noreply.github.com commit -qm "final_v3 difix_probe: Difix on 20 see-through views (no training)"
git push -q origin HEAD:indoorgs
Log "pushed (exit $LASTEXITCODE)"
