param(
  [Parameter(Mandatory=$true)][string]$Frozen,
  [Parameter(Mandatory=$true)][string]$Execution,
  [Parameter(Mandatory=$true)][string]$Analysis,
  [Parameter(Mandatory=$true)][string]$ExistingCpu,
  [Parameter(Mandatory=$true)][string]$Public
)
$ErrorActionPreference = "Stop"
$r = (Resolve-Path (Join-Path $PSScriptRoot "../../..")).Path
$python = Join-Path $r ".venv/Scripts/python.exe"
$cpu = Join-Path $r ".venv_flamapy/Scripts/python.exe"
$plot = Join-Path $r ".venv_rq4/Scripts/python.exe"
if (Test-Path -LiteralPath $Execution) { throw "Execution directory already exists; no retry." }
if (Test-Path -LiteralPath $Analysis) { throw "Analysis directory already exists." }
if (Test-Path Env:CUDA_VISIBLE_DEVICES) { Remove-Item Env:CUDA_VISIBLE_DEVICES }
& $python -B (Join-Path $PSScriptRoot "execute.py") --frozen $Frozen --out $Execution --authorization (Join-Path $Frozen "AUTHORIZATION.json")
$gpuExit = $LASTEXITCODE
if (!(Test-Path -LiteralPath (Join-Path $Execution "protocol.json"))) {
  throw "GPU work was not launched; preserve the admission failure and do not retry automatically."
}
# Even if a supervised workload stops, use only sealed complete cells.
& $cpu -B (Join-Path $PSScriptRoot "postprocess.py") --frozen $Frozen --execution $Execution --out $Analysis
if ($LASTEXITCODE -ne 0) { throw "Postprocess failed; raw receipts retained." }
$checks=@{}
Get-Content (Join-Path $ExistingCpu "SHA256SUMS.txt") | ForEach-Object {
  $pair = $_ -split "s+",2
  $checks[$pair[1].Trim()]=$pair[0]
}
foreach ($file in @("FINAL_AUGMENTATION_MATCHED_EFFECTS.csv","FINAL_AUGMENTATION_TRANSITIONS.csv","FINAL_UNKNOWN_P_AUGMENTATION.csv","FINAL_NORMAL_COST.csv","AUGMENTATION_CPU_ACCEPTANCE.json")) {
  $src=Join-Path $ExistingCpu $file
  if ((Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant() -ne $checks[$file]) { throw "Source SHA mismatch: $file" }
  Copy-Item -LiteralPath $src -Destination (Join-Path $Analysis $file)
}
& $plot -B (Join-Path $PSScriptRoot "figures.py") --frozen $Frozen --results $Analysis --out (Join-Path $Analysis "paper_figures")
if ($LASTEXITCODE -ne 0) { throw "Figure generation failed." }
& $cpu -B (Join-Path $PSScriptRoot "seal.py") --frozen $Frozen --results $Analysis --public $Public
if ($LASTEXITCODE -ne 0) { throw "Publication evidence seal failed." }
if ($gpuExit -ne 0) { Write-Output "Supervised GPU work stopped. Only actual COMPLETE cells are reported."; exit $gpuExit }

