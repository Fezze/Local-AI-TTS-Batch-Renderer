param(
  [string]$Python = "python",
  [switch]$Dev
)

$ErrorActionPreference = "Stop"
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
$Lock = New-Item -ItemType Directory -Path .setup-lock -ErrorAction Stop
try {
if ((Test-Path -LiteralPath .venv) -and ((Get-Item -LiteralPath .venv).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
  throw "Expected .venv to be a local directory."
}
$Probe = 'import pathlib,sys;sys.exit(not (sys.version_info >= (3,11) and pathlib.Path(sys.prefix).resolve()==pathlib.Path(sys.argv[1]).resolve()))'

$VenvReady = $false
if (Test-Path ".venv/Scripts/python.exe") {
  try {
    & .\.venv\Scripts\python.exe -I -c $Probe .venv
    $VenvReady = ($LASTEXITCODE -eq 0)
  } catch {
    throw
  }
}
if ((Test-Path ".venv") -and -not $VenvReady) {
  if (-not (Test-Path ".venv" -PathType Container)) { throw ".venv is not a directory" }
  $Backup = ".venv-backup-" + [guid]::NewGuid().ToString()
  Move-Item -LiteralPath .venv -Destination $Backup
  Write-Warning "Previous environment saved in $Backup"
}
if (-not $VenvReady) {
  & $Python -m venv .venv
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& .\.venv\Scripts\python.exe -I -c $Probe .venv
if ($LASTEXITCODE -ne 0) { throw "Expected Python 3.11+ in .venv." }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($Dev) {
  & .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& .\.venv\Scripts\python.exe scripts/check_runtime.py
if ($LASTEXITCODE -ne 0) {
  $GpuSpec = Get-Content requirements.txt | Where-Object { $_ -match '^onnxruntime-gpu==' }
  & .\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps $GpuSpec
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  & .\.venv\Scripts\python.exe scripts/check_runtime.py
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
} finally {
  Remove-Item -LiteralPath $Lock.FullName
}
} finally {
  Pop-Location
}
exit 0
