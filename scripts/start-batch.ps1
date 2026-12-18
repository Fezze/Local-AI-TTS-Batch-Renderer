param(
  [switch]$SkipDoctor
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$ForwardArgs = @($args)
$ModelFreeCommand = ($ForwardArgs -contains "-h") -or ($ForwardArgs -contains "--help")
if ($ModelFreeCommand) {
  & .\.venv\Scripts\python.exe .\run_tts_batch.py @ForwardArgs
} else {
  $Check = if ($SkipDoctor) { "skip" } else { "check" }
  & .\.venv\Scripts\python.exe .\scripts\launch.py batch $Check @ForwardArgs
}
exit $LASTEXITCODE
