param(
  [switch]$SkipDoctor
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$ForwardArgs = @($args)
$ModelFreeCommand = $false
foreach ($Argument in $ForwardArgs) {
  if ($Argument -eq "-h" -or $Argument -eq "--help" -or $Argument -eq "--list-chapters" -or $Argument -eq "--wav-to-mp3" -or $Argument.StartsWith("--wav-to-mp3=")) {
    $ModelFreeCommand = $true
    break
  }
}
if ($ModelFreeCommand) {
  & .\.venv\Scripts\python.exe .\md_to_audio.py @ForwardArgs
} else {
  $Check = if ($SkipDoctor) { "skip" } else { "check" }
  & .\.venv\Scripts\python.exe .\scripts\launch.py single $Check @ForwardArgs
}
exit $LASTEXITCODE
