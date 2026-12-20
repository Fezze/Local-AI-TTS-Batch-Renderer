[CmdletBinding(SupportsShouldProcess, ConfirmImpact='High')]
param(
    [string]$ProjectRoot = (Resolve-Path "$PSScriptRoot\..").Path,
    [switch]$Apply
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot "src/local_tts_renderer") -PathType Container)) {
    throw "Expected a renderer project root."
}
$Output = Get-Item -LiteralPath (Join-Path $ProjectRoot "out")
if (-not $Output.PSIsContainer -or ($Output.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw "Expected a regular output directory."
}
$Target = $Output.FullName
if (-not $Apply) {
    Write-Host "Preview only. The proposed Defender path exclusion is $Target"
    return
}
if (@((Get-MpPreference).ExclusionPath) -contains $Target) {
    Write-Host "The path is already excluded."
    return
}
if ($PSCmdlet.ShouldProcess($Target, "Exclude the output directory from Defender scans")) {
    $Record = Join-Path $ProjectRoot ("defender-change-" + [guid]::NewGuid().ToString() + ".json")
    Add-MpPreference -ExclusionPath $Target
    try {
        @{AddedPath = $Target} | ConvertTo-Json | Set-Content -LiteralPath $Record -Encoding UTF8
    } catch {
        Remove-MpPreference -ExclusionPath $Target
        throw
    }
    Write-Host "Change recorded in $Record"
}
