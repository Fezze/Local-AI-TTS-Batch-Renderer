param(
    [string]$ProjectRoot = (Resolve-Path "$PSScriptRoot\..").Path,
    [string]$OutputDir = "out",
    [switch]$ClearResume
)

$ErrorActionPreference = "Stop"

$projectRootResolved = (Resolve-Path -LiteralPath $ProjectRoot).Path
$outputDirResolved = Join-Path $projectRootResolved $OutputDir
$batchTmpRoot = Join-Path $env:TEMP "local-tts-batch"

Write-Host "Project root: $projectRootResolved"

$python = Join-Path $projectRootResolved ".venv\Scripts\python.exe"
$pythonw = Join-Path $projectRootResolved ".venv\Scripts\pythonw.exe"
$projectPath = [regex]::Escape($projectRootResolved)
$script = '(?:"?(?:' + $projectPath + '[\\/]|\.([\\/]))?(?:md_to_audio|run_tts_batch)\.py"?)'
$launcher = '(?:"?(?:' + $projectPath + '[\\/]|\.[\\/])?scripts[\\/]launch\.py"?\s+(?:single|batch))'
$entry = '(?i)^(?:"[^"]+"|\S+)\s+(?:-u\s+)?(?:-m\s+local_tts_renderer\.(?:cli|worker_server|scheduler)|' + $script + '|' + $launcher + ')(?:\s|$)'
$processes = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'"
foreach ($process in $processes) {
    if (($process.ExecutablePath -ieq $python -or $process.ExecutablePath -ieq $pythonw) -and
        $process.CommandLine -match $entry) {
        $current = Get-Process -Id $process.ProcessId -ErrorAction SilentlyContinue
        if ($current -and $current.Path -ieq $process.ExecutablePath -and
            [math]::Abs(($current.StartTime - $process.CreationDate).TotalSeconds) -lt 1) {
            Write-Host "Stopping renderer PID $($current.Id)"
            Stop-Process -InputObject $current -Force
            $current.WaitForExit()
        }
    }
}

# Only remove sessions whose scheduler is gone and whose ownership is verified.
if (Test-Path -LiteralPath $batchTmpRoot) {
    foreach ($dir in (Get-ChildItem -LiteralPath $batchTmpRoot -Directory)) {
        if ($dir.Name -notmatch '^pid-(\d+)$' -or ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint)) { continue }
        $ownerId = [int]$Matches[1]
        $marker = Join-Path $dir.FullName 'owner.json'
        if (!(Test-Path -LiteralPath $marker -PathType Leaf)) { continue }
        try { $owner = Get-Content -LiteralPath $marker -Raw -Encoding UTF8 | ConvertFrom-Json }
        catch { continue }
        if ($owner.project -ine $projectRootResolved -or $owner.pid -ne $ownerId) { continue }
        if (Get-Process -Id $ownerId -ErrorAction SilentlyContinue) { continue }
        Remove-Item -LiteralPath $dir.FullName -Recurse -Force
    }
}

if ($ClearResume -and (Test-Path -LiteralPath $outputDirResolved)) {
    Write-Host "Removing resume checkpoints under: $outputDirResolved"
    Get-ChildItem -LiteralPath $outputDirResolved -Filter *.resume.json -Recurse -ErrorAction SilentlyContinue |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue }
}

Write-Host "Recovery completed."
