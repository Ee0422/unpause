# Start the local Python video coach bridge for the Unpause web Practice Room
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe. Run 'python -m venv .venv' and install dependencies first."
    exit 1
}

Push-Location $RepoRoot
try {
    & $PythonExe "video_bridge\server.py" @args
}
finally {
    Pop-Location
}
