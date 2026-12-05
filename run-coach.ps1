# Run the video coach from the repo root using the shared venv
# Usage: .\run-coach.ps1   (or .\run-coach.ps1 -OutfitOnly)
param([switch]$OutfitOnly)

$python = "C:\Users\Admin\Downloads\CV\.venv\Scripts\python.exe"
$args = @("video\main.py")
if ($OutfitOnly) { $args += "--outfit-only" }

& $python @args
