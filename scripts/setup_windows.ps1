# PharmaIntelligence Windows Setup Helper (PowerShell)
param(
    [switch]$WithDev,
    [switch]$CpuTorch
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not (Test-Path ".venv")) {
    py -3.11 -m venv .venv
}

$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
& $Py -m pip install --upgrade pip

if ($CpuTorch) {
    & $Py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
}

Set-Location (Join-Path $RepoRoot "backend")
if ($WithDev) {
    & $Py -m pip install -e ".[dev]" --no-build-isolation
} else {
    & $Py -m pip install -e . --no-build-isolation
}

Set-Location (Join-Path $RepoRoot "frontend")
npm install

Write-Host "Setup complete. Start backend with: cd backend && ..\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000"
Write-Host "Start frontend with: cd frontend && npm run dev"
