# AION API Edition — Standalone Launcher
# Runs completely independently from the original AION repository.

param(
    [int]$Port = 8100,
    [switch]$DevFrontend
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path "$Root\.env")) {
    Write-Host "Note: .env not found in $Root. Ensure AION_API_KEY is set in environment or .env." -ForegroundColor Yellow
}

$env:AION_PORT = "$Port"
$env:AION_WORKSPACE_DIR = "$Root\workspace"

if ($DevFrontend) {
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\frontend'; pnpm run dev -- --port 5174"
    Write-Host "Started Vite dev server at http://127.0.0.1:5174 (proxying /api to :$Port)" -ForegroundColor Cyan
} elseif (-not (Test-Path "$Root\frontend\dist\index.html")) {
    Write-Host "Building standalone frontend..." -ForegroundColor Cyan
    Push-Location "$Root\frontend"
    pnpm run build
    Pop-Location
}

Write-Host "Starting AION API Edition on http://127.0.0.1:$Port" -ForegroundColor Green
python -m backend.app
